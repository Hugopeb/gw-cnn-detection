"""GWOSC strain fetching and good-segment selection (decision 003.2, 003.9).

Pipeline:
  1. Pre-compute a list of CBC_CAT1 science segments minus event exclusions and segments
     shorter than the minimum sub-chunk duration. Persist as JSON (one-time cost).
  2. Sampler draws sub-chunks uniformly in GPS time over the pooled good-segment duration.
  3. Each sub-chunk is fetched from GWOSC (cached locally) and handed to the dataset
     builder, which rejects it if it contains NaN.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests.exceptions
import urllib3.exceptions
from gwpy.segments import DataQualityFlag
from gwpy.timeseries import TimeSeries
from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from tfg_gw.catalog import event_exclusion_windows
from tfg_gw.config import (
    CBC_CAT_FLAG,
    DETECTORS,
    EVENT_EXCLUSION_BUFFER,
    GOOD_SEGMENTS_PATH,
    MIN_SEGMENT_DURATION,
    O1_END_GPS,
    O1_START_GPS,
    O2_END_GPS,
    O2_START_GPS,
    SAMPLE_RATE,
    STRAIN_CACHE_DIR,
    SUBCHUNK_DURATION,
)

log = logging.getLogger(__name__)


# GWOSC's own gwosc.api.v2 retries on HTTP error codes, but TCP-level drops
# (RemoteDisconnected, ChunkedEncoding, connection-reset) bubble up as
# requests.ConnectionError and aren't retried. On a 2-3 h signal-generation
# run that fetches 1500+ chunks one drop kills the whole job (incident
# 6816364, 2026-05-05).
_RETRYABLE_NETWORK = (
    requests.exceptions.ConnectionError,
    requests.exceptions.Timeout,
    requests.exceptions.ChunkedEncodingError,
    urllib3.exceptions.ProtocolError,
    ConnectionResetError,
)


def _retry_network(fn, *args, **kwargs):
    """Run `fn(*args, **kwargs)` with exponential-backoff retry on transient TCP failures.

    Six attempts, 4 → 60 s backoff. Logs each failed attempt at WARNING.
    Non-network exceptions propagate immediately.
    """
    for attempt in Retrying(
        stop=stop_after_attempt(6),
        wait=wait_exponential(multiplier=2, min=4, max=60),
        retry=retry_if_exception_type(_RETRYABLE_NETWORK),
        before_sleep=before_sleep_log(log, logging.WARNING),
        reraise=True,
    ):
        with attempt:
            return fn(*args, **kwargs)


def observing_run_ranges() -> list[tuple[float, float]]:
    """GPS ranges for O1 and O2."""
    return [(O1_START_GPS, O1_END_GPS), (O2_START_GPS, O2_END_GPS)]


# ────────────────────────────────────────────────────────────────────────────
# Strain fetch (with on-disk cache)
# ────────────────────────────────────────────────────────────────────────────


def fetch_strain(
    start_gps: float,
    end_gps: float,
    detector: str = DETECTORS[0],
    *,
    use_cache: bool = True,
) -> TimeSeries:
    """Download (or load from cache) `detector` strain for [start_gps, end_gps).

    `detector` defaults to ``DETECTORS[0]`` to keep v1 callers working during
    the v2 migration. Cache key includes ``detector`` so H1 and L1 segments at
    the same GPS interval don't collide. Bloque C (dataset.py) explicitly
    passes ``detector`` for both channels.
    """
    STRAIN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = (
        STRAIN_CACHE_DIR
        / f"{detector}-{int(start_gps)}-{int(end_gps - start_gps)}.hdf5"
    )
    if use_cache and cache_path.exists():
        log.debug("cache hit: %s", cache_path.name)
        return TimeSeries.read(cache_path, format="hdf5")

    log.info("fetching %s [%d, %d) from GWOSC", detector, int(start_gps), int(end_gps))
    ts = _retry_network(
        TimeSeries.fetch_open_data,
        detector,
        start_gps,
        end_gps,
        sample_rate=SAMPLE_RATE,
        cache=True,
        verbose=False,
    )

    if use_cache:
        ts.write(cache_path, format="hdf5", overwrite=True)
    return ts


# ────────────────────────────────────────────────────────────────────────────
# Good-segment precompute (CBC_CAT1 ∩ run ∖ event exclusions, filtered by duration)
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class GoodSegments:
    """Pooled list of (start, end) GPS intervals, plus metadata for versioning.

    `detectors` is a tuple. When `len(detectors) == 1`, `segments` is that single
    detector's CBC_CAT1 minus event exclusions (the v1 behaviour). When
    `len(detectors) > 1`, `segments` is the **intersection** of the per-detector
    CBC_CAT1 across all listed detectors, minus event exclusions — i.e. the GPS
    intervals where every detector in `detectors` is in science mode at CAT1
    simultaneously. v2 default (decision 010): `("H1", "L1")`.
    """
    segments: list[tuple[float, float]]
    detectors: tuple[str, ...]
    cat_flag: str
    min_duration: float
    event_buffer: float
    runs: list[tuple[float, float]]

    @property
    def total_duration(self) -> float:
        return sum(e - s for s, e in self.segments)


def _subtract_exclusions(
    segs: list[tuple[float, float]],
    exclusions: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Remove overlap of each exclusion window from segs. Returns a new list."""
    if not exclusions:
        return list(segs)
    out: list[tuple[float, float]] = []
    for s, e in segs:
        pieces = [(s, e)]
        for ex_s, ex_e in exclusions:
            new_pieces: list[tuple[float, float]] = []
            for ps, pe in pieces:
                if ex_e <= ps or ex_s >= pe:
                    new_pieces.append((ps, pe))
                    continue
                if ex_s > ps:
                    new_pieces.append((ps, ex_s))
                if ex_e < pe:
                    new_pieces.append((ex_e, pe))
            pieces = new_pieces
        out.extend(pieces)
    return out


def intersect_segments(
    a: list[tuple[float, float]],
    b: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Intersection of two interval lists. Inputs assumed sorted by start, non-overlapping.

    Two-pointer sweep, O(|a| + |b|). Output preserves the same invariants
    (sorted by start, non-overlapping). Used to build the H1∩L1 coincident pool.
    """
    out: list[tuple[float, float]] = []
    i = j = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if s < e:
            out.append((s, e))
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return out


def build_good_segments(
    *,
    detectors: tuple[str, ...] = DETECTORS,
    cat_flag: str = CBC_CAT_FLAG,
    min_duration: float = MIN_SEGMENT_DURATION,
    event_buffer: float = EVENT_EXCLUSION_BUFFER,
    runs: list[tuple[float, float]] | None = None,
) -> GoodSegments:
    """Query GWOSC for `detectors`' CBC_CAT1 across O1+O2, intersect, subtract events, filter.

    This hits the network once per detector — call sparingly. Cache via
    `save_good_segments`. For multi-detector calls (e.g. ("H1", "L1")) the
    intersection is the GPS intervals where every detector is in CBC_CAT1
    simultaneously; per the v2 design (decision 010) this is the canonical
    coincident pool.
    """
    if isinstance(detectors, str):  # tolerate single-string callers
        detectors = (detectors,)
    if not detectors:
        raise ValueError("detectors must be non-empty")
    if runs is None:
        runs = observing_run_ranges()

    per_detector: dict[str, list[tuple[float, float]]] = {}
    for detector in detectors:
        flag_name = f"{detector}_{cat_flag}"
        active: list[tuple[float, float]] = []
        for run_start, run_end in runs:
            log.info("querying %s for [%d, %d)…", flag_name, int(run_start), int(run_end))
            flag = _retry_network(
                DataQualityFlag.fetch_open_data, flag_name, run_start, run_end #EXCLUSION: CBC_CAT1
            )
            for seg in flag.active:
                active.append((float(seg[0]), float(seg[1])))
        active.sort()
        per_detector[detector] = active
        log.info("  %s active: %d segments, %.1f h", detector, len(active),
                 sum(e - s for s, e in active) / 3600.0)

    if len(detectors) == 1:
        all_active = per_detector[detectors[0]]
    else:
        # Reduce by pairwise intersection across the tuple.
        all_active = per_detector[detectors[0]]
        for det in detectors[1:]:
            all_active = intersect_segments(all_active, per_detector[det]) # EXCLUSION: Intersect H1/L1 segments
        log.info("after intersection: %d segments, %.1f h",
                 len(all_active), sum(e - s for s, e in all_active) / 3600.0)

    # EXCLUSIONS: GWTC-1 events | segments > 128s 
    exclusions = event_exclusion_windows(event_buffer)
    after_excl = _subtract_exclusions(all_active, exclusions)
    filtered = [(s, e) for s, e in after_excl if (e - s) >= min_duration]
    filtered.sort()

    log.info(
        "good segments (%s): %d (total %.1f h)",
        "+".join(detectors),
        len(filtered),
        sum(e - s for s, e in filtered) / 3600.0,
    )
    return GoodSegments(
        segments=filtered,
        detectors=tuple(detectors),
        cat_flag=cat_flag,
        min_duration=min_duration,
        event_buffer=event_buffer,
        runs=list(runs),
    )


def save_good_segments(gs: GoodSegments, path: Path = GOOD_SEGMENTS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "detectors": list(gs.detectors),
        "cat_flag": gs.cat_flag,
        "min_duration": gs.min_duration,
        "event_buffer": gs.event_buffer,
        "runs": gs.runs,
        "segments": gs.segments,
    }
    path.write_text(json.dumps(payload, indent=2))
    log.info("wrote %s (%d segments)", path, len(gs.segments))


def load_good_segments(path: Path = GOOD_SEGMENTS_PATH) -> GoodSegments:
    payload = json.loads(path.read_text())
    # Schema migration: pre-v2 files persisted `detector: str`; v2 uses `detectors: list[str]`.
    if "detectors" in payload:
        detectors = tuple(payload["detectors"])
    else:
        detectors = (payload["detector"],)
    return GoodSegments(
        segments=[tuple(x) for x in payload["segments"]],
        detectors=detectors,
        cat_flag=payload["cat_flag"],
        min_duration=payload["min_duration"],
        event_buffer=payload["event_buffer"],
        runs=[tuple(x) for x in payload["runs"]],
    )


def ensure_good_segments(
    path: Path = GOOD_SEGMENTS_PATH,
    *,
    force_rebuild: bool = False,
) -> GoodSegments:
    """Load from disk if present; otherwise build, save, return."""
    if path.exists() and not force_rebuild:
        return load_good_segments(path)
    gs = build_good_segments()
    save_good_segments(gs, path)
    return gs


# ────────────────────────────────────────────────────────────────────────────
# Partition for background split (decision 005): disjoint from train/val/test
# ────────────────────────────────────────────────────────────────────────────


def reserve_background_segments(
    gs: GoodSegments,
    background_duration_s: float,
) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
    """Split the good-segments list by total duration: last N s go to background.

    Deterministic: takes from the tail of each segment, starting from the latest segment
    in GPS time, until `background_duration_s` is met. Returns (train_pool, background_pool).
    """
    remaining = background_duration_s
    background: list[tuple[float, float]] = []
    train_pool: list[tuple[float, float]] = []

    for s, e in reversed(gs.segments):
        if remaining <= 0:
            train_pool.append((s, e))
            continue
        take = min(e - s, remaining)
        bg_start = e - take
        background.append((bg_start, e))
        remaining -= take
        if bg_start > s:
            train_pool.append((s, bg_start))

    background.reverse()
    train_pool.reverse()
    return train_pool, background


# ────────────────────────────────────────────────────────────────────────────
# GPS-uniform sub-chunk sampler (decision 003.9)
# ────────────────────────────────────────────────────────────────────────────


def iter_subchunks(
    segments: list[tuple[float, float]],
    rng: np.random.Generator,
    *,
    subchunk_duration: float = SUBCHUNK_DURATION,
) -> Iterator[tuple[float, float]]:
    """Infinite generator of sub-chunk (start, end) windows drawn GPS-uniform.

    Each good-segment is weighted by its duration, and within each draw the sub-chunk start
    is uniform within `[seg_start, seg_end - subchunk_duration]`.
    """
    usable = [(s, e, e - s) for s, e in segments if (e - s) >= subchunk_duration]
    if not usable:
        raise ValueError(
            f"no segment ≥ {subchunk_duration} s; increase MIN_SEGMENT_DURATION or lower SUBCHUNK_DURATION"
        )
    starts = np.array([s for s, _, _ in usable])
    ends = np.array([e for _, e, _ in usable])
    weights = np.array([w for _, _, w in usable], dtype=np.float64)
    cdf = np.cumsum(weights) / weights.sum()

    while True:
        i = int(np.searchsorted(cdf, rng.random()))
        if i >= len(usable):
            i = len(usable) - 1
        start = float(rng.uniform(starts[i], ends[i] - subchunk_duration))
        yield start, start + subchunk_duration


def partition_into_subchunks(
    segments: list[tuple[float, float]],
    *,
    subchunk_duration: float = SUBCHUNK_DURATION,
) -> list[tuple[float, float]]:
    """Tile each segment with non-overlapping ``subchunk_duration``-second windows.

    For a segment of duration ``D``, returns ``floor(D / subchunk_duration)``
    contiguous sub-chunks anchored at the segment start; the trailing
    ``D mod subchunk_duration`` seconds are dropped. Output sub-chunks are
    pairwise disjoint across the whole pool.

    The dataset orchestrator uses this to pre-allocate sub-chunks across
    train / val / test_synthetic before sampling, so the three splits are
    guaranteed disjoint at the GPS-strain level — replacing the old
    ``iter_subchunks`` GPS-uniform sampler that drew each split independently
    and admitted partial overlaps between splits (~3% of val/test_synthetic
    sub-chunks landed within ±128 s of a train sub-chunk).
    """
    out: list[tuple[float, float]] = []
    for s, e in segments:
        n = int((e - s) // subchunk_duration)
        for k in range(n):
            sub_s = s + k * subchunk_duration
            out.append((sub_s, sub_s + subchunk_duration))
    return out
