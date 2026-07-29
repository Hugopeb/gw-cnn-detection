"""Unit tests for the v2 multi-detector pieces in tfg_gw.strain.

Covers:
  * `intersect_segments` — two-pointer sweep used to build the H1∩L1 pool
    (decision 010). Edge cases: partial overlap, disjoint, nested, empty,
    touching boundaries, identity.
  * `build_good_segments` — single-detector branch reproduces v1 semantics;
    multi-detector branch reduces by pairwise intersection. Network is
    mocked via monkeypatch on `DataQualityFlag.fetch_open_data`.
  * `load_good_segments` — silent migration of pre-v2 caches that persisted
    `detector: str` instead of `detectors: list[str]`.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from tfg_gw import strain
from tfg_gw.strain import (
    GoodSegments,
    build_good_segments,
    intersect_segments,
    load_good_segments,
    save_good_segments,
)


# ────────────────────────────────────────────────────────────────────────────
# intersect_segments
# ────────────────────────────────────────────────────────────────────────────


def test_intersect_partial_overlap():
    a = [(0.0, 10.0), (20.0, 30.0)]
    b = [(5.0, 25.0)]
    assert intersect_segments(a, b) == [(5.0, 10.0), (20.0, 25.0)]


def test_intersect_disjoint_returns_empty():
    a = [(0.0, 10.0), (20.0, 30.0)]
    b = [(10.0, 15.0), (40.0, 50.0)]
    # (10.0, 15.0) touches (0,10) at the boundary; intersection has zero length → dropped.
    assert intersect_segments(a, b) == []


def test_intersect_nested():
    a = [(0.0, 100.0)]
    b = [(20.0, 30.0), (50.0, 60.0)]
    assert intersect_segments(a, b) == [(20.0, 30.0), (50.0, 60.0)]


def test_intersect_empty_inputs():
    assert intersect_segments([], [(0.0, 10.0)]) == []
    assert intersect_segments([(0.0, 10.0)], []) == []
    assert intersect_segments([], []) == []


def test_intersect_touching_boundary_drops_zero_length():
    """[0, 10) and [10, 20) share only the point 10 → empty intersection."""
    assert intersect_segments([(0.0, 10.0)], [(10.0, 20.0)]) == []


def test_partition_into_subchunks_drops_tail_and_is_disjoint():
    """Each segment is tiled with non-overlapping sub-chunks; tail < dur is dropped."""
    from tfg_gw.strain import partition_into_subchunks

    # 400 s segment with 128 s sub-chunks → 3 sub-chunks (384 s used, 16 s dropped).
    out = partition_into_subchunks([(1000.0, 1400.0)], subchunk_duration=128.0)
    assert out == [(1000.0, 1128.0), (1128.0, 1256.0), (1256.0, 1384.0)]

    # Multi-segment: each segment tiled independently; output remains pairwise disjoint.
    out = partition_into_subchunks(
        [(0.0, 256.0), (1000.0, 1300.0)],
        subchunk_duration=100.0,
    )
    assert out == [(0.0, 100.0), (100.0, 200.0),
                   (1000.0, 1100.0), (1100.0, 1200.0), (1200.0, 1300.0)]
    # Pairwise disjoint check.
    for i, (a_s, a_e) in enumerate(out):
        for b_s, b_e in out[i + 1:]:
            assert a_e <= b_s or b_e <= a_s


def test_partition_into_subchunks_segment_shorter_than_dur_yields_nothing():
    from tfg_gw.strain import partition_into_subchunks

    assert partition_into_subchunks([(0.0, 50.0)], subchunk_duration=128.0) == []


def test_intersect_identity():
    a = [(0.0, 5.0), (10.0, 15.0), (20.0, 25.0)]
    assert intersect_segments(a, a) == a


def test_intersect_preserves_sorted_non_overlapping_invariant():
    """Output remains sorted by start and non-overlapping for any well-formed input."""
    a = [(0.0, 50.0), (60.0, 100.0)]
    b = [(10.0, 20.0), (30.0, 40.0), (70.0, 90.0)]
    out = intersect_segments(a, b)
    assert out == [(10.0, 20.0), (30.0, 40.0), (70.0, 90.0)]
    starts = [s for s, _ in out]
    assert starts == sorted(starts)
    for (_, e1), (s2, _) in zip(out, out[1:]):
        assert e1 <= s2


# ────────────────────────────────────────────────────────────────────────────
# build_good_segments — mocked network
# ────────────────────────────────────────────────────────────────────────────


class _FakeFlag:
    """Minimal stand-in for gwpy.segments.DataQualityFlag returned by
    `fetch_open_data`. The strain code only reads `.active` and treats each
    element as a (start, end) indexable.
    """
    def __init__(self, active):
        self.active = active


def _fake_fetcher(per_detector_segments):
    """Build a fake `fetch_open_data` that returns segments keyed by `H1_CBC_CAT1`/`L1_CBC_CAT1`."""
    def _fake(flag_name, run_start, run_end):
        # `flag_name` is like "L1_CBC_CAT1"; first token is the detector code.
        detector = flag_name.split("_", 1)[0]
        active = [
            seg for seg in per_detector_segments.get(detector, [])
            if seg[0] >= run_start and seg[1] <= run_end
        ]
        return _FakeFlag(active)
    return _fake


@pytest.fixture
def patch_fetcher(monkeypatch):
    """Patch the network call site used by build_good_segments."""
    def _install(per_detector_segments):
        # `build_good_segments` does `from gwpy.segments import DataQualityFlag`
        # at module import time and calls `DataQualityFlag.fetch_open_data(...)`.
        # We patch the bound classmethod on the class object referenced by `strain`.
        monkeypatch.setattr(
            strain.DataQualityFlag,
            "fetch_open_data",
            staticmethod(_fake_fetcher(per_detector_segments)),
        )
    return _install


# A run window large enough to swallow our synthetic segments and cleanly miss
# every GWTC-1 event (all GWTC-1 events live near GPS ~1.13e9 / ~1.18e9).
_FAKE_RUN = (1_000_000.0, 1_001_000.0)


def test_build_good_segments_single_detector_v1_behaviour(patch_fetcher):
    """detectors=("L1",) skips intersection; output is L1's CBC_CAT1 minus event/duration filters."""
    segs = [
        (1_000_100.0, 1_000_500.0),  # 400 s, kept
        (1_000_600.0, 1_000_700.0),  # 100 s, dropped by min_duration=256
    ]
    patch_fetcher({"L1": segs})

    gs = build_good_segments(
        detectors=("L1",),
        runs=[_FAKE_RUN],
        min_duration=256.0,
        event_buffer=0.0,
    )
    assert gs.detectors == ("L1",)
    assert gs.segments == [(1_000_100.0, 1_000_500.0)]


def test_build_good_segments_multi_detector_intersects(patch_fetcher):
    """detectors=("H1","L1") returns the pairwise intersection minus filters."""
    patch_fetcher({
        "H1": [(1_000_100.0, 1_000_900.0)],          # one wide block
        "L1": [(1_000_200.0, 1_000_400.0),           # 200 s — dropped
               (1_000_500.0, 1_000_850.0)],          # 350 s — kept
    })

    gs = build_good_segments(
        detectors=("H1", "L1"),
        runs=[_FAKE_RUN],
        min_duration=256.0,
        event_buffer=0.0,
    )
    assert gs.detectors == ("H1", "L1")
    # Intersection of the two lists, then min_duration filter:
    #   ∩ = [(200,400), (500,850)] — first dropped (200<256), second kept.
    assert gs.segments == [(1_000_500.0, 1_000_850.0)]


def test_build_good_segments_string_detector_promoted(patch_fetcher):
    """Passing a bare string `detectors="L1"` is tolerated and behaves as ("L1",)."""
    patch_fetcher({"L1": [(1_000_100.0, 1_000_500.0)]})

    gs = build_good_segments(
        detectors="L1",  # type: ignore[arg-type]
        runs=[_FAKE_RUN],
        min_duration=256.0,
        event_buffer=0.0,
    )
    assert gs.detectors == ("L1",)
    assert gs.segments == [(1_000_100.0, 1_000_500.0)]


def test_build_good_segments_empty_detectors_raises():
    with pytest.raises(ValueError, match="non-empty"):
        build_good_segments(detectors=())


# ────────────────────────────────────────────────────────────────────────────
# load_good_segments — schema migration
# ────────────────────────────────────────────────────────────────────────────


def _write_json(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload))


def test_load_good_segments_v1_schema_promotes_detector_to_tuple(tmp_path):
    """Old caches stored `detector: "L1"`; load must promote to `detectors=("L1",)`."""
    cache = tmp_path / "good_segments_L1.json"
    _write_json(cache, {
        "detector": "L1",  # legacy key
        "cat_flag": "CBC_CAT1",
        "min_duration": 256.0,
        "event_buffer": 64.0,
        "runs": [[1_000_000.0, 1_001_000.0]],
        "segments": [[1_000_100.0, 1_000_500.0]],
    })

    gs = load_good_segments(cache)
    assert gs.detectors == ("L1",)
    assert gs.segments == [(1_000_100.0, 1_000_500.0)]
    assert gs.cat_flag == "CBC_CAT1"


def test_load_good_segments_v2_schema_reads_detectors_list(tmp_path):
    cache = tmp_path / "good_segments_H1_L1.json"
    _write_json(cache, {
        "detectors": ["H1", "L1"],
        "cat_flag": "CBC_CAT1",
        "min_duration": 256.0,
        "event_buffer": 64.0,
        "runs": [[1_000_000.0, 1_001_000.0]],
        "segments": [[1_000_500.0, 1_000_850.0]],
    })

    gs = load_good_segments(cache)
    assert gs.detectors == ("H1", "L1")
    assert gs.segments == [(1_000_500.0, 1_000_850.0)]


def test_save_then_load_roundtrip(tmp_path):
    cache = tmp_path / "good_segments_roundtrip.json"
    original = GoodSegments(
        segments=[(1_000_100.0, 1_000_500.0)],
        detectors=("H1", "L1"),
        cat_flag="CBC_CAT1",
        min_duration=256.0,
        event_buffer=64.0,
        runs=[(1_000_000.0, 1_001_000.0)],
    )
    save_good_segments(original, cache)
    loaded = load_good_segments(cache)
    assert loaded == original


# ────────────────────────────────────────────────────────────────────────────
# _retry_network — transient-failure resilience for GWOSC fetches
# ────────────────────────────────────────────────────────────────────────────


def test_retry_network_recovers_after_transient_failures(monkeypatch):
    """Two retryable failures, then success → wrapper returns the success value."""
    import requests.exceptions

    monkeypatch.setattr("time.sleep", lambda _s: None)

    calls = {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise requests.exceptions.ConnectionError("simulated drop")
        return "ok"

    assert strain._retry_network(flaky) == "ok"
    assert calls["n"] == 3


def test_retry_network_propagates_non_retryable():
    """A non-network exception is raised immediately, no retry."""
    calls = {"n": 0}

    def boom():
        calls["n"] += 1
        raise ValueError("not a network error")

    with pytest.raises(ValueError):
        strain._retry_network(boom)
    assert calls["n"] == 1


def test_retry_network_gives_up_after_max_attempts(monkeypatch):
    """After 6 failures the underlying exception is re-raised."""
    import requests.exceptions

    monkeypatch.setattr("time.sleep", lambda _s: None)

    calls = {"n": 0}

    def always_fails():
        calls["n"] += 1
        raise requests.exceptions.ConnectionError("simulated drop")

    with pytest.raises(requests.exceptions.ConnectionError):
        strain._retry_network(always_fails)
    assert calls["n"] == 6
