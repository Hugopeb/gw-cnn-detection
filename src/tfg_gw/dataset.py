"""Orchestrator: generate all splits and write the HDF5 file (v2 multi-detector).

Per decisions 003.9, 003.11 (v1) and 010 (v2 H1+L1 coincidence):
  • Sub-chunks of SUBCHUNK_DURATION seconds are drawn GPS-uniform from the precomputed
    H1∩L1 CBC_CAT1 good-segments list.
  • For each accepted sub-chunk we fetch the **same** GPS interval on every detector
    in DETECTORS, estimate one PSD per detector, and condition each chunk
    independently. Sub-chunks where any detector contains NaN or fails to fetch are
    skipped — the network needs both channels intact to learn coincidence.
  • K = SAMPLES_PER_SUBCHUNK dataset samples are sliced from the conditioned chunks at
    the same offsets, inside SUBCHUNK_EDGE_BUFFER margin.

Each sample (per decision 010 Q1):
  • noise-only: per-detector slice from each conditioned chunk → labelled 0
  • signal:     same waveform projected into every detector with its own F+, F× and
                its own light-travel offset Δt_d (decision 010 Q4); placed in each
                detector's window with merger at peak_time_s_geo + Δt_d; rescaled by a
                **single** factor scale = ρ_target / ρ_net,raw applied to every channel
                so the physical ρ_H1/ρ_L1 ratio is preserved; conditioned independently
                per detector and summed onto each detector's noise window.

The HDF5 strain layout is `(N, n_detectors, SAMPLES_PER_WINDOW)`. Background split
(decision 005) is noise-only and drawn from a disjoint reserved pool — also per
detector.
"""
from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import h5py
import numpy as np
from tqdm import tqdm

from tfg_gw import injection, preprocessing, strain, waveform
from tfg_gw.config import (
    BACKGROUND_DURATION_S,
    DATASET_PATH,
    DATASET_VERSION,
    DEFAULT_SEED,
    DETECTORS,
    GLITCH_FRACTION,
    KIND_GLITCH,
    KIND_NOISE,
    KIND_SIGNAL,
    N_BACKGROUND,
    N_DETECTORS,
    PARAMS_DTYPE,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLES_PER_SUBCHUNK,
    SAMPLES_PER_WINDOW,
    SAMPLE_RATE,
    SIGNAL_FRACTION,
    SPLITS,
    SUBCHUNK_DURATION,
    SUBCHUNK_EDGE_BUFFER,
    SplitConfig,
)


# How many sub-chunks above the nominal need-count we hand to each split,
# to absorb GWOSC fetch failures and NaN drops without re-using sub-chunks
# from another split's quota. Picked from empirical drop rates on the v1
# big runs (~0–2% NaN/fetch drop) plus comfortable headroom.
_SUBCHUNK_OVERSAMPLE_FACTOR = 1.5

log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Sub-chunk pool — fetch every detector, NaN reject any, PSD per detector,
# yield (chunks_per_det, psds_per_det, gps_start)
# ────────────────────────────────────────────────────────────────────────────


def _iter_noise_chunks(
    subchunks: Iterable[tuple[float, float]],
) -> Iterator[tuple[dict[str, np.ndarray], dict[str, np.ndarray], float]]:
    """Yield ``({det: processed_chunk}, {det: psd}, gps_start)`` for each accepted sub-chunk.

    Consumes ``subchunks`` in order — the caller decides the sampling strategy
    (random GPS-uniform via ``strain.iter_subchunks`` for the disjoint background
    pool; pre-partitioned + shuffled non-overlapping list for the labeled splits,
    so train / val / test_synthetic stay disjoint at the GPS-strain level).

    A sub-chunk is accepted only if **every** detector in DETECTORS fetches without
    error and contains no NaN. Each detector's chunk is whitened + bandpassed
    independently against its own PSD (decision 003.11 per channel). The chunk-native
    PSD is yielded unchanged so signal builders can reuse it for SNR computation and
    for whitening scaled waveforms separately (linearity of whitening).
    """
    for start, end in subchunks:
        try:
            timeseries_per_det = {
                d: strain.fetch_strain(start, end, detector=d) for d in DETECTORS
            }
        except Exception as exc:  # noqa: BLE001 — GWOSC sporadic failures; skip chunk.
            log.warning("fetch failed [%d, %d): %s", int(start), int(end), exc)
            continue

        arrs: dict[str, np.ndarray] = {}
        any_nan = False
        for d, ts in timeseries_per_det.items():
            arr = np.asarray(ts.value, dtype=np.float64)
            if np.any(np.isnan(arr)):
                log.debug("skip sub-chunk with NaN at %d on %s", int(start), d)
                any_nan = True
                break
            arrs[d] = arr
        if any_nan:
            continue

        psds: dict[str, np.ndarray] = {d: preprocessing.estimate_psd(arr) for d, arr in arrs.items()}
        processed: dict[str, np.ndarray] = {
            d: preprocessing.condition(arrs[d], psds[d]) for d in DETECTORS
        }
        # Use the first detector's t0 as the chunk GPS start; all fetches share the
        # same [start, end) window so they're aligned.
        gps_start = float(next(iter(timeseries_per_det.values())).t0.value)
        yield processed, psds, gps_start


def _draw_sample_indices(
    rng: np.random.Generator,
    k: int,
    subchunk_samples: int,
) -> np.ndarray:
    """Return k start indices inside a sub-chunk, respecting edge buffers."""
    edge_samples = int(SUBCHUNK_EDGE_BUFFER * SAMPLE_RATE)
    low = edge_samples
    high = subchunk_samples - edge_samples - SAMPLES_PER_WINDOW
    return rng.integers(low, high, size=k, endpoint=True)


# ────────────────────────────────────────────────────────────────────────────
# Sample builders
# ────────────────────────────────────────────────────────────────────────────


def _build_signal_sample(
    noise_windows: dict[str, np.ndarray],
    psds: dict[str, np.ndarray],
    target_snr_net: float,
    gps_time: float,
    gps_chunk_start: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(strain[n_det, T], params)`` for one signal sample.

    `noise_windows` and `psds` are dicts keyed by detector. Each `noise_windows[d]` is
    already conditioned (sliced from a pre-whitened chunk per 003.11). One waveform +
    sky position is sampled, projected to every detector, time-shifted by Δt_d
    (light-travel from geocentre), placed in each window, and rescaled by a single
    network factor (decision 010 Q1).
    """
    m1, m2 = waveform.sample_bbh_masses(rng)
    extr = waveform.sample_extrinsic(rng)
    hp, hc = waveform.generate_bbh_waveform(m1, m2, distance_mpc=1.0)
    per_det_signal_raw = injection.project_to_detectors(
        hp, hc, extr["ra"], extr["dec"], extr["psi"], gps_time,
    )
    peak_time_s_geo = float(rng.uniform(PEAK_PLACEMENT_MIN, PEAK_PLACEMENT_MAX))

    placed: dict[str, np.ndarray] = {}
    for d in DETECTORS:
        dt_d = injection.time_delay_from_earth_center(
            extr["ra"], extr["dec"], gps_time, d,
        )
        placed[d] = injection.place_signal_in_window(
            per_det_signal_raw[d], peak_time_s_geo + dt_d,
        )

    rho_net_raw, _ = injection.compute_network_snr(placed, psds)
    if not np.isfinite(rho_net_raw) or rho_net_raw <= 0:
        # Both detectors in geometric null simultaneously — extremely rare for two
        # non-coplanar IFOs but possible at exact angles. Resample sky.
        return _build_signal_sample(
            noise_windows, psds, target_snr_net, gps_time, gps_chunk_start, rng,
        )
    scale = target_snr_net / rho_net_raw

    scaled = {d: (placed[d] * scale).astype(np.float32) for d in DETECTORS}
    rho_net_achieved, rho_per_det = injection.compute_network_snr(scaled, psds)
    signal_processed = {d: preprocessing.condition(scaled[d], psds[d]) for d in DETECTORS}

    sample = np.stack(
        [(noise_windows[d] + signal_processed[d]).astype(np.float32) for d in DETECTORS],
        axis=0,
    )

    d_eff_per_det = {
        d: injection.effective_distance_mpc(
            extr["ra"], extr["dec"], extr["psi"], extr["iota"],
            gps_time, reference_distance_mpc=1.0, detector=d,
        ) / scale
        for d in DETECTORS
    }

    params = np.array(
        (
            m1, m2,
            target_snr_net,
            rho_per_det.get("H1", np.nan), rho_per_det.get("L1", np.nan),
            d_eff_per_det.get("H1", np.nan), d_eff_per_det.get("L1", np.nan),
            extr["ra"], extr["dec"], extr["psi"], extr["iota"], peak_time_s_geo,
            gps_chunk_start,
        ),
        dtype=PARAMS_DTYPE,
    )
    return sample, params


def _build_glitch_sample(
    noise_windows: dict[str, np.ndarray],
    psds: dict[str, np.ndarray],
    target_snr_loud: float,
    gps_time: float,
    gps_chunk_start: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(strain[n_det, T], params)`` for one single-detector glitch negative (v3).

    A CBC chirp is sampled exactly as for a signal but injected into **one** detector
    only (chosen uniformly from DETECTORS); the other detector keeps its pure
    conditioned noise window. Morphologically identical to a real signal in the loud
    channel — the hardest possible negative, forcing the network to learn the H1↔L1
    coincidence veto instead of an amplitude shortcut (decision 013). The waveform is
    rescaled so the loud detector's single-detector SNR equals ``target_snr_loud``.
    Labelled 0 / kind=KIND_GLITCH by the caller.
    """
    loud = DETECTORS[int(rng.integers(0, N_DETECTORS))]

    m1, m2 = waveform.sample_bbh_masses(rng)
    extr = waveform.sample_extrinsic(rng)
    hp, hc = waveform.generate_bbh_waveform(m1, m2, distance_mpc=1.0)

    # Single-detector injection: project + place only in the loud detector. No
    # light-travel alignment — there is no coincident second channel.
    h_loud = injection.project_polarizations(
        hp, hc, extr["ra"], extr["dec"], extr["psi"], gps_time, detector=loud,
    )
    peak_time_s = float(rng.uniform(PEAK_PLACEMENT_MIN, PEAK_PLACEMENT_MAX))
    placed = injection.place_signal_in_window(h_loud, peak_time_s)

    rho_raw = injection.compute_optimal_snr(placed, psds[loud])
    if not np.isfinite(rho_raw) or rho_raw <= 0:
        # Exact antenna-pattern null for the chosen detector — resample the sky
        # (mirrors _build_signal_sample). Measure-zero but possible at exact angles.
        return _build_glitch_sample(
            noise_windows, psds, target_snr_loud, gps_time, gps_chunk_start, rng,
        )
    scale = target_snr_loud / rho_raw
    scaled = (placed * scale).astype(np.float32)
    rho_achieved = injection.compute_optimal_snr(scaled, psds[loud])
    signal_processed = preprocessing.condition(scaled, psds[loud])

    # Loud detector = noise + chirp; quiet detector = pure conditioned noise.
    sample = np.stack(
        [
            (noise_windows[d] + signal_processed).astype(np.float32)
            if d == loud
            else noise_windows[d].astype(np.float32, copy=False)
            for d in DETECTORS
        ],
        axis=0,
    )

    d_eff_loud = injection.effective_distance_mpc(
        extr["ra"], extr["dec"], extr["psi"], extr["iota"],
        gps_time, reference_distance_mpc=1.0, detector=loud,
    ) / scale

    # Single-detector injection ⇒ the "network" SNR is the loud per-detector SNR.
    # The quiet detector's per-detector SNR is exactly 0 (no signal injected there);
    # keeping it 0.0 — not NaN — preserves √(ρ_H1²+ρ_L1²)=ρ_opt so the network-SNR
    # consistency sanity check still holds for glitch rows.
    rho_h1 = rho_achieved if loud == "H1" else 0.0
    rho_l1 = rho_achieved if loud == "L1" else 0.0
    d_eff_h1 = d_eff_loud if loud == "H1" else np.nan
    d_eff_l1 = d_eff_loud if loud == "L1" else np.nan

    params = np.array(
        (
            m1, m2,
            rho_achieved,
            rho_h1, rho_l1,
            d_eff_h1, d_eff_l1,
            extr["ra"], extr["dec"], extr["psi"], extr["iota"], peak_time_s,
            gps_chunk_start,
        ),
        dtype=PARAMS_DTYPE,
    )
    return sample, params


def _build_noise_sample(
    noise_windows: dict[str, np.ndarray], gps_chunk_start: float = float("nan"),
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(strain[n_det, T], params)`` for one noise sample."""
    from tfg_gw.config import _make_noise_params
    sample = np.stack(
        [noise_windows[d].astype(np.float32, copy=False) for d in DETECTORS], axis=0,
    )
    return sample, _make_noise_params(gps_chunk_start)


# ────────────────────────────────────────────────────────────────────────────
# Splits
# ────────────────────────────────────────────────────────────────────────────


def build_split(
    split: SplitConfig,
    rng: np.random.Generator,
    subchunks: list[tuple[float, float]],
) -> dict:
    """Generate all samples for one labeled split. Samples come in sub-chunk batches of K.

    ``subchunks`` is the pre-allocated list of disjoint (start, end) windows assigned
    to this split by ``build_full_dataset``. They are consumed in order; sub-chunks
    that fail GWOSC fetch or contain NaN are skipped silently. If the list is
    exhausted before reaching ``split.n_samples``, ``RuntimeError`` is raised — the
    caller has under-budgeted the oversample factor.
    """
    n_signal = int(split.n_samples * SIGNAL_FRACTION)
    n_glitch = int(split.n_samples * GLITCH_FRACTION)
    n_noise = split.n_samples - n_signal - n_glitch
    # Ternary kind plan (v3, decision 013): signal / single-detector glitch / noise.
    # One shuffle of one array keeps the master-rng consumption seed-coherent with
    # the signals/background partition. label is derived — never independently drawn.
    kind_plan = np.concatenate([
        np.full(n_signal, KIND_SIGNAL, dtype=np.int8),
        np.full(n_glitch, KIND_GLITCH, dtype=np.int8),
        np.full(n_noise, KIND_NOISE, dtype=np.int8),
    ])
    rng.shuffle(kind_plan)
    label_plan = (kind_plan == KIND_SIGNAL).astype(np.int8)

    def _draw_snr() -> float:
        if split.snr_mode is None:
            return injection.sample_snr_uniform(split.snr_low, split.snr_high, rng)
        return injection.sample_snr_triangular(
            split.snr_low, split.snr_mode, split.snr_high, rng
        )

    strain_out = np.zeros(
        (split.n_samples, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32,
    )
    params_out = np.zeros(split.n_samples, dtype=PARAMS_DTYPE)
    pbar = tqdm(total=split.n_samples, desc=f"split={split.name}", unit="sample")

    chunk_iter = _iter_noise_chunks(iter(subchunks))
    i = 0
    while i < split.n_samples:
        try:
            chunks_per_det, psds, gps_start = next(chunk_iter)
        except StopIteration:
            raise RuntimeError(
                f"split {split.name!r}: exhausted {len(subchunks)} sub-chunks "
                f"after producing {i}/{split.n_samples} samples — increase the "
                f"oversample factor in build_full_dataset"
            )
        chunk_len = len(next(iter(chunks_per_det.values())))
        k = min(SAMPLES_PER_SUBCHUNK, split.n_samples - i)
        starts = _draw_sample_indices(rng, k, chunk_len)
        for j in range(k):
            s_idx = int(starts[j])
            noise_windows = {
                d: chunks_per_det[d][s_idx : s_idx + SAMPLES_PER_WINDOW].astype(np.float32)
                for d in DETECTORS
            }
            gps_time = gps_start + s_idx / SAMPLE_RATE
            if kind_plan[i] == KIND_SIGNAL:
                sample, params = _build_signal_sample(
                    noise_windows, psds, _draw_snr(), gps_time, gps_start, rng,
                )
            elif kind_plan[i] == KIND_GLITCH:
                sample, params = _build_glitch_sample(
                    noise_windows, psds, _draw_snr(), gps_time, gps_start, rng,
                )
            else:
                sample, params = _build_noise_sample(noise_windows, gps_start)
            strain_out[i] = sample
            params_out[i] = params
            i += 1
            pbar.update(1)
    pbar.close()

    return {
        "strain": strain_out,
        "label": label_plan,
        "kind": kind_plan,
        "params": params_out,
    }


def build_background_split(
    rng: np.random.Generator,
    segments: list[tuple[float, float]],
    n_samples: int = N_BACKGROUND,
) -> dict:
    """Noise-only split drawn from a reserved, disjoint pool (decision 005)."""
    strain_out = np.zeros(
        (n_samples, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32,
    )
    params_out = np.zeros(n_samples, dtype=PARAMS_DTYPE)
    labels = np.zeros(n_samples, dtype=np.int8)
    kinds = np.full(n_samples, KIND_NOISE, dtype=np.int8)
    pbar = tqdm(total=n_samples, desc="split=background", unit="sample")

    chunk_iter = _iter_noise_chunks(strain.iter_subchunks(segments, rng))
    i = 0
    while i < n_samples:
        chunks_per_det, _psds, gps_start = next(chunk_iter)
        chunk_len = len(next(iter(chunks_per_det.values())))
        k = min(SAMPLES_PER_SUBCHUNK, n_samples - i)
        starts = _draw_sample_indices(rng, k, chunk_len)
        for j in range(k):
            s_idx = int(starts[j])
            noise_windows = {
                d: chunks_per_det[d][s_idx : s_idx + SAMPLES_PER_WINDOW].astype(np.float32)
                for d in DETECTORS
            }
            sample, params = _build_noise_sample(noise_windows, gps_start)
            strain_out[i] = sample
            params_out[i] = params
            i += 1
            pbar.update(1)
    pbar.close()

    return {"strain": strain_out, "label": labels, "kind": kinds, "params": params_out}


# ────────────────────────────────────────────────────────────────────────────
# HDF5 writer
# ────────────────────────────────────────────────────────────────────────────


def write_hdf5(path: Path, splits_data: dict[str, dict], seed: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.attrs["dataset_version"] = DATASET_VERSION
        f.attrs["seed"] = seed
        f.attrs["detectors"] = list(DETECTORS)
        f.attrs["sample_rate"] = SAMPLE_RATE
        f.attrs["samples_per_window"] = SAMPLES_PER_WINDOW
        f.attrs["snr_target_kind"] = "network"  # decision 010 Q1
        for name, data in splits_data.items():
            strain = data["strain"]
            if strain.ndim != 3 or strain.shape[1:] != (N_DETECTORS, SAMPLES_PER_WINDOW):
                raise ValueError(
                    f"split {name!r}: strain shape {strain.shape} is not "
                    f"(N, {N_DETECTORS}, {SAMPLES_PER_WINDOW})"
                )
            if strain.dtype != np.float32:
                raise ValueError(
                    f"split {name!r}: strain dtype {strain.dtype} is not float32"
                )
            if len(data["label"]) != strain.shape[0]:
                raise ValueError(
                    f"split {name!r}: label length {len(data['label'])} != "
                    f"strain N {strain.shape[0]}"
                )
            kind = np.asarray(data["kind"])
            if len(kind) != strain.shape[0]:
                raise ValueError(
                    f"split {name!r}: kind length {len(kind)} != "
                    f"strain N {strain.shape[0]}"
                )
            label = np.asarray(data["label"], dtype=np.int8)
            if not np.array_equal(label, (kind == KIND_SIGNAL).astype(np.int8)):
                raise ValueError(
                    f"split {name!r}: label does not match (kind == KIND_SIGNAL)"
                )
            g = f.create_group(name)
            g.create_dataset("strain", data=strain, compression="gzip", compression_opts=4)
            g.create_dataset("label", data=data["label"])
            g.create_dataset("kind", data=kind)
            g.create_dataset("params", data=data["params"])
    log.info("wrote %s (%.1f MB)", path, path.stat().st_size / 1e6)


# ────────────────────────────────────────────────────────────────────────────
# Entry point
# ────────────────────────────────────────────────────────────────────────────


def build_full_dataset(
    seed: int = DEFAULT_SEED,
    output: Path = DATASET_PATH,
    *,
    only: str = "all",
    skip_background: bool = False,
    skip_real_events: bool = False,
    splits: tuple[SplitConfig, ...] = SPLITS,
    n_background: int = N_BACKGROUND,
) -> None:
    """Full dataset pipeline: good-segments precompute → selected splits → HDF5.

    The ``only`` argument lets the caller split the work into two independent jobs
    (signals + background). The pools are partitioned with the same seed regardless of
    mode, so the two outputs can later be merged byte-coherently with
    ``tools/merge_datasets.py``.

    Modes:
    - ``all``: train, val, test_synthetic, (test_real), background — original behaviour.
    - ``signals``: train, val, test_synthetic, (test_real). Skips background.
    - ``background``: only the background split. Skips signal splits and test_real.

    ``splits``/``n_background`` can be overridden for mini-runs that validate the
    pipeline against real GWOSC data without paying the full 65 K + 90 K cost.
    """
    if only not in {"all", "signals", "background"}:
        raise ValueError(f"only must be one of all/signals/background, got {only!r}")
    from tfg_gw.real_events import build_real_events_split

    rng = np.random.default_rng(seed)

    gs = strain.ensure_good_segments()
    bg_duration_s = max(n_background * 2.0 + 3600.0, BACKGROUND_DURATION_S)
    train_pool, background_pool = strain.reserve_background_segments(gs, bg_duration_s)
    log.info(
        "segments (%s): train_pool=%.1f h, background_pool=%.1f h (mode=%s)",
        "+".join(DETECTORS),
        sum(e - s for s, e in train_pool) / 3600.0,
        sum(e - s for s, e in background_pool) / 3600.0,
        only,
    )

    splits_data: dict[str, dict] = {}
    if only in ("all", "signals"):
        # Pre-partition the train_pool into pairwise-disjoint sub-chunks, shuffle
        # the whole list once with the master rng, and hand each split a private
        # contiguous slice. This is what guarantees train / val / test_synthetic
        # never share GPS strain — replacing the per-split independent GPS-uniform
        # samplers that admitted ~3% partial overlap (audit 2026-05-05).
        all_subchunks = strain.partition_into_subchunks(train_pool)
        rng.shuffle(all_subchunks)

        per_split_quota: dict[str, int] = {}
        for split in splits:
            nominal = math.ceil(split.n_samples / SAMPLES_PER_SUBCHUNK)
            per_split_quota[split.name] = math.ceil(nominal * _SUBCHUNK_OVERSAMPLE_FACTOR)
        total_quota = sum(per_split_quota.values())
        if total_quota > len(all_subchunks):
            raise ValueError(
                f"train_pool yields {len(all_subchunks)} disjoint sub-chunks but "
                f"the per-split quota requires {total_quota} — pool too small for "
                f"requested split sizes at oversample={_SUBCHUNK_OVERSAMPLE_FACTOR}"
            )
        log.info(
            "train_pool partitioned: %d disjoint sub-chunks, allocated %d (quotas=%s, oversample=%.2fx)",
            len(all_subchunks), total_quota, per_split_quota, _SUBCHUNK_OVERSAMPLE_FACTOR,
        )

        cursor = 0
        for split in splits:
            quota = per_split_quota[split.name]
            split_subchunks = all_subchunks[cursor : cursor + quota]
            cursor += quota
            splits_data[split.name] = build_split(split, rng, split_subchunks)

        if not skip_real_events:
            splits_data["test_real"] = build_real_events_split()
    if only in ("all", "background") and not skip_background:
        splits_data["background"] = build_background_split(rng, background_pool, n_samples=n_background)

    write_hdf5(output, splits_data, seed=seed)
