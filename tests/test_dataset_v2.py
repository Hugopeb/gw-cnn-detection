"""Integration tests for the v2 multi-detector dataset orchestrator.

Mocks GWOSC fetches with synthetic Gaussian noise so the full pipeline (fetch →
condition → place → project → rescale → write HDF5) runs end-to-end on a tiny
config without network or pycbc waveform calls.
"""
from __future__ import annotations

import h5py
import numpy as np
import pytest

from tfg_gw import dataset, real_events, strain
from tfg_gw.config import (
    DATASET_VERSION,
    DETECTORS,
    N_DETECTORS,
    PARAMS_DTYPE,
    SAMPLES_PER_WINDOW,
    SAMPLE_RATE,
    SUBCHUNK_DURATION,
    SplitConfig,
)


# ────────────────────────────────────────────────────────────────────────────
# Synthetic strain stand-ins
# ────────────────────────────────────────────────────────────────────────────


class _FakeTimeSeries:
    """Just enough of a gwpy TimeSeries to satisfy fetch_strain consumers."""
    def __init__(self, value: np.ndarray, t0: float):
        self.value = value
        # gwpy exposes t0 as a Quantity-like with `.value`. Mimic that.
        self.t0 = type("T0", (), {"value": float(t0)})()


@pytest.fixture
def stub_fetch(monkeypatch):
    """Patch strain.fetch_strain to return seeded synthetic noise per (detector, gps)."""
    def _fake(start_gps, end_gps, detector="H1", *, use_cache=True):
        seed = abs(hash((round(start_gps), detector))) % (2**32)
        rng = np.random.default_rng(seed)
        n = int((end_gps - start_gps) * SAMPLE_RATE)
        return _FakeTimeSeries(rng.standard_normal(n) * 1e-21, start_gps)
    monkeypatch.setattr(strain, "fetch_strain", _fake)


# ────────────────────────────────────────────────────────────────────────────
# _iter_noise_chunks
# ────────────────────────────────────────────────────────────────────────────


def _disjoint_subchunks(seg_start: float, n: int) -> list[tuple[float, float]]:
    """Helper: build n contiguous non-overlapping sub-chunks from seg_start."""
    return [
        (seg_start + i * SUBCHUNK_DURATION, seg_start + (i + 1) * SUBCHUNK_DURATION)
        for i in range(n)
    ]


def test_iter_noise_chunks_yields_dict_per_detector(stub_fetch):
    subchunks = _disjoint_subchunks(1_000_000.0, 4)
    it = dataset._iter_noise_chunks(iter(subchunks))
    chunks_per_det, psds, gps_start = next(it)
    assert set(chunks_per_det) == set(DETECTORS)
    assert set(psds) == set(DETECTORS)
    for d in DETECTORS:
        assert chunks_per_det[d].shape == (int(SUBCHUNK_DURATION * SAMPLE_RATE),)
        assert chunks_per_det[d].dtype == np.float32  # condition() returns float32
    assert isinstance(gps_start, float)


def test_iter_noise_chunks_skips_chunk_with_nan_on_any_detector(monkeypatch):
    """If H1 has a NaN on the first sub-chunk, it must be dropped — even if L1 is clean."""

    def _fake_with_nan_on_first(start_gps, end_gps, detector="H1", *, use_cache=True):
        n = int((end_gps - start_gps) * SAMPLE_RATE)
        arr = np.zeros(n, dtype=np.float64)
        if start_gps < 1_000_000.0 + SUBCHUNK_DURATION and detector == "H1":
            arr[0] = np.nan
        return _FakeTimeSeries(arr, start_gps)

    monkeypatch.setattr(strain, "fetch_strain", _fake_with_nan_on_first)
    subchunks = _disjoint_subchunks(1_000_000.0, 4)
    it = dataset._iter_noise_chunks(iter(subchunks))
    chunks_per_det, _, _ = next(it)  # First yield must come from a clean chunk.
    for d in DETECTORS:
        assert not np.any(np.isnan(chunks_per_det[d]))


# ────────────────────────────────────────────────────────────────────────────
# build_split / build_background_split — full multi-IFO integration
# ────────────────────────────────────────────────────────────────────────────


def test_build_split_produces_multi_detector_strain(stub_fetch):
    rng = np.random.default_rng(7)
    subchunks = _disjoint_subchunks(1_000_000.0, 4)
    split = SplitConfig(name="train_mini", n_samples=4, snr_low=4.0, snr_high=20.0, snr_mode=5.0)
    out = dataset.build_split(split, rng, subchunks)

    assert out["strain"].shape == (4, N_DETECTORS, SAMPLES_PER_WINDOW)
    assert out["strain"].dtype == np.float32
    assert out["label"].shape == (4,)
    assert out["kind"].shape == (4,)
    assert out["params"].dtype == PARAMS_DTYPE
    # label is exactly the signal indicator derived from kind (v3).
    assert np.array_equal(out["label"], (out["kind"] == 1).astype(np.int8))
    # Per-detector params populated for any signal sample.
    sig_idx = np.where(out["label"] == 1)[0]
    if sig_idx.size:
        i = int(sig_idx[0])
        assert np.isfinite(out["params"]["rho_h1"][i])
        assert np.isfinite(out["params"]["rho_l1"][i])
        assert np.isfinite(out["params"]["d_eff_h1"][i])
        assert np.isfinite(out["params"]["d_eff_l1"][i])
    # Glitch samples (kind==2) are negatives with exactly one detector silent.
    for i in np.where(out["kind"] == 2)[0]:
        assert out["label"][i] == 0
        rhos = np.array([out["params"]["rho_h1"][i], out["params"]["rho_l1"][i]])
        assert int(np.sum(rhos == 0.0)) == 1
        assert int(np.sum(rhos > 0.0)) == 1


def test_build_background_split_shape(stub_fetch):
    rng = np.random.default_rng(7)
    segments = [(1_000_000.0, 1_000_000.0 + 4 * SUBCHUNK_DURATION)]
    out = dataset.build_background_split(rng, segments, n_samples=8)
    assert out["strain"].shape == (8, N_DETECTORS, SAMPLES_PER_WINDOW)
    assert (out["label"] == 0).all()
    assert (out["kind"] == 0).all()  # background is 100% pure noise (decision 013)
    # Background params are NaN-filled except gps_chunk_start.
    assert np.all(np.isfinite(out["params"]["gps_chunk_start"]))
    assert np.all(np.isnan(out["params"]["m1"]))


# ────────────────────────────────────────────────────────────────────────────
# _build_glitch_sample / 50-25-25 composition — v3 single-detector glitches
# ────────────────────────────────────────────────────────────────────────────


def _one_noise_window(seg_start: float, s_idx: int = 2000):
    """Yield (noise_windows, psds, gps_start) for one conditioned sub-chunk slice."""
    subchunks = _disjoint_subchunks(seg_start, 2)
    chunks_per_det, psds, gps_start = next(dataset._iter_noise_chunks(iter(subchunks)))
    noise_windows = {
        d: chunks_per_det[d][s_idx : s_idx + SAMPLES_PER_WINDOW].astype(np.float32)
        for d in DETECTORS
    }
    return noise_windows, psds, gps_start, s_idx


def test_build_glitch_sample_one_detector_loud_one_quiet(stub_fetch):
    """A glitch injects a chirp into one detector; the other stays pure noise."""
    rng = np.random.default_rng(3)
    noise_windows, psds, gps_start, s_idx = _one_noise_window(1_000_000.0)
    sample, params = dataset._build_glitch_sample(
        noise_windows, psds, 12.0, gps_start + s_idx / SAMPLE_RATE, gps_start, rng,
    )
    assert sample.shape == (N_DETECTORS, SAMPLES_PER_WINDOW)
    assert sample.dtype == np.float32
    # Exactly one per-detector SNR is 0 (the silent detector).
    rhos = np.array([params["rho_h1"], params["rho_l1"]])
    assert int(np.sum(rhos == 0.0)) == 1
    loud = "H1" if params["rho_h1"] > params["rho_l1"] else "L1"
    for j, d in enumerate(DETECTORS):
        if d == loud:
            assert not np.array_equal(sample[j], noise_windows[d])  # chirp injected
        else:
            assert np.array_equal(sample[j], noise_windows[d])       # untouched noise


def test_build_glitch_sample_snr_bookkeeping(stub_fetch):
    """rho_opt == loud per-detector SNR == target; quiet detector SNR is exactly 0."""
    rng = np.random.default_rng(11)
    noise_windows, psds, gps_start, s_idx = _one_noise_window(1_000_000.0)
    target = 13.0
    _, params = dataset._build_glitch_sample(
        noise_windows, psds, target, gps_start + s_idx / SAMPLE_RATE, gps_start, rng,
    )
    rho_h1, rho_l1 = float(params["rho_h1"]), float(params["rho_l1"])
    loud, quiet = max(rho_h1, rho_l1), min(rho_h1, rho_l1)
    assert quiet == 0.0
    assert loud == pytest.approx(target, rel=0.05)
    assert float(params["rho_opt"]) == pytest.approx(loud, rel=1e-6)


def test_build_split_composition_is_50_25_25(stub_fetch):
    """A labeled split is 50% signal / 25% noise / 25% single-detector glitch."""
    rng = np.random.default_rng(5)
    subchunks = _disjoint_subchunks(1_000_000.0, 4)
    split = SplitConfig(name="train_mini", n_samples=80, snr_low=4.0, snr_high=20.0, snr_mode=5.0)
    out = dataset.build_split(split, rng, subchunks)
    kind = out["kind"]
    assert kind.size == 80
    assert int((kind == 1).sum()) == 40  # signal
    assert int((kind == 0).sum()) == 20  # noise
    assert int((kind == 2).sum()) == 20  # glitch
    assert np.array_equal(out["label"], (kind == 1).astype(np.int8))
    # Glitch rows are negatives carrying finite injection params.
    g = np.where(kind == 2)[0]
    assert (out["label"][g] == 0).all()
    assert np.all(np.isfinite(out["params"]["m1"][g]))


# ────────────────────────────────────────────────────────────────────────────
# write_hdf5 — schema attrs and round-trip
# ────────────────────────────────────────────────────────────────────────────


def test_write_hdf5_records_v2_schema_attrs(tmp_path, stub_fetch):
    rng = np.random.default_rng(0)
    subchunks = _disjoint_subchunks(1_000_000.0, 4)
    split = SplitConfig(name="val_mini", n_samples=2, snr_low=4.0, snr_high=20.0, snr_mode=5.0)
    splits_data = {"val_mini": dataset.build_split(split, rng, subchunks)}

    out = tmp_path / "mini.h5"
    dataset.write_hdf5(out, splits_data, seed=12345)

    with h5py.File(out, "r") as f:
        assert f.attrs["dataset_version"] == DATASET_VERSION
        assert f.attrs["seed"] == 12345
        assert list(f.attrs["detectors"]) == list(DETECTORS)
        assert f.attrs["snr_target_kind"] == "network"
        assert f["val_mini/strain"].shape == (2, N_DETECTORS, SAMPLES_PER_WINDOW)
        assert "kind" in f["val_mini"]
        assert f["val_mini/kind"].shape == (2,)
        assert np.array_equal(
            f["val_mini/label"][:], (f["val_mini/kind"][:] == 1).astype(np.int8)
        )


# ────────────────────────────────────────────────────────────────────────────
# Cross-split disjointness — the property the partition refactor enforces
# ────────────────────────────────────────────────────────────────────────────


def test_build_full_dataset_train_val_test_pools_are_disjoint(tmp_path, monkeypatch, stub_fetch):
    """train, val, test_synthetic must not share a single GPS sub-chunk start.

    With the old per-split independent samplers, this test would fail
    probabilistically: each split drew sub-chunks GPS-uniform from the same
    pool, with no memory of prior splits, so partial overlaps were expected
    in proportion to (split sub-chunks × sub-chunk duration / pool duration).
    """
    from tfg_gw import dataset, strain
    from tfg_gw.config import SplitConfig
    import tfg_gw.real_events as real_events_mod

    # Mock pool large enough to cover BACKGROUND_DURATION_S (50 h = 180 000 s) plus
    # the per-split quotas at the 1.5× oversample. 2000 sub-chunks × 128 s = 256 000 s.
    pool_seconds = 2000 * SUBCHUNK_DURATION
    fake_gs = strain.GoodSegments(
        segments=[(2_000_000.0, 2_000_000.0 + pool_seconds)],
        detectors=tuple(DETECTORS),
        cat_flag="CBC_CAT1",
        min_duration=SUBCHUNK_DURATION,
        event_buffer=0.0,
        runs=[(2_000_000.0, 2_000_000.0 + pool_seconds)],
    )
    monkeypatch.setattr(strain, "ensure_good_segments", lambda *a, **kw: fake_gs)
    # Skip the real-events split (network + pycbc); not relevant to this test.
    monkeypatch.setattr(
        real_events_mod, "build_real_events_split",
        lambda *a, **kw: {"strain": np.zeros((0, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32),
                          "label": np.zeros((0,), dtype=np.int8),
                          "kind": np.zeros((0,), dtype=np.int8),
                          "params": np.zeros((0,), dtype=PARAMS_DTYPE)},
    )

    splits = (
        SplitConfig("train", 8, 4.0, 20.0, 5.0),
        SplitConfig("val", 4, 4.0, 20.0, None),
        SplitConfig("test_synthetic", 4, 4.0, 20.0, None),
    )
    out = tmp_path / "disjoint.h5"
    dataset.build_full_dataset(
        seed=42,
        output=out,
        only="signals",
        splits=splits,
        skip_real_events=True,
    )

    with h5py.File(out, "r") as f:
        gps_per_split = {
            name: set(np.unique(np.asarray(f[name]["params"]["gps_chunk_start"])).tolist())
            for name in ("train", "val", "test_synthetic")
        }

    pairs = [("train", "val"), ("train", "test_synthetic"), ("val", "test_synthetic")]
    for a, b in pairs:
        shared = gps_per_split[a] & gps_per_split[b]
        assert not shared, f"{a} ∩ {b} must be empty, got {len(shared)} shared chunks: {sorted(shared)[:5]}"


# ────────────────────────────────────────────────────────────────────────────
# real_events — multi-IFO fetch + skip-on-OOB safety
# ────────────────────────────────────────────────────────────────────────────


def test_real_events_split_has_multi_detector_layout(stub_fetch):
    """build_real_events_split returns the v2 (n_det, T) layout."""
    out = real_events.build_real_events_split()
    assert out["strain"].shape[1:] == (N_DETECTORS, SAMPLES_PER_WINDOW)
    assert out["label"].shape == (out["strain"].shape[0],)
    assert (out["label"] == 1).all()
    assert (out["kind"] == 1).all()  # every GWTC-1 event is a real signal
    assert out["params"].dtype == PARAMS_DTYPE


def test_real_events_split_handles_fetch_failure(monkeypatch):
    """If a detector fetch raises, the event row is NaN-params + zero strain (label still 1)."""
    def _fake_raise(*args, **kwargs):
        raise RuntimeError("simulated GWOSC outage")
    monkeypatch.setattr(strain, "fetch_strain", _fake_raise)

    out = real_events.build_real_events_split()
    assert out["strain"].shape[1:] == (N_DETECTORS, SAMPLES_PER_WINDOW)
    assert (out["strain"] == 0.0).all()
    assert (out["label"] == 1).all()
    assert np.isnan(out["params"]["m1"]).all()
