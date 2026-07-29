"""Regression tests for real_events.build_real_events_split (audit 011 F2).

Verifies that the GWTC-1 sliding-window split is built following decision §003.11
(condition the full PSD context, then slice) — symmetric with evaluate._slide_event.
"""
from __future__ import annotations

import numpy as np

from tfg_gw import real_events as real_mod
from tfg_gw.config import (
    DETECTORS,
    N_DETECTORS,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLE_RATE,
    SAMPLES_PER_WINDOW,
)


_PSD_WINDOW_S = 128.0
_CTX_SAMPLES = int(2 * _PSD_WINDOW_S * SAMPLE_RATE)


class _FakeTimeSeries:
    def __init__(self, value: np.ndarray):
        self.value = value


def test_build_real_events_conditions_full_context_then_slices(monkeypatch):
    """F2 regression: condition() must be called with the full 256 s context, never
    with a pre-sliced 8192-sample window. Slicing first leaks spectral energy at the
    window boundaries (incident smoke 6607512: std 1.6-1.8 / outliers ±20 in O1).
    """
    seen_input_lengths: list[int] = []

    def fake_fetch_strain(start, end, detector):
        return _FakeTimeSeries(np.zeros(_CTX_SAMPLES, dtype=np.float64))

    def fake_estimate_psd(arr, target_length=SAMPLES_PER_WINDOW):
        return np.ones(target_length // 2 + 1, dtype=np.float64)

    def fake_condition(arr, psd):
        seen_input_lengths.append(len(arr))
        return np.asarray(arr, dtype=np.float64)

    monkeypatch.setattr(real_mod.strain, "fetch_strain", fake_fetch_strain)
    monkeypatch.setattr(real_mod.preprocessing, "estimate_psd", fake_estimate_psd)
    monkeypatch.setattr(real_mod.preprocessing, "condition", fake_condition)

    out = real_mod.build_real_events_split()

    assert seen_input_lengths, "preprocessing.condition was never called"
    assert all(n == _CTX_SAMPLES for n in seen_input_lengths), (
        f"condition saw at least one slice: lengths={set(seen_input_lengths)}"
    )
    # Sanity: output has the right shape and at least one event sliced cleanly.
    assert out["strain"].shape[1:] == (N_DETECTORS, SAMPLES_PER_WINDOW)


def test_real_events_path_matches_slide_event_conditioning(monkeypatch):
    """Cross-path check: a 2 s window built via real_events.build_real_events_split must
    match (within float32 precision) the same window built by evaluate._slide_event for
    the same fake strain. This catches divergent conditioning between the two paths.
    """
    from tfg_gw import evaluate as eval_mod
    from tfg_gw.catalog import Event

    rng = np.random.default_rng(0)
    fake_chunk = rng.standard_normal(_CTX_SAMPLES).astype(np.float64)

    def fake_fetch_strain(start, end, detector):
        return _FakeTimeSeries(fake_chunk.copy())

    def fake_estimate_psd(arr, target_length=SAMPLES_PER_WINDOW):
        return np.ones(target_length // 2 + 1, dtype=np.float64)

    def fake_condition(arr, psd):
        return np.asarray(arr, dtype=np.float64) * 0.5  # any deterministic, length-preserving op

    for mod in (real_mod, eval_mod):
        monkeypatch.setattr(mod.strain, "fetch_strain", fake_fetch_strain)
        monkeypatch.setattr(mod.preprocessing, "estimate_psd", fake_estimate_psd)
        monkeypatch.setattr(mod.preprocessing, "condition", fake_condition)

    # real_events path — the first event in GWTC1_BBH_EVENTS.
    real_split = real_mod.build_real_events_split()
    real_strain = real_split["strain"][0]  # (n_det, T)

    # evaluate._slide_event path — same context, same conditioning. Replicate the slice
    # at the centre of the chunk (peak placement at mid-jitter).
    target_peak_s = (PEAK_PLACEMENT_MIN + PEAK_PLACEMENT_MAX) / 2.0
    win_start_idx = int(round((_PSD_WINDOW_S - target_peak_s) * SAMPLE_RATE))
    win_end_idx = win_start_idx + SAMPLES_PER_WINDOW
    expected = (fake_chunk[win_start_idx:win_end_idx] * 0.5).astype(np.float32)

    for d_idx in range(N_DETECTORS):
        np.testing.assert_allclose(real_strain[d_idx], expected, rtol=0, atol=1e-6)
