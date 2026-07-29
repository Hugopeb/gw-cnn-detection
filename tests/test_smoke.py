"""Smoke tests — fast checks that imports resolve and core functions produce expected shapes.

These do NOT hit GWOSC; they use synthetic Gaussian noise. For an end-to-end test with real
data run `python scripts/build_dataset.py` on a tiny split config.
"""
from __future__ import annotations

import numpy as np

from tfg_gw import injection, preprocessing, waveform
from tfg_gw.config import SAMPLES_PER_WINDOW, SAMPLE_RATE


def _fake_sample(seed: int = 0) -> np.ndarray:
    """2 s of synthetic Gaussian noise — the unit that feeds whitening/condition."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(SAMPLES_PER_WINDOW) * 1e-21


def _fake_psd_context(seed: int = 0, seconds: float = 128.0) -> np.ndarray:
    """Long synthetic noise used as PSD context (decision 003.9: 128 s sub-chunk)."""
    rng = np.random.default_rng(seed)
    return rng.standard_normal(int(seconds * SAMPLE_RATE)) * 1e-21


def test_mass_sampling_respects_bounds():
    rng = np.random.default_rng(0)
    for _ in range(200):
        m1, m2 = waveform.sample_bbh_masses(rng)
        assert 5.0 <= m2 <= m1 <= 95.0
        assert m1 / m2 <= 8.0


def test_waveform_is_non_empty():
    hp, hc = waveform.generate_bbh_waveform(30.0, 30.0, distance_mpc=1.0)
    assert hp.shape == hc.shape
    assert len(hp) > 0
    assert np.isfinite(hp).all()


def test_preprocessing_preserves_length():
    """condition() on a 2 s sample returns a 2 s float32 output."""
    context = _fake_psd_context()
    psd = preprocessing.estimate_psd(context, target_length=SAMPLES_PER_WINDOW)
    sample = _fake_sample(seed=1)
    out = preprocessing.condition(sample, psd)
    assert out.shape == (SAMPLES_PER_WINDOW,)
    assert out.dtype == np.float32


def test_snr_scaling_roundtrip():
    """After rescaling to target SNR, compute_optimal_snr should return the target within 1%."""
    context = _fake_psd_context()
    psd = preprocessing.estimate_psd(context, target_length=SAMPLES_PER_WINDOW)
    hp, hc = waveform.generate_bbh_waveform(30.0, 30.0, distance_mpc=1.0)
    signal = injection.project_polarizations(hp, hc, 1.0, 0.5, 0.3, gps_time=1187000000.0)
    placed = injection.place_signal_in_window(signal, peak_time_s=1.8)
    rho_ref = injection.compute_optimal_snr(placed, psd)
    scaled = placed * (12.0 / rho_ref)
    rho_final = injection.compute_optimal_snr(scaled, psd)
    assert abs(rho_final - 12.0) / 12.0 < 0.01


def test_snr_calibration_matches_whitened_norm():
    """Matched-filter identity: ‖h_w‖₂ must equal ρ_opt of the un-whitened signal.

    Roundtrip-only tests pass even when compute_optimal_snr is mis-normalized by a
    constant factor (the factor cancels in target/measured ratios). This test catches
    absolute miscalibration: it independently computes ‖h_w‖₂ from `whiten()` and
    asserts it matches the SNR returned by `compute_optimal_snr()`.

    Detected (and now guards against) the rfft missing-dt bug that silently rescaled
    injected signals to ~ρ/fs, making a full dataset un-trainable (6745648 incident).
    """
    context = _fake_psd_context()
    psd = preprocessing.estimate_psd(context, target_length=SAMPLES_PER_WINDOW)
    hp, hc = waveform.generate_bbh_waveform(30.0, 30.0, distance_mpc=1.0)
    signal = injection.project_polarizations(hp, hc, 1.0, 0.5, 0.3, gps_time=1187000000.0)
    placed = injection.place_signal_in_window(signal, peak_time_s=1.8)
    target = 12.0
    rho_ref = injection.compute_optimal_snr(placed, psd)
    scaled = (placed * (target / rho_ref)).astype(np.float32)
    whitened = preprocessing.whiten(scaled, psd)
    norm = float(np.linalg.norm(whitened))
    assert abs(norm - target) / target < 0.05, (
        f"‖h_w‖₂={norm:.3f} vs target={target}: matched-filter identity violated. "
        "If norm ≈ target/fs, compute_optimal_snr is missing the dt=1/fs factor in rfft."
    )


def test_whiten_handles_psd_grid_mismatch():
    """Regression: whiten must interpolate PSD when len(psd) != rfft(len(strain)).

    Previously the scaffold estimated one PSD on a large chunk of strain and reused it on a
    2 s sample, crashing with a numpy broadcast error. Decision 003.10 + the updated
    _align_psd_to_rfft helper fix this.
    """
    rng = np.random.default_rng(42)
    long_noise = rng.standard_normal(SAMPLES_PER_WINDOW * 16) * 1e-21   # 16× sample length
    short_sample = rng.standard_normal(SAMPLES_PER_WINDOW) * 1e-21
    psd_big = preprocessing.estimate_psd(long_noise)       # native grid of long input
    out = preprocessing.whiten(short_sample, psd_big)      # must not raise
    assert out.shape == (SAMPLES_PER_WINDOW,)
    assert np.isfinite(out).all()


def test_estimate_psd_target_length_matches_rfft_grid():
    """estimate_psd(target_length=N) must return exactly floor(N/2)+1 bins."""
    rng = np.random.default_rng(0)
    long_noise = rng.standard_normal(SAMPLE_RATE * 128) * 1e-21  # 128 s
    psd = preprocessing.estimate_psd(long_noise, target_length=SAMPLES_PER_WINDOW)
    assert psd.shape == (SAMPLES_PER_WINDOW // 2 + 1,)
    # And the PSD at this length can be used directly by whiten without interpolation.
    sample = rng.standard_normal(SAMPLES_PER_WINDOW) * 1e-21
    out = preprocessing.whiten(sample, psd)
    assert out.shape == (SAMPLES_PER_WINDOW,)


def test_place_signal_aligns_internal_peak_to_peak_time():
    """Regression for decision 003.12 (place_signal_in_window peak alignment).

    pycbc.get_td_waveform returns a long array (~16 s for BBH at f_lower=20 Hz) where
    the merger peak sits in the middle and ~5 s of decayed ringdown trails after it.
    The previous implementation assumed `signal[-1]` was the peak and copied the last
    `len_window` samples — i.e., dead ringdown, amplitude ~10⁻⁵ × the merger peak.
    Compute_optimal_snr then rescaled that ringdown to the target SNR, and the dataset
    silently shipped "signal" samples indistinguishable from noise. (Detected during
    the smoke 6617888 sanity check via SNR-conservation matched-filter test.)
    """
    hp, _ = waveform.generate_bbh_waveform(30.0, 30.0, distance_mpc=1.0)
    raw_peak = float(np.abs(hp).max())
    placed = injection.place_signal_in_window(hp, peak_time_s=1.7)

    expected_peak_idx = int(round(1.7 * SAMPLE_RATE))
    actual_peak_idx = int(np.argmax(np.abs(placed)))
    assert abs(actual_peak_idx - expected_peak_idx) <= 1, (
        f"placed peak at idx {actual_peak_idx}, expected ~{expected_peak_idx}"
    )
    placed_peak = float(np.abs(placed).max())
    assert placed_peak >= 0.5 * raw_peak, (
        f"placed peak {placed_peak:.2e} ≪ raw waveform peak {raw_peak:.2e} "
        "— ringdown-only placement bug?"
    )


def test_chunk_then_slice_handles_nonstationary_strain():
    """Regression for decision 003.11 (whiten the full sub-chunk, then slice).

    Real LIGO strain is non-stationary on minute scales (calibration drift, seismic floor).
    A 2 s slice cut from such a chunk is not periodic at its boundaries — slice-then-whiten
    leaks the boundary discontinuity across the spectrum and the PSD division cannot fix
    it. The fix is to whiten the whole chunk first, then slice.

    Test: synthesize a 128 s chunk with large low-frequency drift on top of gaussian
    noise, run the chunk-then-slice path as `dataset.py` now does it, and assert the
    sliced samples have well-behaved stats and no boundary blow-up.

    Note on the expected std: whitening alone yields unit variance, but `condition`
    also bandpasses to 30-512 Hz, retaining only (512-30)/2048 ≈ 0.235 of the band up
    to Nyquist. Variance scales with retained bandwidth, so std ≈ sqrt(0.235) ≈ 0.49 —
    NOT 1. The 0.3-0.7 acceptance band brackets that ~0.5 value.
    """
    from tfg_gw.config import SUBCHUNK_DURATION, SUBCHUNK_EDGE_BUFFER

    rng = np.random.default_rng(0)
    n = int(SUBCHUNK_DURATION * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    drift = 200.0 * np.sin(2 * np.pi * 0.05 * t) + 80.0 * np.sin(2 * np.pi * 0.3 * t)
    chunk = (rng.standard_normal(n) + drift).astype(np.float64) * 1e-21

    psd_native = preprocessing.estimate_psd(chunk)
    processed = preprocessing.condition(chunk, psd_native)

    edge = int(SUBCHUNK_EDGE_BUFFER * SAMPLE_RATE)
    starts = rng.integers(edge, n - edge - SAMPLES_PER_WINDOW, size=8)
    slices = np.stack([processed[s : s + SAMPLES_PER_WINDOW] for s in starts])

    stds = np.std(slices, axis=1)
    edge_max = np.max(np.abs(np.concatenate([slices[:, :128], slices[:, -128:]], axis=1)))
    assert np.all((0.3 < stds) & (stds < 0.7)), f"stds out of band: {stds}"
    assert edge_max < 5.0, f"edge_max {edge_max} suggests boundary artifact"
