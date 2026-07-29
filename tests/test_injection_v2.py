"""Unit tests for the v2 multi-detector pieces in tfg_gw.injection.

Covers (decision 010):
  * `_get_detector` cache.
  * `project_polarizations(..., detector=...)` back-compat default.
  * `project_to_detectors` per-detector projection dict.
  * `time_delay_from_earth_center` bounds (R_earth/c, baseline H1↔L1).
  * `compute_network_snr` root-sum-of-squares + key validation.
  * `effective_distance_mpc(..., detector=...)` back-compat default.

Tests use synthetic signals + flat PSDs — no GWOSC, no pycbc waveform calls.
"""
from __future__ import annotations

import numpy as np
import pytest

from tfg_gw import injection
from tfg_gw.config import DETECTORS, SAMPLE_RATE, SAMPLES_PER_WINDOW
from tfg_gw.injection import (
    _get_detector,
    compute_network_snr,
    compute_optimal_snr,
    effective_distance_mpc,
    project_polarizations,
    project_to_detectors,
    time_delay_from_earth_center,
)


# Light travel time across the Earth diameter ≈ 2 R_earth / c ≈ 42.5 ms.
# Geocentre→detector path is bounded by R_earth / c ≈ 21.3 ms.
_GEOCENTRE_BOUND_S = 0.022
# H1↔L1 baseline ≈ 3002 km / c ≈ 10.0 ms.
_H1_L1_BOUND_S = 0.0105


def _flat_psd(seconds: float = 2.0) -> np.ndarray:
    """Flat PSD on the rFFT grid for a `seconds`-long signal at SAMPLE_RATE."""
    n = int(seconds * SAMPLE_RATE)
    return np.full(n // 2 + 1, 1.0e-46, dtype=np.float64)


def _sinusoid(freq_hz: float = 100.0, amp: float = 1e-21, seconds: float = 2.0) -> np.ndarray:
    """Synthetic sinusoid with float64 precision; usable as both h+ and h×."""
    n = int(seconds * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE
    return amp * np.sin(2.0 * np.pi * freq_hz * t)


# ────────────────────────────────────────────────────────────────────────────
# Detector cache
# ────────────────────────────────────────────────────────────────────────────


def test_get_detector_caches_instance():
    d1 = _get_detector("H1")
    d2 = _get_detector("H1")
    assert d1 is d2
    assert _get_detector("L1") is not d1


# ────────────────────────────────────────────────────────────────────────────
# project_polarizations / project_to_detectors
# ────────────────────────────────────────────────────────────────────────────


def test_project_polarizations_default_detector_is_first():
    """Calling without `detector` uses DETECTORS[0] — equal to passing it explicitly."""
    hp = _sinusoid(freq_hz=100.0)
    hc = _sinusoid(freq_hz=100.0, amp=2e-22)
    gps = 1_126_259_462.0  # GW150914 — any well-defined GPS time works

    auto = project_polarizations(hp, hc, ra=1.0, dec=0.5, psi=0.3, gps_time=gps)
    explicit = project_polarizations(
        hp, hc, ra=1.0, dec=0.5, psi=0.3, gps_time=gps, detector=DETECTORS[0],
    )
    np.testing.assert_array_equal(auto, explicit)


def test_project_to_detectors_returns_per_detector_dict():
    hp = _sinusoid()
    hc = _sinusoid(amp=5e-22)
    out = project_to_detectors(
        hp, hc, ra=1.2, dec=-0.3, psi=0.4, gps_time=1_126_259_462.0,
    )
    assert set(out) == set(DETECTORS)
    for d, h in out.items():
        assert h.shape == hp.shape, f"shape mismatch for {d}"
        assert np.isfinite(h).all()


def test_project_to_detectors_h1_l1_amplitudes_differ():
    """Same source, two detectors → different F+, F× → different strain shapes (in general)."""
    hp = _sinusoid()
    hc = _sinusoid(amp=5e-22)
    out = project_to_detectors(
        hp, hc, ra=1.2, dec=-0.3, psi=0.4, gps_time=1_126_259_462.0,
        detectors=("H1", "L1"),
    )
    h_h, h_l = out["H1"], out["L1"]
    # The two arrays must not be identical for a generic sky position; the
    # antenna patterns differ. Allow ample slack — we only check they're
    # distinguishable, not orthogonal.
    assert not np.allclose(h_h, h_l, rtol=1e-6, atol=1e-30)


def test_project_to_detectors_single_detector_matches_project_polarizations():
    hp = _sinusoid()
    hc = _sinusoid(amp=5e-22)
    out = project_to_detectors(
        hp, hc, ra=1.2, dec=-0.3, psi=0.4, gps_time=1_126_259_462.0,
        detectors=("L1",),
    )
    expected = project_polarizations(
        hp, hc, ra=1.2, dec=-0.3, psi=0.4, gps_time=1_126_259_462.0, detector="L1",
    )
    assert set(out) == {"L1"}
    np.testing.assert_array_equal(out["L1"], expected)


# ────────────────────────────────────────────────────────────────────────────
# time_delay_from_earth_center
# ────────────────────────────────────────────────────────────────────────────


def test_time_delay_per_detector_bounded_by_earth_radius():
    """For 1024 isotropic sky points, |Δt_d| ≤ R_earth/c ≈ 21 ms."""
    rng = np.random.default_rng(0)
    n = 1024
    ra = rng.uniform(0.0, 2.0 * np.pi, n)
    dec = np.arcsin(rng.uniform(-1.0, 1.0, n))
    gps = 1_126_259_462.0
    for det in DETECTORS:
        deltas = np.array([
            time_delay_from_earth_center(float(r), float(d), gps, det)
            for r, d in zip(ra, dec)
        ])
        assert np.all(np.abs(deltas) <= _GEOCENTRE_BOUND_S), (
            f"{det}: max |Δt| = {np.max(np.abs(deltas)):.4f}s > {_GEOCENTRE_BOUND_S}s"
        )


def test_time_delay_h1_l1_baseline_bounded():
    """|Δt_L1 - Δt_H1| ≤ H1-L1 baseline / c ≈ 10 ms, for any sky position."""
    rng = np.random.default_rng(1)
    n = 1024
    ra = rng.uniform(0.0, 2.0 * np.pi, n)
    dec = np.arcsin(rng.uniform(-1.0, 1.0, n))
    gps = 1_126_259_462.0
    diffs = np.array([
        time_delay_from_earth_center(float(r), float(d), gps, "L1")
        - time_delay_from_earth_center(float(r), float(d), gps, "H1")
        for r, d in zip(ra, dec)
    ])
    assert np.all(np.abs(diffs) <= _H1_L1_BOUND_S), (
        f"max |Δt_HL| = {np.max(np.abs(diffs)):.4f}s > {_H1_L1_BOUND_S}s"
    )
    # The distribution should explore the full range, not collapse to ~0.
    assert np.max(np.abs(diffs)) > 0.5 * _H1_L1_BOUND_S


# ────────────────────────────────────────────────────────────────────────────
# compute_network_snr
# ────────────────────────────────────────────────────────────────────────────


def test_compute_network_snr_root_sum_of_squares_equal_signals():
    """Two identical (signal, PSD) channels ⇒ ρ_net = sqrt(2) · ρ_single."""
    sig = _sinusoid(freq_hz=100.0)
    psd = _flat_psd()
    rho_single = compute_optimal_snr(sig, psd)
    rho_net, per_det = compute_network_snr(
        {"H1": sig, "L1": sig}, {"H1": psd, "L1": psd},
    )
    np.testing.assert_allclose(rho_net, np.sqrt(2.0) * rho_single, rtol=1e-9)
    np.testing.assert_allclose(per_det["H1"], rho_single, rtol=1e-9)
    np.testing.assert_allclose(per_det["L1"], rho_single, rtol=1e-9)


def test_compute_network_snr_zero_signal_returns_zero():
    n = SAMPLES_PER_WINDOW
    zero = np.zeros(n, dtype=np.float64)
    psd = _flat_psd()
    rho_net, per_det = compute_network_snr(
        {"H1": zero, "L1": zero}, {"H1": psd, "L1": psd},
    )
    assert rho_net == 0.0
    assert per_det == {"H1": 0.0, "L1": 0.0}


def test_compute_network_snr_key_mismatch_raises():
    sig = _sinusoid()
    psd = _flat_psd()
    with pytest.raises(ValueError, match="detector sets disagree"):
        compute_network_snr({"H1": sig}, {"H1": psd, "L1": psd})


def test_compute_network_snr_single_detector_equals_optimal_snr():
    sig = _sinusoid()
    psd = _flat_psd()
    rho_net, per_det = compute_network_snr({"L1": sig}, {"L1": psd})
    np.testing.assert_allclose(rho_net, compute_optimal_snr(sig, psd), rtol=1e-12)
    assert per_det == pytest.approx({"L1": rho_net})


# ────────────────────────────────────────────────────────────────────────────
# effective_distance_mpc back-compat
# ────────────────────────────────────────────────────────────────────────────


def test_effective_distance_default_detector_is_first():
    auto = effective_distance_mpc(
        ra=1.0, dec=0.5, psi=0.3, iota=0.7, gps_time=1_126_259_462.0,
    )
    explicit = effective_distance_mpc(
        ra=1.0, dec=0.5, psi=0.3, iota=0.7, gps_time=1_126_259_462.0, detector=DETECTORS[0],
    )
    assert auto == explicit


def test_effective_distance_per_detector_differs():
    """For a generic sky position, d_eff(H1) ≠ d_eff(L1) due to F+, F× asymmetry."""
    args = dict(ra=1.0, dec=0.5, psi=0.3, iota=0.7, gps_time=1_126_259_462.0)
    d_h = effective_distance_mpc(**args, detector="H1")
    d_l = effective_distance_mpc(**args, detector="L1")
    assert d_h != d_l
