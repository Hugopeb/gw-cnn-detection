"""Project BBH waveforms through detector antenna patterns, rescale to target SNR, inject.

V1 (single-detector L1) workflow per signal sample (see decision 002):
  1. Sample intrinsic (m1, m2) and extrinsic (ra, dec, psi, iota) parameters.
  2. Generate h_plus, h_cross at a reference distance via IMRPhenomD.
  3. Project through the L1 antenna pattern at the sample GPS time.
  4. Compute the optimal SNR of the unscaled signal against the local PSD.
  5. Rescale amplitude so the achieved SNR equals the target (triangular-sampled for train).
  6. Place the merger peak at t_peak in [1.6, 1.9] s; pad with zeros outside.
  7. Add to the (unwhitened) noise segment.

V2 (two-detector H1+L1, decision 010) extends step 3-5 to iterate over
``DETECTORS`` and rescale by a single network factor:

  3'. For each detector d: project (h+, h×) through F+_d, F×_d at gps_time and
      shift the merger peak by Δt_d (light-travel from geocentre).
  4'. Compute ρ_d² for each detector against its own PSD; the network SNR is
      ρ_net = sqrt(Σ_d ρ_d²).
  5'. Apply a single scale = ρ_target / ρ_net,raw to **both** channels — this
      preserves the physical relative amplitudes ρ_H1/ρ_L1 that the network
      uses to learn coincidence.

Final whitening + bandpass happens once, after injection, in preprocessing.condition().
"""
from __future__ import annotations

import numpy as np
from pycbc.detector import Detector

from tfg_gw.config import (
    DETECTORS,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLE_RATE,
    SAMPLES_PER_WINDOW,
)


# Module-level cache for pycbc Detector instances. Constructing one re-reads
# the detector site files; with 65 K samples × 2 detectors the overhead adds
# up. Lazy init via _get_detector.
_DET_CACHE: dict[str, Detector] = {}


def _get_detector(name: str) -> Detector:
    det = _DET_CACHE.get(name)
    if det is None:
        det = Detector(name)
        _DET_CACHE[name] = det
    return det


def sample_snr_triangular(low: float, mode: float, high: float, rng: np.random.Generator) -> float:
    return float(rng.triangular(low, mode, high))


def sample_snr_uniform(low: float, high: float, rng: np.random.Generator) -> float:
    return float(rng.uniform(low, high))


def project_polarizations(
    h_plus: np.ndarray,
    h_cross: np.ndarray,
    ra: float,
    dec: float,
    psi: float,
    gps_time: float,
    detector: str = DETECTORS[0],
) -> np.ndarray:
    """Combine h_plus, h_cross into `detector`'s strain via F+, F× at (ra, dec, psi, t).

    `detector` defaults to ``DETECTORS[0]`` (the historical v1 detector). v2
    callers iterate ``DETECTORS`` explicitly via `project_to_detectors`.
    """
    det = _get_detector(detector)
    fp, fc = det.antenna_pattern(ra, dec, psi, gps_time)
    return fp * h_plus + fc * h_cross


def project_to_detectors(
    h_plus: np.ndarray,
    h_cross: np.ndarray,
    ra: float,
    dec: float,
    psi: float,
    gps_time: float,
    *,
    detectors: tuple[str, ...] = DETECTORS,
) -> dict[str, np.ndarray]:
    """Project (h+, h×) through every detector's antenna pattern at gps_time.

    Returns ``{detector: h_d}`` where each ``h_d = F+_d · h_plus + F×_d · h_cross``.
    Same source ⇒ same (h+, h×); per-detector difference comes from F+, F× alone
    here. The light-travel offset Δt_d (decision 010 Q4) is applied later by
    `place_signal_in_window` via `time_delay_from_earth_center`, **not** here.
    """
    return {
        d: project_polarizations(h_plus, h_cross, ra, dec, psi, gps_time, detector=d)
        for d in detectors
    }


def time_delay_from_earth_center(
    ra: float, dec: float, gps_time: float, detector: str,
) -> float:
    """Light-travel time from Earth's centre to `detector` for source at (ra, dec) at gps_time.

    For two detectors, Δt_HL = Δt_L1 - Δt_H1 lives in roughly [-10, +10] ms (the
    H1↔L1 baseline divided by c). v2 uses this to align each per-detector
    waveform window so the merger arrives at peak_time_s_geo + Δt_d in the
    detector's window — same source, two consistent strains, the network learns
    the coincidence prior from the relative offset (decision 010 Q2/Q4).
    """
    return float(
        _get_detector(detector).time_delay_from_earth_center(ra, dec, gps_time)
    )


def compute_optimal_snr(signal: np.ndarray, psd: np.ndarray, sample_rate: int = SAMPLE_RATE) -> float:
    """ρ_opt^2 = 4 Re ∫ |h̃(f)|² / S_n(f) df. Returns ρ_opt.

    `np.fft.rfft` returns the unnormalized DFT; the physical Fourier transform is
    `dt · rfft(h)` (units strain·s = strain/Hz). Without the dt factor, ρ comes out
    inflated by a factor `fs`, which silently rescales injected signals to ~ρ/fs in
    the dataset (root cause of the 6745648 non-convergence incident, 2026-05-01).

    Promotes to float64 internally — float32 input loses ~1e-7 relative precision per FFT
    bin, which multiplied through an SNR rescaling round-trip leaks several percent.
    """
    n = len(signal)
    dt = 1.0 / sample_rate
    spec = np.fft.rfft(np.asarray(signal, dtype=np.float64)) * dt
    df = sample_rate / n
    if len(psd) != len(spec):
        freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
        psd_grid = np.linspace(0.0, 0.5 * sample_rate, len(psd))
        psd = np.interp(freqs, psd_grid, psd)
    integrand = np.abs(spec) ** 2 / np.where(psd > 0, psd, np.inf)
    return float(np.sqrt(4.0 * np.sum(integrand) * df))


def place_signal_in_window(
    signal: np.ndarray,
    peak_time_s: float,
    samples_per_window: int = SAMPLES_PER_WINDOW,
    sample_rate: int = SAMPLE_RATE,
) -> np.ndarray:
    """Embed `signal` in a zero-padded window so its merger sample lands at `peak_time_s`.

    `signal` is the full waveform array from pycbc.get_td_waveform — it spans roughly
    [-T_inspiral, +T_ringdown] with the merger peak at np.argmax(|signal|), generally
    NOT at signal[-1]: pycbc returns several seconds of decayed ringdown after the
    merger. We locate the internal peak and align it to peak_idx in the window so the
    chirp arrives just before peak_idx and the ringdown trails after, both clipped to
    the window bounds.
    """
    window_duration_s = samples_per_window / sample_rate
    if not 0.0 <= peak_time_s <= window_duration_s:
        raise ValueError(
            f"peak_time_s must be in [0, {window_duration_s}] s, got {peak_time_s}"
        )
    window = np.zeros(samples_per_window, dtype=np.float32)
    peak_idx = int(round(peak_time_s * sample_rate))
    internal_peak = int(np.argmax(np.abs(signal)))
    start = peak_idx - internal_peak  # signal[internal_peak] lands at window[peak_idx]
    s0 = max(0, -start)
    w0 = max(0, start)
    n = min(len(signal) - s0, samples_per_window - w0)
    if n > 0:
        window[w0 : w0 + n] = signal[s0 : s0 + n]
    return window


def effective_distance_mpc(
    ra: float,
    dec: float,
    psi: float,
    iota: float,
    gps_time: float,
    reference_distance_mpc: float = 1.0,
    detector: str = DETECTORS[0],
) -> float:
    """d_eff = d / sqrt(F+² (1+cos²ι)²/4 + F×² cos²ι), per `detector`.

    v2 callers report per-detector d_eff (one for H1, one for L1) since each
    has its own F+, F×.
    """
    det = _get_detector(detector)
    fp, fc = det.antenna_pattern(ra, dec, psi, gps_time)
    ci = np.cos(iota)
    proj = np.sqrt(fp**2 * (1.0 + ci**2) ** 2 / 4.0 + fc**2 * ci**2)
    if proj <= 0:
        return float("inf")
    return float(reference_distance_mpc / proj)


def compute_network_snr(
    per_detector_signals: dict[str, np.ndarray],
    per_detector_psds: dict[str, np.ndarray],
    sample_rate: int = SAMPLE_RATE,
) -> tuple[float, dict[str, float]]:
    """Network SNR ρ_net = sqrt(Σ_d ρ_d²) across the given detectors.

    Each ρ_d is computed by `compute_optimal_snr` against `per_detector_psds[d]`.
    Used by v2's single-rescale rule (decision 010 Q1): scale = ρ_target / ρ_net,raw,
    applied to **both** channels so the relative ρ_H1/ρ_L1 — which encodes sky
    location and antenna asymmetry — is preserved.

    Raises ValueError if the two dicts disagree on detector keys.
    """
    if set(per_detector_signals) != set(per_detector_psds):
        raise ValueError(
            f"detector sets disagree: signals={sorted(per_detector_signals)} "
            f"psds={sorted(per_detector_psds)}"
        )
    per_det = {
        d: compute_optimal_snr(per_detector_signals[d], per_detector_psds[d], sample_rate)
        for d in per_detector_signals
    }
    rho_net = float(np.sqrt(sum(rho * rho for rho in per_det.values())))
    return rho_net, per_det
