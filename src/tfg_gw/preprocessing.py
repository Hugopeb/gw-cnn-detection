"""Signal conditioning: PSD estimation, whitening, bandpass.

Linearity of the whitening operation means we can whiten noise and waveform independently
with the same PSD and then sum — this is the trick used by Qiu 2023 and is exploited by
injection.py to compute SNR cleanly.
"""
from __future__ import annotations

import numpy as np
from gwpy.timeseries import TimeSeries
from scipy.signal import butter, sosfiltfilt
from scipy.signal.windows import tukey

from tfg_gw.config import (
    BANDPASS_HIGH,
    BANDPASS_LOW,
    PSD_FFTLENGTH,
    PSD_OVERLAP,
    SAMPLE_RATE,
    TUKEY_ALPHA,
)


def estimate_psd(
    strain: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    *,
    target_length: int | None = None,
) -> np.ndarray:
    """Welch PSD of a noise segment.

    Returns a one-sided PSD. If `target_length` is given, the PSD is interpolated onto the
    rFFT grid of a window of that length (typical use: pass SAMPLES_PER_WINDOW so downstream
    whitening of 2 s samples needs no further interpolation). If omitted, the PSD is
    interpolated onto the rFFT grid of the input strain — preserving legacy behavior used by
    tests where input length matches whitening length.

    See decision 003.9 (hybrid sub-chunk PSD) and 003.10 (grid matching).
    """
    ts = TimeSeries(strain, sample_rate=sample_rate)
    psd = ts.psd(fftlength=PSD_FFTLENGTH, overlap=PSD_OVERLAP, method="welch")
    n = target_length if target_length is not None else len(strain)
    freqs = np.fft.rfftfreq(n, d=1.0 / sample_rate)
    psd_interp = np.interp(freqs, psd.frequencies.value, psd.value)
    psd_interp[psd_interp <= 0] = np.inf
    return psd_interp.astype(np.float64)


def _align_psd_to_rfft(psd: np.ndarray, rfft_len: int, sample_rate: int) -> np.ndarray:
    """Interpolate `psd` onto the rFFT grid of length `rfft_len` if lengths mismatch.

    Assumes the input PSD lives on a uniform grid from 0 to Nyquist (true for Welch PSDs
    and for rFFT-based PSDs).
    """
    if len(psd) == rfft_len:
        return psd
    freqs = np.linspace(0.0, 0.5 * sample_rate, rfft_len)
    psd_grid = np.linspace(0.0, 0.5 * sample_rate, len(psd))
    return np.interp(freqs, psd_grid, psd)


def whiten(strain: np.ndarray, psd: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Frequency-domain whitening: h_w(f) = h(f) / sqrt(PSD(f) * fs / 2).

    The normalization factor `sqrt(fs/2)` makes the output unit-variance if the noise really
    has the estimated PSD. Returns a real array of the same length as input.

    If `len(psd) != rfft_len`, the PSD is interpolated onto the sample's rFFT grid assuming
    a uniform [0, Nyquist] source grid (decision 003.10).
    """
    n = len(strain)
    windowed = strain * tukey(n, alpha=TUKEY_ALPHA)
    spec = np.fft.rfft(windowed)
    psd_aligned = _align_psd_to_rfft(psd, len(spec), sample_rate)
    norm = np.sqrt(psd_aligned * sample_rate / 2.0)
    spec_w = spec / norm
    return np.fft.irfft(spec_w, n=n).astype(np.float32)


def bandpass(
    strain: np.ndarray,
    low: float = BANDPASS_LOW,
    high: float = BANDPASS_HIGH,
    sample_rate: int = SAMPLE_RATE,
    order: int = 8,
) -> np.ndarray:
    """Zero-phase Butterworth bandpass. Applied after whitening."""
    nyq = 0.5 * sample_rate
    sos = butter(order, [low / nyq, high / nyq], btype="bandpass", output="sos")
    return sosfiltfilt(sos, strain).astype(np.float32)


def condition(strain: np.ndarray, psd: np.ndarray) -> np.ndarray:
    """Whiten + bandpass. The canonical preprocessing applied to every dataset sample."""
    return bandpass(whiten(strain, psd))
