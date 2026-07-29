"""Dataset-generation constants from decision 002_dataset_spec.

Single source of truth. Any code that needs a number from the spec imports it from here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ────────────────────────────────────────────────────────────────────────────
# Paths
# ────────────────────────────────────────────────────────────────────────────

REPO_ROOT = Path(__file__).resolve().parents[2]

# Heavy artefacts (dataset, strain cache, segments) live in $TFG_DATA_DIR if set,
# otherwise default to <repo>/data for local development. On CESGA the Slurm
# templates set TFG_DATA_DIR=$LUSTRE/tfg_gw_data so $HOME (20 GB quota) stays clean.
DATA_DIR = Path(os.environ.get("TFG_DATA_DIR", REPO_ROOT / "data"))
STRAIN_CACHE_DIR = DATA_DIR / "strain_cache"
DATASET_PATH = DATA_DIR / "dataset.h5"

# ────────────────────────────────────────────────────────────────────────────
# Noise source — O1 + O2 H1 + L1 coincident @ 4096 Hz (decision 010, v2)
# ────────────────────────────────────────────────────────────────────────────

# v2 = coincident H1+L1 pool. The first detector is the v1 historical default;
# downstream code that needs a single-detector reference uses ``DETECTORS[0]``.
DETECTORS: tuple[str, ...] = ("H1", "L1")
N_DETECTORS = len(DETECTORS)

# Good-segments cache key incluye los detectores en orden alfabético para que
# (H1, L1) y (L1, H1) compartan archivo.
GOOD_SEGMENTS_PATH = DATA_DIR / f"good_segments_{'_'.join(sorted(DETECTORS))}.json"

SAMPLE_RATE = 4096  # Hz

# GPS ranges per GWOSC open-data releases
O1_START_GPS = 1126051217  # 2015-09-12 00:00:00 UTC
O1_END_GPS = 1137254417    # 2016-01-19 16:00:00 UTC
O2_START_GPS = 1164556817  # 2016-11-30 16:00:17 UTC
O2_END_GPS = 1187733618    # 2017-08-25 22:00:00 UTC

EVENT_EXCLUSION_BUFFER = 64.0  # seconds on each side of a GWTC-1 event

# Data-quality veto applied to raw GWOSC strain. CBC_CAT1 is the minimum science-mode gate.
CBC_CAT_FLAG = "CBC_CAT1"

# Minimum good-segment duration retained in the precomputed list — must be ≥ SUBCHUNK_DURATION
# plus a comfortable margin so the sub-chunk sampler never rejects a segment after the fact.
MIN_SEGMENT_DURATION = 256.0  # seconds

# ────────────────────────────────────────────────────────────────────────────
# Sample geometry
# ────────────────────────────────────────────────────────────────────────────

WINDOW_DURATION = 2.0  # seconds
SAMPLES_PER_WINDOW = int(WINDOW_DURATION * SAMPLE_RATE)  # 8192
PEAK_PLACEMENT_MIN = 1.6  # seconds inside the window
PEAK_PLACEMENT_MAX = 1.9

# ────────────────────────────────────────────────────────────────────────────
# Signal — BBH IMRPhenomD, zero spin
# ────────────────────────────────────────────────────────────────────────────

APPROXIMANT = "IMRPhenomD"
MASS_MIN = 5.0   # solar masses
MASS_MAX = 95.0
MASS_RATIO_MAX = 8.0
SPIN = 0.0
ECCENTRICITY = 0.0
F_LOWER = 20.0  # Hz — waveform generation start frequency

# ────────────────────────────────────────────────────────────────────────────
# Signal processing
# ────────────────────────────────────────────────────────────────────────────

PSD_FFTLENGTH = 4.0    # seconds — Welch segment length
PSD_OVERLAP = 2.0      # seconds — 50% overlap
BANDPASS_LOW = 30.0    # Hz
BANDPASS_HIGH = 512.0  # Hz
TUKEY_ALPHA = 0.08

# Sub-chunk strategy (decision 003.9): one Welch PSD per sub-chunk, K samples extracted
# from within the sub-chunk (amortizes PSD cost while keeping PSD locality).
SUBCHUNK_DURATION = 128.0       # seconds — fetched+PSD'd per unit
SAMPLES_PER_SUBCHUNK = 32       # K — how many dataset samples share one sub-chunk PSD
SUBCHUNK_EDGE_BUFFER = 16.0     # seconds clipped from each end before placing a sample

# ────────────────────────────────────────────────────────────────────────────
# SNR sampling (ρ_opt)
# ────────────────────────────────────────────────────────────────────────────

SNR_TRAIN_LOW = 4.0
SNR_TRAIN_MODE = 5.0
SNR_TRAIN_HIGH = 20.0
SNR_VAL_LOW = 5.0
SNR_VAL_HIGH = 20.0
SNR_TEST_LOW = 1.0
SNR_TEST_HIGH = 20.0

# ────────────────────────────────────────────────────────────────────────────
# Dataset sizes
# ────────────────────────────────────────────────────────────────────────────

N_TRAIN = 50_000
N_VAL = 5_000
N_TEST_SYNTHETIC = 10_000
# Per-split sample mix (v3, decision 013). Positives fixed at 50% to keep the
# operating point comparable with v2; the negative half is split between plain
# noise and single-detector glitch negatives. The noise fraction is derived in
# build_split (n - n_signal - n_glitch), never stored, so it cannot desync.
SIGNAL_FRACTION = 0.5   # signal samples per split
GLITCH_FRACTION = 0.25  # single-detector CBC-chirp glitch negatives per split

# Background split (decision 005): ~50 h of H1+L1 coincident noise, noise-only, disjoint
# from other splits. 50 h × 3600 s / 2 s per window = 90 000 samples.
BACKGROUND_DURATION_S = 50.0 * 3600.0
N_BACKGROUND = int(BACKGROUND_DURATION_S / WINDOW_DURATION)  # 90 000

# ────────────────────────────────────────────────────────────────────────────
# Reproducibility
# ────────────────────────────────────────────────────────────────────────────

DEFAULT_SEED = 20260424  # YYYYMMDD — change only for a reproduction study

# ────────────────────────────────────────────────────────────────────────────
# HDF5 structured dtype for the params array
# ────────────────────────────────────────────────────────────────────────────

PARAMS_DTYPE = np.dtype([
    ("m1", "f4"),                # primary mass, solar
    ("m2", "f4"),                # secondary mass, solar
    ("rho_opt", "f4"),           # target NETWORK SNR ρ_net (decision 010 Q1) — NOT the matched-filter SNR commonly called ρ_opt in GW literature
    ("rho_h1", "f4"),            # achieved per-detector ρ_H1 after rescale
    ("rho_l1", "f4"),            # achieved per-detector ρ_L1 after rescale
    ("d_eff_h1", "f4"),          # effective distance H1, Mpc
    ("d_eff_l1", "f4"),          # effective distance L1, Mpc
    ("ra", "f4"),                # right ascension, rad
    ("dec", "f4"),               # declination, rad
    ("psi", "f4"),                # polarization, rad
    ("iota", "f4"),              # inclination, rad
    ("t_peak", "f4"),            # merger peak time inside window (geocentre), s
    ("gps_chunk_start", "f8"),   # GPS start of the 128 s sub-chunk this sample came from
])
DATASET_VERSION = "3.0"  # v3: adds per-split `kind` dataset + single-detector glitch negatives

# ────────────────────────────────────────────────────────────────────────────
# Sample provenance — stored per split alongside `label` (v3, decision 013).
# `label == (kind == KIND_SIGNAL)` holds by construction.
# ────────────────────────────────────────────────────────────────────────────

KIND_NOISE = 0   # noise-only window, both detectors
KIND_SIGNAL = 1  # CBC signal coincident in H1+L1
KIND_GLITCH = 2  # single-detector CBC chirp — loud in one detector, noise in the other


def _make_noise_params(gps_chunk_start: float = float("nan")) -> np.ndarray:
    """NaN-filled params for noise samples; only gps_chunk_start carries metadata."""
    nan_fields = [np.nan] * (len(PARAMS_DTYPE.names) - 1)
    return np.array([tuple(nan_fields + [gps_chunk_start])], dtype=PARAMS_DTYPE)[0]


NOISE_PARAMS = _make_noise_params()  # back-compat: callers without gps default to NaN


@dataclass(frozen=True)
class SplitConfig:
    name: str
    n_samples: int
    snr_low: float
    snr_high: float
    snr_mode: float | None  # None → uniform in [low, high]

SPLITS = (
    SplitConfig("train", N_TRAIN, SNR_TRAIN_LOW, SNR_TRAIN_HIGH, SNR_TRAIN_MODE),
    SplitConfig("val", N_VAL, SNR_VAL_LOW, SNR_VAL_HIGH, None),
    SplitConfig("test_synthetic", N_TEST_SYNTHETIC, SNR_TEST_LOW, SNR_TEST_HIGH, None),
)
