"""Fetch GWTC-1 BBH event strain on every detector and condition for evaluation.

Creates the `test_real` split by downloading a 2 s window centred on each event's peak
on H1 and L1, applying the same whitening + bandpass pipeline as for synthetic samples,
and stacking into the v2 (n_det, T) layout. Per decision 010 Q4 the alignment uses the
geocentric event GPS for both detectors — the physical ~10 ms H1↔L1 offset already
lives in the strain.
"""
from __future__ import annotations

import logging

import numpy as np

from tfg_gw import preprocessing, strain
from tfg_gw.catalog import GWTC1_BBH_EVENTS
from tfg_gw.config import (
    DETECTORS,
    NOISE_PARAMS,
    N_DETECTORS,
    PARAMS_DTYPE,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLES_PER_WINDOW,
    SAMPLE_RATE,
)

log = logging.getLogger(__name__)


def build_real_events_split() -> dict:
    """Return a dict matching the HDF5 layout of synthetic splits (v2 multi-detector).

    A 2 s window is sliced from each conditioned chunk so the event peak falls at the
    middle of the training jitter band. If any detector's fetch fails, the event is
    written as zeros + NaN params.
    """
    n = len(GWTC1_BBH_EVENTS)
    strain_out = np.zeros((n, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32)
    params_out = np.zeros(n, dtype=PARAMS_DTYPE)
    labels = np.ones(n, dtype=np.int8)
    kinds = np.ones(n, dtype=np.int8)  # every GWTC-1 event is a real signal → KIND_SIGNAL

    target_peak_s = (PEAK_PLACEMENT_MIN + PEAK_PLACEMENT_MAX) / 2.0
    psd_window_s = 128.0  # context around the event for a clean PSD

    for i, event in enumerate(GWTC1_BBH_EVENTS):
        ctx_start = event.gps - psd_window_s
        ctx_end = event.gps + psd_window_s
        per_det_conditioned: dict[str, np.ndarray] = {}
        skip = False
        for d in DETECTORS:
            try:
                ts = strain.fetch_strain(ctx_start, ctx_end, detector=d)
            except Exception as e:  # noqa: BLE001
                log.warning("skip %s on %s: %s", event.name, d, e)
                skip = True
                break
            arr = np.asarray(ts.value, dtype=np.float64)
            psd = preprocessing.estimate_psd(arr, target_length=SAMPLES_PER_WINDOW)
            # §003.11: condition the full sub-chunk before slicing — slicing first
            # leaks spectral energy at the window edges (audit F2).
            conditioned_full = preprocessing.condition(arr, psd)
            win_start_gps = event.gps - target_peak_s
            win_start_idx = int(round((win_start_gps - ctx_start) * SAMPLE_RATE))
            win_end_idx = win_start_idx + SAMPLES_PER_WINDOW
            if win_start_idx < 0 or win_end_idx > len(conditioned_full):
                log.warning("window OOB for %s on %s — skipping", event.name, d)
                skip = True
                break
            per_det_conditioned[d] = conditioned_full[win_start_idx:win_end_idx].astype(np.float32)

        if skip:
            params_out[i] = NOISE_PARAMS
            continue

        strain_out[i] = np.stack([per_det_conditioned[d] for d in DETECTORS], axis=0)
        params_out[i] = np.array(
            (
                event.m1, event.m2,
                np.nan,                    # rho_opt unknown for real events
                np.nan, np.nan,            # rho_h1, rho_l1 unknown
                event.distance_mpc, event.distance_mpc,  # d_eff_h1, d_eff_l1: use luminosity distance as a placeholder
                np.nan, np.nan, np.nan, np.nan,  # ra, dec, psi, iota
                target_peak_s,
                ctx_start,
            ),
            dtype=PARAMS_DTYPE,
        )

    return {"strain": strain_out, "label": labels, "kind": kinds, "params": params_out}
