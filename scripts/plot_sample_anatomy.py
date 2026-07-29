#!/usr/bin/env python
"""The three classes of the training set, as the CNN sees them (whitened + bandpassed).

Columns: noise (class 0) | single-detector glitch (class 0) | coincident signal (class 1).
Rows: H1, L1. Mirrors src/tfg_gw/dataset._build_{noise,glitch,signal}_sample exactly
(same PSD, projection, network-SNR rescale, conditioning) so the figure is faithful to
the data the network actually trains on.

The point of the figure is the H1/L1 coincidence: the glitch chirp lives in one channel
only, the signal chirp appears in both. To make that contrast legible the signal's sky
position is drawn with rejection sampling until the antenna response is near-balanced
(min per-detector SNR >= BALANCE_MIN x network SNR); a generic sky draw often leaves one
detector much quieter. Per-detector SNRs are printed on each panel so the figure stays
honest about what was chosen.

Output: memoria_latex/memoria/figures/sample_anatomy.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tfg_gw import injection, preprocessing, strain, waveform
from tfg_gw.strain import intersect_segments, observing_run_ranges, _subtract_exclusions
from tfg_gw.catalog import event_exclusion_windows
from tfg_gw.config import (
    DETECTORS, SAMPLE_RATE, SAMPLES_PER_WINDOW,
    EVENT_EXCLUSION_BUFFER, CBC_CAT_FLAG,
)
from gwpy.segments import DataQualityFlag

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                          "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "sample_anatomy.png")

TARGET_SNR = 20.0          # top of the training SNR range — a loud, clearly visible example
PEAK_TIME = 1.75           # s inside the 2 s window (geocentre)
GLITCH_LOUD = "H1"         # detector carrying the single-detector chirp
BALANCE_MIN = 0.60         # min rho_det / rho_net accepted for the signal sky position
SEED = 7
CHUNK_DUR = 128            # s of noise fetched for a local PSD

rng = np.random.default_rng(SEED)

# --- 1. Find a clean coincident 128 s chunk (O2, deep inside a long segment) -----
print("Locating a coincident H1∩L1 segment ...")
o2 = observing_run_ranges()[1]
h1 = [(float(s), float(e)) for s, e in
      DataQualityFlag.fetch_open_data(f"H1_{CBC_CAT_FLAG}", *o2).active]
l1 = [(float(s), float(e)) for s, e in
      DataQualityFlag.fetch_open_data(f"L1_{CBC_CAT_FLAG}", *o2).active]
coinc = intersect_segments(h1, l1)
coinc = _subtract_exclusions(coinc, event_exclusion_windows(EVENT_EXCLUSION_BUFFER))
seg = max(coinc, key=lambda se: se[1] - se[0])          # longest segment
gps_start = float(int((seg[0] + seg[1]) / 2 - CHUNK_DUR / 2))
print(f"Using chunk [{gps_start:.0f}, {gps_start + CHUNK_DUR:.0f}) GPS")

# --- 2. Fetch noise, estimate PSD, condition (whiten + bandpass) -----------------
arrs, psds, noise_cond = {}, {}, {}
for d in DETECTORS:
    ts = strain.fetch_strain(gps_start, gps_start + CHUNK_DUR, detector=d)
    arrs[d] = np.asarray(ts.value, dtype=np.float64)
    psds[d] = preprocessing.estimate_psd(arrs[d])
    noise_cond[d] = preprocessing.condition(arrs[d], psds[d])

# Two disjoint 2 s noise windows from the chunk interior: one is the noise-class sample,
# the other is the background the glitch and the signal are injected into.
i0 = int(CHUNK_DUR // 2 * SAMPLE_RATE)
i1 = i0 + SAMPLES_PER_WINDOW
noise_only = {d: noise_cond[d][i0:i0 + SAMPLES_PER_WINDOW] for d in DETECTORS}
noise_bkg = {d: noise_cond[d][i1:i1 + SAMPLES_PER_WINDOW] for d in DETECTORS}


def _chirp(extr, m1, m2, coincident: bool, detector: str | None = None):
    """Conditioned chirp per detector: coincident (both, with light-travel delay) or
    single-detector (glitch). Returns dict detector -> whitened waveform."""
    hp, hc = waveform.generate_bbh_waveform(m1, m2, distance_mpc=1.0)
    if coincident:
        proj = injection.project_to_detectors(hp, hc, extr["ra"], extr["dec"],
                                              extr["psi"], gps_start)
        placed = {}
        for d in DETECTORS:
            dt = injection.time_delay_from_earth_center(extr["ra"], extr["dec"],
                                                        gps_start, d)
            placed[d] = injection.place_signal_in_window(proj[d], PEAK_TIME + dt)
        rho_raw, _ = injection.compute_network_snr(placed, psds)
        scale = TARGET_SNR / rho_raw
        scaled = {d: (placed[d] * scale).astype(np.float64) for d in DETECTORS}
        rho_net, rho_det = injection.compute_network_snr(scaled, psds)
        cond = {d: preprocessing.condition(scaled[d], psds[d]) for d in DETECTORS}
        return cond, rho_net, rho_det

    h = injection.project_polarizations(hp, hc, extr["ra"], extr["dec"], extr["psi"],
                                        gps_start, detector=detector)
    placed = injection.place_signal_in_window(h, PEAK_TIME)
    scale = TARGET_SNR / injection.compute_optimal_snr(placed, psds[detector])
    scaled = (placed * scale).astype(np.float64)
    rho = injection.compute_optimal_snr(scaled, psds[detector])
    cond = {d: preprocessing.condition(scaled, psds[d]) if d == detector
            else np.zeros(SAMPLES_PER_WINDOW) for d in DETECTORS}
    return cond, rho, {detector: rho}


# --- 3. Signal: resample the sky until both detectors see the chirp --------------
for attempt in range(200):
    m1_s, m2_s = waveform.sample_bbh_masses(rng)
    extr_s = waveform.sample_extrinsic(rng)
    sig_cond, rho_net, rho_det = _chirp(extr_s, m1_s, m2_s, coincident=True)
    if not np.isfinite(rho_net) or rho_net <= 0:
        continue
    ratios = [rho_det.get(d, 0.0) / rho_net for d in DETECTORS]
    if min(ratios) >= BALANCE_MIN:
        break
print(f"Signal: m1={m1_s:.1f} m2={m2_s:.1f} Msun;  rho_net={rho_net:.1f}  "
      f"(H1 {rho_det.get('H1', 0):.1f}, L1 {rho_det.get('L1', 0):.1f})  "
      f"[{attempt + 1} sky draws]")

# --- 4. Glitch: same chirp machinery, injected into one detector only ------------
m1_g, m2_g = waveform.sample_bbh_masses(rng)
extr_g = waveform.sample_extrinsic(rng)
gli_cond, rho_gli, _ = _chirp(extr_g, m1_g, m2_g, coincident=False, detector=GLITCH_LOUD)
print(f"Glitch: m1={m1_g:.1f} m2={m2_g:.1f} Msun;  rho_{GLITCH_LOUD}={rho_gli:.1f}")

# --- 5. Plot: 2 rows (H1, L1) x 3 cols (noise | glitch | signal) -----------------
t = np.arange(SAMPLES_PER_WINDOW) / SAMPLE_RATE
colors = {"H1": "#1f77b4", "L1": "#d62728"}

cols = [
    ("Noise  (class 0)", {d: np.zeros(SAMPLES_PER_WINDOW) for d in DETECTORS}, noise_only),
    (f"Glitch  (class 0)\nchirp in {GLITCH_LOUD} only", gli_cond, noise_bkg),
    ("Signal  (class 1)\ncoincident H1+L1 chirp", sig_cond, noise_bkg),
]

fig, axes = plt.subplots(2, 3, figsize=(9.0, 4.0), sharex=True, sharey=True)

for c, (title, chirp, bkg) in enumerate(cols):
    for r, d in enumerate(DETECTORS):
        ax = axes[r, c]
        ax.plot(t, bkg[d] + chirp[d], color=colors[d], lw=0.4, alpha=0.55)
        if np.any(chirp[d]):
            ax.plot(t, chirp[d], color="k", lw=0.9)
            ax.axvline(PEAK_TIME, color="0.4", ls="--", lw=0.7)
        ax.grid(True, ls=":", alpha=0.4)
    axes[0, c].set_title(title, fontsize=8)
    axes[1, c].set_xlabel("time [s]")

# Per-detector SNR annotations — say exactly how loud each chirp is.
axes[0, 1].text(0.02, 0.93, f"$\\rho_\\mathrm{{H1}}={rho_gli:.0f}$", fontsize=7,
                transform=axes[0, 1].transAxes, va="top")
axes[1, 1].text(0.02, 0.93, "$\\rho_\\mathrm{L1}=0$", fontsize=7,
                transform=axes[1, 1].transAxes, va="top")
axes[0, 2].text(0.02, 0.93, f"$\\rho_\\mathrm{{H1}}={rho_det.get('H1', 0):.0f}$",
                fontsize=7, transform=axes[0, 2].transAxes, va="top")
axes[1, 2].text(0.02, 0.93, f"$\\rho_\\mathrm{{L1}}={rho_det.get('L1', 0):.0f}$",
                fontsize=7, transform=axes[1, 2].transAxes, va="top")

for r, d in enumerate(DETECTORS):
    axes[r, 0].set_ylabel(d, fontsize=10)

fig.supylabel("whitened strain", fontsize=8)
fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"Saved {OUT_PDF}")
