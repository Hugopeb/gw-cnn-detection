#!/usr/bin/env python
"""Sequence of conditioning steps applied to real LIGO-Hanford strain around
GW150914: raw data -> windowed -> whitened -> bandpassed, the last panel
revealing the GW150914 chirp. Reproduction, with our own open data, of Fig. 3 of
the LIGO-Virgo noise guide (Abbott et al. 2020, arXiv:1908.11170).

Output: memoria_latex/memoria/figures/conditioning_steps.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal.windows import tukey

from gwpy.timeseries import TimeSeries

OUT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..",
                          "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "conditioning_steps.png")

GPS_EVENT = 1126259462          # GW150914 (Hanford), as in the noise guide's Fig. 3
SAMPLE_RATE = 4096
PSD_PAD = 32                    # s fetched on each side for a clean PSD / whitening
DISPLAY = 2.0                   # s shown on each side of the event (x in [-2, 2])
ROLLOFF = 0.5                   # s Tukey roll-off of the displayed window (paper recipe)
BAND = (35.0, 350.0)           # Hz analysis band of the guide's Fig. 3

# --- 1. Fetch a wide stretch so the PSD/whitening has clean data on both sides ---
print("Fetching H1 open data around GW150914 ...")
ts = TimeSeries.fetch_open_data("H1", GPS_EVENT - PSD_PAD, GPS_EVENT + PSD_PAD,
                                sample_rate=SAMPLE_RATE, cache=True)

# --- 2. Whitening (shared ASD) and bandpass on the wide stretch ------------------
# A single ASD estimated from the data is reused to whiten BOTH the data and the
# template, so the close-up overlay is an apples-to-apples comparison.
asd = ts.asd(fftlength=4, overlap=2, window="tukey", method="median")
white = ts.whiten(asd=asd)
band = white.bandpass(*BAND)


def crop(series, lo=GPS_EVENT - DISPLAY, hi=GPS_EVENT + DISPLAY):
    c = series.crop(lo, hi)
    return c.times.value - GPS_EVENT, c.value


t_raw, raw = crop(ts)
# illustrative Tukey taper on the displayed 4 s segment
alpha = 2 * ROLLOFF / (2 * DISPLAY)
windowed = raw * tukey(len(raw), alpha=alpha)
t_w, whit = crop(white)
t_b, bp = crop(band)

# --- 3. Best-fit template: IMRPhenomD at GW150914 detector-frame parameters ------
# Whitened + bandpassed with the SAME ASD, then aligned to the data by a small
# time shift and a least-squares amplitude (sign included). This is the standard
# "data vs best-fit model" overlay (cf. Abbott et al. 2016, Fig. 1).
from tfg_gw import waveform  # noqa: E402

print("Generating IMRPhenomD template (GW150914) ...")
hp, _ = waveform.generate_bbh_waveform(39.0, 32.0, distance_mpc=410.0)
hp_arr = np.asarray(hp, dtype=np.float64)
merger_local = int(np.argmax(np.abs(hp_arr)))           # coalescence sample

# Embed the template into a zero array aligned to the data, merger near +0.42 s.
tmpl_arr = np.zeros(ts.size, dtype=np.float64)
target_idx = int(round((0.42 + PSD_PAD) * SAMPLE_RATE))  # +0.42 s after GPS_EVENT
lo = target_idx - merger_local
seg = hp_arr[max(0, -lo): len(hp_arr)]
lo = max(lo, 0)
end = min(lo + len(seg), len(tmpl_arr))
tmpl_arr[lo:end] = seg[: end - lo]
tmpl = TimeSeries(tmpl_arr, t0=ts.t0, sample_rate=SAMPLE_RATE)
tmpl_band = tmpl.whiten(asd=asd).bandpass(*BAND)

# Close-up window around the merger
CU_LO, CU_HI = GPS_EVENT + 0.25, GPS_EVENT + 0.45
t_cu, data_cu = crop(band, CU_LO, CU_HI)
_, tmpl_cu = crop(tmpl_band, CU_LO, CU_HI)

# Align: best integer lag (|±0.05 s|) maximising correlation, then LS amplitude.
max_lag = int(0.05 * SAMPLE_RATE)
best_lag, best_corr = 0, -np.inf
for lag in range(-max_lag, max_lag + 1):
    rolled = np.roll(tmpl_cu, lag)
    c = abs(float(np.dot(data_cu, rolled)))
    if c > best_corr:
        best_corr, best_lag = c, lag
tmpl_cu = np.roll(tmpl_cu, best_lag)
scale = float(np.dot(data_cu, tmpl_cu) / np.dot(tmpl_cu, tmpl_cu))
tmpl_cu = scale * tmpl_cu
print(f"template aligned: lag={best_lag} samples, scale={scale:+.3f}")

# --- 4. Plot: 4 conditioning panels + 1 data-vs-model close-up -------------------
fig, axes = plt.subplots(5, 1, figsize=(6.6, 7.6))
panels = [
    (axes[0], t_raw, raw,      "Hanford Data", "#1f77b4", r"$d(t)$"),
    (axes[1], t_raw, windowed, "Windowed",     "#2ca02c", r"$d(t)$"),
    (axes[2], t_w,   whit,     "Whitened",     "#d62728", r"$d_w(t)$"),
    (axes[3], t_b,   bp,       "Bandpassed",   "k",       r"$d_{w,f}(t)$"),
]
for ax, t, y, label, color, ylab in panels:
    ax.plot(t, y, color=color, lw=0.7)
    ax.set_ylabel(ylab)
    ax.text(0.012, 0.86, label, transform=ax.transAxes, fontsize=9,
            va="top", ha="left",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5))
    ax.grid(True, ls=":", alpha=0.35)
    ax.set_xlim(-DISPLAY, DISPLAY)
    ax.set_xticklabels([])
axes[3].tick_params(labelbottom=True)

# 5th panel: close-up data vs best-fit model
ax5 = axes[4]
ax5.plot(t_cu, data_cu, color="#1f77b4", lw=1.0)
ax5.plot(t_cu, tmpl_cu, color="#d62728", lw=1.4)
ax5.set_xlim(CU_LO - GPS_EVENT, CU_HI - GPS_EVENT)
ax5.set_ylabel(r"$d_{w,f}(t)$")
ax5.set_xlabel(r"$t$ [s]  (relativo a GPS 1126259462)")
ax5.text(0.012, 0.90, "Close-up", transform=ax5.transAxes,
         fontsize=9, va="top", ha="left",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.7", lw=0.5))
ax5.grid(True, ls=":", alpha=0.35)

fig.align_ylabels(axes)
fig.tight_layout(h_pad=0.4)
fig.savefig(OUT_PDF)
print(f"Saved {OUT_PDF}")
