#!/usr/bin/env python
"""Conditioned H1 vs L1 strain around the merger of GW170818, with GW150914 as reference.

GW170818 is the structural failure of a two-channel coincidence network: the chirp is
present in L1 and absent from H1 (most of its network SNR sits in Virgo, which this model
never sees). A network that learned "loud in both detectors = signal" cannot recover it.

Zoomed to +-0.25 s around the merger: over the full 2 s window the chirp is squeezed into a
sliver and reads as noise.

Data: reports/eval_v3_s2/event_windows_aligned_all.npz — the conditioned 2 s windows with
      the merger placed at 1.75 s (tools/dump_event_windows.py --align-merger), i.e. the
      same whitened strain the CNN is fed.
Output: memoria_latex/memoria/figures/gw170818_strain.pdf
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
NPZ = os.path.join(HERE, "..", "results", "data", "event_windows_aligned_all.npz")
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "gw170818_strain.png")

SAMPLE_RATE = 4096
PEAK_S = 1.75          # merger position inside the window
TMIN, TMAX = -0.25, 0.05   # zoom around the merger

ROWS = [("GW170818", "#b3283c"),   # no recuperado: la señal sólo está en L1
        ("GW150914", "#1b6ca8")]   # referencia: se ve en los dos canales

d = np.load(NPZ)
strain = d["strain"]
names = [str(n) for n in d["name"]]
t = np.arange(strain.shape[2]) / SAMPLE_RATE - PEAK_S   # merger at t = 0
sel = (t >= TMIN) & (t <= TMAX)

fig, axes = plt.subplots(2, 2, figsize=(9.6, 5.0), sharex=True)

for r, (name, colour) in enumerate(ROWS):
    idx = names.index(name)
    ymax = 1.15 * np.abs(strain[idx][:, sel]).max()   # misma escala H1 vs L1
    for c, det in enumerate(["H1", "L1"]):
        ax = axes[r, c]
        ax.plot(t[sel], strain[idx, c][sel], lw=0.9, color=colour)
        ax.axvline(0.0, color="0.3", ls="--", lw=1.0)
        ax.set_xlim(TMIN, TMAX)
        ax.set_ylim(-ymax, ymax)
        ax.tick_params(labelsize=8)
        ax.set_title(f"{name} · {det}", fontsize=11, pad=4, color=colour)
        if c == 0:
            ax.set_ylabel("whitened strain [$\\sigma$]", fontsize=9)
        if r == 1:
            ax.set_xlabel("time from merger [s]", fontsize=9)

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"wrote {OUT_PDF}")
