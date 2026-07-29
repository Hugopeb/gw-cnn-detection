#!/usr/bin/env python
"""Training-set coverage over the same (network SNR, detector-frame chirp mass) grid as
plot_efficiency_2d.py: how many of the 25 000 training injections land in each cell.

Read it against the efficiency map. The naive reading — "the net fails where it saw few
examples" — is *refuted along the SNR axis*: the triangular SNR prior (mode 5) puts most
training samples at low SNR, where efficiency is worst, and fewest at high SNR (80 samples
in the top-right cell), where efficiency is 91%. Across the 48 populated cells,
corr(n_train, efficiency) = -0.37.

Along the *mass* axis, however, sample count and physical difficulty are confounded: the
light rows hold both fewer examples and intrinsically harder (longer, lower-amplitude)
signals. This figure shows the coverage; it cannot separate the two causes.

Data: reports/eval_v3_s2/train_params.npz (m1, m2, rho_opt of the 25 000 train signals,
      read from the CESGA dataset.h5).
Output: memoria_latex/memoria/figures/train_coverage.pdf
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = os.path.dirname(os.path.abspath(__file__))
PARAMS = os.path.join(HERE, "..", "results", "data", "train_params.npz")
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "train_coverage.png")

# Same events and offsets as plot_efficiency_2d.py (detector-frame chirp mass).
EVENTS = {
    "GW150914": (24.0, 31.2, True),
    "GW170814": (17.7, 27.0, True),
    "GW170608": (15.0,  8.5, True),
    "GW151226": (13.1,  9.7, False),
    "GW170104": (13.0, 25.7, True),
    "GW170809": (12.4, 29.9, True),
    "GW170823": (11.5, 39.4, True),
    "GW170818": (11.3, 32.1, False),
    "GW170729": (10.8, 52.7, True),
    "GW151012": (10.0, 18.4, False),
}
LABEL_OFFSET = {
    "GW150914": (-0.35, 0.0, "right"), "GW170814": (-0.35, 0.0, "right"),
    "GW170608": (0.35, 0.0, "left"),   "GW151226": (0.35, -0.4, "left"),
    "GW170104": (-0.35, 0.0, "right"), "GW170809": (0.35, 1.5, "left"),
    "GW170823": (0.35, 0.0, "left"),   "GW170818": (-0.35, 1.5, "right"),
    "GW170729": (0.35, 0.0, "left"),   "GW151012": (0.35, 0.0, "left"),
}

d = np.load(PARAMS)
m1, m2, rho = d["m1"], d["m2"], d["rho_opt"]
mc = (m1 * m2) ** 0.6 / (m1 + m2) ** 0.2

snr_edges = np.linspace(4, 20, 9)
mc_edges = np.linspace(5, 82, 9)
counts = np.zeros((len(mc_edges) - 1, len(snr_edges) - 1))
for i in range(len(mc_edges) - 1):
    for j in range(len(snr_edges) - 1):
        counts[i, j] = ((mc >= mc_edges[i]) & (mc < mc_edges[i + 1])
                        & (rho >= snr_edges[j]) & (rho < snr_edges[j + 1])).sum()

fig, ax = plt.subplots(figsize=(9.6, 5.7))
pcm = ax.pcolormesh(snr_edges, mc_edges, counts, cmap="magma",
                    vmin=0, vmax=counts.max(),
                    shading="flat", edgecolors="white", linewidth=0.4)
cb = fig.colorbar(pcm, ax=ax, pad=0.02)
cb.set_label("training injections per cell")

# Print the count inside each cell — the numbers are the point of this figure.
for i in range(len(mc_edges) - 1):
    for j in range(len(snr_edges) - 1):
        n = int(counts[i, j])
        ax.text(0.5 * (snr_edges[j] + snr_edges[j + 1]),
                0.5 * (mc_edges[i] + mc_edges[i + 1]), f"{n}",
                ha="center", va="center", fontsize=7, clip_on=True,
                color="white" if n < 0.5 * counts.max() else "black")

for name, (r, m, rec) in EVENTS.items():
    ax.scatter(r, m, marker="o" if rec else "X", s=64, zorder=5,
               c="white" if rec else "crimson",
               edgecolors="black", linewidths=1.0)
    dx, dy, ha = LABEL_OFFSET[name]
    ax.annotate(name, (r + dx, m + dy), fontsize=6.5, ha=ha, va="center",
                zorder=6, color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

ax.axvline(20, color="0.35", ls=":", lw=1.0)

ax.set_xlim(9, 25.5)
ax.set_ylim(5, 82)
ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80])
ax.set_xlabel(r"Official network SNR $\rho$")
ax.set_ylabel(r"Chirp mass $\mathcal{M}\ [M_\odot]$")

h = [plt.Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="recovered"),
     plt.Line2D([], [], ls="", marker="X", mfc="crimson", mec="black", label="missed")]
ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=0.9)

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"wrote {OUT_PDF}")
