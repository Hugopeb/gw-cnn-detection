#!/usr/bin/env python
"""2-D detection efficiency of the reported model (seed s2) over the synthetic test
injections, as a function of network SNR and detector-frame chirp mass, with the 10
GWTC-1 BBH events overlaid.

Answers "why were GW151226 / GW151012 missed?": both land in low-efficiency regions
of the model's own (SNR, Mc) plane. GW170729, despite the lowest network SNR of the
catalogue, lands in a high-efficiency region because its redshift (z = 0.49) pushes its
detector-frame chirp mass to 52.7 Msun — the highest of the ten. Chirp mass, not spin,
separates the recovered from the missed.

The injections carry no redshift, so their masses are detector-frame by construction;
the GWTC-1 events must therefore be placed at their *detector-frame* chirp mass
Mc_det = Mc_source * (1 + z), not the source-frame value quoted in the catalogue.

Data: reports/eval_v3_s2/test_scores.npz (per-sample score + injection params,
      produced by tools/dump_test_scores.py on CESGA)
      threshold z* = 6.84 (time-slide K=150 operating point, FAR = 12/yr)
      GWTC-1 medians from the GWOSC event API (GWTC-1-confident).
Output: memoria_latex/memoria/figures/efficiency_2d.pdf
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# "linear" (default) or "log" — y axis only. Bin edges are equally spaced in Mc, matching
# plot_train_coverage.py so the two maps are cell-for-cell comparable.
YSCALE = sys.argv[1] if len(sys.argv) > 1 else "linear"

HERE = os.path.dirname(os.path.abspath(__file__))
SCORES = os.path.join(HERE, "..", "results", "data", "test_scores.npz")
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "efficiency_2d.png")

THR = 6.84  # time-slide operating point, FAR = 12/yr

# GWTC-1 BBH: (network SNR, detector-frame chirp mass, model score, recovered).
# Mc_det = Mc_source * (1 + z), both from the GWOSC event API (GWTC-1-confident).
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
LABEL_OFFSET = {  # (dx, dy, ha) in data units, to avoid overlaps
    "GW150914": (-0.35, 0.0, "right"), "GW170814": (-0.35, 0.0, "right"),
    "GW170608": (0.35, 0.0, "left"),   "GW151226": (0.35, -0.4, "left"),
    "GW170104": (-0.35, 0.0, "right"), "GW170809": (0.35, 1.5, "left"),
    "GW170823": (0.35, 0.0, "left"),   "GW170818": (-0.35, 1.5, "right"),
    "GW170729": (0.35, 0.0, "left"),   "GW151012": (0.35, 0.0, "left"),
}

d = np.load(SCORES)
score, rho, mc = d["score"], d["rho_opt"], d["mchirp"]
det = score >= THR

# Efficiency on a (SNR, Mc) grid. Cells with too few injections stay blank.
snr_edges = np.linspace(4, 20, 9)
mc_edges = np.linspace(5, 82, 9)
eff = np.full((len(mc_edges) - 1, len(snr_edges) - 1), np.nan)
for i in range(len(mc_edges) - 1):
    for j in range(len(snr_edges) - 1):
        m = ((mc >= mc_edges[i]) & (mc < mc_edges[i + 1])
             & (rho >= snr_edges[j]) & (rho < snr_edges[j + 1]))
        if m.sum() >= 10:
            eff[i, j] = det[m].mean()

fig, ax = plt.subplots(figsize=(9.6, 5.7))
pcm = ax.pcolormesh(snr_edges, mc_edges, eff, cmap="viridis", vmin=0, vmax=1,
                    shading="flat", edgecolors="white", linewidth=0.4)
cb = fig.colorbar(pcm, ax=ax, pad=0.02)
cb.set_label(r"detection efficiency ($z > 6.84$)")

for name, (r, m, rec) in EVENTS.items():
    ax.scatter(r, m, marker="o" if rec else "X", s=64, zorder=5,
               c="white" if rec else "crimson",
               edgecolors="black", linewidths=1.0)
    dx, dy, ha = LABEL_OFFSET[name]
    ax.annotate(name, (r + dx, m + dy), fontsize=6.5, ha=ha, va="center",
                zorder=6, color="black",
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.75))

ax.axvline(20, color="0.35", ls=":", lw=1.0)
ax.text(20.4, 72, "soporte de\nlas inyecciones", fontsize=6, color="0.35", va="top")

# With linear Mc bins the coarse low-mass row holds >=26 injections per cell, so the old
# low-mass "extrapolation floor" no longer exists; the only under-populated cells are in
# the top (high-mass) row and the >=10 rule blanks them out on its own.

if YSCALE == "log":
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 40, 80])
    ax.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
else:
    ax.set_yticks([10, 20, 30, 40, 50, 60, 70, 80])
ax.set_xlim(9, 25.5)
ax.set_ylim(5, 82)
ax.set_xlabel(r"Official network SNR $\rho$")
ax.set_ylabel(r"Chirp mass $\mathcal{M}\ [M_\odot]$")

h = [plt.Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="recovered"),
     plt.Line2D([], [], ls="", marker="X", mfc="crimson", mec="black", label="missed")]
ax.legend(handles=h, loc="lower right", fontsize=7, framealpha=0.9)

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"wrote {OUT_PDF}")
