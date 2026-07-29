#!/usr/bin/env python
"""Model score vs official network SNR for the 10 GWTC-1 BBH events, for the
reported v3 model (seed 20260531, s2). A point above the FAR=12/yr threshold line
counts as a detection (presence-classifier criterion: score > threshold). The
three sub-threshold misses sit on/below the line.

The per-event max_score is intrinsic to the model, so it is read from the zero-lag
eval; the threshold is the time-slide (K=150) operating point z*=6.84 (same
checkpoint). No event score lies between 5.90 and 6.84, so the 7/10 split is
unchanged — only the threshold line moves.

Data: reports/eval_v3_s2/summary.json (gwtc1_recovery, max_score) +
      reports/eval_v3_timeslide_s2/summary.json (far_12_per_year threshold).
Output: memoria_latex/memoria/figures/gwtc1_scatter.pdf
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "..", "results", "summary_zerolag.json")
THR_SUMMARY = os.path.join(HERE, "..", "results", "summary_timeslide.json")
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "gwtc1_scatter.png")

# manual label offsets (dx, dy, ha) per event to avoid overlaps, in data units
LABEL_OFFSET = {
    "GW150914": (-0.4, -1.4, "right"), "GW170104": (0.4, 0.5, "left"),
    "GW170814": (0.4, 0.5, "left"),    "GW170823": (0.35, 0.6, "left"),
    "GW170729": (-0.18, -1.35, "left"), "GW170809": (0.4, -0.2, "left"),
    "GW170608": (0.4, 0.4, "left"),    "GW151226": (0.28, -0.75, "left"),
    "GW151012": (0.0, -1.05, "center"), "GW170818": (0.0, -1.05, "center"),
}

with open(SUMMARY) as fh:
    summary = json.load(fh)
with open(THR_SUMMARY) as fh:
    thr = json.load(fh)["thresholds"]["far_12_per_year"]["threshold"]
events = summary["gwtc1_recovery"]

fig, ax = plt.subplots(figsize=(9.6, 5.7))

for e in events:
    rho, score, name = e["rho_official"], e["max_score"], e["name"]
    detected = score >= thr
    ax.scatter(rho, score, s=55, zorder=3,
               color="#2ca02c" if detected else "#d62728",
               edgecolor="k", linewidth=0.5,
               marker="o" if detected else "X")
    dx, dy, ha = LABEL_OFFSET.get(name, (0.3, 0.4, "left"))
    ax.annotate(name, (rho, score), (rho + dx, score + dy),
                fontsize=7.5, ha=ha, va="center")

ax.axhline(thr, color="0.35", ls="--", lw=1.0)
ax.text(0.99, thr, f" umbral FAR=12/yr = {thr:.2f}", color="0.35",
        fontsize=8, va="bottom", ha="right", transform=ax.get_yaxis_transform())

# legend proxies
ax.scatter([], [], marker="o", s=55, color="#2ca02c", edgecolor="k",
           linewidth=0.5, label="Detectado (score $>$ umbral)")
ax.scatter([], [], marker="X", s=55, color="#d62728", edgecolor="k",
           linewidth=0.5, label="No detectado (sub-umbral)")

ax.set_xlabel(r"Official network SNR $\rho$")
ax.set_ylabel("Model score (logit)")
ax.set_xlim(9, 25.5)
ax.set_ylim(0, 38)
ax.grid(True, ls=":", alpha=0.4)
ax.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"Saved {OUT_PDF}")
