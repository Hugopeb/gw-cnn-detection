#!/usr/bin/env python
"""Detection efficiency (recall) as a function of injected optimal SNR, at the
FAR=12/yr operating point, for the reported v3 model (seed 20260531, s2).

Threshold is set with the time-slide background (K=150), z*=6.84 — the empirical
operating point (no GPD extrapolation). Each point is one SNR bucket of
test_synthetic; the vertical bars are 95 % Wilson score intervals from the
per-bucket counts (n, recovered). The dashed line marks the headline restricted
efficiency eff[5,20]=59.7 %.

Data: reports/eval_v3_timeslide_s2/summary.json  (recall_by_bucket at z*=6.84).
Output: memoria_latex/memoria/figures/efficiency_vs_snr.pdf
"""
import os
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
SUMMARY = os.path.join(HERE, "..", "results", "summary_timeslide.json")
OUT_DIR = os.path.abspath(os.path.join(HERE, "..", "results", "figures"))
os.makedirs(OUT_DIR, exist_ok=True)
OUT_PDF = os.path.join(OUT_DIR, "efficiency_vs_snr.png")

EFF_5_20 = 0.597           # headline restricted efficiency eff[5,20] @ FAR=12/yr (z*=6.84)


def wilson(k, n, z=1.96):
    """95 % Wilson score interval (low, high) for k successes out of n."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return centre - half, centre + half


with open(SUMMARY) as fh:
    summary = json.load(fh)
buckets = summary["recall_by_bucket"]

# bucket label -> (lo, hi) SNR edges, kept in order
edges = {"[4,6)": (4, 6), "[6,8)": (6, 8), "[8,10)": (8, 10),
         "[10,15)": (10, 15), "[15,20)": (15, 20)}

mids, recalls, lo_err, hi_err = [], [], [], []
for label, (lo, hi) in edges.items():
    b = buckets[label]
    k, n, r = b["recovered"], b["n"], b["recall"]
    mids.append(0.5 * (lo + hi))
    recalls.append(r)
    wl, wh = wilson(k, n)
    lo_err.append(r - wl)
    hi_err.append(wh - r)

mids = np.array(mids)
recalls = np.array(recalls)

fig, ax = plt.subplots(figsize=(7.0, 4.3))
ax.errorbar(mids, 100 * recalls,
            yerr=[100 * np.array(lo_err), 100 * np.array(hi_err)],
            fmt="o-", color="#1f77b4", lw=1.4, ms=6, capsize=3,
            label="efficiency per SNR bucket")

ax.set_xlim(3.5, 18.5)
ax.set_ylim(-3, 100)
ax.set_xlabel(r"Injected optimal SNR $\rho$")
ax.set_ylabel("Detection efficiency [%]")
ax.grid(True, which="both", ls=":", alpha=0.4)
ax.legend(loc="upper left", frameon=True)

fig.tight_layout()
fig.savefig(OUT_PDF)
print(f"Saved {OUT_PDF}")
