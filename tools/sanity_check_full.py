"""Sanity checks for the full dataset HDF5 produced by build_dataset.py.

Standalone diagnostic — does NOT import tfg_gw, only h5py + numpy + scipy + matplotlib.
Prints a verdict table, writes report.json + report.md + figures/*.png to --output-dir.
Exit 0 if all PASS or WARN, 1 if any FAIL.

Checks (01-07) operate on dataset content; (09-11) require schema v1.1
(``gps_chunk_start`` field in params) and are skipped on v1.0 datasets.

Note: checks 03 (SNR conservation) and 04 (var local vs far) need n >> 64 signals to
discriminate against the whitened-noise floor (signal magnitude is ~ρ/fs² ≈ 6e-6 vs
noise std ≈ 0.5). Smoke datasets are expected to FAIL them by construction; the full
dataset (~65K signals) is where these checks become discriminating.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats


SAMPLE_RATE = 4096
SAMPLES_PER_WINDOW = 8192
WINDOW_DURATION_S = SAMPLES_PER_WINDOW / SAMPLE_RATE  # 2.0
SUBCHUNK_DURATION_S = 128.0
MASS_MIN, MASS_MAX = 5.0, 95.0
SNR_TRAIN_LOW, SNR_TRAIN_HIGH, SNR_TRAIN_MODE = 4.0, 20.0, 5.0
PEAK_LOCAL_HALFWIDTH_MS = 50.0
FAR_GUARD_MS = 200.0

# Sample provenance values (v3) — mirror src/tfg_gw/config.py. This module
# deliberately does not import tfg_gw, so they are kept literal here.
KIND_NOISE, KIND_SIGNAL, KIND_GLITCH = 0, 1, 2

# O1+O2 GPS bounds (LIGO-quoted, identical to src/tfg_gw/config.py).
O1_GPS = (1126051217, 1137254417)
O2_GPS = (1164556817, 1187733618)

# GWTC-1 BBH events to exclude from training pool (decision 005 §recovery test).
# Source: src/tfg_gw/catalog.py.
GWTC1_BBH_GPS = {
    "GW150914": 1126259462.4, "GW151012": 1128678900.4, "GW151226": 1135136350.6,
    "GW170104": 1167559936.6, "GW170608": 1180922494.5, "GW170729": 1185389807.3,
    "GW170809": 1186302519.8, "GW170814": 1186741861.5, "GW170818": 1187058327.1,
    "GW170823": 1187529256.5,
}
GWTC1_EXCLUSION_BUFFER_S = SUBCHUNK_DURATION_S  # any chunk that overlaps an event window must be excluded


@dataclass
class CheckResult:
    name: str
    verdict: str
    summary: str
    metrics: dict[str, Any] = field(default_factory=dict)
    figure: str | None = None


def load_split(h5: h5py.File, split: str) -> dict[str, np.ndarray] | None:
    if split not in h5:
        return None
    grp = h5[split]
    out = {
        "strain": np.asarray(grp["strain"], dtype=np.float32),
        "label": np.asarray(grp["label"], dtype=np.int8),
    }
    if "kind" in grp:
        out["kind"] = np.asarray(grp["kind"], dtype=np.int8)
    if "params" in grp:
        out["params"] = np.asarray(grp["params"])
    return out


def _strain_per_sample_1d(strain: np.ndarray) -> np.ndarray:
    """Return a (N, T) view for sanity-check purposes regardless of v1/v2 layout.

    v1: (N, T) → returned unchanged.
    v2: (N, n_det, T) → per-sample max-|·| across detectors. The local-energy
        checks (03/04) measure whether *any* channel sees the merger; collapsing
        with max-abs is the right envelope for that question.
    """
    if strain.ndim == 2:
        return strain
    if strain.ndim == 3:
        return np.max(np.abs(strain), axis=1)
    raise ValueError(f"unexpected strain rank {strain.ndim}")


def check_structure(splits: dict[str, dict | None]) -> CheckResult:
    expected = {"train", "val", "test_synthetic", "background"}
    missing = sorted(expected - {k for k, v in splits.items() if v is not None})
    issues: list[str] = []
    metrics: dict[str, Any] = {}
    for name, data in splits.items():
        if data is None:
            continue
        s = data["strain"]
        if s.shape[-1] != SAMPLES_PER_WINDOW:
            issues.append(f"{name}.strain shape[-1]={s.shape[-1]} != {SAMPLES_PER_WINDOW}")
        if s.ndim not in (2, 3):
            issues.append(f"{name}.strain rank {s.ndim} not in (2, 3)")
        if s.dtype != np.float32:
            issues.append(f"{name}.strain dtype={s.dtype} != float32")
        n_nan = int(np.isnan(s).sum())
        n_inf = int(np.isinf(s).sum())
        if n_nan or n_inf:
            issues.append(f"{name}.strain has {n_nan} NaN + {n_inf} Inf")
        n_det = int(s.shape[1]) if s.ndim == 3 else 1
        metrics[name] = {"n": int(s.shape[0]), "n_det": n_det, "nan": n_nan, "inf": n_inf,
                        "min": float(s.min()), "max": float(s.max()),
                        "mean": float(s.mean()), "std": float(s.std())}
    verdict = "PASS"
    summary_parts: list[str] = []
    if missing:
        verdict = "FAIL"
        summary_parts.append(f"missing splits: {missing}")
    if issues:
        verdict = "FAIL"
        summary_parts.extend(issues)
    if not summary_parts:
        summary_parts.append("all splits present, shapes/dtypes OK, no NaN/Inf")
    return CheckResult("01_structure", verdict, "; ".join(summary_parts), metrics)


def check_labels(splits: dict[str, dict | None]) -> CheckResult:
    metrics: dict[str, Any] = {}
    issues: list[str] = []
    for name, data in splits.items():
        if data is None:
            continue
        labels = data["label"]
        n0 = int((labels == 0).sum())
        n1 = int((labels == 1).sum())
        n = n0 + n1
        ratio_1 = n1 / n if n else 0.0
        metrics[name] = {"n0": n0, "n1": n1, "ratio_1": ratio_1}
        if name == "background":
            if n1 != 0:
                issues.append(f"{name} has {n1} label=1 samples (expected 0)")
        elif name == "test_real":
            # test_real is 100% positive by design (GWTC-1 events); the ~50/50
            # ratio check does not apply to it (K5 / F4.1.1).
            pass
        else:
            if abs(ratio_1 - 0.5) > 0.05:
                issues.append(f"{name} ratio_1={ratio_1:.3f} (expected ~0.5)")
        if "params" in data:
            params = data["params"]
            kind = data.get("kind")
            # Noise (kind 0) → params all-NaN; signal (1) and glitch (2) are CBC
            # injections → finite params. Pre-v3 datasets have no `kind`, so fall
            # back to label (no glitches existed before v3).
            nan_expected = (kind == KIND_NOISE) if kind is not None else (labels == 0)
            finite_expected = ~nan_expected
            for fname in ("m1", "m2", "rho_opt"):
                if fname in params.dtype.names:
                    p = params[fname]
                    nan_at_noise = int(np.isnan(p[nan_expected]).sum())
                    nan_at_injected = int(np.isnan(p[finite_expected]).sum())
                    metrics[name][f"{fname}_nan_at_noise"] = nan_at_noise
                    metrics[name][f"{fname}_nan_at_injected"] = nan_at_injected
                    if nan_expected.any() and nan_at_noise != int(nan_expected.sum()):
                        issues.append(f"{name}.{fname}: noise samples should be all NaN")
                    if finite_expected.any() and nan_at_injected != 0:
                        issues.append(f"{name}.{fname}: injected samples have {nan_at_injected} NaN params")
    verdict = "FAIL" if issues else "PASS"
    summary = "; ".join(issues) if issues else "ratios ~50/50, background pure noise, params NaN-consistent"
    return CheckResult("02_labels", verdict, summary, metrics)


def _peak_local_amp(strain: np.ndarray, t_peak: float, halfwidth_s: float) -> float:
    idx = int(round(t_peak * SAMPLE_RATE))
    halfwidth = int(halfwidth_s * SAMPLE_RATE)
    lo = max(0, idx - halfwidth)
    hi = min(strain.size, idx + halfwidth)
    if hi <= lo:
        return float("nan")
    return float(np.max(np.abs(strain[lo:hi])))


def check_snr_conservation(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    rho_all: list[float] = []
    peak_all: list[float] = []
    bucket_keys: list[str] = []
    halfwidth_s = PEAK_LOCAL_HALFWIDTH_MS / 1000.0
    for name, data in splits.items():
        if data is None or "params" not in data or name == "background":
            continue
        strain = _strain_per_sample_1d(data["strain"])
        labels = data["label"]
        params = data["params"]
        for i in np.where(labels == 1)[0]:
            rho = float(params["rho_opt"][i])
            tpeak = float(params["t_peak"][i])
            peak = _peak_local_amp(strain[i], tpeak, halfwidth_s)
            if np.isfinite(rho) and np.isfinite(peak) and peak > 0:
                rho_all.append(rho)
                peak_all.append(peak)
                bucket_keys.append(name)
    if len(rho_all) < 5:
        return CheckResult("03_snr_conservation", "SKIP", f"only {len(rho_all)} signal samples — not enough")
    rho_arr = np.array(rho_all)
    peak_arr = np.array(peak_all)
    spearman = stats.spearmanr(rho_arr, peak_arr)
    log_slope, log_intercept, log_r, log_p, _ = stats.linregress(np.log(rho_arr), np.log(peak_arr))

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(rho_arr, peak_arr, s=8, alpha=0.4, c="steelblue")
    grid = np.linspace(rho_arr.min(), rho_arr.max(), 50)
    ax.plot(grid, np.exp(log_intercept) * grid ** log_slope, "r--",
            label=f"fit slope={log_slope:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(r"$\rho_{\rm opt}$ (target SNR)")
    ax.set_ylabel("peak local amplitude in $t_{\\rm peak}\\pm 50$ ms")
    ax.set_title(f"SNR conservation — Spearman ρ={spearman.statistic:.3f} (p={spearman.pvalue:.1e})")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    fig_path = output_dir / "figures" / "03_snr_conservation.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)

    metrics = {
        "n_signals": len(rho_all),
        "spearman": float(spearman.statistic),
        "spearman_p": float(spearman.pvalue),
        "log_log_slope": float(log_slope),
        "log_log_r2": float(log_r ** 2),
    }
    if spearman.statistic > 0.7 and spearman.pvalue < 1e-6:
        verdict = "PASS"
    elif spearman.statistic > 0.4:
        verdict = "WARN"
    else:
        verdict = "FAIL"
    summary = (f"n={len(rho_all)} signals; Spearman={spearman.statistic:.3f} "
               f"(p={spearman.pvalue:.1e}); log-log slope={log_slope:.2f}, R²={log_r**2:.3f}")
    return CheckResult("03_snr_conservation", verdict, summary, metrics, str(fig_path))


def check_var_local_vs_far(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    halfwidth = int(PEAK_LOCAL_HALFWIDTH_MS / 1000.0 * SAMPLE_RATE)
    far_guard = int(FAR_GUARD_MS / 1000.0 * SAMPLE_RATE)
    rho_list: list[float] = []
    excess_list: list[float] = []
    for name, data in splits.items():
        if data is None or "params" not in data or name == "background":
            continue
        strain = _strain_per_sample_1d(data["strain"])
        labels = data["label"]
        params = data["params"]
        T = strain.shape[1]
        for i in np.where(labels == 1)[0]:
            rho = float(params["rho_opt"][i])
            tpeak = float(params["t_peak"][i])
            idx = int(round(tpeak * SAMPLE_RATE))
            lo, hi = max(0, idx - halfwidth), min(T, idx + halfwidth)
            if hi <= lo:
                continue
            near = strain[i, lo:hi]
            far_mask = np.ones(T, dtype=bool)
            far_mask[max(0, idx - far_guard): min(T, idx + far_guard)] = False
            if not far_mask.any():
                continue
            far = strain[i, far_mask]
            v_near = float(near.var())
            v_far = float(far.var())
            if v_far > 0 and np.isfinite(rho):
                rho_list.append(rho)
                excess_list.append(v_near / v_far)
    if len(rho_list) < 10:
        return CheckResult("04_var_local_vs_far", "SKIP", f"only {len(rho_list)} samples")
    rho_arr = np.array(rho_list)
    excess_arr = np.array(excess_list)
    edges = [4, 6, 8, 10, 15, 20.01]
    bucket_means: list[float] = []
    bucket_sems: list[float] = []
    bucket_ns: list[int] = []
    labels_buckets: list[str] = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (rho_arr >= lo) & (rho_arr < hi)
        n = int(mask.sum())
        bucket_ns.append(n)
        labels_buckets.append(f"[{lo:.0f},{hi:.0f})")
        if n:
            bucket_means.append(float(excess_arr[mask].mean()))
            bucket_sems.append(float(excess_arr[mask].std(ddof=1) / max(np.sqrt(n), 1.0)) if n > 1 else 0.0)
        else:
            bucket_means.append(float("nan")); bucket_sems.append(float("nan"))

    fig, ax = plt.subplots(figsize=(7, 5))
    xpos = np.arange(len(labels_buckets))
    ax.bar(xpos, bucket_means, yerr=bucket_sems, capsize=4, color="steelblue", alpha=0.85)
    ax.axhline(1.0, color="grey", linestyle="--", label="chance (1.0)")
    ax.set_xticks(xpos); ax.set_xticklabels(labels_buckets)
    ax.set_xlabel(r"$\rho_{\rm opt}$ bucket")
    ax.set_ylabel(r"$\sigma^2_{\rm near}/\sigma^2_{\rm far}$")
    ax.set_title("Excess variance at $t_{\\rm peak}$ vs far away (per SNR bucket)")
    for x, m, n in zip(xpos, bucket_means, bucket_ns):
        if np.isfinite(m):
            ax.text(x, m, f"n={n}", ha="center", va="bottom", fontsize=8)
    ax.legend(); ax.grid(True, alpha=0.3)
    fig_path = output_dir / "figures" / "04_var_local_vs_far.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)

    valid = [m for m in bucket_means if np.isfinite(m)]
    monotonic = all(b >= a - 0.1 for a, b in zip(valid, valid[1:])) if len(valid) >= 3 else False
    last_minus_first = (valid[-1] - valid[0]) if len(valid) >= 2 else 0.0
    if monotonic and last_minus_first > 0.5:
        verdict = "PASS"
    elif last_minus_first > 0.2:
        verdict = "WARN"
    else:
        verdict = "FAIL"
    summary = (f"buckets {labels_buckets} → means {[round(m, 2) if np.isfinite(m) else None for m in bucket_means]}; "
               f"monotonic={monotonic}; last-first={last_minus_first:.2f}")
    metrics = {"buckets": labels_buckets, "means": bucket_means, "sems": bucket_sems,
               "ns": bucket_ns, "monotonic": monotonic}
    return CheckResult("04_var_local_vs_far", verdict, summary, metrics, str(fig_path))


def _triangular_cdf(x: np.ndarray, lo: float, hi: float, mode: float) -> np.ndarray:
    out = np.zeros_like(x, dtype=float)
    left = (x >= lo) & (x < mode)
    right = (x >= mode) & (x <= hi)
    out[left] = (x[left] - lo) ** 2 / ((hi - lo) * (mode - lo))
    out[right] = 1.0 - (hi - x[right]) ** 2 / ((hi - lo) * (hi - mode))
    out[x > hi] = 1.0
    return out


def check_snr_distribution(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    train = splits.get("train")
    if train is None or "params" not in train:
        return CheckResult("05_snr_distribution", "SKIP", "train missing")
    rho = train["params"]["rho_opt"][train["label"] == 1]
    rho = rho[np.isfinite(rho)]
    if rho.size < 50:
        return CheckResult("05_snr_distribution", "SKIP", f"only {rho.size} train signals")

    ks = stats.kstest(rho, lambda x: _triangular_cdf(np.asarray(x), SNR_TRAIN_LOW, SNR_TRAIN_HIGH, SNR_TRAIN_MODE))
    in_range = float(((rho >= SNR_TRAIN_LOW) & (rho <= SNR_TRAIN_HIGH)).mean())

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(rho, bins=40, density=True, alpha=0.6, label=f"train signals (n={rho.size})", color="steelblue")
    grid = np.linspace(SNR_TRAIN_LOW, SNR_TRAIN_HIGH, 400)
    pdf = np.where(
        grid < SNR_TRAIN_MODE,
        2 * (grid - SNR_TRAIN_LOW) / ((SNR_TRAIN_HIGH - SNR_TRAIN_LOW) * (SNR_TRAIN_MODE - SNR_TRAIN_LOW)),
        2 * (SNR_TRAIN_HIGH - grid) / ((SNR_TRAIN_HIGH - SNR_TRAIN_LOW) * (SNR_TRAIN_HIGH - SNR_TRAIN_MODE)),
    )
    ax.plot(grid, pdf, "r--", label=f"triangular({SNR_TRAIN_LOW},{SNR_TRAIN_HIGH},mode={SNR_TRAIN_MODE})")
    ax.set_xlabel(r"$\rho_{\rm opt}$"); ax.set_ylabel("density")
    ax.set_title(f"Train SNR distribution — KS={ks.statistic:.3f} (p={ks.pvalue:.1e})")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig_path = output_dir / "figures" / "05_snr_distribution.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)

    metrics = {"n": int(rho.size), "ks": float(ks.statistic), "ks_p": float(ks.pvalue),
               "in_range_frac": in_range, "mean": float(rho.mean()), "std": float(rho.std())}
    if in_range < 0.999:
        verdict = "FAIL"
    elif ks.pvalue > 0.01:
        verdict = "PASS"
    elif ks.pvalue > 1e-4:
        verdict = "WARN"
    else:
        verdict = "FAIL"
    summary = (f"n={rho.size}; in-range={in_range*100:.2f}%; KS={ks.statistic:.3f} "
               f"(p={ks.pvalue:.2e})")
    return CheckResult("05_snr_distribution", verdict, summary, metrics, str(fig_path))


def check_mass_distribution(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    train = splits.get("train")
    if train is None or "params" not in train:
        return CheckResult("06_mass_distribution", "SKIP", "train missing")
    sig_mask = train["label"] == 1
    m1 = train["params"]["m1"][sig_mask]
    m2 = train["params"]["m2"][sig_mask]
    m1 = m1[np.isfinite(m1)]
    m2 = m2[np.isfinite(m2)]
    if m1.size < 50:
        return CheckResult("06_mass_distribution", "SKIP", f"only {m1.size} signals")
    in_range = float(((m1 >= MASS_MIN) & (m1 <= MASS_MAX) &
                      (m2 >= MASS_MIN) & (m2 <= MASS_MAX)).mean())
    chirp = (m1 * m2) ** (3 / 5) / (m1 + m2) ** (1 / 5)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    axes[0].hist(m1, bins=30, color="steelblue", alpha=0.7); axes[0].set_xlabel("m1 [M☉]")
    axes[0].axvline(MASS_MIN, color="r", linestyle="--"); axes[0].axvline(MASS_MAX, color="r", linestyle="--")
    axes[0].set_title(f"m1 (mean={m1.mean():.1f}, std={m1.std():.1f})")
    axes[1].hist(m2, bins=30, color="steelblue", alpha=0.7); axes[1].set_xlabel("m2 [M☉]")
    axes[1].axvline(MASS_MIN, color="r", linestyle="--"); axes[1].axvline(MASS_MAX, color="r", linestyle="--")
    axes[1].set_title(f"m2 (mean={m2.mean():.1f}, std={m2.std():.1f})")
    axes[2].hist(chirp, bins=30, color="seagreen", alpha=0.7); axes[2].set_xlabel(r"$\mathcal{M}$ [M☉]")
    axes[2].set_title(f"chirp mass (mean={chirp.mean():.1f})")
    for ax in axes: ax.grid(True, alpha=0.3)
    fig_path = output_dir / "figures" / "06_mass_distribution.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)

    metrics = {"n": int(m1.size), "in_range_frac": in_range,
               "m1_mean": float(m1.mean()), "m1_std": float(m1.std()),
               "m2_mean": float(m2.mean()), "m2_std": float(m2.std()),
               "chirp_mean": float(chirp.mean()), "chirp_std": float(chirp.std())}
    verdict = "PASS" if in_range > 0.999 else "FAIL"
    summary = f"n={m1.size}; in-range={in_range*100:.2f}%; chirp mean={chirp.mean():.1f} M☉"
    return CheckResult("06_mass_distribution", verdict, summary, metrics, str(fig_path))


def check_sky_distribution(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    train = splits.get("train")
    if train is None or "params" not in train:
        return CheckResult("07_sky_distribution", "SKIP", "train missing")
    sig = train["label"] == 1
    p = train["params"]
    fields_test = {
        "ra": (p["ra"][sig], 0.0, 2 * np.pi),
        "psi": (p["psi"][sig], 0.0, np.pi),
        "cos_iota": (np.cos(p["iota"][sig]), -1.0, 1.0),
        "sin_dec": (np.sin(p["dec"][sig]), -1.0, 1.0),
    }
    metrics: dict[str, Any] = {}
    issues: list[str] = []
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.2))
    for ax, (key, (vals, lo, hi)) in zip(axes, fields_test.items()):
        v = vals[np.isfinite(vals)]
        if v.size < 50:
            metrics[key] = {"n": int(v.size), "skipped": True}
            ax.text(0.5, 0.5, f"{key}\n(n={v.size})", ha="center", va="center")
            continue
        ks = stats.kstest(v, "uniform", args=(lo, hi - lo))
        metrics[key] = {"n": int(v.size), "ks": float(ks.statistic), "ks_p": float(ks.pvalue),
                       "mean": float(v.mean())}
        if ks.pvalue < 1e-4:
            issues.append(f"{key} KS p={ks.pvalue:.1e}")
        ax.hist(v, bins=30, density=True, color="steelblue", alpha=0.7)
        ax.axhline(1.0 / (hi - lo), color="r", linestyle="--", label=f"uniform({lo:.2f},{hi:.2f})")
        ax.set_title(f"{key} — KS p={ks.pvalue:.2e}"); ax.set_xlabel(key); ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
    fig_path = output_dir / "figures" / "07_sky_distribution.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)
    if not issues:
        verdict = "PASS"
        summary = "all 4 angles consistent with isotropic priors (KS p>1e-4)"
    elif len(issues) <= 1:
        verdict = "WARN"
        summary = "; ".join(issues)
    else:
        verdict = "FAIL"
        summary = "; ".join(issues)
    return CheckResult("07_sky_distribution", verdict, summary, metrics, str(fig_path))


def _collect_gps_starts(splits: dict[str, dict | None]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name, data in splits.items():
        if data is None or "params" not in data:
            continue
        params = data["params"]
        if "gps_chunk_start" not in params.dtype.names:
            continue
        gps = np.asarray(params["gps_chunk_start"], dtype=np.float64)
        out[name] = gps[np.isfinite(gps)]
    return out


def check_pool_disjoint(splits: dict[str, dict | None]) -> CheckResult:
    """Verify GPS chunk pools are disjoint across train / val / test_synthetic / background."""
    gps_by_split = _collect_gps_starts(splits)
    if not gps_by_split:
        return CheckResult("09_pool_disjoint", "SKIP", "params lacks gps_chunk_start (dataset v1.0)")
    chunk_sets = {name: set(np.unique(gps).tolist()) for name, gps in gps_by_split.items()}
    overlaps: list[tuple[str, str, int]] = []
    names = list(chunk_sets)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            shared = chunk_sets[a] & chunk_sets[b]
            if shared:
                overlaps.append((a, b, len(shared)))
    metrics = {"unique_chunks_per_split": {k: len(v) for k, v in chunk_sets.items()},
               "overlaps": [{"a": a, "b": b, "n": n} for a, b, n in overlaps]}
    if not overlaps:
        return CheckResult("09_pool_disjoint", "PASS",
                          "all GPS-chunk pools disjoint across splits", metrics)
    summary = "; ".join(f"{a}∩{b}={n}" for a, b, n in overlaps)
    return CheckResult("09_pool_disjoint", "FAIL", summary, metrics)


def check_gwtc1_exclusion(splits: dict[str, dict | None]) -> CheckResult:
    """Verify no training-pool sample's chunk overlaps a GWTC-1 BBH event window."""
    gps_by_split = _collect_gps_starts(splits)
    if not gps_by_split:
        return CheckResult("10_gwtc1_exclusion", "SKIP", "params lacks gps_chunk_start (dataset v1.0)")
    violations: list[dict] = []
    for split_name, gps_arr in gps_by_split.items():
        if split_name == "test_real":
            continue  # test_real is supposed to contain GWTC-1 events
        for event_name, event_gps in GWTC1_BBH_GPS.items():
            event_lo = event_gps - GWTC1_EXCLUSION_BUFFER_S
            event_hi = event_gps + GWTC1_EXCLUSION_BUFFER_S
            chunk_los = gps_arr
            chunk_his = gps_arr + SUBCHUNK_DURATION_S
            overlap = (chunk_los < event_hi) & (chunk_his > event_lo)
            n_hit = int(overlap.sum())
            if n_hit:
                violations.append({"split": split_name, "event": event_name, "n_samples": n_hit})
    metrics = {"violations": violations,
               "buffer_s": GWTC1_EXCLUSION_BUFFER_S,
               "events_checked": list(GWTC1_BBH_GPS)}
    if not violations:
        return CheckResult("10_gwtc1_exclusion", "PASS",
                          f"no chunk overlaps any of the {len(GWTC1_BBH_GPS)} GWTC-1 BBH event windows", metrics)
    summary = "; ".join(f"{v['split']}∩{v['event']}={v['n_samples']}" for v in violations[:5])
    return CheckResult("10_gwtc1_exclusion", "FAIL", summary, metrics)


def check_o1_o2_coverage(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    """Verify all chunk starts fall inside O1 or O2, and visualise the coverage."""
    gps_by_split = _collect_gps_starts(splits)
    if not gps_by_split:
        return CheckResult("11_o1_o2_coverage", "SKIP", "params lacks gps_chunk_start (dataset v1.0)")
    issues: list[str] = []
    metrics: dict[str, Any] = {"O1": O1_GPS, "O2": O2_GPS, "splits": {}}
    fig, ax = plt.subplots(figsize=(11, 4))
    for j, (split_name, gps_arr) in enumerate(gps_by_split.items()):
        in_o1 = ((gps_arr >= O1_GPS[0]) & (gps_arr <= O1_GPS[1])).sum()
        in_o2 = ((gps_arr >= O2_GPS[0]) & (gps_arr <= O2_GPS[1])).sum()
        out = gps_arr.size - in_o1 - in_o2
        metrics["splits"][split_name] = {"n": int(gps_arr.size),
                                         "O1": int(in_o1), "O2": int(in_o2), "outside": int(out)}
        if out > 0:
            issues.append(f"{split_name}: {out} chunks outside O1∪O2")
        ax.scatter(gps_arr, np.full_like(gps_arr, j), s=4, alpha=0.4, label=f"{split_name} (n={gps_arr.size})")
    ax.axvspan(*O1_GPS, alpha=0.1, color="steelblue", label="O1")
    ax.axvspan(*O2_GPS, alpha=0.1, color="seagreen", label="O2")
    ax.set_yticks(range(len(gps_by_split)))
    ax.set_yticklabels(list(gps_by_split.keys()))
    ax.set_xlabel("GPS chunk start"); ax.set_title("Coverage of GPS-chunk pools over O1+O2")
    ax.legend(loc="upper left", fontsize=8); ax.grid(True, alpha=0.3)
    fig_path = output_dir / "figures" / "11_o1_o2_coverage.png"
    fig.tight_layout(); fig.savefig(fig_path, dpi=120); plt.close(fig)

    if not issues:
        return CheckResult("11_o1_o2_coverage", "PASS",
                          "all chunks inside O1∪O2", metrics, str(fig_path))
    return CheckResult("11_o1_o2_coverage", "FAIL", "; ".join(issues), metrics, str(fig_path))


def check_pool_integrity(splits: dict[str, dict | None]) -> CheckResult:
    """Light check: noise pool uniqueness via strain hashing.

    Without gps_chunk_start in params, true pool-disjoint verification is impossible.
    What we *can* check: no two label=0 samples within or across train/val/test/background
    are byte-identical (would indicate pool collision).
    """
    sample_hashes: dict[str, list[bytes]] = {}
    for name, data in splits.items():
        if data is None:
            continue
        strain = data["strain"]
        labels = data["label"]
        sample_hashes[name] = [strain[i].tobytes()[:512] for i in np.where(labels == 0)[0]]
    all_hashes: list[tuple[str, int, bytes]] = []
    for name, h_list in sample_hashes.items():
        for i, h in enumerate(h_list):
            all_hashes.append((name, i, h))
    seen: dict[bytes, tuple[str, int]] = {}
    collisions: list[tuple[tuple[str, int], tuple[str, int]]] = []
    for name, idx, h in all_hashes:
        if h in seen:
            collisions.append((seen[h], (name, idx)))
        else:
            seen[h] = (name, idx)
    metrics = {"total_noise_samples": len(all_hashes),
               "n_collisions": len(collisions),
               "collisions_preview": [str(c) for c in collisions[:5]]}
    if collisions:
        verdict = "FAIL"
        summary = f"{len(collisions)} byte-identical noise samples across pools"
    else:
        verdict = "PASS"
        summary = f"{len(all_hashes)} noise samples, all unique (first 512 bytes)"
    return CheckResult("08_pool_integrity", verdict, summary, metrics)


def check_h1_l1_coincidence(splits: dict[str, dict | None], output_dir: Path) -> CheckResult:
    """v2-only: verify H1↔L1 coherence for signals and decoherence for noise.

    Cross-correlate the two detector channels and inspect the peak-lag distribution:
      * signals (label=1) must concentrate within ~10 ms (the H1↔L1 light-travel
        bound); 90% within ±12 ms (3× the bin tolerance) is the PASS bar.
      * backgrounds (label=0) must spread broadly — the noise has no preferred
        coincidence — measured as `>= 50%` of |lags| larger than 50 ms.

    SKIPs cleanly on v1 datasets (rank-2 strain) and when sample counts are too
    low to be statistically meaningful (< 32 of either class).

    Signal evaluation is restricted to ρ_opt ≥ 12 to keep the cross-correlation
    peak above the noise floor: at 2 s × 4 kHz with std ≈ 0.5, the noise floor
    is ≈ √N · σ² ≈ 23 (cross-corr units), and the signal peak ≈ ρ_H1·ρ_L1.
    For a symmetric ρ_opt = 12 ≈ √(8.5² + 8.5²), peak ≈ 72 (3× noise floor) —
    argmax is reliable. Below this threshold, argmax lands on noise spikes
    and we get a false negative. Backgrounds use all samples (no SNR filter
    needed; the assertion is *broad* spread, not concentration).
    """
    from scipy.signal import correlate

    name = "12_h1_l1_coincidence"
    train = splits.get("train")
    if train is None:
        return CheckResult(name, "SKIP", "no train split", {})
    strain = train["strain"]
    if strain.ndim != 3:
        return CheckResult(name, "SKIP", "v1 dataset (single channel), nothing to check", {})
    if strain.shape[1] != 2:
        return CheckResult(name, "SKIP", f"unexpected n_det={strain.shape[1]}", {})

    labels = train["label"]
    # Background = pure noise only. v3 glitches are label==0 but carry a coherent
    # chirp in one detector; exclude them via `kind` so the noise-decoherence
    # statistic stays clean. Pre-v3 datasets fall back to label.
    kind = train.get("kind")
    if kind is not None:
        bg_idx = np.where(kind == KIND_NOISE)[0]
    else:
        bg_idx = np.where(labels == 0)[0]
    sig_idx_all = np.where(labels == 1)[0]

    # Filter signals to high-SNR regime where cross-correlation argmax is reliable.
    rho_opt = train["params"]["rho_opt"] if "params" in train else None
    if rho_opt is None:
        return CheckResult(name, "SKIP", "no params/rho_opt available", {})
    sig_idx = sig_idx_all[rho_opt[sig_idx_all] >= 12.0]

    if len(sig_idx) < 32 or len(bg_idx) < 32:
        return CheckResult(name, "SKIP",
                           f"only {len(sig_idx)} signals (ρ_opt≥12) of {len(sig_idx_all)} total, "
                           f"{len(bg_idx)} backgrounds (need ≥ 32 each)",
                           {"n_signals_total": int(len(sig_idx_all)),
                            "n_signals_high_snr": int(len(sig_idx)),
                            "n_backgrounds": int(len(bg_idx))})

    def _peak_lag_ms(h1: np.ndarray, l1: np.ndarray) -> float:
        """Cross-correlation peak lag in milliseconds. Positive = L1 leads H1."""
        cc = correlate(h1, l1, mode="same")
        lag_bin = int(np.argmax(np.abs(cc))) - (len(cc) // 2)
        return 1000.0 * lag_bin / SAMPLE_RATE

    sig_lags_ms = np.array([_peak_lag_ms(strain[i, 0], strain[i, 1]) for i in sig_idx])
    bg_lags_ms = np.array([_peak_lag_ms(strain[i, 0], strain[i, 1]) for i in bg_idx])

    # Signal check: ≥90% of |lags| within ±12 ms (10 ms light-travel + 2 ms tolerance for
    # numerical noise + finite-time-resolution argmax).
    sig_within_10ms = float(np.mean(np.abs(sig_lags_ms) <= 12.0))
    # Background check: ≥50% of |lags| outside ±50 ms (noise has no preferred coincidence).
    bg_outside_50ms = float(np.mean(np.abs(bg_lags_ms) > 50.0))

    metrics = {
        "n_signals": int(len(sig_idx)),
        "n_backgrounds": int(len(bg_idx)),
        "signal_lag_ms": {"mean": float(np.mean(sig_lags_ms)),
                          "std": float(np.std(sig_lags_ms)),
                          "median_abs": float(np.median(np.abs(sig_lags_ms))),
                          "within_12ms_frac": sig_within_10ms},
        "background_lag_ms": {"mean": float(np.mean(bg_lags_ms)),
                              "std": float(np.std(bg_lags_ms)),
                              "median_abs": float(np.median(np.abs(bg_lags_ms))),
                              "outside_50ms_frac": bg_outside_50ms},
    }

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(sig_lags_ms, bins=40, range=(-100, 100), color="steelblue")
    axes[0].axvspan(-10, 10, color="orange", alpha=0.25, label="±10 ms physical bound")
    axes[0].set_xlabel("H1↔L1 cross-corr peak lag (ms)")
    axes[0].set_ylabel("# signals")
    axes[0].set_title(f"signals (n={len(sig_idx)}) — within ±12 ms: {sig_within_10ms:.0%}")
    axes[0].legend(fontsize=8)
    axes[1].hist(bg_lags_ms, bins=40, color="dimgray")
    axes[1].set_xlabel("H1↔L1 cross-corr peak lag (ms)")
    axes[1].set_ylabel("# backgrounds")
    axes[1].set_title(f"backgrounds (n={len(bg_idx)}) — outside ±50 ms: {bg_outside_50ms:.0%}")
    fig.tight_layout()
    fig_path = output_dir / "figures" / "12_h1_l1_coincidence.png"
    fig_path.parent.mkdir(exist_ok=True)
    fig.savefig(fig_path, dpi=120)
    plt.close(fig)

    issues = []
    if sig_within_10ms < 0.90:
        issues.append(f"signals within ±12 ms: {sig_within_10ms:.0%} < 90% threshold")
    if bg_outside_50ms < 0.50:
        issues.append(f"backgrounds outside ±50 ms: {bg_outside_50ms:.0%} < 50% threshold")
    if not issues:
        return CheckResult(name, "PASS",
                           f"signals coherent (within ±12 ms: {sig_within_10ms:.0%}); "
                           f"backgrounds incoherent (outside ±50 ms: {bg_outside_50ms:.0%})",
                           metrics, str(fig_path))
    return CheckResult(name, "FAIL", "; ".join(issues), metrics, str(fig_path))


def check_test_real_integrity(splits: dict[str, dict | None]) -> CheckResult:
    """v2-only: verify GWTC-1 BBH events in test_real are fully fetched on H1+L1.

    `real_events.build_real_events_split` initialises the strain array to zeros
    and overwrites only events where every detector fetch succeeded. Failed
    events keep zero strain + NaN params (per ``real_events.py:69``). The
    v1↔v2 comparativa needs at least 8/10 BBHs cleanly recovered to keep
    statistical power.

    Cross-checks:
      * strain has no NaN/Inf;
      * count of zero-only rows matches count of all-NaN-params rows;
      * for OK events m1, m2 are finite (real BBH masses).
    """
    name = "14_test_real_integrity"
    test_real = splits.get("test_real")
    if test_real is None:
        return CheckResult(name, "SKIP", "no test_real split", {})
    strain = test_real["strain"]
    if strain.ndim != 3:
        return CheckResult(name, "SKIP", "v1 dataset (single channel), nothing to check", {})

    params = test_real.get("params")
    n_events, n_det, _ = strain.shape

    n_ok, n_zeroed, n_nan_inf = 0, 0, 0
    statuses: list[tuple[int, str]] = []
    for i in range(n_events):
        if np.any(np.isnan(strain[i])) or np.any(np.isinf(strain[i])):
            n_nan_inf += 1
            statuses.append((i, "NAN_INF"))
        elif np.all(strain[i] == 0):
            n_zeroed += 1
            statuses.append((i, "ZEROS_FAILED_FETCH"))
        else:
            n_ok += 1
            statuses.append((i, "OK"))

    issues: list[str] = []
    if n_nan_inf > 0:
        issues.append(f"{n_nan_inf} events have NaN/Inf in strain")

    # Strain ↔ params consistency: an OK event must have finite m1, m2.
    inconsistent_idx: list[int] = []
    if params is not None and "m1" in (params.dtype.names or ()):
        for i, (_, status) in enumerate(statuses):
            m1_finite = np.isfinite(params["m1"][i])
            if status == "OK" and not m1_finite:
                inconsistent_idx.append(i)
            if status == "ZEROS_FAILED_FETCH" and m1_finite:
                inconsistent_idx.append(i)
        if inconsistent_idx:
            issues.append(f"{len(inconsistent_idx)} strain↔params inconsistencies: {inconsistent_idx[:5]}")

    metrics = {
        "n_events": int(n_events),
        "n_det": int(n_det),
        "n_ok": int(n_ok),
        "n_zeroed_failed_fetch": int(n_zeroed),
        "n_nan_inf": int(n_nan_inf),
        "per_event_status": [[i, s] for i, s in statuses],
        "n_strain_params_inconsistencies": len(inconsistent_idx),
    }

    if issues:
        return CheckResult(name, "FAIL", "; ".join(issues), metrics)
    if n_ok >= 8:
        return CheckResult(name, "PASS",
                           f"{n_ok}/{n_events} GWTC-1 events fully fetched (H1+L1 finite, non-zero)",
                           metrics)
    return CheckResult(name, "FAIL",
                       f"only {n_ok}/{n_events} events recovered — v1↔v2 comparison needs ≥ 8",
                       metrics)


def check_network_snr_consistency(splits: dict[str, dict | None]) -> CheckResult:
    """v2-only: verify ρ_opt² ≈ ρ_H1² + ρ_L1² across all signals (numerical sanity).

    The dataset reports ρ_opt as the network SNR target (decision 010 Q1) and
    populates ρ_H1, ρ_L1 as the per-detector projections. Their relation is
    fixed by the matched-filter formula: ρ_net² = Σ_d ρ_d². A 5% relative
    tolerance covers the float32 round-trip (the actual residual is usually
    ~1e-6 relative).
    """
    name = "13_network_snr_consistency"
    train = splits.get("train")
    if train is None or "params" not in train:
        return CheckResult(name, "SKIP", "no train.params", {})
    p = train["params"]
    fields = p.dtype.names or ()
    if not {"rho_opt", "rho_h1", "rho_l1"}.issubset(fields):
        return CheckResult(name, "SKIP", "v1 dataset (no per-detector ρ fields)", {})

    sig_mask = ~np.isnan(p["rho_opt"])
    if int(sig_mask.sum()) < 32:
        return CheckResult(name, "SKIP", f"only {int(sig_mask.sum())} signals (< 32)", {})

    rho_opt = p["rho_opt"][sig_mask].astype(np.float64)
    rho_quad = np.sqrt(p["rho_h1"][sig_mask].astype(np.float64) ** 2
                       + p["rho_l1"][sig_mask].astype(np.float64) ** 2)
    rel_err = np.abs(rho_opt - rho_quad) / np.maximum(rho_opt, 1e-9)
    p99 = float(np.quantile(rel_err, 0.99))
    metrics = {
        "n_signals": int(sig_mask.sum()),
        "rel_err_mean": float(np.mean(rel_err)),
        "rel_err_p99": p99,
        "rel_err_max": float(np.max(rel_err)),
    }
    if p99 < 0.05:
        return CheckResult(name, "PASS",
                           f"n={int(sig_mask.sum())}; |ρ_opt − √(ρ_H1²+ρ_L1²)|/ρ_opt p99={p99:.2e}",
                           metrics)
    return CheckResult(name, "FAIL",
                       f"network-SNR identity violates 5% tol at p99={p99:.2%}",
                       metrics)


def check_kind_composition(splits: dict[str, dict | None]) -> CheckResult:
    """v3: verify the `kind` dataset is well-formed and the 50/25/25 mix holds.

    `kind` ∈ {0=noise, 1=signal, 2=glitch}; `label == (kind == 1)` by construction.
    Signal-bearing splits (train/val/test_synthetic) must be ~50% signal /
    25% noise / 25% glitch (±0.03). `background` must be 100% noise — the FAR
    estimate is defined w.r.t. pure noise — and `test_real` 100% signal.
    SKIPs cleanly on pre-v3 datasets that have no `kind`.
    """
    name = "15_kind_composition"
    if not any(d is not None and "kind" in d for d in splits.values()):
        return CheckResult(name, "SKIP", "no `kind` dataset (pre-v3 dataset)", {})
    metrics: dict[str, Any] = {}
    issues: list[str] = []
    for split_name, data in splits.items():
        if data is None or "kind" not in data:
            continue
        kind = data["kind"]
        labels = data["label"]
        n = int(kind.size)
        n_noise = int((kind == KIND_NOISE).sum())
        n_signal = int((kind == KIND_SIGNAL).sum())
        n_glitch = int((kind == KIND_GLITCH).sum())
        metrics[split_name] = {
            "n": n, "n_noise": n_noise, "n_signal": n_signal, "n_glitch": n_glitch,
            "frac_noise": n_noise / n if n else 0.0,
            "frac_signal": n_signal / n if n else 0.0,
            "frac_glitch": n_glitch / n if n else 0.0,
        }
        if n_noise + n_signal + n_glitch != n:
            issues.append(f"{split_name}: kind has values outside {{0,1,2}}")
        if not np.array_equal(labels.astype(np.int8), (kind == KIND_SIGNAL).astype(np.int8)):
            issues.append(f"{split_name}: label != (kind == KIND_SIGNAL)")
        if split_name == "background":
            if n_signal or n_glitch:
                issues.append(f"{split_name}: not pure noise ({n_signal} signal, {n_glitch} glitch)")
        elif split_name == "test_real":
            if n_noise or n_glitch:
                issues.append(f"{split_name}: not pure signal ({n_noise} noise, {n_glitch} glitch)")
        elif n:
            for kname, frac, target in (
                ("signal", n_signal / n, 0.50),
                ("noise", n_noise / n, 0.25),
                ("glitch", n_glitch / n, 0.25),
            ):
                if abs(frac - target) > 0.03:
                    issues.append(f"{split_name}: {kname} frac {frac:.3f} (expected ~{target:.2f})")
    verdict = "FAIL" if issues else "PASS"
    summary = "; ".join(issues) if issues else "kind well-formed; 50/25/25 mix; background pure noise"
    return CheckResult(name, verdict, summary, metrics)


def check_glitch_single_detector_snr(splits: dict[str, dict | None]) -> CheckResult:
    """v3: verify each glitch sample is loud in exactly one detector.

    A single-detector CBC glitch (kind=2) is injected into one detector only, so
    exactly one of (rho_h1, rho_l1) must be ≈0 and the other finite and above the
    SNR floor. The loud per-detector SNR must also equal rho_opt (the builder sets
    them equal). SKIPs on pre-v3 datasets or when no glitch rows are present.
    """
    name = "16_glitch_single_detector_snr"
    quiet_tol = 0.5   # the silent detector's per-detector SNR must be below this
    loud_floor = 1.0  # the loud detector's per-detector SNR must clear this
    pass_bar = 0.99   # fraction of glitch rows that must satisfy the property
    metrics: dict[str, Any] = {}
    issues: list[str] = []
    total_glitch = 0
    for split_name, data in splits.items():
        if data is None or "kind" not in data or "params" not in data:
            continue
        p = data["params"]
        if not {"rho_h1", "rho_l1", "rho_opt"}.issubset(p.dtype.names or ()):
            continue
        g = np.where(data["kind"] == KIND_GLITCH)[0]
        if g.size == 0:
            continue
        total_glitch += int(g.size)
        rho_h1 = p["rho_h1"][g].astype(np.float64)
        rho_l1 = p["rho_l1"][g].astype(np.float64)
        rho_opt = p["rho_opt"][g].astype(np.float64)
        loud = np.maximum(rho_h1, rho_l1)
        quiet = np.minimum(rho_h1, rho_l1)
        frac_single = float(((quiet <= quiet_tol) & (loud >= loud_floor)).mean())
        frac_optmatch = float((np.abs(loud - rho_opt) <= 0.05 * np.maximum(rho_opt, 1e-9)).mean())
        metrics[split_name] = {
            "n_glitch": int(g.size),
            "frac_one_detector_quiet": frac_single,
            "frac_loud_matches_rho_opt": frac_optmatch,
        }
        if frac_single < pass_bar:
            issues.append(f"{split_name}: only {frac_single:.1%} glitches have one detector quiet")
        if frac_optmatch < pass_bar:
            issues.append(f"{split_name}: only {frac_optmatch:.1%} glitches have loud SNR == rho_opt")
    if total_glitch == 0:
        return CheckResult(name, "SKIP", "no glitch rows (pre-v3 dataset)", {})
    verdict = "FAIL" if issues else "PASS"
    summary = ("; ".join(issues) if issues
               else f"all {total_glitch} glitches single-detector, loud SNR == rho_opt")
    return CheckResult(name, verdict, summary, metrics)


def write_report(results: list[CheckResult], dataset_path: Path, output_dir: Path) -> None:
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat() + "Z",
        "dataset": str(dataset_path),
        "checks": [asdict(r) for r in results],
    }
    (output_dir / "report.json").write_text(json.dumps(payload, indent=2, default=str))

    lines = [f"# Sanity report — {dataset_path.name}",
             f"_{datetime.now(timezone.utc).isoformat()}Z_", "",
             "| # | Check | Verdict | Summary |",
             "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r.name.split('_')[0]} | {r.name} | **{r.verdict}** | {r.summary} |")
    lines.append("")
    for r in results:
        lines.append(f"## {r.name} — {r.verdict}\n\n{r.summary}\n")
        if r.figure:
            rel = Path(r.figure).relative_to(output_dir) if str(r.figure).startswith(str(output_dir)) else r.figure
            lines.append(f"![]({rel})\n")
        if r.metrics:
            lines.append("```\n" + json.dumps(r.metrics, indent=2, default=str) + "\n```\n")
    (output_dir / "report.md").write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("reports") / f"sanity_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "figures").mkdir(exist_ok=True)

    print(f"[sanity] dataset={args.dataset}\n[sanity] output={args.output_dir}")
    with h5py.File(args.dataset, "r") as h5:
        splits = {name: load_split(h5, name) for name in ("train", "val", "test_synthetic", "background", "test_real")}

    checks = [
        check_structure(splits),
        check_labels(splits),
        check_snr_conservation(splits, args.output_dir),
        check_var_local_vs_far(splits, args.output_dir),
        check_snr_distribution(splits, args.output_dir),
        check_mass_distribution(splits, args.output_dir),
        check_sky_distribution(splits, args.output_dir),
        check_pool_integrity(splits),
        check_pool_disjoint(splits),
        check_gwtc1_exclusion(splits),
        check_o1_o2_coverage(splits, args.output_dir),
        check_h1_l1_coincidence(splits, args.output_dir),
        check_network_snr_consistency(splits),
        check_test_real_integrity(splits),
        check_kind_composition(splits),
        check_glitch_single_detector_snr(splits),
    ]
    write_report(checks, args.dataset, args.output_dir)

    print(f"\n{'#':>3} {'check':<28} {'verdict':<8} summary")
    print("-" * 100)
    any_fail = False
    for r in checks:
        if r.verdict == "FAIL":
            any_fail = True
        print(f"{r.name.split('_')[0]:>3} {r.name:<28} {r.verdict:<8} {r.summary[:70]}")
    print(f"\n[sanity] report → {args.output_dir / 'report.md'}")
    sys.exit(1 if any_fail else 0)


if __name__ == "__main__":
    main()
