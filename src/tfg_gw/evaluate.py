"""Evaluation pipeline — decision 005.

Generates the entire deliverable block for the TFG memory:
- efficiency-vs-FAR curve (headline)
- recall by SNR bucket at FAR = 1/month
- GWTC-1 BBH recovery via sliding window
- background score histogram + signal score histogram
- LaTeX tables for the memory and a JSON summary

Usage
-----
    python -m tfg_gw.evaluate \\
        --checkpoint runs/20260605_120000_tfg_v1/best_val_auc.pt \\
        --dataset data/dataset.h5 \\
        --out-dir reports/eval_v1

Heavy steps (online GWTC-1 fetch + bootstrap) are flag-gated so the same script can run as
a fast smoke check on a laptop.
"""
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import genpareto
from torch.utils.data import DataLoader

from tfg_gw import preprocessing, strain
from tfg_gw.catalog import GWTC1_BBH_EVENTS, Event
from tfg_gw.config import (
    DETECTORS,
    KIND_GLITCH,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLES_PER_WINDOW,
    SAMPLE_RATE,
    WINDOW_DURATION,
)
from tfg_gw.model import QiuBinary2s
from tfg_gw.torch_dataset import StrainHDF5Dataset

log = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400.0
SECONDS_PER_MONTH = SECONDS_PER_DAY * 30.0
SECONDS_PER_YEAR = SECONDS_PER_DAY * 365.25

SNR_BUCKETS: tuple[tuple[float, float], ...] = (
    (4.0, 6.0), (6.0, 8.0), (8.0, 10.0), (10.0, 15.0), (15.0, 20.0),
)


# ────────────────────────────────────────────────────────────────────────────
# Score computation
# ────────────────────────────────────────────────────────────────────────────


def compute_scores(
    model: torch.nn.Module,
    dataset: StrainHDF5Dataset,
    device: torch.device,
    batch_size: int = 256,
    num_workers: int = 4,
) -> np.ndarray:
    """Forward pass over a whole HDF5 split, return logits as a 1-D float64 array."""
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=(device.type == "cuda"),
    )
    model.eval()
    out: list[torch.Tensor] = []
    with torch.no_grad():
        for x, _ in loader:
            x = x.to(device, non_blocking=True)
            logits = model(x)
            out.append(logits.detach().cpu())
    return torch.cat(out).numpy().astype(np.float64)


def _timeslide_offsets(n: int, n_slides: int) -> np.ndarray:
    """``n_slides`` distinct, well-separated channel-reassignment offsets in ``[1, n)``.

    Each offset ``k`` defines a re-pairing ``H1[i] ↔ L1[(i+k) % n]``. Because the background
    sub-chunks were already sampled iid at random (``strain.iter_subchunks``), any offset
    ``k ≥ SAMPLES_PER_SUBCHUNK`` yields the same distribution of cross-sub-chunk random pairs
    — the concrete value is cosmetic. We pick ``k_m = round(m·n/(n_slides+1))`` purely so the
    offsets are deterministic (reproducible without a seed), all comfortably ≥ 32, and never
    adjacent to each other (adjacent offsets would make two slides reuse contiguous sub-chunks
    for the same H1 window → correlated slides).
    """
    if n_slides < 1:
        raise ValueError(f"n_slides must be >= 1, got {n_slides}")
    if n_slides >= n:
        raise ValueError(f"n_slides {n_slides} must be < n_background {n}")
    offsets = np.unique(
        np.round(np.arange(1, n_slides + 1) * n / (n_slides + 1)).astype(np.int64)
    )
    if offsets.size != n_slides:
        raise ValueError(
            f"offset collisions ({offsets.size} unique of {n_slides}) — n_background {n} "
            f"too small for {n_slides} distinct slides"
        )
    return offsets


def compute_timeslide_bg_scores(
    model: torch.nn.Module,
    bg_strain: np.ndarray,
    device: torch.device,
    n_slides: int,
    *,
    batch_size: int = 1024,
) -> tuple[np.ndarray, np.ndarray]:
    """Time-slide background: re-pair ``H1[i]`` with ``L1[(i+k) % N]`` over ``n_slides`` offsets.

    Each offset is an independent accidental-coincidence realisation of the noise (the LIGO
    time-slide analogue adapted to pre-windowed two-channel data, see
    ``wiki/concepts/false_alarm_rate.md``). Returns ``(scores_flat, scores_by_slide)`` with
    ``scores_by_slide`` shaped ``(n_slides, N)``. Pairs are generated on the fly — the full
    ``n_slides·N`` window tensor (~TB at K=150) is never materialised; only the two channel
    arrays (~6 GB at N=90 K) live on the device.
    """
    if bg_strain.ndim != 3 or bg_strain.shape[1] != 2:
        raise ValueError(f"bg_strain must be (N, 2, T), got {bg_strain.shape}")
    n = bg_strain.shape[0]
    offsets = _timeslide_offsets(n, n_slides)
    h1 = torch.from_numpy(np.ascontiguousarray(bg_strain[:, 0, :])).to(device)
    l1 = torch.from_numpy(np.ascontiguousarray(bg_strain[:, 1, :])).to(device)
    idx = torch.arange(n, device=device)
    model.eval()
    by_slide = np.empty((offsets.size, n), dtype=np.float64)
    with torch.no_grad():
        for s, k in enumerate(offsets):
            l1_idx = (idx + int(k)) % n
            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)
                x = torch.stack((h1[start:end], l1[l1_idx[start:end]]), dim=1)
                logits = model(x)
                by_slide[s, start:end] = logits.detach().cpu().numpy().astype(np.float64)
    return by_slide.reshape(-1), by_slide


# ────────────────────────────────────────────────────────────────────────────
# FAR machinery
# ────────────────────────────────────────────────────────────────────────────


def empirical_far_per_year(
    bg_scores: np.ndarray, threshold: float, t_bg_seconds: float
) -> float:
    n_above = int(np.sum(bg_scores >= threshold))
    return n_above / t_bg_seconds * SECONDS_PER_YEAR


def gpd_threshold_for_far(
    bg_scores: np.ndarray,
    target_far_per_year: float,
    t_bg_seconds: float,
    *,
    pot_quantile: float = 0.95,
) -> float:
    """Peaks-Over-Threshold extrapolation for FAR rates beyond the empirical range.

    Returns the score threshold ``s*`` such that
    ``rate(score >= s*) ~ target_far_per_year``, using a generalized Pareto fit on the
    exceedances above ``quantile(bg_scores, pot_quantile)``.
    """
    if not 0.0 < pot_quantile < 1.0:
        raise ValueError(f"pot_quantile must be in (0,1), got {pot_quantile}")
    u = float(np.quantile(bg_scores, pot_quantile))
    exceed = bg_scores[bg_scores > u] - u
    if len(exceed) < 30:
        raise ValueError(
            f"only {len(exceed)} exceedances over the POT threshold — too few for a "
            f"stable GPD fit (need >= 30); use a larger background or lower pot_quantile"
        )
    n_u = len(exceed)
    rate_above_u = n_u / t_bg_seconds * SECONDS_PER_YEAR  # events/year above u
    target_tail_prob = target_far_per_year / rate_above_u
    if target_tail_prob >= 1.0:
        # Target FAR is more frequent than POT threshold u itself — return u.
        return u
    if target_tail_prob <= 0.0:
        return float(np.max(bg_scores))
    c, _, scale = genpareto.fit(exceed, floc=0.0)
    excess = genpareto.isf(target_tail_prob, c, loc=0.0, scale=scale)
    return float(u + excess)


def threshold_for_far(
    bg_scores: np.ndarray,
    target_far_per_year: float,
    t_bg_seconds: float,
    *,
    use_gpd_when_needed: bool = True,
    pot_quantile: float = 0.95,
) -> float:
    """Score threshold corresponding to a target FAR (events/year).

    Empirical inversion when ``target_far`` puts at least ~10 events above the resulting
    threshold inside the background; GPD extrapolation otherwise (controlled by
    ``use_gpd_when_needed``).
    """
    target_far_per_sec = target_far_per_year / SECONDS_PER_YEAR
    expected_count = target_far_per_sec * t_bg_seconds
    if expected_count >= 10.0 or not use_gpd_when_needed:
        # Empirical: pick the (1 - expected/N)-th quantile of bg.
        n = len(bg_scores)
        rank_quantile = max(0.0, 1.0 - expected_count / n)
        return float(np.quantile(bg_scores, rank_quantile))
    return gpd_threshold_for_far(
        bg_scores, target_far_per_year, t_bg_seconds, pot_quantile=pot_quantile
    )


def bootstrap_threshold_ci(
    bg_scores: np.ndarray,
    target_far_per_year: float,
    t_bg_seconds: float,
    *,
    n_boot: int = 500,
    ci: float = 0.9,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Bootstrap CI on the threshold@target_FAR.

    Returns ``(median, low, high)`` quantiles of the bootstrap distribution at
    ``[(1-ci)/2, 1-(1-ci)/2]``.
    """
    rng = np.random.default_rng(seed)
    n = len(bg_scores)
    samples = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        samples[i] = threshold_for_far(bg_scores[idx], target_far_per_year, t_bg_seconds)
    half = (1.0 - ci) / 2.0
    return (
        float(np.quantile(samples, 0.5)),
        float(np.quantile(samples, half)),
        float(np.quantile(samples, 1.0 - half)),
    )


def threshold_convergence(
    by_slide: np.ndarray,
    target_far_per_year: float,
    *,
    pot_quantile: float = 0.95,
    grid: tuple[int, ...] = (1, 5, 20, 50, 100, 150),
) -> dict[str, float]:
    """Threshold@target_FAR vs number of time-slides K' (subset of ``by_slide`` rows).

    For each K' ≤ K, take K' evenly-spaced slides, pool their scores, scale ``t_bg`` by K',
    and recompute the threshold. A flattening curve evidences convergence — the empirical
    justification for the chosen K (the effective-background number is *not* trustworthy on
    its own, see Was et al. 2010). Always includes the full K actually used.
    """
    k_total, n = by_slide.shape
    points = sorted({kp for kp in grid if kp <= k_total} | {k_total})
    out: dict[str, float] = {}
    for kp in points:
        rows = np.unique(np.linspace(0, k_total - 1, kp).astype(int))
        sub = by_slide[rows].reshape(-1)
        t_bg_kp = rows.size * n * WINDOW_DURATION
        out[str(kp)] = float(
            threshold_for_far(sub, target_far_per_year, t_bg_kp, pot_quantile=pot_quantile)
        )
    return out


# ────────────────────────────────────────────────────────────────────────────
# Curves and breakdowns
# ────────────────────────────────────────────────────────────────────────────


def efficiency_vs_far_curve(
    signal_scores: np.ndarray,
    bg_scores: np.ndarray,
    t_bg_seconds: float,
    n_thresholds: int = 200,
) -> tuple[np.ndarray, np.ndarray]:
    """Sweep thresholds across the background's score range; return ``(eff, far_per_year)``.

    Both arrays are sorted by decreasing FAR (i.e., increasing threshold).
    """
    lo = float(np.min(bg_scores))
    hi = float(np.max(bg_scores))
    thresholds = np.linspace(lo, hi, n_thresholds)
    eff = np.array([(signal_scores >= t).mean() for t in thresholds], dtype=np.float64)
    far = np.array(
        [empirical_far_per_year(bg_scores, t, t_bg_seconds) for t in thresholds],
        dtype=np.float64,
    )
    return eff, far


def recall_by_snr_bucket(
    signal_scores: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    buckets: tuple[tuple[float, float], ...] = SNR_BUCKETS,
) -> dict[str, dict[str, float]]:
    """Per-bucket recall at a fixed threshold."""
    out: dict[str, dict[str, float]] = {}
    for low, high in buckets:
        mask = (snr >= low) & (snr < high)
        n = int(mask.sum())
        if n == 0:
            out[f"[{low:g},{high:g})"] = {"n": 0, "recall": float("nan")}
            continue
        recovered = int((signal_scores[mask] >= threshold).sum())
        out[f"[{low:g},{high:g})"] = {
            "n": n,
            "recovered": recovered,
            "recall": recovered / n,
        }
    return out


# ────────────────────────────────────────────────────────────────────────────
# GWTC-1 sliding-window recovery
# ────────────────────────────────────────────────────────────────────────────


@dataclass
class RecoveryResult:
    name: str
    rho_official: float
    recovered: bool
    max_score: float
    delta_t_s: float
    threshold: float


def _slide_event(
    model: torch.nn.Module,
    event: Event,
    device: torch.device,
    threshold: float,
    *,
    half_window_s: float = 32.0,
    search_half_s: float = 2.0,
    tolerance_s: float = 0.5,
    stride_s: float = 0.1,
    rho_official: float = float("nan"),
) -> RecoveryResult:
    """Download ±half_window_s around the merger on every detector, condition, slide a 2 s window.

    v2 (decision 010): one fetch + condition per detector, stacked into (n_det, T).
    The sliding window batch ends up shaped (n_steps, n_det, T) — matches what the
    network sees during training, with the physical ~10 ms H1↔L1 offset already in
    the strain (no manual alignment, decision 010 Q4).
    """
    conditioned_per_det: list[np.ndarray] = []
    for d in DETECTORS:
        ts = strain.fetch_strain(
            event.gps - half_window_s, event.gps + half_window_s, detector=d,
        )
        arr = np.asarray(ts.value, dtype=np.float64)
        psd = preprocessing.estimate_psd(arr, target_length=SAMPLES_PER_WINDOW)
        conditioned_per_det.append(preprocessing.condition(arr, psd))
    conditioned = np.stack(conditioned_per_det, axis=0)  # (n_det, T_chunk)

    sample_offset = int(SAMPLE_RATE * (half_window_s - search_half_s))
    n_steps = int(2 * search_half_s / stride_s) + 1
    stride_samples = int(stride_s * SAMPLE_RATE)
    window_samples = SAMPLES_PER_WINDOW
    last_start = sample_offset + (n_steps - 1) * stride_samples
    if last_start + window_samples > conditioned.shape[1]:
        n_steps = (conditioned.shape[1] - sample_offset - window_samples) // stride_samples + 1

    starts = sample_offset + np.arange(n_steps) * stride_samples
    batch = np.stack(
        [conditioned[:, s : s + window_samples] for s in starts]
    ).astype(np.float32)

    with torch.no_grad():
        x = torch.from_numpy(batch).to(device)
        logits = model(x).detach().cpu().numpy()

    best_idx = int(np.argmax(logits))
    max_score = float(logits[best_idx])
    # Peak placement during training is uniform in [PEAK_PLACEMENT_MIN, PEAK_PLACEMENT_MAX]
    # (decision 002), so the network expects the merger at mid-jitter, not at the window
    # centre. Reporting `WINDOW_DURATION/2.0` here biased every Δt by ≈ -0.7 s (audit F1).
    target_peak_in_window_s = (PEAK_PLACEMENT_MIN + PEAK_PLACEMENT_MAX) / 2.0
    t_max_gps = (event.gps - half_window_s) + (starts[best_idx] / SAMPLE_RATE) + target_peak_in_window_s
    delta_t = float(t_max_gps - event.gps)
    recovered = bool(max_score >= threshold and abs(delta_t) <= tolerance_s)
    return RecoveryResult(
        name=event.name,
        rho_official=float(rho_official),
        recovered=recovered,
        max_score=max_score,
        delta_t_s=delta_t,
        threshold=float(threshold),
    )


def gwtc1_recovery(
    model: torch.nn.Module,
    device: torch.device,
    threshold: float,
    rho_table: dict[str, float] | None = None,
) -> list[RecoveryResult]:
    """Run sliding-window recovery on every GWTC-1 BBH event.

    Network-bound (one fetch per event, 64 s each). Failures on individual events are caught
    and surfaced as ``recovered=False`` with NaN score.
    """
    rho_table = rho_table or {}
    results: list[RecoveryResult] = []
    for event in GWTC1_BBH_EVENTS:
        rho = rho_table.get(event.name, float("nan"))
        try:
            results.append(_slide_event(model, event, device, threshold, rho_official=rho))
        except Exception as exc:  # noqa: BLE001 — GWOSC sporadic failures shouldn't kill the eval.
            log.warning("recovery failed for %s: %s", event.name, exc)
            results.append(
                RecoveryResult(
                    name=event.name, rho_official=rho, recovered=False,
                    max_score=float("nan"), delta_t_s=float("nan"), threshold=threshold,
                )
            )
    return results


# Official network SNR values from GWTC-1 (used for reporting only).
GWTC1_RHO_OFFICIAL: dict[str, float] = {
    "GW150914": 24.0, "GW151012": 10.0, "GW151226": 13.1, "GW170104": 13.0,
    "GW170608": 15.0, "GW170729": 10.8, "GW170809": 12.4, "GW170814": 17.7,
    "GW170818": 11.3, "GW170823": 11.5,
}


# ────────────────────────────────────────────────────────────────────────────
# LaTeX export
# ────────────────────────────────────────────────────────────────────────────


def latex_recall_by_bucket(buckets_recall: dict[str, dict[str, float]]) -> str:
    rows = ["\\toprule", "Bucket $\\rho_{\\mathrm{opt}}$ & $n$ & Recall \\\\", "\\midrule"]
    for label, info in buckets_recall.items():
        n = info.get("n", 0)
        recall = info.get("recall", float("nan"))
        recall_str = "—" if not np.isfinite(recall) else f"{recall:.3f}"
        rows.append(f"{label} & {n} & {recall_str} \\\\")
    rows.append("\\bottomrule")
    body = "\n".join(rows)
    return f"\\begin{{tabular}}{{lrr}}\n{body}\n\\end{{tabular}}\n"


def latex_gwtc1_recovery(results: list[RecoveryResult]) -> str:
    rows = [
        "\\toprule",
        "Event & $\\rho_{\\mathrm{net}}$ & Recovered & Score & $\\Delta t$ (s) \\\\",
        "\\midrule",
    ]
    for r in results:
        recovered = "yes" if r.recovered else "no"
        score_str = "—" if not np.isfinite(r.max_score) else f"{r.max_score:.2f}"
        dt_str = "—" if not np.isfinite(r.delta_t_s) else f"{r.delta_t_s:+.3f}"
        rho_str = "—" if not np.isfinite(r.rho_official) else f"{r.rho_official:.1f}"
        rows.append(f"{r.name} & {rho_str} & {recovered} & {score_str} & {dt_str} \\\\")
    rows.append("\\bottomrule")
    body = "\n".join(rows)
    return f"\\begin{{tabular}}{{lrlrr}}\n{body}\n\\end{{tabular}}\n"


# ────────────────────────────────────────────────────────────────────────────
# Plots
# ────────────────────────────────────────────────────────────────────────────


def plot_efficiency_vs_far(
    eff: np.ndarray, far: np.ndarray, out_dir: Path,
    *, far_marks: tuple[float, ...] = (1.0 / 12.0, 1.0),  # 1/month and 1/year (per year)
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    valid = far > 0
    ax.semilogx(far[valid], eff[valid], lw=1.5)
    ax.set_xlabel("FAR (events / year)")
    ax.set_ylabel("Detection efficiency")
    ax.set_xlim(left=max(far[valid].min(), 1e-3))
    ax.set_ylim(0, 1)
    for mark in far_marks:
        ax.axvline(mark, ls="--", color="grey", alpha=0.5)
    ax.set_title("Efficiency vs FAR")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "efficiency_vs_far.pdf")
    fig.savefig(out_dir / "efficiency_vs_far.png", dpi=160)
    plt.close(fig)


def plot_score_histograms(
    bg_scores: np.ndarray, sig_scores: np.ndarray, out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 4))
    bins = np.linspace(
        min(bg_scores.min(), sig_scores.min()),
        max(bg_scores.max(), sig_scores.max()),
        80,
    )
    ax.hist(bg_scores, bins=bins, alpha=0.6, label="background (noise)", density=True)
    ax.hist(sig_scores, bins=bins, alpha=0.6, label="signals", density=True)
    ax.set_xlabel("Logit score")
    ax.set_ylabel("Density")
    ax.set_title("Score distribution: background vs signals")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "score_histograms.pdf")
    fig.savefig(out_dir / "score_histograms.png", dpi=160)
    plt.close(fig)


def plot_recall_by_bucket(
    buckets_recall: dict[str, dict[str, float]], out_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    labels = list(buckets_recall.keys())
    values = [info.get("recall", 0.0) for info in buckets_recall.values()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, alpha=0.8)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Recall @ FAR = 1/month")
    ax.set_xlabel(r"$\rho_{\mathrm{opt}}$ bucket")
    ax.set_title("Recall by SNR bucket")
    for i, v in enumerate(values):
        if np.isfinite(v):
            ax.text(i, v + 0.02, f"{v:.2f}", ha="center")
    fig.tight_layout()
    fig.savefig(out_dir / "recall_by_bucket.pdf")
    fig.savefig(out_dir / "recall_by_bucket.png", dpi=160)
    plt.close(fig)


# ────────────────────────────────────────────────────────────────────────────
# Driver
# ────────────────────────────────────────────────────────────────────────────


@dataclass
class EvalConfig:
    checkpoint: str
    dataset_path: str
    out_dir: str
    batch_size: int = 256
    num_workers: int = 4
    device: str = "auto"
    far_targets_per_year: tuple[float, ...] = (12.0, 1.0)  # 1/month, 1/year
    n_bootstrap: int = 500
    pot_quantile: float = 0.95
    skip_online_events: bool = False
    # If > 0, estimate the background with K channel-reassignment time-slides
    # (H1[i] ↔ L1[(i+k)%N]) instead of the aligned background — multiplies the effective
    # background ×K and collapses the GPD tail extrapolation. 0 = aligned (unchanged).
    bg_time_slides: int = 0
    snr_buckets: tuple[tuple[float, float], ...] = field(default_factory=lambda: SNR_BUCKETS)
    # Optional (lo, hi) SNR window over which to additionally report efficiency at each
    # FAR target. The FAR threshold itself is set on pure-noise background and is
    # unaffected; this only re-weights which signals count in the numerator/denominator.
    # `None` → headline efficiency over the full test_synthetic SNR support only.
    eval_snr_range: tuple[float, float] | None = None


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _load_model(checkpoint_path: str, device: torch.device) -> QiuBinary2s:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def _load_test_metadata(dataset_path: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Return ``(test_synthetic snr array, test_synthetic kind array, t_bg_seconds)``.

    `kind` is the v3 provenance dataset (0=noise, 1=signal, 2=glitch). On a pre-v3
    dataset that lacks it, fall back to ``kind = label`` so glitch-aware code
    degrades cleanly to "no glitch rows present".
    """
    with h5py.File(dataset_path, "r") as f:
        snr = np.asarray(f["test_synthetic/params"]["rho_opt"], dtype=np.float64)
        n_test = int(f["test_synthetic/strain"].shape[0])
        n_bg = int(f["background/strain"].shape[0])
        if "kind" in f["test_synthetic"]:
            kind = np.asarray(f["test_synthetic/kind"], dtype=np.int8)
        else:
            kind = np.asarray(f["test_synthetic/label"], dtype=np.int8)
    if snr.shape[0] != n_test:
        raise ValueError(
            f"test_synthetic: rho_opt length {snr.shape[0]} != strain N {n_test}"
        )
    if kind.shape[0] != n_test:
        raise ValueError(
            f"test_synthetic: kind length {kind.shape[0]} != strain N {n_test}"
        )
    return snr, kind, n_bg * WINDOW_DURATION


def evaluate(cfg: EvalConfig) -> dict:
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _resolve_device(cfg.device)
    log.info("device=%s out_dir=%s", device, out_dir)

    model = _load_model(cfg.checkpoint, device)

    test_set = StrainHDF5Dataset(cfg.dataset_path, "test_synthetic")
    bg_set = StrainHDF5Dataset(cfg.dataset_path, "background")
    snr_array, kind_array, t_bg_seconds = _load_test_metadata(cfg.dataset_path)
    log.info(
        "test_synthetic=%d background=%d (T_bg=%.1f h)",
        len(test_set), len(bg_set), t_bg_seconds / 3600.0,
    )

    sig_scores = compute_scores(model, test_set, device, cfg.batch_size, cfg.num_workers)
    # Only true signals contribute to efficiency.
    sig_labels = test_set.label.astype(bool)
    sig_scores_only = sig_scores[sig_labels]
    snr_signals = snr_array[sig_labels]
    if cfg.bg_time_slides > 0:
        n_bg = len(bg_set)
        bg_scores, bg_by_slide = compute_timeslide_bg_scores(
            model, bg_set.strain, device, cfg.bg_time_slides, batch_size=cfg.batch_size,
        )
        t_bg_seconds = n_bg * cfg.bg_time_slides * WINDOW_DURATION
        log.info(
            "time-slide background: %d slides × %d windows → T_bg_eff=%.3f yr",
            cfg.bg_time_slides, n_bg, t_bg_seconds / SECONDS_PER_YEAR,
        )
    else:
        bg_by_slide = None
        bg_scores = compute_scores(model, bg_set, device, cfg.batch_size, cfg.num_workers)

    # Curve + thresholds
    eff, far = efficiency_vs_far_curve(sig_scores_only, bg_scores, t_bg_seconds)

    threshold_results: dict[str, dict[str, float]] = {}
    for far_per_year in cfg.far_targets_per_year:
        thr = threshold_for_far(bg_scores, far_per_year, t_bg_seconds, pot_quantile=cfg.pot_quantile)
        ci = bootstrap_threshold_ci(
            bg_scores, far_per_year, t_bg_seconds,
            n_boot=cfg.n_bootstrap, seed=0,
        )
        eff_at_thr = float((sig_scores_only >= thr).mean())
        entry = {
            "threshold": thr,
            "ci_low": ci[1], "ci_high": ci[2], "ci_median": ci[0],
            "efficiency": eff_at_thr,
        }
        if cfg.eval_snr_range is not None:
            lo, hi = cfg.eval_snr_range
            in_range = (snr_signals >= lo) & (snr_signals <= hi)
            n_in = int(in_range.sum())
            entry["snr_range"] = [lo, hi]
            entry["n_signals_in_range"] = n_in
            entry["efficiency_in_range"] = (
                float((sig_scores_only[in_range] >= thr).mean()) if n_in else None
            )
        threshold_results[f"far_{far_per_year:g}_per_year"] = entry
        log.info(
            "FAR=%.3g/yr: thr=%.3f [%.3f, %.3f]  eff=%.3f%s",
            far_per_year, thr, ci[1], ci[2], eff_at_thr,
            (f"  eff[{cfg.eval_snr_range[0]:g},{cfg.eval_snr_range[1]:g}]="
             f"{entry['efficiency_in_range']:.3f} (n={entry['n_signals_in_range']})")
            if cfg.eval_snr_range is not None and entry["efficiency_in_range"] is not None
            else "",
        )

    # Recall by bucket at the headline FAR (first target — typically 1/month = 12/year).
    headline_thr = threshold_results[
        f"far_{cfg.far_targets_per_year[0]:g}_per_year"
    ]["threshold"]
    buckets_recall = recall_by_snr_bucket(
        sig_scores_only, snr_signals, headline_thr, cfg.snr_buckets,
    )

    # Glitch rejection (v3): fraction of single-detector glitch negatives in
    # test_synthetic scoring *below* the headline FAR threshold — i.e. correctly
    # rejected. The direct measure that the coincidence veto was learned. Empty
    # on pre-v3 datasets (no glitch rows).
    glitch_mask = kind_array == KIND_GLITCH
    n_glitch_test = int(glitch_mask.sum())
    glitch_rejection_rate = (
        float((sig_scores[glitch_mask] < headline_thr).mean()) if n_glitch_test else None
    )
    if n_glitch_test:
        log.info(
            "glitch rejection @ headline FAR: %.3f (%d glitch test samples)",
            glitch_rejection_rate, n_glitch_test,
        )

    # GWTC-1 recovery (online unless skipped)
    recovery: list[RecoveryResult] = []
    if not cfg.skip_online_events:
        log.info("running GWTC-1 sliding-window recovery (online fetch)")
        recovery = gwtc1_recovery(model, device, headline_thr, GWTC1_RHO_OFFICIAL)
        for r in recovery:
            log.info(
                "%s: rho=%.1f recovered=%s score=%.2f dt=%+.3fs",
                r.name, r.rho_official, r.recovered, r.max_score, r.delta_t_s,
            )

    # Plots
    plot_efficiency_vs_far(eff, far, out_dir)
    plot_score_histograms(bg_scores, sig_scores_only, out_dir)
    plot_recall_by_bucket(buckets_recall, out_dir)

    # LaTeX tables
    (out_dir / "table_recall_by_bucket.tex").write_text(latex_recall_by_bucket(buckets_recall))
    if recovery:
        (out_dir / "table_gwtc1_recovery.tex").write_text(latex_gwtc1_recovery(recovery))

    # Time-slide convergence curve (threshold@headline_FAR vs K') — defends the chosen K.
    convergence = None
    if bg_by_slide is not None:
        convergence = threshold_convergence(
            bg_by_slide, cfg.far_targets_per_year[0], pot_quantile=cfg.pot_quantile,
        )
        log.info("threshold convergence vs K': %s", convergence)

    # JSON summary
    summary = {
        "checkpoint": cfg.checkpoint,
        "dataset": cfg.dataset_path,
        "t_bg_seconds": t_bg_seconds,
        "n_test_synthetic": len(test_set),
        "n_signals": int(sig_labels.sum()),
        "n_glitch_test": n_glitch_test,
        "n_background": len(bg_set),
        "bg_time_slides": cfg.bg_time_slides,
        "t_bg_seconds_effective": t_bg_seconds,
        "threshold_convergence": convergence,
        "eval_snr_range": list(cfg.eval_snr_range) if cfg.eval_snr_range else None,
        "thresholds": threshold_results,
        "glitch_rejection_rate": glitch_rejection_rate,
        "recall_by_bucket": buckets_recall,
        "gwtc1_recovery": [asdict(r) for r in recovery],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    log.info("wrote %s", out_dir / "summary.json")
    return summary


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────


def parse_args() -> EvalConfig:
    p = argparse.ArgumentParser(description="Evaluate Qiu-2s checkpoint (decision 005).")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--dataset", required=True)
    # Required so a bare invocation can never silently overwrite a previous run
    # (audit 011 W3). Sbatch wrappers always pass an explicit OUT_DIR.
    p.add_argument("--out-dir", required=True)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--far-target", type=float, action="append",
                   help="FAR targets in events/year. May be repeated. Default: 12 (1/month) and 1 (1/year)")
    p.add_argument("--n-bootstrap", type=int, default=500)
    p.add_argument("--pot-quantile", type=float, default=0.95)
    p.add_argument("--skip-online-events", action="store_true",
                   help="Skip GWTC-1 sliding-window recovery (no GWOSC fetch)")
    p.add_argument("--snr-min", type=float, default=None,
                   help="If set (with --snr-max), additionally report efficiency over "
                        "signals with SNR in [snr-min, snr-max] at each FAR target.")
    p.add_argument("--snr-max", type=float, default=None,
                   help="Upper bound of the SNR window for restricted-efficiency reporting.")
    p.add_argument("--bg-time-slides", type=int, default=0,
                   help="If >0, estimate the background with K channel-reassignment time-slides "
                        "(H1[i] paired with L1[(i+k)%%N]) instead of the aligned background. "
                        "Multiplies the effective background ×K and collapses the GPD "
                        "extrapolation. Default 0 = aligned background (unchanged).")
    args = p.parse_args()
    snr_range: tuple[float, float] | None = None
    if (args.snr_min is None) != (args.snr_max is None):
        p.error("--snr-min and --snr-max must be given together")
    if args.snr_min is not None:
        snr_range = (args.snr_min, args.snr_max)
    return EvalConfig(
        checkpoint=args.checkpoint,
        dataset_path=args.dataset,
        out_dir=args.out_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=args.device,
        far_targets_per_year=tuple(args.far_target) if args.far_target else (12.0, 1.0),
        n_bootstrap=args.n_bootstrap,
        pot_quantile=args.pot_quantile,
        skip_online_events=args.skip_online_events,
        eval_snr_range=snr_range,
        bg_time_slides=args.bg_time_slides,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    evaluate(cfg)


if __name__ == "__main__":
    main()
