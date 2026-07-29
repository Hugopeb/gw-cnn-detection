"""Smoke tests for evaluate.py — pure functions, no torch / no GWOSC."""
from __future__ import annotations

import h5py
import numpy as np
import pytest
import torch

from tfg_gw import evaluate as eval_mod
from tfg_gw.catalog import Event
from tfg_gw.config import (
    N_DETECTORS,
    PEAK_PLACEMENT_MAX,
    PEAK_PLACEMENT_MIN,
    SAMPLE_RATE,
    SAMPLES_PER_WINDOW,
)
from tfg_gw.evaluate import (
    SECONDS_PER_YEAR,
    bootstrap_threshold_ci,
    compute_timeslide_bg_scores,
    efficiency_vs_far_curve,
    empirical_far_per_year,
    gpd_threshold_for_far,
    latex_gwtc1_recovery,
    latex_recall_by_bucket,
    recall_by_snr_bucket,
    threshold_convergence,
    threshold_for_far,
    RecoveryResult,
    _slide_event,
    _timeslide_offsets,
)
from tfg_gw.config import WINDOW_DURATION


# ────────────────────────────────────────────────────────────────────────────
# FAR machinery
# ────────────────────────────────────────────────────────────────────────────


def test_empirical_far_per_year_counts_match():
    rng = np.random.default_rng(0)
    bg = rng.standard_normal(10_000)
    threshold = float(np.quantile(bg, 0.99))
    t_bg = 50 * 3600.0  # 50 hours
    far = empirical_far_per_year(bg, threshold, t_bg)
    expected = (bg >= threshold).sum() / t_bg * SECONDS_PER_YEAR
    assert abs(far - expected) < 1e-9


def test_threshold_for_far_round_trip_empirical():
    """If a target FAR has plenty of empirical support, we should recover it within bin width."""
    rng = np.random.default_rng(42)
    bg = rng.standard_normal(100_000)
    t_bg = 50 * 3600.0
    # Pick a FAR that puts ~100 events above threshold → empirical regime.
    target_far = 100.0 / t_bg * SECONDS_PER_YEAR
    thr = threshold_for_far(bg, target_far, t_bg)
    obtained = empirical_far_per_year(bg, thr, t_bg)
    rel_err = abs(obtained - target_far) / target_far
    assert rel_err < 0.2, f"target {target_far:.3g}, got {obtained:.3g}"


def test_threshold_for_far_falls_back_to_gpd_for_rare_targets():
    rng = np.random.default_rng(0)
    bg = rng.standard_normal(5_000)
    t_bg = 50 * 3600.0
    # FAR = 1/year is far rarer than what 5000 samples can resolve empirically.
    thr_gpd = threshold_for_far(bg, 1.0, t_bg, use_gpd_when_needed=True)
    thr_emp = threshold_for_far(bg, 1.0, t_bg, use_gpd_when_needed=False)
    # Empirical falls back to max — GPD must give a finite, sensible value somewhere near
    # the upper tail.
    assert np.isfinite(thr_gpd)
    assert thr_gpd >= float(np.quantile(bg, 0.95))
    # GPD value usually >= empirical-clipped-at-max because empirical can't extrapolate.
    assert thr_gpd >= thr_emp - 1e-6


def test_gpd_threshold_for_far_exponential_tail():
    """For exponential bg, GPD with xi=0 should recover the analytic tail roughly."""
    rng = np.random.default_rng(1)
    bg = rng.exponential(scale=1.0, size=20_000)
    t_bg = 50 * 3600.0
    target_far = 1.0  # 1/year
    thr = gpd_threshold_for_far(bg, target_far, t_bg, pot_quantile=0.95)
    # Analytic: P(X > x) = e^{-x} → x* = log(N_year / target_far) where N_year is the
    # expected event count in 1 year if the rate equals total_count / t_bg.
    rate_per_year = len(bg) / t_bg * SECONDS_PER_YEAR
    expected = float(np.log(rate_per_year / target_far))
    assert abs(thr - expected) / expected < 0.3, f"thr={thr:.3f} expected={expected:.3f}"


def test_bootstrap_threshold_ci_brackets_truth():
    rng = np.random.default_rng(7)
    bg = rng.standard_normal(20_000)
    t_bg = 50 * 3600.0
    target_far = 200.0 / t_bg * SECONDS_PER_YEAR  # empirical regime
    truth = threshold_for_far(bg, target_far, t_bg)
    median, low, high = bootstrap_threshold_ci(
        bg, target_far, t_bg, n_boot=80, ci=0.9, seed=0,
    )
    assert low <= truth <= high
    assert low < median < high


# ────────────────────────────────────────────────────────────────────────────
# Curves and breakdowns
# ────────────────────────────────────────────────────────────────────────────


def test_efficiency_vs_far_curve_monotonicity():
    """Efficiency must be non-increasing as FAR decreases (i.e., as threshold rises)."""
    rng = np.random.default_rng(3)
    bg = rng.standard_normal(5_000)
    sig = rng.standard_normal(5_000) + 2.0  # signals shifted up
    t_bg = 50 * 3600.0
    eff, far = efficiency_vs_far_curve(sig, bg, t_bg, n_thresholds=50)
    # Sort by threshold (ascending) — far should be non-increasing, eff non-increasing.
    assert np.all(np.diff(far) <= 1e-9)
    assert np.all(np.diff(eff) <= 1e-9)


def test_recall_by_snr_bucket_balances_count_and_recall():
    sig_scores = np.array([1.0, 0.5, -0.5, 2.0, 3.0, 0.1, -1.0, 1.5])
    snr = np.array([4.5, 5.5, 7.0, 9.0, 11.0, 12.0, 16.0, 17.0])
    threshold = 1.0
    out = recall_by_snr_bucket(
        sig_scores, snr, threshold,
        buckets=((4.0, 6.0), (6.0, 10.0), (10.0, 20.0)),
    )
    assert out["[4,6)"]["n"] == 2
    assert out["[4,6)"]["recovered"] == 1
    assert out["[6,10)"]["n"] == 2
    assert out["[6,10)"]["recovered"] == 1
    assert out["[10,20)"]["n"] == 4
    assert out["[10,20)"]["recovered"] == 2
    # Empty bucket → NaN, no crash.
    out2 = recall_by_snr_bucket(sig_scores, snr, threshold, buckets=((100.0, 200.0),))
    assert np.isnan(out2["[100,200)"]["recall"])


# ────────────────────────────────────────────────────────────────────────────
# LaTeX export
# ────────────────────────────────────────────────────────────────────────────


def test_latex_recall_table_contains_rows_and_rules():
    bucket = {
        "[4,6)": {"n": 100, "recovered": 30, "recall": 0.30},
        "[10,15)": {"n": 200, "recovered": 180, "recall": 0.90},
    }
    out = latex_recall_by_bucket(bucket)
    assert "\\toprule" in out and "\\midrule" in out and "\\bottomrule" in out
    assert "0.300" in out and "0.900" in out
    assert "[4,6)" in out and "[10,15)" in out


def test_latex_gwtc1_table_handles_nan():
    rows = [
        RecoveryResult("GW150914", 24.0, True, 5.4, 0.012, 1.2),
        RecoveryResult("GW000000", float("nan"), False, float("nan"), float("nan"), 1.2),
    ]
    out = latex_gwtc1_recovery(rows)
    assert "GW150914" in out and "yes" in out and "no" in out
    assert "—" in out  # NaN rendered as em dash


# ────────────────────────────────────────────────────────────────────────────
# v3 — test_synthetic metadata carries the `kind` provenance dataset
# ────────────────────────────────────────────────────────────────────────────


def _write_eval_dataset(path, kind=None, label=None, n_bg: int = 10) -> None:
    """Tiny HDF5 with just what _load_test_metadata reads."""
    n_test = len((kind if kind is not None else label))
    with h5py.File(path, "w") as f:
        ts = f.create_group("test_synthetic")
        ts.create_dataset(
            "strain", data=np.zeros((n_test, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32)
        )
        ts.create_dataset("label", data=np.asarray(label, dtype=np.int8))
        if kind is not None:
            ts.create_dataset("kind", data=np.asarray(kind, dtype=np.int8))
        ts.create_dataset("params", data=np.zeros(n_test, dtype=[("rho_opt", "<f8")]))
        bg = f.create_group("background")
        bg.create_dataset(
            "strain", data=np.zeros((n_bg, N_DETECTORS, SAMPLES_PER_WINDOW), dtype=np.float32)
        )


def test_load_test_metadata_reads_kind(tmp_path):
    """v3: _load_test_metadata returns the kind array (0=noise, 1=signal, 2=glitch)."""
    kind = np.array([1, 1, 0, 0, 2, 2], dtype=np.int8)
    path = tmp_path / "v3.h5"
    _write_eval_dataset(path, kind=kind, label=(kind == 1).astype(np.int8), n_bg=10)
    snr, kind_out, t_bg = eval_mod._load_test_metadata(str(path))
    assert np.array_equal(kind_out, kind)
    assert snr.shape == (6,)
    assert t_bg == 10 * 2.0  # n_bg * WINDOW_DURATION
    assert int((kind_out == 2).sum()) == 2  # glitch rows are visible to evaluate()


def test_load_test_metadata_falls_back_to_label_pre_v3(tmp_path):
    """A pre-v3 dataset has no `kind` → falls back to label, so no glitch rows."""
    label = np.array([1, 0, 1, 0], dtype=np.int8)
    path = tmp_path / "v2.h5"
    _write_eval_dataset(path, kind=None, label=label, n_bg=8)
    _, kind_out, _ = eval_mod._load_test_metadata(str(path))
    assert np.array_equal(kind_out, label)
    assert not (kind_out == 2).any()


# ────────────────────────────────────────────────────────────────────────────
# F1 regression — sliding-window Δt centred on geocentre (audit 011)
# ────────────────────────────────────────────────────────────────────────────


class _AlignmentModel(torch.nn.Module):
    """Picks the window where the brightest sample of channel 0 falls closest to
    ``target_idx``. With ``target_idx == round(1.75 * SAMPLE_RATE)``, the reported
    ``delta_t_s`` should be ≈ 0 (limited by stride resolution) iff evaluate uses the
    correct mid-jitter offset.
    """

    def __init__(self, target_idx: int):
        super().__init__()
        self.target_idx = target_idx

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (n_steps, n_det, T)
        argmax_per_window = x[:, 0, :].argmax(dim=1)
        return -(argmax_per_window - self.target_idx).abs().to(torch.float32)


class _FakeTimeSeries:
    def __init__(self, value: np.ndarray):
        self.value = value


def test_slide_event_delta_t_centered_when_signal_at_geocentre(monkeypatch):
    """F1 regression: a perfectly placed merger at ``event.gps`` should yield Δt ≈ 0,
    not the −0.7 s constant offset produced by the pre-fix ``target_peak = WINDOW/2``."""
    half_window_s = 32.0
    chunk_samples = int(2 * half_window_s * SAMPLE_RATE)
    impulse_idx = chunk_samples // 2  # corresponds exactly to event.gps

    def fake_fetch_strain(start, end, detector):
        arr = np.zeros(chunk_samples, dtype=np.float64)
        arr[impulse_idx] = 1.0
        return _FakeTimeSeries(arr)

    def fake_estimate_psd(arr, target_length=SAMPLES_PER_WINDOW):
        return np.ones(target_length // 2 + 1, dtype=np.float64)

    def fake_condition(arr, psd):
        return np.asarray(arr, dtype=np.float64)

    monkeypatch.setattr(eval_mod.strain, "fetch_strain", fake_fetch_strain)
    monkeypatch.setattr(eval_mod.preprocessing, "estimate_psd", fake_estimate_psd)
    monkeypatch.setattr(eval_mod.preprocessing, "condition", fake_condition)

    target_idx = int(round(((PEAK_PLACEMENT_MIN + PEAK_PLACEMENT_MAX) / 2.0) * SAMPLE_RATE))
    model = _AlignmentModel(target_idx=target_idx)

    event = Event(name="GWFAKE", gps=1126259462.0, m1=30.0, m2=30.0,
                  distance_mpc=400.0, cls="BBH")
    result = _slide_event(
        model=model,
        event=event,
        device=torch.device("cpu"),
        threshold=-1e9,
        half_window_s=half_window_s,
    )

    # Stride is 0.1 s → Δt resolution is ±half-stride ≈ 0.05 s. Allow a 0.06 s margin.
    assert abs(result.delta_t_s) < 0.06, (
        f"Δt={result.delta_t_s:+.4f}s — expected ≈ 0 with target_peak fix"
    )
    assert result.recovered, f"impulse at event.gps should pass |Δt|≤0.5: {result}"


# ────────────────────────────────────────────────────────────────────────────
# Time-slide background (re-pairing H1[i] ↔ L1[(i+k)%N]) — variance stabilisation
# ────────────────────────────────────────────────────────────────────────────


def test_timeslide_offsets_spaced_and_in_range():
    n, k = 90_000, 150
    offsets = _timeslide_offsets(n, k)
    assert offsets.shape == (k,)
    assert np.unique(offsets).size == k                 # distinct
    assert offsets.min() >= 32                          # cross sub-chunk (hygiene floor)
    assert offsets.max() < n                            # in [1, n)
    assert np.all(np.diff(np.sort(offsets)) >= 32)      # not adjacent → uncorrelated slides


def test_timeslide_offsets_small_n_still_distinct():
    offsets = _timeslide_offsets(10, 4)
    assert np.array_equal(offsets, np.array([2, 4, 6, 8]))


def test_timeslide_offsets_rejects_bad_k():
    with pytest.raises(ValueError):
        _timeslide_offsets(100, 0)
    with pytest.raises(ValueError):
        _timeslide_offsets(100, 100)


class _L1SumModel(torch.nn.Module):
    """Logit depends only on L1 → exposes which L1 window each pair used."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, 2, T)
        return x[:, 1, :].sum(dim=-1)


def test_compute_timeslide_bg_scores_repairs_correctly():
    rng = np.random.default_rng(0)
    n, t = 6, 4
    bg = rng.standard_normal((n, 2, t)).astype(np.float32)
    flat, by_slide = compute_timeslide_bg_scores(
        _L1SumModel(), bg, torch.device("cpu"), n_slides=2, batch_size=4,
    )
    offsets = _timeslide_offsets(n, 2)
    assert by_slide.shape == (2, n)
    assert flat.shape == (2 * n,)
    assert np.array_equal(flat, by_slide.reshape(-1))
    # Slide s pairs H1[i] with L1[(i+k)%n] → score[i] = sum(L1[(i+k)%n]) = roll(l1_sums, -k).
    l1_sums = bg[:, 1, :].sum(axis=-1).astype(np.float64)
    for s, k in enumerate(offsets):
        np.testing.assert_allclose(by_slide[s], np.roll(l1_sums, -int(k)), rtol=1e-5)


def test_compute_timeslide_bg_scores_deterministic():
    rng = np.random.default_rng(1)
    bg = rng.standard_normal((20, 2, 8)).astype(np.float32)
    a, _ = compute_timeslide_bg_scores(_L1SumModel(), bg, torch.device("cpu"), 3)
    b, _ = compute_timeslide_bg_scores(_L1SumModel(), bg, torch.device("cpu"), 3)
    assert np.array_equal(a, b)


def test_threshold_convergence_keys_and_full_k():
    rng = np.random.default_rng(2)
    by_slide = rng.standard_normal((4, 2000))  # K=4, N=2000
    out = threshold_convergence(by_slide, 12.0, pot_quantile=0.95)
    # grid {1,5,20,...} filtered to <=4, plus k_total=4 → {1, 4}.
    assert set(out) == {"1", "4"}
    assert all(np.isfinite(v) for v in out.values())


# ────────────────────────────────────────────────────────────────────────────
# Time-slide integration in evaluate() — smoke end-to-end (fake model, no plots)
# ────────────────────────────────────────────────────────────────────────────


def _write_full_eval_dataset(path, n_bg: int) -> None:
    """HDF5 with everything evaluate() touches: test_synthetic + a labelled background."""
    rng = np.random.default_rng(7)
    kind = np.array([1, 1, 0, 0, 2, 2], dtype=np.int8)
    n_test = len(kind)
    with h5py.File(path, "w") as f:
        ts = f.create_group("test_synthetic")
        ts.create_dataset(
            "strain",
            data=rng.standard_normal((n_test, N_DETECTORS, SAMPLES_PER_WINDOW)).astype(np.float32),
        )
        ts.create_dataset("label", data=(kind == 1).astype(np.int8))
        ts.create_dataset("kind", data=kind)
        ts.create_dataset(
            "params",
            data=np.array([(8.0,)] * n_test, dtype=[("rho_opt", "<f8")]),
        )
        bg = f.create_group("background")
        bg.create_dataset(
            "strain",
            data=rng.standard_normal((n_bg, N_DETECTORS, SAMPLES_PER_WINDOW)).astype(np.float32),
        )
        bg.create_dataset("label", data=np.zeros(n_bg, dtype=np.int8))
        bg.create_dataset("kind", data=np.zeros(n_bg, dtype=np.int8))


class _MeanModel(torch.nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 2, T)
        return x.mean(dim=(1, 2))


def test_evaluate_timeslide_smoke(tmp_path, monkeypatch):
    """bg_time_slides>0 wires through evaluate() and emits the new summary fields."""
    from tfg_gw import evaluate as ev

    monkeypatch.setattr(ev, "_load_model", lambda ckpt, dev: _MeanModel())
    for fn in ("plot_efficiency_vs_far", "plot_score_histograms", "plot_recall_by_bucket"):
        monkeypatch.setattr(ev, fn, lambda *a, **k: None)

    n_bg = 800
    ds = tmp_path / "v3.h5"
    _write_full_eval_dataset(ds, n_bg=n_bg)
    cfg = ev.EvalConfig(
        checkpoint="unused", dataset_path=str(ds), out_dir=str(tmp_path / "out"),
        num_workers=0, n_bootstrap=20, skip_online_events=True, bg_time_slides=4,
    )
    summary = ev.evaluate(cfg)
    assert summary["bg_time_slides"] == 4
    assert summary["t_bg_seconds_effective"] == n_bg * 4 * WINDOW_DURATION
    assert summary["threshold_convergence"] is not None
    assert set(summary["threshold_convergence"]) == {"1", "4"}


def test_evaluate_no_timeslide_leaves_fields_off(tmp_path, monkeypatch):
    """Default (bg_time_slides=0) → aligned background, convergence None (regression guard)."""
    from tfg_gw import evaluate as ev

    monkeypatch.setattr(ev, "_load_model", lambda ckpt, dev: _MeanModel())
    for fn in ("plot_efficiency_vs_far", "plot_score_histograms", "plot_recall_by_bucket"):
        monkeypatch.setattr(ev, fn, lambda *a, **k: None)

    n_bg = 800
    ds = tmp_path / "v3.h5"
    _write_full_eval_dataset(ds, n_bg=n_bg)
    cfg = ev.EvalConfig(
        checkpoint="unused", dataset_path=str(ds), out_dir=str(tmp_path / "out"),
        num_workers=0, n_bootstrap=20, skip_online_events=True,
    )
    summary = ev.evaluate(cfg)
    assert summary["bg_time_slides"] == 0
    assert summary["threshold_convergence"] is None
    assert summary["t_bg_seconds_effective"] == n_bg * WINDOW_DURATION
