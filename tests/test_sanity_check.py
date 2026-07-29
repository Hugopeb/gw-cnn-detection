"""Unit tests for the v1.1 sanity checks in tools/sanity_check_full.py.

Covers checks 09 (pool_disjoint), 10 (gwtc1_exclusion) and 11 (o1_o2_coverage).
The remaining checks (01-08) are exercised end-to-end against real datasets.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "sanity_check_full",
    Path(__file__).parent.parent / "tools" / "sanity_check_full.py",
)
sanity = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
sys.modules["sanity_check_full"] = sanity  # @dataclass needs the module registered before exec
_SPEC.loader.exec_module(sanity)


GW150914_GPS = sanity.GWTC1_BBH_GPS["GW150914"]
O1_MID = (sanity.O1_GPS[0] + sanity.O1_GPS[1]) / 2  # 1131652817 — between GW151012 and GW151226
O2_MID = (sanity.O2_GPS[0] + sanity.O2_GPS[1]) / 2
INTER_RUN_GAP = (sanity.O1_GPS[1] + sanity.O2_GPS[0]) / 2  # GW-quiet gap, no events


def _split_with_gps(gps_starts: list[float]) -> dict:
    n = len(gps_starts)
    params = np.zeros(n, dtype=np.dtype([("gps_chunk_start", "f8")]))
    params["gps_chunk_start"] = gps_starts
    return {
        "strain": np.zeros((n, 8192), dtype=np.float32),
        "label": np.zeros(n, dtype=np.int8),
        "params": params,
    }


def _split_v10(n: int = 4) -> dict:
    """v1.0 fixture: params has no `gps_chunk_start` field."""
    return {
        "strain": np.zeros((n, 8192), dtype=np.float32),
        "label": np.zeros(n, dtype=np.int8),
        "params": np.zeros(n, dtype=np.dtype([("m1", "f4")])),
    }


# ──────────────────────────────────────────────────────────────────────
# 09 pool_disjoint
# ──────────────────────────────────────────────────────────────────────


def test_pool_disjoint_pass_with_distinct_chunks() -> None:
    splits = {
        "train": _split_with_gps([O1_MID, O1_MID + 200.0]),
        "val": _split_with_gps([O2_MID]),
        "test_synthetic": _split_with_gps([O2_MID + 200.0]),
        "background": _split_with_gps([O2_MID + 400.0]),
    }
    result = sanity.check_pool_disjoint(splits)
    assert result.verdict == "PASS", result.summary
    assert result.metrics["overlaps"] == []


def test_pool_disjoint_fails_when_train_and_val_share_chunk() -> None:
    shared = O1_MID + 1024.0
    splits = {
        "train": _split_with_gps([O1_MID, shared]),
        "val": _split_with_gps([shared]),
        "test_synthetic": _split_with_gps([O2_MID]),
        "background": _split_with_gps([O2_MID + 400.0]),
    }
    result = sanity.check_pool_disjoint(splits)
    assert result.verdict == "FAIL"
    assert any(
        o["a"] == "train" and o["b"] == "val" and o["n"] == 1
        for o in result.metrics["overlaps"]
    )


def test_pool_disjoint_skip_for_v10_dataset() -> None:
    splits = {"train": _split_v10(), "val": _split_v10()}
    result = sanity.check_pool_disjoint(splits)
    assert result.verdict == "SKIP"


# ──────────────────────────────────────────────────────────────────────
# 10 gwtc1_exclusion
# ──────────────────────────────────────────────────────────────────────


def test_gwtc1_exclusion_pass_when_far_from_all_events() -> None:
    splits = {
        "train": _split_with_gps([INTER_RUN_GAP, INTER_RUN_GAP + 200.0]),
        "val": _split_with_gps([INTER_RUN_GAP + 400.0]),
        "test_synthetic": _split_with_gps([INTER_RUN_GAP + 600.0]),
        "background": _split_with_gps([INTER_RUN_GAP + 800.0]),
    }
    result = sanity.check_gwtc1_exclusion(splits)
    assert result.verdict == "PASS"
    assert result.metrics["violations"] == []


def test_gwtc1_exclusion_flags_train_chunk_overlapping_event() -> None:
    overlap_gps = GW150914_GPS - 64.0  # chunk extends [GW150914 - 64, GW150914 + 64]
    splits = {"train": _split_with_gps([overlap_gps])}
    result = sanity.check_gwtc1_exclusion(splits)
    assert result.verdict == "FAIL"
    assert any(
        v["split"] == "train" and v["event"] == "GW150914"
        for v in result.metrics["violations"]
    )


def test_gwtc1_exclusion_does_not_count_test_real_against_violations() -> None:
    """test_real is *expected* to contain GWTC-1 events; never flagged."""
    splits = {"test_real": _split_with_gps([GW150914_GPS - 128.0])}
    result = sanity.check_gwtc1_exclusion(splits)
    assert result.verdict == "PASS"


def test_gwtc1_exclusion_skip_for_v10_dataset() -> None:
    splits = {"train": _split_v10()}
    result = sanity.check_gwtc1_exclusion(splits)
    assert result.verdict == "SKIP"


# ──────────────────────────────────────────────────────────────────────
# 11 o1_o2_coverage
# ──────────────────────────────────────────────────────────────────────


def _make_output_dir(tmp_path: Path) -> Path:
    out = tmp_path / "out"
    (out / "figures").mkdir(parents=True)
    return out


def test_o1_o2_coverage_pass_when_all_chunks_inside_runs(tmp_path: Path) -> None:
    splits = {
        "train": _split_with_gps([O1_MID, O2_MID]),
        "val": _split_with_gps([O1_MID + 100.0]),
        "test_synthetic": _split_with_gps([O2_MID + 100.0]),
        "background": _split_with_gps([O2_MID + 200.0]),
    }
    result = sanity.check_o1_o2_coverage(splits, _make_output_dir(tmp_path))
    assert result.verdict == "PASS"
    assert Path(result.figure).exists()


def test_o1_o2_coverage_fail_when_chunk_outside_both_runs(tmp_path: Path) -> None:
    outside = sanity.O1_GPS[0] - 10_000.0
    splits = {"train": _split_with_gps([outside])}
    result = sanity.check_o1_o2_coverage(splits, _make_output_dir(tmp_path))
    assert result.verdict == "FAIL"
    assert result.metrics["splits"]["train"]["outside"] == 1
    assert result.metrics["splits"]["train"]["O1"] == 0
    assert result.metrics["splits"]["train"]["O2"] == 0


def test_o1_o2_coverage_skip_for_v10_dataset(tmp_path: Path) -> None:
    splits = {"train": _split_v10()}
    result = sanity.check_o1_o2_coverage(splits, _make_output_dir(tmp_path))
    assert result.verdict == "SKIP"


# ──────────────────────────────────────────────────────────────────────
# v3 — 15 kind_composition, 16 glitch_single_detector_snr, check_labels
# ──────────────────────────────────────────────────────────────────────


def _split_with_kind(kinds: list[int]) -> dict:
    kind_arr = np.array(kinds, dtype=np.int8)
    return {
        "strain": np.zeros((len(kinds), 2, 8192), dtype=np.float32),
        "label": (kind_arr == 1).astype(np.int8),
        "kind": kind_arr,
    }


def _split_with_glitch_params(kinds, rho_h1, rho_l1, rho_opt) -> dict:
    dt = np.dtype([("rho_h1", "f4"), ("rho_l1", "f4"), ("rho_opt", "f4")])
    params = np.zeros(len(kinds), dtype=dt)
    params["rho_h1"], params["rho_l1"], params["rho_opt"] = rho_h1, rho_l1, rho_opt
    out = _split_with_kind(kinds)
    out["params"] = params
    return out


def test_kind_composition_pass_on_50_25_25() -> None:
    splits = {
        "train": _split_with_kind([1] * 200 + [0] * 100 + [2] * 100),
        "background": _split_with_kind([0] * 50),
        "test_real": _split_with_kind([1] * 10),
    }
    result = sanity.check_kind_composition(splits)
    assert result.verdict == "PASS", result.summary


def test_kind_composition_skip_for_pre_v3_dataset() -> None:
    splits = {"train": _split_v10()}  # no `kind` dataset
    result = sanity.check_kind_composition(splits)
    assert result.verdict == "SKIP"


def test_kind_composition_fails_when_background_has_glitch() -> None:
    splits = {
        "train": _split_with_kind([1] * 200 + [0] * 100 + [2] * 100),
        "background": _split_with_kind([0] * 49 + [2]),  # a glitch leaked in
    }
    result = sanity.check_kind_composition(splits)
    assert result.verdict == "FAIL"
    assert "background" in result.summary


def test_kind_composition_fails_on_label_kind_mismatch() -> None:
    bad = _split_with_kind([1, 1, 2, 0])
    bad["label"] = np.array([1, 1, 1, 0], dtype=np.int8)  # corrupt: claims glitch is signal
    result = sanity.check_kind_composition({"train": bad})
    assert result.verdict == "FAIL"


def test_glitch_single_detector_snr_pass() -> None:
    # 4 glitches: 2 loud in H1, 2 loud in L1; quiet detector exactly 0.
    splits = {
        "train": _split_with_glitch_params(
            [2, 2, 2, 2],
            rho_h1=[12.0, 8.0, 0.0, 0.0],
            rho_l1=[0.0, 0.0, 15.0, 9.0],
            rho_opt=[12.0, 8.0, 15.0, 9.0],
        )
    }
    result = sanity.check_glitch_single_detector_snr(splits)
    assert result.verdict == "PASS", result.summary


def test_glitch_single_detector_snr_fails_when_both_detectors_loud() -> None:
    splits = {
        "train": _split_with_glitch_params(
            [2, 2],
            rho_h1=[12.0, 10.0],
            rho_l1=[11.0, 0.0],   # first glitch loud in BOTH → invalid
            rho_opt=[16.3, 10.0],
        )
    }
    result = sanity.check_glitch_single_detector_snr(splits)
    assert result.verdict == "FAIL"


def test_glitch_single_detector_snr_skip_when_no_glitches() -> None:
    splits = {
        "train": _split_with_glitch_params(
            [1, 1, 0], rho_h1=[10.0, 8.0, 0.0],
            rho_l1=[9.0, 7.0, 0.0], rho_opt=[13.4, 10.6, 0.0],
        )
    }
    result = sanity.check_glitch_single_detector_snr(splits)
    assert result.verdict == "SKIP"


def test_check_labels_accepts_finite_params_on_glitch_rows() -> None:
    """v3 regression: glitch rows are label==0 with finite injection params —
    check_labels must key NaN-consistency on `kind`, not `label`."""
    n = 8
    kind = np.array([1, 1, 1, 1, 2, 2, 0, 0], dtype=np.int8)  # 4 signal, 2 glitch, 2 noise
    params = np.zeros(n, dtype=np.dtype([("m1", "f4"), ("m2", "f4"), ("rho_opt", "f4")]))
    for fname in ("m1", "m2", "rho_opt"):
        params[fname][:6] = 10.0       # signal + glitch → finite
        params[fname][6:] = np.nan     # noise → NaN
    split = {
        "strain": np.zeros((n, 2, 8192), dtype=np.float32),
        "label": (kind == 1).astype(np.int8),
        "kind": kind,
        "params": params,
    }
    result = sanity.check_labels({"train": split})
    assert result.verdict == "PASS", result.summary
