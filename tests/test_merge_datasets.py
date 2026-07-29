"""Unit tests for tools/merge_datasets.py.

Validates the merge contract: same seed required, groups must not overlap, all
expected groups present in the output. Uses tiny in-memory HDF5 fixtures.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "merge_datasets", Path(__file__).parent.parent / "tools" / "merge_datasets.py"
)
merge_datasets = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(merge_datasets)


def _write_partial(
    path: Path, groups: list[str], seed: int = 42, kind=None
) -> None:
    with h5py.File(path, "w") as f:
        f.attrs["dataset_version"] = "1.0"
        f.attrs["seed"] = seed
        f.attrs["detector"] = "L1"
        f.attrs["sample_rate"] = 4096
        f.attrs["samples_per_window"] = 8192
        for g in groups:
            grp = f.create_group(g)
            grp.create_dataset("strain", data=np.zeros((4, 8192), dtype=np.float32))
            grp.create_dataset("label", data=np.array([0, 1, 0, 1], dtype=np.int8))
            if kind is not None:
                grp.create_dataset("kind", data=np.asarray(kind, dtype=np.int8))
            grp.create_dataset(
                "params",
                data=np.zeros(4, dtype=[("m1", "<f4"), ("rho_opt", "<f4")]),
            )


def test_merge_signals_and_background_roundtrip(tmp_path: Path) -> None:
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    out = tmp_path / "merged.h5"
    _write_partial(sig, ["train", "val", "test_synthetic"])
    _write_partial(bg, ["background"])

    merge_datasets.merge(sig, bg, out)

    with h5py.File(out, "r") as f:
        assert set(f.keys()) == {"train", "val", "test_synthetic", "background"}
        assert int(f.attrs["seed"]) == 42


def test_merge_rejects_seed_mismatch(tmp_path: Path) -> None:
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    _write_partial(sig, ["train"], seed=1)
    _write_partial(bg, ["background"], seed=2)
    with pytest.raises(RuntimeError, match="seed mismatch"):
        merge_datasets.merge(sig, bg, tmp_path / "out.h5")


def test_merge_rejects_group_overlap(tmp_path: Path) -> None:
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    _write_partial(sig, ["train", "background"])
    _write_partial(bg, ["background"])
    with pytest.raises(RuntimeError, match="unexpected groups"):
        merge_datasets.merge(sig, bg, tmp_path / "out.h5")


def test_merge_rejects_unexpected_group_in_signals(tmp_path: Path) -> None:
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    _write_partial(sig, ["train", "weird_group"])
    _write_partial(bg, ["background"])
    with pytest.raises(RuntimeError, match="unexpected groups"):
        merge_datasets.merge(sig, bg, tmp_path / "out.h5")


def test_merge_backfills_kind_when_absent(tmp_path: Path) -> None:
    """v3: groups without a `kind` dataset (v2 files) get kind backfilled = label."""
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    out = tmp_path / "merged.h5"
    _write_partial(sig, ["train", "val", "test_synthetic"])  # no kind
    _write_partial(bg, ["background"])                       # no kind (v2-style)

    merge_datasets.merge(sig, bg, out)

    with h5py.File(out, "r") as f:
        for g in ("train", "val", "test_synthetic", "background"):
            assert "kind" in f[g]
            # pre-v3 groups held only signal/noise → kind == label exactly.
            assert np.array_equal(f[g]["kind"][:], f[g]["label"][:])


def test_merge_preserves_existing_kind(tmp_path: Path) -> None:
    """v3: a signals file that already carries `kind` (with glitches) is untouched."""
    sig = tmp_path / "signals.h5"
    bg = tmp_path / "background.h5"
    out = tmp_path / "merged.h5"
    glitch_kind = np.array([0, 1, 2, 1], dtype=np.int8)  # index 2 is a glitch
    _write_partial(sig, ["train", "val", "test_synthetic"], kind=glitch_kind)
    _write_partial(bg, ["background"])  # v2-style background, no kind

    merge_datasets.merge(sig, bg, out)

    with h5py.File(out, "r") as f:
        assert np.array_equal(f["train"]["kind"][:], glitch_kind)
        # background lacked kind → backfilled from its (all-zero) label.
        assert np.array_equal(f["background"]["kind"][:], f["background"]["label"][:])


def test_build_full_dataset_rejects_invalid_only() -> None:
    from tfg_gw.dataset import build_full_dataset

    with pytest.raises(ValueError, match="only must be one of"):
        build_full_dataset(only="bogus")
