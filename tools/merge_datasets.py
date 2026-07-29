"""Merge a signals-only HDF5 and a background-only HDF5 into the unified dataset.

Used after running ``build_dataset.py --only signals`` and ``--only background`` as two
parallel CESGA jobs. The two outputs share the same seed and segment partitioning, so
their groups are guaranteed disjoint by construction (the generator reserves the
background pool from the signal pool deterministically given the seed).

Usage:
    python tools/merge_datasets.py \\
        --signals data/dataset_signals.h5 \\
        --background data/dataset_background.h5 \\
        --output data/dataset.h5
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


SIGNAL_GROUPS = {"train", "val", "test_synthetic", "test_real"}
BACKGROUND_GROUPS = {"background"}


def _backfill_kind(f_out: h5py.File) -> None:
    """Synthesize a `kind` dataset for any group that lacks one (v3 schema).

    Pre-v3 datasets only ever held signal (label 1) or noise (label 0) samples —
    no glitches — so ``kind == label`` is the exact backfill. This covers a v2
    ``dataset_background.h5`` reused unchanged in a v3 merge (background → all 0)
    and any pre-v3 ``test_real`` (→ all 1). Groups that already carry `kind`
    (a v3 signals file) are left untouched.
    """
    for name in f_out:
        grp = f_out[name]
        if "kind" in grp:
            continue
        label = np.asarray(grp["label"], dtype=np.int8)
        grp.create_dataset("kind", data=label)
        print(f"  backfilled kind for group {name!r} (kind = label, n={label.size})")


def merge(signals: Path, background: Path, output: Path) -> None:
    with h5py.File(signals, "r") as f_sig, h5py.File(background, "r") as f_bg:
        seed_sig = int(f_sig.attrs.get("seed", -1))
        seed_bg = int(f_bg.attrs.get("seed", -1))
        if seed_sig != seed_bg:
            raise RuntimeError(
                f"seed mismatch: signals={seed_sig} vs background={seed_bg}; "
                "the segment pools are not coherent"
            )

        sig_groups = set(f_sig.keys())
        bg_groups = set(f_bg.keys())
        unexpected_in_sig = sig_groups - SIGNAL_GROUPS
        unexpected_in_bg = bg_groups - BACKGROUND_GROUPS
        if unexpected_in_sig:
            raise RuntimeError(f"signals file has unexpected groups: {unexpected_in_sig}")
        if unexpected_in_bg:
            raise RuntimeError(f"background file has unexpected groups: {unexpected_in_bg}")
        overlap = sig_groups & bg_groups
        if overlap:
            raise RuntimeError(f"groups overlap between files: {overlap}")

        output.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output, "w") as f_out:
            for k, v in f_sig.attrs.items():
                f_out.attrs[k] = v
            for grp in sig_groups:
                f_sig.copy(grp, f_out)
            for grp in bg_groups:
                f_bg.copy(grp, f_out)
            # v3: every group must carry a `kind` dataset. A v3 signals file
            # already has it; a reused v2 background file does not — backfill it.
            _backfill_kind(f_out)

    print(f"merged {sorted(sig_groups)} + {sorted(bg_groups)} → {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signals", type=Path, required=True)
    parser.add_argument("--background", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    merge(args.signals, args.background, args.output)


if __name__ == "__main__":
    main()
