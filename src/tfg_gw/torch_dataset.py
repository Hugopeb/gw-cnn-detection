"""PyTorch ``Dataset`` wrappers around the HDF5 produced by ``build_dataset.py``.

The strain array of one split is loaded fully into RAM (v2 train: 50K × 2 × 8192 × float32
≈ 3.2 GB; full dataset ~9.9 GB) so random access during training is bounded only by host
memory bandwidth.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


class StrainHDF5Dataset(Dataset):
    """Loads one split from the dataset HDF5 and exposes ``(strain, label)`` pairs.

    Parameters
    ----------
    hdf5_path : path
        File produced by ``build_dataset.py``.
    split : str
        Group name inside the HDF5 — ``train``, ``val``, ``test_synthetic``, ``background``,
        ``test_real``.
    time_reversal_prob : float, default 0.0
        Per-sample probability of reversing the strain along the time axis. Decision 004.4
        sets this to 0.5 for the train split only; other splits leave it at 0.
    """

    def __init__(
        self,
        hdf5_path: str | Path,
        split: str,
        *,
        time_reversal_prob: float = 0.0,
    ) -> None:
        with h5py.File(hdf5_path, "r") as f:
            grp = f[split]
            self.strain = np.asarray(grp["strain"], dtype=np.float32)
            self.label = np.asarray(grp["label"], dtype=np.float32)
        if self.strain.shape[0] != self.label.shape[0]:
            raise ValueError(
                f"strain/label length mismatch in {split}: "
                f"{self.strain.shape[0]} vs {self.label.shape[0]}"
            )
        prob = float(time_reversal_prob)
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"time_reversal_prob must be in [0, 1], got {prob}")
        self.time_reversal_prob = prob

    def __len__(self) -> int:
        return len(self.label)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.strain[idx]
        if self.time_reversal_prob > 0.0 and torch.rand(1).item() < self.time_reversal_prob:
            # v2 (N, n_det, T): reverse along the time axis (last). v1 (N, T): same.
            # Reversing all detectors with a single flip preserves H1+L1 phase
            # coherence (decision 010 Q3).
            x = np.ascontiguousarray(x[..., ::-1])
        # .clone() so the returned tensor owns its memory: torch.from_numpy aliases
        # self.strain on the non-reversed path, and an in-place op downstream would
        # otherwise corrupt the split for every later epoch.
        return torch.from_numpy(x).clone(), torch.tensor(self.label[idx], dtype=torch.float32)
