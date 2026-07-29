"""Qiu-2s binary CNN — decision 004.2 (v1) + decision 010 (v2 multi-detector).

Adapted from Qiu et al. 2023 (4-class NSBH detector) to the binary 2 s scope of this TFG.
Window 8192 samples @ 4096 Hz; output is a single logit fed to ``BCEWithLogitsLoss``.
v2 (decision 010) feeds (B, n_detectors, 8192); the first Conv1d takes
``in_channels=n_detectors`` and the convolution mixes both channels — the
network learns the H1+L1 coincidence prior from training data, no explicit
coincidence filter (decision 010 Q2).

Total parameters with the v1 single-channel filters were ~1.39 M; with v2
in_channels=2 it grows to ~1.39 M + ~512 (negligible — just the first-layer
weights gain one extra channel).
"""
from __future__ import annotations

import torch
from torch import nn

from tfg_gw.config import N_DETECTORS

CONV_FILTERS: tuple[int, ...] = (32, 64, 128, 256)
CONV_KERNELS: tuple[int, ...] = (16, 8, 8, 8)
POOL_SIZE: int = 4
FC_HIDDEN: int = 128
DEFAULT_DROPOUT: float = 0.3


class QiuBinary2s(nn.Module):
    """4×(Conv1D+BN+ReLU+MaxPool) feature stack + 2 FC head, single-logit output."""

    def __init__(
        self,
        input_length: int = 8192,
        dropout: float = DEFAULT_DROPOUT,
        in_channels: int = N_DETECTORS,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_in_channels = in_channels
        current_length = input_length
        for out_channels, kernel in zip(CONV_FILTERS, CONV_KERNELS):
            layers += [
                nn.Conv1d(current_in_channels, out_channels, kernel_size=kernel, padding="same"),
                nn.BatchNorm1d(out_channels),
                nn.ReLU(inplace=True),
                nn.MaxPool1d(POOL_SIZE),
            ]
            current_in_channels = out_channels
            current_length = current_length // POOL_SIZE

        if current_length <= 0:
            raise ValueError(
                f"input_length={input_length} too short for 4 MaxPool({POOL_SIZE}) stages"
            )

        self.in_channels = in_channels
        self.features = nn.Sequential(*layers)
        flat_dim = current_length * CONV_FILTERS[-1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(flat_dim, FC_HIDDEN),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(FC_HIDDEN, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Accept 2-D (B, T) when in_channels == 1 (v1 compat); else expect 3-D.
        if x.dim() == 2:
            x = x.unsqueeze(1)
        logits = self.classifier(self.features(x))
        return logits.squeeze(-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
