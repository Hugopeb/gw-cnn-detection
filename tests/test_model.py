"""Smoke tests for QiuBinary2s — forward, backward, output shape, parameter count."""
from __future__ import annotations

import torch

from tfg_gw.config import N_DETECTORS, SAMPLES_PER_WINDOW
from tfg_gw.model import QiuBinary2s, count_parameters


def test_forward_shape_v2_default_two_channels():
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW)
    x = torch.randn(4, N_DETECTORS, SAMPLES_PER_WINDOW)
    y = model(x)
    assert y.shape == (4,)
    assert y.dtype == torch.float32


def test_forward_shape_v1_single_channel_back_compat():
    """in_channels=1 keeps v1 single-detector input working."""
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW, in_channels=1)
    x = torch.randn(4, 1, SAMPLES_PER_WINDOW)
    y = model(x)
    assert y.shape == (4,)


def test_forward_shape_without_channel_dim():
    """A 2-D input is still accepted by unsqueezing — only meaningful for in_channels=1."""
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW, in_channels=1)
    x = torch.randn(4, SAMPLES_PER_WINDOW)
    y = model(x)
    assert y.shape == (4,)


def test_param_count_within_expected_range():
    """Architectural drift detector. v1 in_channels=1 was ~1.39 M; v2 in_channels=2
    adds a handful of weights to the first Conv1d. Pin a reasonable band so any
    accidental change in CONV_FILTERS or FC_HIDDEN trips it."""
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW)
    n = count_parameters(model)
    assert 1_000_000 < n < 2_500_000, f"unexpected parameter count: {n}"


def test_backward_pass_runs_with_bce_logits():
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    x = torch.randn(2, N_DETECTORS, SAMPLES_PER_WINDOW)
    y_true = torch.tensor([1.0, 0.0])
    logits = model(x)
    loss = loss_fn(logits, y_true)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_features_reduce_length_by_pool_factor_4():
    """Each MaxPool(4) divides the time axis by 4; after 4 stages we expect L/256."""
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW)
    x = torch.randn(1, N_DETECTORS, SAMPLES_PER_WINDOW)
    feat = model.features(x)
    assert feat.shape == (1, 256, SAMPLES_PER_WINDOW // 256)
