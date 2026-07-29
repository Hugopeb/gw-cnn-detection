"""CNN training loop — decisions 004 (architecture + hyperparams) and 006 (infra).

Usage
-----
    python -m tfg_gw.train --dataset data/dataset.h5 --run-name tfg_v1

The loop trains ``QiuBinary2s`` with AdamW + CosineAnnealingWarmRestarts, mixed precision
on CUDA, gradient clipping, and TensorBoard logging. Two checkpoints are kept per run
(``best_val_auc.pt`` and ``last.pt``). Early stopping monitors val-AUC.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from tfg_gw.config import DEFAULT_SEED, REPO_ROOT, SAMPLES_PER_WINDOW
from tfg_gw.model import QiuBinary2s, count_parameters
from tfg_gw.torch_dataset import StrainHDF5Dataset

log = logging.getLogger(__name__)

RUNS_DIR = REPO_ROOT / "runs"


# ────────────────────────────────────────────────────────────────────────────
# Config
# ────────────────────────────────────────────────────────────────────────────


@dataclass
class TrainConfig:
    dataset_path: str
    run_name: str = "tfg_v1"
    epochs: int = 50
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-4
    cosine_t0: int = 10
    cosine_tmult: int = 2
    early_stopping_patience: int = 7
    grad_clip: float = 1.0
    dropout: float = 0.3
    time_reversal_prob: float = 0.5
    num_workers: int = 4
    seed: int = DEFAULT_SEED
    deterministic: bool = True
    mixed_precision: bool = True
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    histogram_every_n_epochs: int = 5


# ────────────────────────────────────────────────────────────────────────────
# Helpers
# ────────────────────────────────────────────────────────────────────────────


def setup_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def make_run_dir(run_name: str) -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = RUNS_DIR / f"{timestamp}_{run_name}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def recall_at_fpr(labels: np.ndarray, scores: np.ndarray, target_fpr: float = 0.01) -> float:
    """True-positive rate at a fixed false-positive rate (no sklearn ROC roundtrip)."""
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    threshold = float(np.quantile(neg, 1.0 - target_fpr))
    return float((pos >= threshold).mean())


# ────────────────────────────────────────────────────────────────────────────
# Eval pass
# ────────────────────────────────────────────────────────────────────────────


def evaluate_split(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: torch.nn.Module,
) -> tuple[float, float, float]:
    """Return ``(mean_loss, AUC, recall@FPR=1%)`` over the loader."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    losses: list[float] = []
    with torch.no_grad():
        for strain, label in loader:
            strain = strain.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            logits = model(strain)
            losses.append(loss_fn(logits, label).item())
            all_logits.append(logits.detach().cpu())
            all_labels.append(label.detach().cpu())
    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()
    mean_loss = float(np.mean(losses))
    auc = float(roc_auc_score(labels, logits))
    recall = recall_at_fpr(labels, logits, target_fpr=0.01)
    return mean_loss, auc, recall


# ────────────────────────────────────────────────────────────────────────────
# Train loop
# ────────────────────────────────────────────────────────────────────────────


def _save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    val_auc: float,
    config_dump: dict,
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "val_auc": val_auc,
            "config": config_dump,
        },
        path,
    )


def train(cfg: TrainConfig) -> Path:
    setup_seed(cfg.seed, cfg.deterministic)
    device = resolve_device(cfg.device)
    use_amp = cfg.mixed_precision and device.type == "cuda"
    log.info("device=%s amp=%s seed=%d", device, use_amp, cfg.seed)

    train_set = StrainHDF5Dataset(
        cfg.dataset_path, "train", time_reversal_prob=cfg.time_reversal_prob,
    )
    val_set = StrainHDF5Dataset(cfg.dataset_path, "val")
    log.info("train=%d val=%d", len(train_set), len(val_set))

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin, drop_last=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin,
    )

    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW, dropout=cfg.dropout).to(device)
    n_params = count_parameters(model)
    log.info("model params=%d (~%.2fM)", n_params, n_params / 1e6)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=cfg.cosine_t0, T_mult=cfg.cosine_tmult,
    )
    loss_fn = torch.nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    run_dir = make_run_dir(cfg.run_name)
    writer = SummaryWriter(str(run_dir))
    config_dump = {**asdict(cfg), "git_sha": git_sha(), "n_params": n_params}
    (run_dir / "config.json").write_text(json.dumps(config_dump, indent=2))
    log.info("run_dir=%s", run_dir)

    best_auc = -1.0
    epochs_without_improve = 0
    for epoch in range(cfg.epochs):
        model.train()
        running_loss = 0.0
        n_seen = 0
        grad_norm_total = 0.0
        for strain, label in tqdm(train_loader, desc=f"epoch {epoch + 1}/{cfg.epochs}"):
            strain = strain.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                logits = model(strain)
                loss = loss_fn(logits, label)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * strain.size(0)
            n_seen += strain.size(0)
            grad_norm_total += float(grad_norm)
        scheduler.step()
        train_loss = running_loss / max(n_seen, 1)
        grad_norm_mean = grad_norm_total / max(len(train_loader), 1)

        val_loss, val_auc, val_recall = evaluate_split(model, val_loader, device, loss_fn)
        lr_now = optimizer.param_groups[0]["lr"]

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/auc", val_auc, epoch)
        writer.add_scalar("val/recall_at_fpr1pct", val_recall, epoch)
        writer.add_scalar("optim/lr", lr_now, epoch)
        writer.add_scalar("optim/grad_norm_mean", grad_norm_mean, epoch)

        if cfg.histogram_every_n_epochs > 0 and (epoch + 1) % cfg.histogram_every_n_epochs == 0:
            for name, param in model.named_parameters():
                writer.add_histogram(f"weights/{name}", param.detach().cpu(), epoch)

        log.info(
            "epoch=%d train_loss=%.4f val_loss=%.4f val_auc=%.4f val_recall@1%%=%.4f lr=%.2e",
            epoch + 1, train_loss, val_loss, val_auc, val_recall, lr_now,
        )

        _save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, val_auc, config_dump)
        if val_auc > best_auc:
            best_auc = val_auc
            epochs_without_improve = 0
            _save_checkpoint(
                run_dir / "best_val_auc.pt",
                model, optimizer, scheduler, epoch, val_auc, config_dump,
            )
            log.info("new best val_auc=%.4f → saved best_val_auc.pt", val_auc)
        else:
            epochs_without_improve += 1
            if epochs_without_improve >= cfg.early_stopping_patience:
                log.info(
                    "early stopping at epoch %d (no improvement in %d epochs, best=%.4f)",
                    epoch + 1, cfg.early_stopping_patience, best_auc,
                )
                break

    writer.close()
    log.info("training complete. best val_auc=%.4f at %s", best_auc, run_dir / "best_val_auc.pt")
    return run_dir


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────


def parse_args() -> TrainConfig:
    p = argparse.ArgumentParser(description="Train Qiu-2s binary CNN (decision 004).")
    p.add_argument("--dataset", required=True, help="Path to dataset.h5 from build_dataset.py")
    p.add_argument("--run-name", default="tfg_v1")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--time-reversal-prob", type=float, default=0.5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--no-amp", action="store_true", help="Disable mixed precision")
    p.add_argument("--no-deterministic", action="store_true")
    args = p.parse_args()
    return TrainConfig(
        dataset_path=args.dataset,
        run_name=args.run_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        dropout=args.dropout,
        time_reversal_prob=args.time_reversal_prob,
        num_workers=args.num_workers,
        seed=args.seed,
        device=args.device,
        mixed_precision=not args.no_amp,
        deterministic=not args.no_deterministic,
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = parse_args()
    train(cfg)


if __name__ == "__main__":
    main()
