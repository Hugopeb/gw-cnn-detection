"""Detect GW150914 with the trained CNN, straight from public LIGO data.

Downloads 64 s of H1 and L1 strain around the event from GWOSC, applies the same
conditioning the network saw during training (whiten with the segment's own Welch
PSD, then bandpass 30-512 Hz), slides a 2 s window across the merger and scores
every position.

    python demo.py

Writes demo_gw150914.png and prints the peak logit next to the detection
threshold. No GPU needed; the whole thing runs on CPU in a couple of minutes,
most of it spent downloading.
"""
from __future__ import annotations

import numpy as np
import torch

from tfg_gw import preprocessing, strain
from tfg_gw.catalog import GWTC1_EVENTS
from tfg_gw.config import DETECTORS, SAMPLE_RATE, SAMPLES_PER_WINDOW
from tfg_gw.model import QiuBinary2s

CHECKPOINT = "checkpoint/best_val_auc.pt"

# Detection threshold at a false-alarm rate of 12/year, calibrated on a
# time-slide background (K = 150). See README, "Results".
Z_STAR = 6.844

HALF_WINDOW_S = 32.0   # how much strain to download either side of the merger
SEARCH_HALF_S = 2.0    # the published sweep: window starts within +/- 2 s of the merger
STRIDE_S = 0.1
WINDOW_S = SAMPLES_PER_WINDOW / SAMPLE_RATE

# The published sweep clips the left-hand peak, so extend it by EXTRA_STEPS_BACK
# strides. Same stride and alignment, so the published grid is a subset and the peak
# logit is unchanged (verified: identical over sweeps out to [-3 s, +5 s]).
EXTRA_STEPS_BACK = 20
EXTRA_STEPS_FWD = 0


def load_model(path: str = CHECKPOINT) -> QiuBinary2s:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = QiuBinary2s(input_length=SAMPLES_PER_WINDOW)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    epoch, auc = ckpt.get("epoch", "?"), ckpt.get("val_auc", float("nan"))
    print(f"checkpoint: epoch {epoch}, val_auc {auc:.4f}")
    return model


def conditioned_strain(gps: float) -> np.ndarray:
    """Fetch and condition both detectors -> (n_detectors, n_samples)."""
    channels = []
    for det in DETECTORS:
        print(f"  fetching {det} from GWOSC ...", flush=True)
        ts = strain.fetch_strain(gps - HALF_WINDOW_S, gps + HALF_WINDOW_S, detector=det)
        arr = np.asarray(ts.value, dtype=np.float64)
        psd = preprocessing.estimate_psd(arr, target_length=SAMPLES_PER_WINDOW)
        channels.append(preprocessing.condition(arr, psd))
    return np.stack(channels, axis=0)


def slide(model: QiuBinary2s, data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Score a 2 s window at every stride step.

    The grid is the published one, extended sideways: same stride, same alignment, so
    the peak logit reproduces the value in results/summary_zerolag.json. Returns
    (window_centre_s, logits), the centre of each window measured from the catalogue
    merger time.
    """
    stride = int(STRIDE_S * SAMPLE_RATE)
    n_steps = int(2 * SEARCH_HALF_S / STRIDE_S) + 1 + EXTRA_STEPS_BACK + EXTRA_STEPS_FWD
    first = int(SAMPLE_RATE * (HALF_WINDOW_S - SEARCH_HALF_S)) - EXTRA_STEPS_BACK * stride
    starts = first + np.arange(n_steps) * stride

    batch = np.stack(
        [data[:, s : s + SAMPLES_PER_WINDOW] for s in starts]
    ).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(batch)).numpy()

    centres = starts / SAMPLE_RATE - HALF_WINDOW_S + WINDOW_S / 2.0
    return centres, logits


def plot(data: np.ndarray, centres: np.ndarray, logits: np.ndarray, out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mid = int(SAMPLE_RATE * HALF_WINDOW_S)
    span = int(SAMPLE_RATE * 0.4)
    t = np.arange(-span, span) / SAMPLE_RATE

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), height_ratios=[1.1, 1])

    for i, det in enumerate(DETECTORS):
        axes[0].plot(t, data[i, mid - span : mid + span], lw=0.8, label=det)
    axes[0].set_ylabel("whitened strain")
    axes[0].set_title("GW150914 — conditioned strain (30-512 Hz)")
    axes[0].legend(loc="upper left")
    axes[0].margins(x=0)

    axes[1].plot(centres, logits, lw=1.4, color="#333")
    axes[1].axhline(Z_STAR, ls="--", color="crimson", label=rf"threshold $z_*$ = {Z_STAR}")
    axes[1].axvline(0.0, ls=":", color="gray", label="catalogue merger time")
    axes[1].set_xlabel("centre of the 2 s window, relative to merger (s)")
    axes[1].set_ylabel("network output (logit)")
    axes[1].legend(loc="upper left")
    axes[1].margins(x=0)

    fig.tight_layout()
    fig.savefig(out, dpi=140)
    print(f"figure: {out}")


def main() -> None:
    event = next(e for e in GWTC1_EVENTS if e.name == "GW150914")
    print(f"{event.name}  GPS {event.gps}  m1={event.m1} m2={event.m2} Mo")

    model = load_model()
    data = conditioned_strain(event.gps)
    centres, logits = slide(model, data)

    best = int(np.argmax(logits))
    peak, centre = float(logits[best]), float(centres[best])
    verdict = "DETECTED" if peak > Z_STAR else "below threshold"

    print(f"\npeak logit       {peak:.2f}")
    print(f"threshold z*     {Z_STAR:.3f}")
    print(f"verdict          {verdict}  ({peak / Z_STAR:.1f}x the threshold)")
    print(f"best window      centred {centre:+.2f} s from the catalogue merger")
    print(f"windows over z*  {int((logits > Z_STAR).sum())} of {logits.size}")

    plot(data, centres, logits, "demo_gw150914.png")


if __name__ == "__main__":
    main()
