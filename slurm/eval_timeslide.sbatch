#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# CESGA Slurm template — time-slide background evaluation
#
# Estimates the background with K channel-reassignment time-slides
# (H1[i] paired with L1[(i+k)%N]) instead of the aligned background, to collapse
# the GPD tail extrapolation and stabilise the FAR=12/yr operating point across
# seeds (see wiki/concepts/false_alarm_rate.md, decision 013).
#
# At K=150 over a 90 K-window background this is ~13.5 M forward passes — heavier
# than a normal eval, hence the longer wall-clock. The two channel arrays (~6 GB
# at N=90 K) are uploaded to the GPU once; pairs are generated on the fly.
#
# Usage:
#   DATASET=$LUSTRE/tfg_gw_data_v3/dataset.h5 \
#   OUT_DIR=$LUSTRE/TFG/reports/eval_v3_timeslide \
#   sbatch scripts/slurm/eval_timeslide.sbatch \
#       --checkpoint runs/20260518_202059_t4_v3_full/best_val_auc.pt \
#       --skip-online-events
#
#   # Override the number of slides (default 150):
#   K=50 DATASET=... OUT_DIR=... sbatch scripts/slurm/eval_timeslide.sbatch --checkpoint <CKPT>
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=tfg_eval_ts
#SBATCH --partition=viz              # T4 partition has idle nodes → no A100 queue wait
#SBATCH --qos=viz
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:t4:1
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

# ─── Environment ─────────────────────────────────────────────────────────────
module purge
module load python/3.10.8
module load cuda/12.1.1
module load cudnn/9.1.1.17-CUDA-12.2.0

REPO_ROOT="${REPO_ROOT:-$LUSTRE/TFG}"
VENV="${VENV:-$REPO_ROOT/.venv}"
export TFG_DATA_DIR="${TFG_DATA_DIR:-$LUSTRE/tfg_gw_data}"
DATASET="${DATASET:-$TFG_DATA_DIR/dataset.h5}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/reports/eval_timeslide}"
K="${K:-150}"                              # number of time-slides

# ─── $HOME quota guard (astropy/gwpy cache → $LUSTRE) ────────────────────────
for d in .astropy .local; do
  src="$HOME/$d"; tgt="$LUSTRE/$d"
  if [ ! -L "$src" ]; then
    [ -d "$src" ] && mv "$src" "$tgt" || mkdir -p "$tgt"
    ln -s "$tgt" "$src"
  fi
done
export XDG_CACHE_HOME="$LUSTRE/.cache"
mkdir -p "$XDG_CACHE_HOME"

# shellcheck source=/dev/null
source "$VENV/bin/activate"

# ─── Run info ────────────────────────────────────────────────────────────────
cd "$REPO_ROOT"
echo "[$(date -Iseconds)] host=$(hostname) job=$SLURM_JOB_ID"
echo "  REPO_ROOT=$REPO_ROOT"
echo "  DATASET=$DATASET"
echo "  OUT_DIR=$OUT_DIR"
echo "  K (time-slides)=$K"
echo "  git SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
python --version
python -c "import torch; print(f'  torch {torch.__version__} cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo

# ─── Dataset validation ──────────────────────────────────────────────────────
test -f "$DATASET" || { echo "ERROR: dataset not found at $DATASET"; exit 2; }
ds_size_bytes=$(stat -c %s "$DATASET")
min_size_bytes=$((100 * 1024 * 1024))
if [ "$ds_size_bytes" -lt "$min_size_bytes" ]; then
    echo "ERROR: $DATASET is only $ds_size_bytes bytes — looks like a smoke. Refuse to run on partial data."
    exit 2
fi
python -c "
import sys, h5py
with h5py.File('$DATASET', 'r') as f:
    version = f.attrs.get('dataset_version', '?')
    groups = sorted(f.keys())
    sizes = {g: int(f[g]['strain'].shape[0]) for g in groups}
    print(f'  dataset version={version} groups={groups} sizes={sizes}')
    required = {'test_synthetic', 'background'}
    missing = required - set(groups)
    if missing:
        print(f'ERROR: missing splits {sorted(missing)}', file=sys.stderr); sys.exit(3)
" || exit $?
echo

# ─── Execute ─────────────────────────────────────────────────────────────────
exec python -m tfg_gw.evaluate \
    --dataset "$DATASET" \
    --out-dir "$OUT_DIR" \
    --device cuda \
    --num-workers 4 \
    --bg-time-slides "$K" \
    "$@"
