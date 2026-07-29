#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# CESGA Slurm template — CNN training on T4 (viz partition)
#
# Backup path para validar convergencia del pipeline cuando los A100 (job
# 6691099 PENDING desde 2026-04-29 con +60 h de resbalo) están saturados.
# Tesla T4 ≈ 2.5–3× más lento que A100 → 50 epochs no caben en wall 8 h.
# Pensado para corridas reducidas (≤25 epochs) que demuestren que loss/AUC
# bajan/suben en la dirección correcta. Para training final, usar train.sbatch.
#
# Usage:
#   sbatch scripts/slurm/train_t4.sbatch --epochs 25 --run-name t4_pipeline_check
#   sbatch scripts/slurm/train_t4.sbatch --epochs 30 --batch-size 128 --seed 42
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=tfg_train_t4
#SBATCH --partition=viz                    # 8h max wall; t4-[3-6,8-10] (7 nodos × 2 T4)
#SBATCH --qos=viz                          # required by viz partition
#SBATCH --time=07:30:00                    # 30 min margen sobre wall máximo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16                 # viz no impone 32/GPU como A100
#SBATCH --mem=64G
#SBATCH --gres=gpu:t4:1                    # 1× Tesla T4 (16 GB HBM, Turing)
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

# ─── $HOME quota guard (idempotent, see 006.9) ───────────────────────────────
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
echo "  git SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
python --version
python -c "import torch; print(f'  torch {torch.__version__} cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo

# ─── Dataset validation (matches train.sbatch) ───────────────────────────────
test -f "$DATASET" || { echo "ERROR: dataset not found at $DATASET"; exit 2; }
ds_size_bytes=$(stat -c %s "$DATASET")
# MIN_DATASET_MB is a guard against accidentally training on a smoke dataset (default
# 100 MB). The midi gate (6745648 fix verification) deliberately uses ~30 MB; export
# MIN_DATASET_MB=10 in the sbatch submission env to skip this guard.
min_size_bytes=$(( ${MIN_DATASET_MB:-100} * 1024 * 1024 ))
if [ "$ds_size_bytes" -lt "$min_size_bytes" ]; then
    echo "ERROR: $DATASET is only $ds_size_bytes bytes — below MIN_DATASET_MB=${MIN_DATASET_MB:-100}. Refuse to burn T4 wall."
    exit 2
fi
python -c "
import sys, h5py
with h5py.File('$DATASET', 'r') as f:
    version = f.attrs.get('dataset_version', '?')
    groups = sorted(f.keys())
    sizes = {g: int(f[g]['strain'].shape[0]) for g in groups}
    print(f'  dataset version={version} groups={groups} sizes={sizes}')
    required = {'train', 'val', 'test_synthetic', 'background'}
    missing = required - set(groups)
    if missing:
        print(f'ERROR: missing splits {sorted(missing)}', file=sys.stderr); sys.exit(3)
" || exit $?
echo

# ─── Execute ─────────────────────────────────────────────────────────────────
exec python -m tfg_gw.train \
    --dataset "$DATASET" \
    --device cuda \
    --num-workers 8 \
    "$@"
