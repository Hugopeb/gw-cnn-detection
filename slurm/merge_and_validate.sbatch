#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# CESGA Slurm template — merge signals + background and validate full dataset.
#
# Runs after build_dataset_signals.sbatch and build_dataset_background.sbatch
# both COMPLETED. Performs:
#   1. tools/merge_datasets.py: dataset_signals.h5 + dataset_background.h5
#      → dataset.h5 (HDF5 group-level copy, no payload re-encoding).
#   2. tools/sanity_check_full.py: the 11 v1.1 checks (01-07 + 09-11) over
#      the merged dataset; writes report.json + report.md + figures/.
#
# CPU-only, I/O bound by h5py copy + numpy reads. Outputs land in
# $TFG_DATA_DIR/dataset.h5 and $TFG_DATA_DIR/sanity_${SLURM_JOB_ID}/.
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=tfg_merge_validate
#SBATCH --partition=short                  # 12 h max wall-clock; we expect <1 h
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

module purge
module load python/3.10.8

REPO_ROOT="${REPO_ROOT:-$LUSTRE/TFG}"
VENV="${VENV:-$REPO_ROOT/.venv}"
export TFG_DATA_DIR="${TFG_DATA_DIR:-$LUSTRE/tfg_gw_data}"

# $HOME quota guard (decision 006 §006.9): redirect astropy/local caches to $LUSTRE.
for d in .astropy .local; do
  src="$HOME/$d"; tgt="$LUSTRE/$d"
  if [ ! -L "$src" ]; then
    [ -d "$src" ] && mv "$src" "$tgt" || mkdir -p "$tgt"
    ln -s "$tgt" "$src"
  fi
done
export XDG_CACHE_HOME="$LUSTRE/.cache"
mkdir -p "$XDG_CACHE_HOME"

source "$VENV/bin/activate"

cd "$REPO_ROOT"
echo "[$(date -Iseconds)] host=$(hostname) job=$SLURM_JOB_ID mode=merge_validate"
echo "  REPO_ROOT=$REPO_ROOT"
echo "  TFG_DATA_DIR=$TFG_DATA_DIR"
echo "  git SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
python --version
echo

SIGNALS="${SIGNALS:-$TFG_DATA_DIR/dataset_signals.h5}"
BACKGROUND="${BACKGROUND:-$TFG_DATA_DIR/dataset_background.h5}"
OUTPUT="${OUTPUT:-$TFG_DATA_DIR/dataset.h5}"
SANITY_DIR="${SANITY_DIR:-$TFG_DATA_DIR/sanity_${SLURM_JOB_ID}}"

echo "=== Step 1/2: merge ==="
python tools/merge_datasets.py \
    --signals "$SIGNALS" \
    --background "$BACKGROUND" \
    --output "$OUTPUT"
echo "merge OK; output size: $(ls -lh "$OUTPUT" | awk '{print $5}')"
echo

echo "=== Step 2/2: sanity_check_full ==="
mkdir -p "$SANITY_DIR"
python tools/sanity_check_full.py \
    --dataset "$OUTPUT" \
    --output-dir "$SANITY_DIR"
echo
echo "sanity report at: $SANITY_DIR"
ls -lh "$SANITY_DIR"
