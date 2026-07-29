#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# CESGA Slurm template — signals-only dataset generation.
#
# Generates train + val + test_synthetic into dataset_signals.h5. Background is
# launched as a separate job (build_dataset_background.sbatch) because the two
# pools are disjoint by construction (decision 005) and a single 48 h wall is
# insufficient for the combined ~155 K samples (see cesga_state.md
# 2026-04-27 incident).
#
# Wall-clock estimate: ~25-30 h for 65 K signals at empirical 1167 sps/h.
# Output: $TFG_DATA_DIR/dataset_signals.h5
# Merge with background later via tools/merge_datasets.py.
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=tfg_signals
#SBATCH --partition=medium                 # 3-day max wall-clock
#SBATCH --time=3-00:00:00                  # 72 h: ample headroom over 25-30 h estimate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=%x_%j.out
#SBATCH --error=%x_%j.err

set -euo pipefail

module purge
module load python/3.10.8

REPO_ROOT="${REPO_ROOT:-$LUSTRE/TFG}"
VENV="${VENV:-$REPO_ROOT/.venv}"
export TFG_DATA_DIR="${TFG_DATA_DIR:-$LUSTRE/tfg_gw_data}"
mkdir -p "$TFG_DATA_DIR"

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
echo "[$(date -Iseconds)] host=$(hostname) job=$SLURM_JOB_ID mode=signals"
echo "  REPO_ROOT=$REPO_ROOT"
echo "  TFG_DATA_DIR=$TFG_DATA_DIR"
echo "  git SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
python --version
echo

exec python scripts/build_dataset.py \
    --log-level INFO \
    --only signals \
    "$@"
