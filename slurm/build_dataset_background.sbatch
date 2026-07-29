#!/bin/bash
# ─────────────────────────────────────────────────────────────────────────────
# CESGA Slurm template — background-only dataset generation.
#
# Generates the 90 K background samples (50 h FAR estimation per decision 005)
# into dataset_background.h5. Runs in parallel with build_dataset_signals.sbatch;
# their pools are reserved disjoint deterministically given the seed.
#
# Wall-clock estimate: ~75-80 h for 90 K samples × ~3 s/sample.
# Output: $TFG_DATA_DIR/dataset_background.h5
# Merge with signals later via tools/merge_datasets.py.
# ─────────────────────────────────────────────────────────────────────────────

#SBATCH --job-name=tfg_background
#SBATCH --partition=long                   # 7-day max wall-clock
#SBATCH --time=4-00:00:00                  # 96 h: ample headroom over 75-80 h estimate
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
echo "[$(date -Iseconds)] host=$(hostname) job=$SLURM_JOB_ID mode=background"
echo "  REPO_ROOT=$REPO_ROOT"
echo "  TFG_DATA_DIR=$TFG_DATA_DIR"
echo "  git SHA=$(git rev-parse HEAD 2>/dev/null || echo unknown)"
python --version
echo

exec python scripts/build_dataset.py \
    --log-level INFO \
    --only background \
    "$@"
