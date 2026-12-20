#!/bin/bash
#SBATCH --job-name=racipe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --time=08:00:00
#SBATCH --output=logs/validation/racipe_%j.out
# RACIPE biological validation on Krumsiek 2011 (myeloid, 8->3) and Shin 2025 (colorectal switch, 3->2->7).
# Builds certified RACIPE Hill ODE ensembles (all/ and attractor-matched/) and scores checkpoints at R = 0, 15.
#
# Usage:
#   bash jobs/racipe.sh                 # Unified 3-seed ensemble (release/unified_seed{0,1,2}.pt, root-only)
#   MODE=baseline bash jobs/racipe.sh   # Baseline Root+Forced 3-seed ensemble
#   NO_CUDA=1 SCORE_WORKERS=8 bash jobs/racipe.sh

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO"
if command -v module > /dev/null 2>&1; then module load anaconda > /dev/null 2>&1 || true; fi
if command -v conda > /dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-pseudo}"
fi
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1

MODE=${MODE:-unified}
MODELS=${MODELS:-2000}
SEED=${SEED:-0}
OUT=${OUT:-$REPO/work/validation/racipe}
SCORES=${SCORES:-$REPO/logs/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
SCORE_WORKERS=${SCORE_WORKERS:-1}
CUDA_FLAG=()
[ -n "${NO_CUDA:-}" ] && CUDA_FLAG=(--no_cuda)
stage() { echo "[$(date '+%F %T')] $*"; }

if [ -n "${ROOT_CKPTS:-}" ]; then
  read -r -a ROOT_ARGS <<< "$ROOT_CKPTS"
  if [ -n "${FORCED_CKPTS:-}" ]; then
    read -r -a FORCED_ARGS <<< "$FORCED_CKPTS"
  else
    FORCED_ARGS=(none)
  fi
  TAG=${TAG:-custom}
elif [ "$MODE" = "baseline" ]; then
  ROOT_ARGS=("$RELEASE"/root_seed{0,1,2}.pt)
  FORCED_ARGS=("$RELEASE"/forced_seed{0,1,2}.pt)
  TAG=${TAG:-baseline}
else
  ROOT_ARGS=("$RELEASE"/unified_seed{0,1,2}.pt)
  FORCED_ARGS=(none)
  TAG=${TAG:-unified}
fi

for f in "${ROOT_ARGS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
if [ "${FORCED_ARGS[0]}" != "none" ]; then
  for f in "${FORCED_ARGS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
fi
mkdir -p "$OUT" "$SCORES"

stage "structure -> $SCORES/structure.txt"
python validation/scripts/racipe.py structure > "$SCORES/structure.txt"

stage "build: $MODELS RACIPE models per network, seed $SEED -> $OUT"
python validation/scripts/racipe.py build --models "$MODELS" --seed "$SEED" --out_dir "$OUT" ${CUDA_FLAG[@]+"${CUDA_FLAG[@]}"}

for subset in all matched; do
  [ -d "$OUT/$subset" ] || { stage "no $subset models"; continue; }
  for R in 0 15; do
    dest=$SCORES/${TAG}_${subset}_r$R
    [ -f "$dest/summary.json" ] && continue
    stage "score $TAG ($subset, R = $R) -> $dest"
    python validation/scripts/validate.py score --data_dir "$OUT/$subset" \
        --root "${ROOT_ARGS[@]}" --forced "${FORCED_ARGS[@]}" \
        --refine_steps "$R" --out_dir "$dest" --table_cache_dir "$OUT/_tables_${subset}" \
        --workers "$SCORE_WORKERS" ${CUDA_FLAG[@]+"${CUDA_FLAG[@]}"}
  done
done
stage "finished: reports in $OUT/*_report.json, scores in $SCORES/"
