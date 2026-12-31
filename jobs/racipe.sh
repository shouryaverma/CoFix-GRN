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
#   bash jobs/racipe.sh                      # Ours (Full: + L_inf & Rel-ODE) 3-seed ensemble
#   MODE=ours_uniform bash jobs/racipe.sh    # Ours (Uniform, n<=6) 3-seed ensemble
#   NO_CUDA=1 SCORE_WORKERS=8 bash jobs/racipe.sh

set -euo pipefail
REPO=${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}
cd "$REPO"
if command -v module > /dev/null 2>&1; then module load anaconda > /dev/null 2>&1 || true; fi
if command -v conda > /dev/null 2>&1; then
  eval "$(conda shell.bash hook)"
  conda activate "${CONDA_ENV:-cofix}"
fi
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1

MODE=${MODE:-ours_full}
MODELS=${MODELS:-2000}
SEED=${SEED:-0}
OUT=${OUT:-$REPO/work/validation/racipe}
SCORES=${SCORES:-$REPO/logs/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
SCORE_WORKERS=${SCORE_WORKERS:-1}
CUDA_FLAG=()
[ -n "${NO_CUDA:-}" ] && CUDA_FLAG=(--no_cuda)
stage() { echo "[$(date '+%F %T')] $*"; }

if [ -n "${CKPTS:-}" ]; then
  read -r -a CKPT_ARGS <<< "$CKPTS"
  TAG=${TAG:-custom}
elif [ "$MODE" = "ours_uniform" ]; then
  CKPT_ARGS=("$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt)
  TAG=${TAG:-ours_uniform_n6}
else
  CKPT_ARGS=("$RELEASE"/ours_full_seed{0,1,2}.pt)
  TAG=${TAG:-ours_full}
fi

for f in "${CKPT_ARGS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT" "$SCORES"

stage "structure -> $SCORES/structure.txt"
python src/validation/scripts/racipe.py structure > "$SCORES/structure.txt"

stage "build: $MODELS RACIPE models per network, seed $SEED -> $OUT"
python src/validation/scripts/racipe.py build --models "$MODELS" --seed "$SEED" --out_dir "$OUT" ${CUDA_FLAG[@]+"${CUDA_FLAG[@]}"}

for subset in all matched; do
  [ -d "$OUT/$subset" ] || { stage "no $subset models"; continue; }
  for R in 0 15; do
    dest=$SCORES/${TAG}_${subset}_r$R
    [ -f "$dest/summary.json" ] && continue
    stage "score $TAG ($subset, R = $R) -> $dest"
    python src/validation/scripts/validate.py score --data_dir "$OUT/$subset" \
        --ckpts "${CKPT_ARGS[@]}" \
        --refine_steps "$R" --out_dir "$dest" --table_cache_dir "$OUT/_tables_${subset}" \
        --workers "$SCORE_WORKERS" ${CUDA_FLAG[@]+"${CUDA_FLAG[@]}"}
  done
done
stage "finished: reports in $OUT/*_report.json, scores in $SCORES/"
