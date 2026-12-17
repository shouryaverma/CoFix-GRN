#!/bin/bash
# Training on the GPU; needs jobs/data.sh.
#
#   nohup bash jobs/train.sh 0     > logs/train/seed0.out 2>&1 &   # root and forced networks, seed 0 (also 1, 2)
#   nohup bash jobs/train.sh whole > logs/train/whole.out 2>&1 &   # whole-network baseline
#
# Checkpoints in work/train/<name>/ (training resumes from last.pt), logs in logs/train/. best.pt is
# copied to RELEASE (default work/release/) as root_seed<S>.pt, forced_seed<S>.pt or whole.pt, the
# names jobs/evaluate.sh and jobs/timing.sh read; release/ is never written.
# Budgets: root 60 x 2000 x 256, forced 60 x 2000 x 128. whole: 90 x 2000 x 256 (the two together),
# Corpus A and Corpus W in equal shares of every batch, 32 slots (composed networks reach 18 fixed points).

set -euo pipefail
WHAT=${1:?usage: bash jobs/train.sh SEED|whole}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
DATA=$REPO/work/full
WORK=$REPO/work/train
LOG=$REPO/logs/train
RELEASE=${RELEASE:-$REPO/work/release}
NPROC=$(nproc)
WORKERS=$(( NPROC > 8 ? 8 : NPROC ))
mkdir -p "$WORK" "$LOG" "$RELEASE"
stage() { echo "[$(date '+%F %T')] $*"; }

train_net() {
  local name=$1
  shift
  if [ ! -f "$WORK/$name/.done" ]; then
    stage "$name: train -> $LOG/$name.log"
    python train.py --mode train --out_dir "$WORK/$name" --num_workers $WORKERS "$@" > "$LOG/$name.log" 2>&1
    touch "$WORK/$name/.done"
  fi
  cp "$WORK/$name/best.pt" "$RELEASE/$name.pt"
}

case $WHAT in
  whole)
    for c in corpusA corpusW; do
      [ -f "$DATA/$c/cache/.done" ] || { echo "missing $DATA/$c/cache"; exit 1; }
    done
    train_net whole --net root --cache_dir "$DATA/corpusA/cache,$DATA/corpusW/cache" --max_fp 32 --epochs 90 ;;
  [0-9]*)
    for c in corpusA corpusD; do
      [ -f "$DATA/$c/cache/.done" ] || { echo "missing $DATA/$c/cache"; exit 1; }
    done
    train_net root_seed$WHAT --net root --cache_dir "$DATA/corpusA/cache" --seed "$WHAT"
    stage "root_seed$WHAT: test split -> $LOG/root_seed$WHAT/"
    python train.py --net root --mode eval --cache_dir "$DATA/corpusA/cache" --ckpt "$RELEASE/root_seed$WHAT.pt" \
        --eval_split test --out_dir "$LOG/root_seed$WHAT" --num_workers $WORKERS > "$LOG/root_seed${WHAT}_eval.log" 2>&1
    train_net forced_seed$WHAT --net forced --cache_dir "$DATA/corpusD/cache" --root_ckpt "$RELEASE/root_seed$WHAT.pt" \
        --seed "$WHAT"
    stage "forced_seed$WHAT: val split -> $LOG/forced_seed$WHAT/"
    python train.py --net forced --mode eval --cache_dir "$DATA/corpusD/cache" --root_ckpt "$RELEASE/root_seed$WHAT.pt" \
        --ckpt "$RELEASE/forced_seed$WHAT.pt" --eval_split val --out_dir "$LOG/forced_seed$WHAT" \
        --num_workers $WORKERS > "$LOG/forced_seed${WHAT}_eval.log" 2>&1 ;;
  *) echo "usage: bash jobs/train.sh SEED|whole"; exit 1 ;;
esac
stage "$WHAT finished"
