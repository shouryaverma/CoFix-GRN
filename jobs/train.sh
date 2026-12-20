#!/bin/bash
# GPU training reproduction script; requires jobs/data.sh.
#
# Usage:
#   bash jobs/train.sh ours_full 0     # Ours (Full: + L_inf & Rel-ODE), seed 0 (also 1, 2)
#   bash jobs/train.sh ours_uniform 0  # Ours (Uniform, n<=6) on Corpus A, seed 0 (also 1, 2)
#   bash jobs/train.sh whole           # Whole-Network GNN baseline (Corpus A + Corpus W, 32 slots)
#
# Checkpoints are written under work/train/<name>/ (resumable from last.pt) and copied to
# RELEASE (default work/release/). The shipped release/ directory is never overwritten by default.

set -euo pipefail
MODE=${1:?usage: bash jobs/train.sh ours_full|ours_uniform|whole [SEED]}
SEED=${2:-0}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
DATA=$REPO/work/full
LARGE=$REPO/work/large_scc
WORK=$REPO/work/train
LOG=$REPO/logs/train
RELEASE=${RELEASE:-$REPO/work/release}
INIT_RELEASE=${INIT_RELEASE:-$REPO/release}
NPROC=$(nproc)
WORKERS=$(( NPROC > 8 ? 8 : NPROC ))
mkdir -p "$WORK" "$LOG" "$RELEASE"
stage() { echo "[$(date '+%F %T')] $*"; }

train_scc() {
  local name=$1
  shift
  if [ ! -f "$WORK/$name/.done" ]; then
    stage "$name: train -> $LOG/$name.log"
    python train.py --mode train --out_dir "$WORK/$name" --num_workers "$WORKERS" "$@" > "$LOG/$name.log" 2>&1
    touch "$WORK/$name/.done"
  fi
  cp "$WORK/$name/best.pt" "$RELEASE/$name.pt"
}

case "$MODE" in
  ours_full)
    # 1. Build 2-round active n<=8 caches and uniform calibration cache (shared across seeds)
    ACT_WORK=$WORK/unified_active_data
    mkdir -p "$ACT_WORK"
    if [ ! -f "$ACT_WORK/round1/cache/.done" ]; then
      stage "Round-1 active forced-frame data (n=3..8, 320k draws) -> $LOG/gen_active_r1.log"
      python jobs/gen_active_scc.py \
          --corpus_a_cache "$DATA/corpusA/cache" \
          --extra_topo "$LARGE/topologies_n7_10.npz" \
          --val_cache "$DATA/corpusA/cache" --max_val_copy 12000 \
          --val_extra_quotas "7:2250,8:2250" \
          --out_cache "$ACT_WORK/round1/cache" \
          --active_ckpt "$INIT_RELEASE/ours_uniform_n6_seed0.pt,$INIT_RELEASE/ours_uniform_n6_seed1.pt,$INIT_RELEASE/ours_uniform_n6_seed2.pt" \
          --quotas "3:20000,4:50000,5:65000,6:75000,7:55000,8:55000" \
          --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.35 --brouwer_max_n 6 \
          --seed 2101 > "$LOG/gen_active_r1.log" 2>&1
    fi
    if [ ! -f "$ACT_WORK/calib_uniform/cache/.done" ]; then
      stage "Uniform calibration cache (n=3..8, 60k draws) -> $LOG/gen_calib_unif.log"
      python jobs/gen_active_scc.py \
          --corpus_a_cache "$DATA/corpusA/cache" \
          --extra_topo "$LARGE/topologies_n7_10.npz" \
          --out_cache "$ACT_WORK/calib_uniform/cache" \
          --quotas "3:6000,4:10000,5:12000,6:12000,7:10000,8:10000" \
          --seed 2301 > "$LOG/gen_calib_unif.log" 2>&1
    fi
    if [ ! -f "$ACT_WORK/round2/cache/.done" ]; then
      stage "Round-2 targeted active data (n=6..8, 100k draws) -> $LOG/gen_active_r2.log"
      python jobs/gen_active_scc.py \
          --corpus_a_cache "$DATA/corpusA/cache" \
          --extra_topo "$LARGE/topologies_n7_10.npz" \
          --out_cache "$ACT_WORK/round2/cache" \
          --active_ckpt "$INIT_RELEASE/ours_uniform_n6_seed0.pt,$INIT_RELEASE/ours_uniform_n6_seed1.pt,$INIT_RELEASE/ours_uniform_n6_seed2.pt" \
          --quotas "6:20000,7:40000,8:40000" \
          --pool_mult 10 --sbal_power 2.0 --uniform_frac 0.30 --brouwer_max_n 8 \
          --seed 2201 > "$LOG/gen_active_r2.log" 2>&1
    fi

    # 2. Train Unified SCCNet (InfoBatch + L_inf & Relative-ODE + 4-epoch uniform calibration tail)
    INIT_CKPT="$INIT_RELEASE/ours_uniform_n6_seed${SEED}.pt"
    [ -f "$INIT_CKPT" ] || { echo "missing $INIT_CKPT (run ours_uniform $SEED first or set INIT_RELEASE)"; exit 1; }
    train_scc "ours_full_seed${SEED}" \
        --cache_dir "$DATA/corpusA/cache,$ACT_WORK/round1/cache,$ACT_WORK/round2/cache" \
        --cache_weights "0.45,0.40,0.15" \
        --init_ckpt "$INIT_CKPT" \
        --epochs 26 --steps_per_epoch 1600 --batch_size 256 \
        --lr 7e-5 --weight_decay 0.05 --warmup_steps 400 --sampler_power 0.5 \
        --w_pos_max 4.0 --w_phys_rel 1.5 --w_phys_rel_max 0.5 \
        --infobatch True --infobatch_ratio 0.5 --infobatch_delta 0.875 \
        --calib_cache "$DATA/corpusA/cache,$ACT_WORK/calib_uniform/cache" \
        --calib_cache_weights "0.35,0.65" \
        --calib_epochs 4 --calib_lr 1.5e-5 --calib_steps 800 --calib_head_only False \
        --max_val_samples 16500 --seed "$SEED" --resume True ;;

  ours_uniform)
    [ -f "$DATA/corpusA/cache/.done" ] || { echo "missing $DATA/corpusA/cache"; exit 1; }
    train_scc "ours_uniform_n6_seed${SEED}" --cache_dir "$DATA/corpusA/cache" --seed "$SEED" ;;

  whole)
    for c in corpusA corpusW; do
      [ -f "$DATA/$c/cache/.done" ] || { echo "missing $DATA/$c/cache"; exit 1; }
    done
    train_scc baseline_whole_gnn --cache_dir "$DATA/corpusA/cache,$DATA/corpusW/cache" --max_fp 32 --epochs 90 ;;

  *)
    echo "usage: bash jobs/train.sh ours_full|ours_uniform|whole [SEED]" >&2
    exit 1 ;;
esac
stage "$MODE (seed=$SEED) finished"
