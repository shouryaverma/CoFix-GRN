#!/bin/bash
# Retrain the 7 isolated ablation arms (3 seeds each, initialized from release/ours_uniform_n6_seed<s>.pt)
# using a single-stage schedule (26 epochs x 1600 steps, lr 7e-5) without --w_pos_max, --w_phys_rel, or --w_phys_rel_max.
#
# Usage:
#   bash jobs/train_ablations.sh
#   ARMS="random_n6 active_n6" SEEDS="0 1 2" bash jobs/train_ablations.sh

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1

DATA=$REPO/work/full
LARGE=$REPO/work/large_scc
WORK=$REPO/work/train
ACT_WORK=$WORK/unified_active_data
LOG=$REPO/logs/train
INIT_RELEASE=${INIT_RELEASE:-$REPO/release}
ARMS=${ARMS:-"random_n6 active_n6 active_ib_n6 random_n8 active_n8 active_ib_n8 active_n8_calib"}
SEEDS=${SEEDS:-"0 1 2"}
NPROC=$(nproc)
WORKERS=$(( NPROC > 8 ? 8 : NPROC ))

mkdir -p "$WORK" "$ACT_WORK" "$LOG"
stage() { echo "[$(date '+%F %T')] $*"; }

SCORERS="$INIT_RELEASE/ours_uniform_n6_seed0.pt,$INIT_RELEASE/ours_uniform_n6_seed1.pt,$INIT_RELEASE/ours_uniform_n6_seed2.pt"

# ------------------------------------------------------------------
# 1. Data caches (reusing round1, round2, calib_uniform if present)
# ------------------------------------------------------------------
if [ ! -f "$ACT_WORK/active_n6/cache/.done" ]; then
  stage "active_n6 (n=3..6, 400k draws) -> $LOG/gen_active_n6.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --val_cache "$DATA/corpusA/cache" --max_val_copy 15000 \
      --out_cache "$ACT_WORK/active_n6/cache" \
      --active_ckpt "$SCORERS" \
      --quotas "3:60000,4:100000,5:120000,6:120000" \
      --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.35 --brouwer_max_n 6 \
      --seed 2001 > "$LOG/gen_active_n6.log" 2>&1
fi

if [ ! -f "$ACT_WORK/random_n6/cache/.done" ]; then
  stage "random_n6 (n=3..6, 400k draws) -> $LOG/gen_random_n6.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --val_cache "$DATA/corpusA/cache" --max_val_copy 15000 \
      --out_cache "$ACT_WORK/random_n6/cache" \
      --quotas "3:60000,4:100000,5:120000,6:120000" \
      --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.35 --brouwer_max_n 6 \
      --seed 2001 > "$LOG/gen_random_n6.log" 2>&1
fi

if [ ! -f "$ACT_WORK/round1/cache/.done" ]; then
  stage "active_n8 round1 (n=3..8, 320k draws) -> $LOG/gen_active_r1.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --extra_topo "$LARGE/topologies_n7_10.npz" \
      --val_cache "$DATA/corpusA/cache" --max_val_copy 12000 \
      --val_extra_quotas "7:2250,8:2250" \
      --out_cache "$ACT_WORK/round1/cache" \
      --active_ckpt "$SCORERS" \
      --quotas "3:20000,4:50000,5:65000,6:75000,7:55000,8:55000" \
      --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.35 --brouwer_max_n 6 \
      --seed 2101 > "$LOG/gen_active_r1.log" 2>&1
fi

if [ ! -f "$ACT_WORK/round2/cache/.done" ]; then
  stage "active_n8 round2 (n=6..8, 100k draws) -> $LOG/gen_active_r2.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --extra_topo "$LARGE/topologies_n7_10.npz" \
      --out_cache "$ACT_WORK/round2/cache" \
      --active_ckpt "$SCORERS" \
      --quotas "6:20000,7:40000,8:40000" \
      --pool_mult 10 --sbal_power 2.0 --uniform_frac 0.30 --brouwer_max_n 8 \
      --seed 2201 > "$LOG/gen_active_r2.log" 2>&1
fi

if [ ! -f "$ACT_WORK/calib_uniform/cache/.done" ]; then
  stage "calib_uniform (n=3..8, 60k draws) -> $LOG/gen_calib_unif.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --extra_topo "$LARGE/topologies_n7_10.npz" \
      --out_cache "$ACT_WORK/calib_uniform/cache" \
      --quotas "3:6000,4:10000,5:12000,6:12000,7:10000,8:10000" \
      --seed 2301 > "$LOG/gen_calib_unif.log" 2>&1
fi

if [ ! -f "$ACT_WORK/random_n8_round1/cache/.done" ]; then
  stage "random_n8 round1 (n=3..8, 320k draws) -> $LOG/gen_random_n8_r1.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --extra_topo "$LARGE/topologies_n7_10.npz" \
      --val_cache "$DATA/corpusA/cache" --max_val_copy 12000 \
      --val_extra_quotas "7:2250,8:2250" \
      --out_cache "$ACT_WORK/random_n8_round1/cache" \
      --quotas "3:20000,4:50000,5:65000,6:75000,7:55000,8:55000" \
      --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.35 --brouwer_max_n 6 \
      --seed 2101 > "$LOG/gen_random_n8_r1.log" 2>&1
fi

if [ ! -f "$ACT_WORK/random_n8_round2/cache/.done" ]; then
  stage "random_n8 round2 (n=6..8, 100k draws) -> $LOG/gen_random_n8_r2.log"
  python jobs/gen_active_scc.py \
      --corpus_a_cache "$DATA/corpusA/cache" \
      --extra_topo "$LARGE/topologies_n7_10.npz" \
      --out_cache "$ACT_WORK/random_n8_round2/cache" \
      --quotas "6:20000,7:40000,8:40000" \
      --pool_mult 10 --sbal_power 2.0 --uniform_frac 0.30 --brouwer_max_n 8 \
      --seed 2201 > "$LOG/gen_random_n8_r2.log" 2>&1
fi

# ------------------------------------------------------------------
# 2. Train each arm across seeds 0, 1, 2
# ------------------------------------------------------------------
train_run() {
  local name=$1 seed=$2 caches=$3 weights=$4 infobatch=$5 calib=$6
  local out="$WORK/$name"
  local init_ckpt="$INIT_RELEASE/ours_uniform_n6_seed${seed}.pt"
  [ -f "$init_ckpt" ] || { echo "missing $init_ckpt"; exit 1; }
  if [ -f "$out/.done" ]; then
    return 0
  fi
  local extra=()
  if [ "$calib" = "True" ]; then
    extra+=(--calib_cache "$DATA/corpusA/cache,$ACT_WORK/calib_uniform/cache"
            --calib_cache_weights "0.35,0.65"
            --calib_epochs 4 --calib_lr 1.5e-5 --calib_steps 800 --calib_head_only False)
  fi
  stage "$name: train -> $LOG/$name.log"
  local t0
  t0=$(date +%s)
  python src/train.py --mode train --out_dir "$out" --num_workers "$WORKERS" \
      --cache_dir "$caches" --cache_weights "$weights" \
      --init_ckpt "$init_ckpt" \
      --epochs 26 --steps_per_epoch 1600 --batch_size 256 \
      --lr 7e-5 --weight_decay 0.05 --warmup_steps 400 --sampler_power 0.5 \
      --infobatch "$infobatch" --infobatch_ratio 0.5 --infobatch_delta 0.875 \
      --max_val_samples 16500 --seed "$seed" --resume True \
      "${extra[@]}" > "$LOG/$name.log" 2>&1
  echo "$(( $(date +%s) - t0 ))" > "$out/elapsed_s.txt"
  touch "$out/.done"
}

for arm in $ARMS; do
  case "$arm" in
    random_n6)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/random_n6/cache"
      WEIGHTS="0.45,0.55"
      IB="False"
      CALIB="False" ;;
    active_n6)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/active_n6/cache"
      WEIGHTS="0.45,0.55"
      IB="False"
      CALIB="False" ;;
    active_ib_n6)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/active_n6/cache"
      WEIGHTS="0.45,0.55"
      IB="True"
      CALIB="False" ;;
    random_n8)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/random_n8_round1/cache,$ACT_WORK/random_n8_round2/cache"
      WEIGHTS="0.45,0.40,0.15"
      IB="False"
      CALIB="False" ;;
    active_n8)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/round1/cache,$ACT_WORK/round2/cache"
      WEIGHTS="0.45,0.40,0.15"
      IB="False"
      CALIB="False" ;;
    active_ib_n8)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/round1/cache,$ACT_WORK/round2/cache"
      WEIGHTS="0.45,0.40,0.15"
      IB="True"
      CALIB="False" ;;
    active_n8_calib)
      CACHES="$DATA/corpusA/cache,$ACT_WORK/round1/cache,$ACT_WORK/round2/cache"
      WEIGHTS="0.45,0.40,0.15"
      IB="True"
      CALIB="True" ;;
    *)
      echo "unknown arm: $arm" >&2
      exit 1 ;;
  esac
  for s in $SEEDS; do
    train_run "ours_${arm}_seed${s}" "$s" "$CACHES" "$WEIGHTS" "$IB" "$CALIB"
  done
done

stage "train_ablations finished"
