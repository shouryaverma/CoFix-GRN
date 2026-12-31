#!/bin/bash
# Standalone From-Scratch 0.25x Data-Efficiency Pipeline (Unified SCCNet, strictly random initialization).
#
# Never loads any pretrained checkpoint for active pool scoring or model training.
# Strict budget cap: <= 577,736 solved SPLIT_TRAIN systems (0.25x Corpus A),
# covering n = 2..8 only (zero n = 9, 10 topologies anywhere in training or active pools).
#
# Usage:
#   bash jobs/train_from_scratch.sh            # builds 0.25x active cache if missing, trains seed 0
#   SEED=1 bash jobs/train_from_scratch.sh     # reuses work/active_025x/cache_active, trains seed 1
#   SEED=2 bash jobs/train_from_scratch.sh     # reuses work/active_025x/cache_active, trains seed 2
#   TRAIN_RANDOM=1 bash jobs/train_from_scratch.sh  # also builds & trains matched 0.25x static random ablation

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1

SEED=${SEED:-0}
TRAIN_RANDOM=${TRAIN_RANDOM:-0}
WORK=${WORK:-$REPO/work/active_025x}
LOG=${LOG:-$REPO/logs/from_scratch}
RELEASE=${RELEASE:-$REPO/work/release}
CORPUS_A=$REPO/work/full/corpusA/cache
LARGE_TOPO=$REPO/work/large_scc/topologies_n7_10.npz
NPROC=$(nproc)
WORKERS=$(( NPROC > 8 ? 8 : NPROC ))

mkdir -p "$WORK" "$LOG" "$RELEASE"
stage() { echo "[$(date '+%F %T')] $*"; }

# ------------------------------------------------------------------
# Stage 1: Iterative 3-Round From-Scratch Active Cache (<= 577,736)
# ------------------------------------------------------------------
if [ ! -f "$WORK/cache_active/meta.json" ]; then
  # Round 0: 30% uniform bootstrap (173,100 drawn) + shared SPLIT_VAL (n=2..8)
  if [ ! -f "$WORK/round0_uniform/cache/meta.json" ]; then
    stage "Round 0 uniform bootstrap (30% of 0.25x budget) -> $LOG/gen_round0.log"
    python jobs/gen_active_scc.py \
        --corpus_a_cache "$CORPUS_A" --extra_topo "$LARGE_TOPO" \
        --val_cache "$CORPUS_A" --max_val_copy 12000 \
        --val_extra_quotas "7:2250,8:2250" \
        --out_cache "$WORK/round0_uniform/cache" \
        --quotas "2:1731,3:13848,4:31158,5:38082,6:38082,7:25965,8:24234" \
        --seed 4100 > "$LOG/gen_round0.log" 2>&1
  fi
  # Bootstrap scorer 0 (strictly random init)
  if [ ! -f "$WORK/scorer_r0/.done" ]; then
    stage "Bootstrap scorer 0 (15 ep x 1000 steps, random init) -> $LOG/scorer_r0.log"
    python src/train.py --mode train \
        --cache_dir "$WORK/round0_uniform/cache" --out_dir "$WORK/scorer_r0" \
        --epochs 15 --steps_per_epoch 1000 --batch_size 256 --lr 3e-4 --weight_decay 0.05 --warmup_steps 500 \
        --w_pos_max 3.0 --w_phys_rel 1.5 --w_phys_rel_max 0.5 --aux_loss_warmup_epochs 3 \
        --max_val_samples 16500 --num_workers "$WORKERS" --seed 0 --resume True > "$LOG/scorer_r0.log" 2>&1
    touch "$WORK/scorer_r0/.done"
  fi
  # Round 1: 35% active Power-SBAL (201,950 drawn, 8x pool)
  if [ ! -f "$WORK/round1_active/cache/meta.json" ]; then
    stage "Round 1 active Power-SBAL (35% of 0.25x budget) -> $LOG/gen_round1.log"
    python jobs/gen_active_scc.py \
        --corpus_a_cache "$CORPUS_A" --extra_topo "$LARGE_TOPO" \
        --out_cache "$WORK/round1_active/cache" \
        --active_ckpt "$WORK/scorer_r0/best.pt" \
        --quotas "2:2020,3:16156,4:36351,5:44429,6:44429,7:30292,8:28273" \
        --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.25 --brouwer_max_n 8 \
        --seed 4200 > "$LOG/gen_round1.log" 2>&1
  fi
  if [ ! -f "$WORK/cache_r01/meta.json" ]; then
    python jobs/merge_root_caches.py \
        --inputs "$WORK/round0_uniform/cache" "$WORK/round1_active/cache" \
        --out_cache "$WORK/cache_r01" --max_train 577736 > "$LOG/merge_r01.log" 2>&1
  fi
  # Bootstrap scorer 1 (warm-continued from scorer 0, zero pretrained weights)
  if [ ! -f "$WORK/scorer_r1/.done" ]; then
    stage "Bootstrap scorer 1 (15 ep x 1000 steps) -> $LOG/scorer_r1.log"
    python src/train.py --mode train \
        --cache_dir "$WORK/cache_r01" --out_dir "$WORK/scorer_r1" \
        --init_ckpt "$WORK/scorer_r0/best.pt" \
        --epochs 15 --steps_per_epoch 1000 --batch_size 256 --lr 2e-4 --weight_decay 0.05 --warmup_steps 300 \
        --w_pos_max 3.0 --w_phys_rel 1.5 --w_phys_rel_max 0.5 \
        --max_val_samples 16500 --num_workers "$WORKERS" --seed 0 --resume True > "$LOG/scorer_r1.log" 2>&1
    touch "$WORK/scorer_r1/.done"
  fi
  # Round 2: 35% active Power-SBAL (201,950 drawn, 8x pool)
  if [ ! -f "$WORK/round2_active/cache/meta.json" ]; then
    stage "Round 2 active Power-SBAL (35% of 0.25x budget) -> $LOG/gen_round2.log"
    python jobs/gen_active_scc.py \
        --corpus_a_cache "$CORPUS_A" --extra_topo "$LARGE_TOPO" \
        --out_cache "$WORK/round2_active/cache" \
        --active_ckpt "$WORK/scorer_r1/best.pt" \
        --quotas "2:2019,3:16156,4:36351,5:44429,6:44429,7:30293,8:28273" \
        --pool_mult 8 --sbal_power 2.0 --uniform_frac 0.25 --brouwer_max_n 8 \
        --seed 4300 > "$LOG/gen_round2.log" 2>&1
  fi
  stage "Merging Rounds 0+1+2 into $WORK/cache_active (cap <= 577,736)"
  python jobs/merge_root_caches.py \
      --inputs "$WORK/round0_uniform/cache" "$WORK/round1_active/cache" "$WORK/round2_active/cache" \
      --out_cache "$WORK/cache_active" --max_train 577736 > "$LOG/merge_active.log" 2>&1
fi

# ------------------------------------------------------------------
# Stage 2: Final From-Scratch Unified SCCNet (InfoBatch + Calib Tail)
# ------------------------------------------------------------------
RUN_DIR="$WORK/run_active_seed${SEED}"
if [ ! -f "$RUN_DIR/.done" ]; then
  stage "Training From-Scratch Active + InfoBatch (seed=$SEED, random init) -> $LOG/train_active_seed${SEED}.log"
  python src/train.py --mode train \
      --cache_dir "$WORK/cache_active" --out_dir "$RUN_DIR" \
      --epochs 60 --steps_per_epoch 2000 --batch_size 256 \
      --lr 3e-4 --weight_decay 0.05 --warmup_steps 1000 \
      --w_pos_max 4.0 --w_phys_rel 1.5 --w_phys_rel_max 0.5 --aux_loss_warmup_epochs 5 \
      --infobatch True --infobatch_ratio 0.5 --infobatch_delta 0.875 \
      --calib_cache "$WORK/round0_uniform/cache" \
      --calib_epochs 5 --calib_lr 1.5e-5 --calib_steps 800 --calib_head_only False \
      --max_val_samples 16500 --num_workers "$WORKERS" --seed "$SEED" --resume True \
      > "$LOG/train_active_seed${SEED}.log" 2>&1
  touch "$RUN_DIR/.done"
fi
cp "$RUN_DIR/best.pt" "$RELEASE/ours_from_scratch_025x_seed${SEED}.pt"
stage "Copied $RUN_DIR/best.pt -> $RELEASE/ours_from_scratch_025x_seed${SEED}.pt"

# Optional matched 0.25x static random ablation
if [ "$TRAIN_RANDOM" = "1" ]; then
  if [ ! -f "$WORK/cache_random/meta.json" ]; then
    stage "Building matched 0.25x static random cache -> $LOG/gen_random.log"
    python jobs/gen_active_scc.py \
        --corpus_a_cache "$CORPUS_A" --extra_topo "$LARGE_TOPO" \
        --val_cache "$CORPUS_A" --max_val_copy 12000 \
        --val_extra_quotas "7:2250,8:2250" \
        --out_cache "$WORK/cache_random" \
        --quotas "2:5770,3:46160,4:103860,5:126940,6:126940,7:86550,8:80780" \
        --seed 4500 > "$LOG/gen_random.log" 2>&1
  fi
  RND_DIR="$WORK/run_random_seed${SEED}"
  if [ ! -f "$RND_DIR/.done" ]; then
    stage "Training From-Scratch Random ablation (seed=$SEED) -> $LOG/train_random_seed${SEED}.log"
    python src/train.py --mode train \
        --cache_dir "$WORK/cache_random" --out_dir "$RND_DIR" \
        --epochs 60 --steps_per_epoch 2000 --batch_size 256 \
        --lr 3e-4 --weight_decay 0.05 --warmup_steps 1000 \
        --w_pos_max 4.0 --w_phys_rel 1.5 --w_phys_rel_max 0.5 --aux_loss_warmup_epochs 5 \
        --infobatch True --infobatch_ratio 0.5 --infobatch_delta 0.875 \
        --calib_cache "$WORK/cache_random" \
        --calib_epochs 5 --calib_lr 1.5e-5 --calib_steps 800 --calib_head_only False \
        --max_val_samples 16500 --num_workers "$WORKERS" --seed "$SEED" --resume True \
        > "$LOG/train_random_seed${SEED}.log" 2>&1
    touch "$RND_DIR/.done"
  fi
fi
stage "train_from_scratch (seed=$SEED) finished"
