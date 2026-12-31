#!/bin/bash
# Evaluation suite into logs/eval_final/ (R = 0) and logs/eval_final/r15_verified/ (R = 15).
#
# Usage:
#   bash jobs/evaluate.sh all          # every neural arm, whole_gnn, decoding ladder, and validation_12
#   bash jobs/evaluate.sh ours_full    # Ours (Full) 3-seed ensemble + seed 0
#   bash jobs/evaluate.sh ours_uniform # Ours (Uniform, n<=6) 3-seed ensemble + seed 0 + whole_gnn
#   bash jobs/evaluate.sh from_scratch # 0.25x Active & Random 3-seed ensembles + seed 0
#   bash jobs/evaluate.sh ablations    # 7 retrained 3-seed ablation ensembles (R = 0)
#   bash jobs/evaluate.sh decoding     # 5-rung decoding ladder on Ours (Full)
#   bash jobs/evaluate.sh validation12 # 12 threshold-logic circuits (R = 0)
#
# Finished files are skipped cleanly.

set -euo pipefail
MODE=${1:-all}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
COMP=$REPO/work/full/compositions
LARGE=$REPO/work/large_scc/benchmarks
GAP=$REPO/work/full/real_grn
REAL=$REPO/work/real/networks
RACIPE=$REPO/work/validation/racipe
VAL12=$REPO/work/validation/cases
TRAIN_DIR=$REPO/work/train
FS_DIR=$REPO/work/active_025x
OUT=${OUT:-$REPO/logs/eval_final}
R15=$OUT/r15_verified
SCORE_WORKERS=${SCORE_WORKERS:-1}

SHAPES="3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6"
DAGS="chain333 chain444 chain3333 fanout333 fanin333 diamond3333"
UNSEEN_SCC="test_scc7 test_scc8 test_scc9 test_scc10 test_7p3 test_7p4 test_7p5 test_8p4 test_9p3 test_3p7 test_4p8"
TEST_STD=$(for s in $SHAPES; do echo "test_$s"; done; for d in $DAGS; do echo "test_dag_$d"; done)
ALL_STD=$(for s in $SHAPES; do echo "test_$s cal_$s"; done; for d in $DAGS; do echo "test_dag_$d cal_dag_$d"; done)
stage() { echo "[$(date '+%F %T')] $*"; }

mkdir -p "$OUT" "$R15"

eval_synth() {
  local tag=$1 sets_mode=$2 rs=$3
  shift 3
  local ckpts=("$@")
  for f in "${ckpts[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
  local sets="$TEST_STD"
  [ "$sets_mode" = "cal" ] && sets="$ALL_STD"
  for R in $rs; do
    local base="$OUT"
    [ "$R" -ne 0 ] && base="$R15"
    mkdir -p "$base/pairs_dags/$tag" "$base/unseen_scc/$tag"
    for s in $sets; do
      [ -f "$base/pairs_dags/$tag/${s}_r$R.json" ] && continue
      python src/evaluate.py pipeline --ckpts "${ckpts[@]}" \
          --eval_dir "$COMP/$s" --refine_steps "$R" \
          --out_csv "$base/pairs_dags/$tag/${s}_r$R.csv" > "$base/pairs_dags/$tag/${s}_r$R.log" 2>&1
    done
    if [ -d "$LARGE" ]; then
      for s in $UNSEEN_SCC; do
        [ -f "$base/unseen_scc/$tag/${s}_r$R.json" ] && continue
        python src/evaluate.py pipeline --ckpts "${ckpts[@]}" \
            --eval_dir "$LARGE/$s" --refine_steps "$R" \
            --out_csv "$base/unseen_scc/$tag/${s}_r$R.csv" > "$base/unseen_scc/$tag/${s}_r$R.log" 2>&1
      done
    fi
  done
}

eval_bio() {
  local tag=$1 rs=$2 subsets=$3 run_gap=$4
  shift 4
  local ckpts=("$@")
  for f in "${ckpts[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
  for R in $rs; do
    local base="$OUT"
    [ "$R" -ne 0 ] && base="$R15"
    mkdir -p "$base/bio_ops/gap_gene" "$base/bio_ops/real_grn" "$base/bio_ops/racipe"
    if [ "$run_gap" = "1" ] && [ -d "$GAP" ] && [ ! -f "$base/bio_ops/gap_gene/${tag}_r$R.json" ]; then
      python src/evaluate.py gap_gene --ckpts "${ckpts[@]}" \
          --data_base "$GAP" --model both --refine_steps "$R" \
          --out_json "$base/bio_ops/gap_gene/${tag}_r$R.json" > "$base/bio_ops/gap_gene/${tag}_r$R.log" 2>&1
    fi
    if [ -d "$REAL" ] && [ ! -f "$base/bio_ops/real_grn/${tag}_r$R/summary.json" ]; then
      python src/real_grn.py evaluate --data_dir "$REAL" --ckpts "${ckpts[@]}" \
          --refine_steps "$R" --out_dir "$base/bio_ops/real_grn/${tag}_r$R" > "$base/bio_ops/real_grn/${tag}_r$R.log" 2>&1
    fi
    if [ -d "$RACIPE/all" ]; then
      for sub in $subsets; do
        [ -f "$base/bio_ops/racipe/${tag}_${sub}_r$R/summary.json" ] && continue
        python src/validation/scripts/validate.py score --data_dir "$RACIPE/$sub" \
            --ckpts "${ckpts[@]}" --refine_steps "$R" \
            --out_dir "$base/bio_ops/racipe/${tag}_${sub}_r$R" \
            --table_cache_dir "$RACIPE/_tables_${sub}" --workers "$SCORE_WORKERS" \
            > "$base/bio_ops/racipe/${tag}_${sub}_r$R.log" 2>&1
      done
    fi
  done
}

eval_whole() {
  local ckpt="$RELEASE/baseline_whole_gnn.pt"
  [ -f "$ckpt" ] || { echo "missing $ckpt"; exit 1; }
  stage "whole_gnn (pairs, DAGs, unseen SCCs, R=0 & R=15)"
  for R in 0 15; do
    local base="$OUT"
    [ "$R" -ne 0 ] && base="$R15"
    mkdir -p "$base/pairs_dags/whole_gnn" "$base/unseen_scc/whole_gnn"
    for s in $TEST_STD; do
      [ -f "$base/pairs_dags/whole_gnn/${s}_r$R.json" ] && continue
      python src/evaluate.py whole --ckpt "$ckpt" --eval_dir "$COMP/$s" --refine_steps "$R" \
          --out_csv "$base/pairs_dags/whole_gnn/${s}_r$R.csv" > "$base/pairs_dags/whole_gnn/${s}_r$R.log" 2>&1
    done
    if [ -d "$LARGE" ]; then
      for s in $UNSEEN_SCC; do
        [ -f "$base/unseen_scc/whole_gnn/${s}_r$R.json" ] && continue
        python src/evaluate.py whole --ckpt "$ckpt" --eval_dir "$LARGE/$s" --refine_steps "$R" \
            --out_csv "$base/unseen_scc/whole_gnn/${s}_r$R.csv" > "$base/unseen_scc/whole_gnn/${s}_r$R.log" 2>&1
      done
    fi
  done
}

eval_ours_full() {
  stage "ours_full (3-seed + seed0, R=0 & R=15)"
  eval_synth ours_full_ens cal "0 15" "$RELEASE"/ours_full_seed{0,1,2}.pt
  eval_bio ours_full "0 15" "all matched" 1 "$RELEASE"/ours_full_seed{0,1,2}.pt
  eval_synth ours_full_seed0 test "0 15" "$RELEASE/ours_full_seed0.pt"
  eval_bio ours_full_seed0 "0 15" "all" 0 "$RELEASE/ours_full_seed0.pt"
}

eval_ours_uniform() {
  stage "ours_uniform_n6 (3-seed + seed0, R=0 & R=15)"
  eval_synth ours_uniform_n6_ens cal "0 15" "$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt
  eval_bio ours_uniform_n6 "0 15" "all matched" 1 "$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt
  eval_synth ours_uniform_n6_seed0 test "0 15" "$RELEASE/ours_uniform_n6_seed0.pt"
  eval_bio ours_uniform_n6_seed0 "0 15" "all" 0 "$RELEASE/ours_uniform_n6_seed0.pt"
}

eval_from_scratch() {
  stage "from_scratch 0.25x Active & Random (3-seed + seed0, R=0 & R=15)"
  eval_synth from_scratch_active_025x_ens cal "0 15" "$RELEASE"/ours_from_scratch_025x_seed{0,1,2}.pt
  eval_bio from_scratch_active_025x_ens "0 15" "all matched" 1 "$RELEASE"/ours_from_scratch_025x_seed{0,1,2}.pt
  eval_synth from_scratch_active_025x_seed0 test "0 15" "$RELEASE/ours_from_scratch_025x_seed0.pt"
  eval_bio from_scratch_active_025x_seed0 "0 15" "all" 0 "$RELEASE/ours_from_scratch_025x_seed0.pt"

  local rnd_ckpts=("$FS_DIR"/run_random_seed{0,1,2}/best.pt)
  eval_synth from_scratch_random_025x_ens cal "0 15" "${rnd_ckpts[@]}"
  eval_bio from_scratch_random_025x_ens "0 15" "all matched" 1 "${rnd_ckpts[@]}"
  eval_synth from_scratch_random_025x_seed0 test "0 15" "$FS_DIR/run_random_seed0/best.pt"
  eval_bio from_scratch_random_025x_seed0 "0 15" "all" 0 "$FS_DIR/run_random_seed0/best.pt"
}

eval_ablations() {
  stage "7 retrained 3-seed ablation ensembles (R=0)"
  for arm in random_n6 active_n6 active_ib_n6 random_n8 active_n8 active_ib_n8 active_n8_calib; do
    local ckpts=("$TRAIN_DIR"/ours_${arm}_seed{0,1,2}/best.pt)
    eval_synth "ours_${arm}_ens" test "0" "${ckpts[@]}"
  done
  eval_bio ours_active_n8_calib "0" "all matched" 0 "$TRAIN_DIR"/ours_active_n8_calib_seed{0,1,2}/best.pt
}

eval_decoding() {
  stage "5-rung decoding ladder on ours_full (test_6p6, test_scc10, RACIPE Krumsiek & Shin)"
  local ckpts=("$RELEASE"/ours_full_seed{0,1,2}.pt)
  local ddir="$R15/decoding_ablation"
  mkdir -p "$ddir"
  for spec in "update_x:--no_brouwer --update_x" "nobrouwer:--no_brouwer" "keep_converged:--no_brouwer --keep_converged"; do
    IFS=: read -r suffix flags <<< "$spec"
    read -r -a flag_arr <<< "$flags"
    if [ ! -f "$ddir/test_6p6_${suffix}.json" ]; then
      python src/evaluate.py pipeline --ckpts "${ckpts[@]}" --eval_dir "$COMP/test_6p6" \
          --refine_steps 15 "${flag_arr[@]}" --out_csv "$ddir/test_6p6_${suffix}.csv" \
          > "$ddir/test_6p6_${suffix}.log" 2>&1
    fi
    if [ ! -f "$ddir/test_scc10_${suffix}.json" ]; then
      python src/evaluate.py pipeline --ckpts "${ckpts[@]}" --eval_dir "$LARGE/test_scc10" \
          --refine_steps 15 "${flag_arr[@]}" --out_csv "$ddir/test_scc10_${suffix}.csv" \
          > "$ddir/test_scc10_${suffix}.log" 2>&1
    fi
    if [ ! -f "$ddir/racipe_${suffix}/summary.json" ]; then
      python src/validation/scripts/validate.py score --data_dir "$RACIPE/all" \
          --ckpts "${ckpts[@]}" --refine_steps 15 "${flag_arr[@]}" \
          --out_dir "$ddir/racipe_${suffix}" --table_cache_dir "$RACIPE/_tables_all" \
          --workers "$SCORE_WORKERS" > "$ddir/racipe_${suffix}.log" 2>&1
    fi
  done
}

eval_validation12() {
  stage "validation_12 (R=0, ours_uniform_n6 & ours_full)"
  mkdir -p "$OUT/bio_ops/validation_12"
  if [ ! -f "$OUT/bio_ops/validation_12/ours_uniform_n6_r0/summary.json" ]; then
    python src/validation/scripts/validate.py score --data_dir "$VAL12" \
        --ckpts "$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt --refine_steps 0 \
        --out_dir "$OUT/bio_ops/validation_12/ours_uniform_n6_r0" \
        --table_cache_dir "$VAL12/_tables_cache" --workers "$SCORE_WORKERS" \
        > "$OUT/bio_ops/validation_12/ours_uniform_n6_r0.log" 2>&1
  fi
  if [ ! -f "$OUT/bio_ops/validation_12/ours_r0/summary.json" ]; then
    python src/validation/scripts/validate.py score --data_dir "$VAL12" \
        --ckpts "$RELEASE"/ours_full_seed{0,1,2}.pt --refine_steps 0 \
        --out_dir "$OUT/bio_ops/validation_12/ours_r0" \
        --table_cache_dir "$VAL12/_tables_cache" --workers "$SCORE_WORKERS" \
        > "$OUT/bio_ops/validation_12/ours_r0.log" 2>&1
  fi
}

case "$MODE" in
  all)
    eval_ours_full
    eval_ours_uniform
    eval_whole
    eval_from_scratch
    eval_ablations
    eval_decoding
    eval_validation12 ;;
  ours_full) eval_ours_full ;;
  ours_uniform) eval_ours_uniform; eval_whole ;;
  whole_gnn) eval_whole ;;
  from_scratch) eval_from_scratch ;;
  ablations) eval_ablations ;;
  decoding) eval_decoding ;;
  validation12) eval_validation12 ;;
  *)
    echo "usage: bash jobs/evaluate.sh all|ours_full|ours_uniform|whole_gnn|from_scratch|ablations|decoding|validation12" >&2
    exit 1 ;;
esac
stage "evaluation ($MODE) finished"
