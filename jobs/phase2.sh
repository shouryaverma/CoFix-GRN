#!/bin/bash
# Phase 2 queue. Rerunning skips finished steps.
#
#   setsid nohup bash jobs/phase2.sh > logs/phase2/phase2.out 2>&1 < /dev/null &

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1 GIT_TERMINAL_PROMPT=0
STATE=$REPO/logs/phase2
mkdir -p "$STATE" logs/data logs/train logs/baselines

exec 9> "$STATE/lock"
flock -n 9 || { echo "phase2.sh is already running"; exit 1; }
touch "$STATE/start"

publish() {
  local rc=$? f
  set +e
  echo "$(date '+%F %T') exit $rc" >> "$STATE/status.log"
  rm -f "$STATE/failure.txt"
  if [ "$rc" -ne 0 ]; then
    f=$(find logs -type f -name '*.log' -newer "$STATE/start" ! -path '*/phase2/*' -printf '%T@ %p\n' \
        | sort -n | tail -n 1 | cut -d' ' -f2-)
    [ -n "$f" ] && { echo "$f"; tail -n 100 "$f"; } > "$STATE/failure.txt"
  else
    git add paper/results paper/figures
  fi
  for f in "$STATE/status.log" "$STATE/phase2.out" "$STATE/failure.txt" logs/label_check.csv \
           logs/eval_final/metadata/*.json logs/eval_final/r15_verified/*.json \
           logs/eval_final/r15_verified/decoding_ablation/decoding_ablation_summary.json; do
    [ -f "$f" ] && git add -f "$f"
  done
  git commit -m "Phase 2 results (exit $rc)" && git push origin HEAD:main
}
trap publish EXIT

step() {
  local name=$1
  [ -f "$STATE/$name.done" ] && return 0
  echo "$(date '+%F %T') start $name" >> "$STATE/status.log"
  "$name"
  touch "$STATE/$name.done"
}

rename() {
  if [ -e "$1" ] && [ ! -e "$2" ]; then mv "$1" "$2"; fi
}

rename_outputs() {
  rename work/full/compositions work/full/compositions_multistart
  rename work/large_scc/benchmarks work/large_scc/benchmarks_multistart
  rename logs/eval_final logs/eval_final_multistart
  rename logs/eval_run logs/eval_run_multistart
  rename logs/eval logs/eval_multistart
  rename work/active_025x/run_random_seed0 work/active_025x/run_random_seed0_noib
  if [ -e work/full/compositions ] || [ -e work/large_scc/benchmarks ] || [ -e logs/eval_final/pairs_dags ]; then
    echo "old outputs are still in place"
    return 1
  fi
  mkdir -p logs/eval_final/metadata
  cp logs/eval_final_multistart/metadata/{training_timings.json,active_yield_stats.json} logs/eval_final/metadata/
}

build_data() {
  JOBS=1 bash jobs/data.sh > logs/data/data_interval.out 2>&1
}

check_labels() {
  python jobs/compare_labels.py
}

train_models() {
  local s
  for s in 0 1 2; do
    SEED=$s TRAIN_RANDOM=1 bash jobs/train_from_scratch.sh
  done
  bash jobs/train_ablations.sh > logs/train/train_ablations.out 2>&1
}

evaluate_models() {
  python jobs/aggregate_results.py --only diagnosis \
      --comp_dir work/full/compositions_multistart \
      --bench_dir work/large_scc/benchmarks_multistart \
      --diag_out logs/eval_final/metadata/coord_error_diagnosis_multistart_check.json
  bash jobs/evaluate.sh all > logs/eval_final/evaluate_all.log 2>&1
  bash jobs/baselines.sh > logs/baselines/baselines.out 2>&1
}

make_report() {
  local runs="ours_uniform_n6_ens ours_full_ens from_scratch_active_025x_ens from_scratch_random_025x_ens"
  python analysis.py select --log_root logs/eval_final/pairs_dags --runs $runs \
      --alphas 0.05 0.10 0.15 0.20 --delta 0.10 --out logs/eval_final/select_r0
  python analysis.py select --log_root logs/eval_final/r15_verified/pairs_dags --runs $runs \
      --alphas 0.05 0.10 0.15 0.20 --delta 0.10 --out logs/eval_final/r15_verified/select_r15
  python jobs/aggregate_results.py > logs/eval_final/aggregate.log 2>&1
  for fig_s in paper/fig1_schematic.py paper/fig2_compositional.py paper/fig3_unseen_scc.py \
               paper/fig4_ablations_efficiency.py paper/fig5_bio_transfer.py paper/fig6_bio_mechanistic.py \
               paper/figS1_training_efficiency.py paper/figS2_diagnostics_boundaries.py paper/figS3_bio_portraits.py \
               paper/figS4_benchmark_matrices.py paper/figS5_ablations_ops_summary.py paper/build_tables.py; do
    python "$fig_s"
  done
}

step rename_outputs
step build_data
step check_labels
step train_models
step evaluate_models
step make_report
