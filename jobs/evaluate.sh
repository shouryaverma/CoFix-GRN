#!/bin/bash
# Full evaluation suite at R = 0 and R = 15 Newton steps per SCC.
#
# Usage:
#   bash jobs/evaluate.sh ours_full     # Ours (Full: + L_inf & Rel-ODE) 3-seed ensemble
#   bash jobs/evaluate.sh ours_uniform  # Ours (Uniform, n<=6) 3-seed ensemble + Whole-Network GNN
#
# Evaluates: 11 SCC-pair sets (test & cal), 6 multi-SCC DAG sets (test & cal), 11 unseen-SCC sets
# (n=7..10 under work/large_scc/benchmarks/), Drosophila gap-gene Models A & B, 84 published real GRNs,
# and Learn-then-Test selective deferral. Finished outputs are skipped cleanly.

set -euo pipefail
MODE=${1:-ours_full}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
COMP=$REPO/work/full/compositions
LARGE=$REPO/work/large_scc/benchmarks
GAP=$REPO/work/full/real_grn
REAL=$REPO/work/real/networks
OUT=${OUT:-$REPO/logs/eval_run}

SHAPES="3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6"
DAGS="chain333 chain444 chain3333 fanout333 fanin333 diamond3333"
UNSEEN_SCC="test_scc7 test_scc8 test_scc9 test_scc10 test_7p3 test_7p4 test_7p5 test_8p4 test_9p3 test_3p7 test_4p8"
ALL_STD=$(for s in $SHAPES; do echo "test_$s cal_$s"; done; for d in $DAGS; do echo "test_dag_$d cal_dag_$d"; done)
PAIR_TEST=$(for s in $SHAPES; do echo "test_$s"; done)
stage() { echo "[$(date '+%F %T')] $*"; }

mkdir -p "$OUT"

eval_ensemble() {
  local tag=$1
  shift
  local ckpts=("$@")
  for f in "${ckpts[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
  mkdir -p "$OUT/pairs_dags/$tag" "$OUT/unseen_scc/$tag" "$OUT/bio_ops/gap_gene" "$OUT/bio_ops/real_grn"

  stage "$tag: standard pairs & DAGs (test + cal)"
  for R in 0 15; do
    for s in $ALL_STD; do
      [ -f "$OUT/pairs_dags/$tag/${s}_r$R.json" ] && continue
      python evaluate.py pipeline --ckpts "${ckpts[@]}" \
          --eval_dir "$COMP/$s" --refine_steps "$R" \
          --out_csv "$OUT/pairs_dags/$tag/${s}_r$R.csv" > "$OUT/pairs_dags/$tag/${s}_r$R.log" 2>&1
    done
    if [ -d "$LARGE" ]; then
      for s in $UNSEEN_SCC; do
        [ -f "$OUT/unseen_scc/$tag/${s}_r$R.json" ] && continue
        python evaluate.py pipeline --ckpts "${ckpts[@]}" \
            --eval_dir "$LARGE/$s" --refine_steps "$R" \
            --out_csv "$OUT/unseen_scc/$tag/${s}_r$R.csv" > "$OUT/unseen_scc/$tag/${s}_r$R.log" 2>&1
      done
    fi
    if [ -d "$GAP" ] && [ ! -f "$OUT/bio_ops/gap_gene/${tag}_r$R.json" ]; then
      python evaluate.py gap_gene --ckpts "${ckpts[@]}" \
          --data_base "$GAP" --model both --refine_steps "$R" \
          --out_json "$OUT/bio_ops/gap_gene/${tag}_r$R.json" > "$OUT/bio_ops/gap_gene/${tag}_r$R.log" 2>&1
    fi
    if [ -d "$REAL" ] && [ ! -f "$OUT/bio_ops/real_grn/${tag}_r$R/summary.json" ]; then
      python real_grn.py evaluate --data_dir "$REAL" --ckpts "${ckpts[@]}" \
          --refine_steps "$R" --out_dir "$OUT/bio_ops/real_grn/${tag}_r$R" > "$OUT/bio_ops/real_grn/${tag}_r$R.log" 2>&1
    fi
  done

  stage "Learn-then-Test selective deferral ($tag) -> $OUT/select_${tag}.txt"
  python analysis.py select --log_root "$OUT/pairs_dags" --runs "$tag" \
      --alphas 0.05 0.10 0.15 0.20 --delta 0.10 --out "$OUT/select_${tag}" > "$OUT/select_${tag}.log" 2>&1
}

if [ "$MODE" = "ours_full" ]; then
  eval_ensemble ours_full_ens "$RELEASE"/ours_full_seed{0,1,2}.pt
elif [ "$MODE" = "ours_uniform" ]; then
  eval_ensemble ours_uniform_n6_ens "$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt
  if [ -f "$RELEASE/baseline_whole_gnn.pt" ]; then
    mkdir -p "$OUT/pairs_dags/whole"
    for R in 0 15; do
      for s in $PAIR_TEST; do
        [ -f "$OUT/pairs_dags/whole/${s}_r$R.json" ] && continue
        python evaluate.py whole --ckpt "$RELEASE/baseline_whole_gnn.pt" --eval_dir "$COMP/$s" --refine_steps "$R" \
            --out_csv "$OUT/pairs_dags/whole/${s}_r$R.csv" > "$OUT/pairs_dags/whole/${s}_r$R.log" 2>&1
      done
    done
  fi
else
  echo "usage: bash jobs/evaluate.sh ours_full|ours_uniform" >&2
  exit 1
fi
stage "evaluation ($MODE) finished"
