#!/bin/bash
# Full evaluation suite at R = 0 and R = 15 Newton steps per SCC.
#
# Usage:
#   bash jobs/evaluate.sh unified      # Unified 3-seed ensemble (release/unified_seed{0,1,2}.pt, root-only)
#   bash jobs/evaluate.sh baseline     # Baseline 3-seed Root+Forced ensemble + single seeds + WholeNet
#
# Evaluates: 11 SCC-pair sets (test & cal), 6 multi-SCC DAG sets (test & cal), 11 unseen-SCC sets
# (n=7..10 under work/large_scc/benchmarks/), Drosophila gap-gene Models A & B, 84 published real GRNs,
# and Learn-then-Test selective deferral. Finished outputs are skipped cleanly.

set -euo pipefail
MODE=${1:-unified}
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

if [ "$MODE" = "unified" ]; then
  ROOTS=("$RELEASE"/unified_seed{0,1,2}.pt)
  for f in "${ROOTS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
  mkdir -p "$OUT/pairs_dags/unified_ens" "$OUT/unseen_scc/unified_ens" "$OUT/bio_ops/gap_gene" "$OUT/bio_ops/real_grn"

  stage "Unified 3-seed ensemble: standard pairs & DAGs (test + cal)"
  for R in 0 15; do
    for s in $ALL_STD; do
      [ -f "$OUT/pairs_dags/unified_ens/${s}_r$R.json" ] && continue
      python baselines.py pipeline --root "${ROOTS[@]}" --forced none \
          --eval_dir "$COMP/$s" --refine_steps "$R" \
          --out_csv "$OUT/pairs_dags/unified_ens/${s}_r$R.csv" > "$OUT/pairs_dags/unified_ens/${s}_r$R.log" 2>&1
    done
    if [ -d "$LARGE" ]; then
      for s in $UNSEEN_SCC; do
        [ -f "$OUT/unseen_scc/unified_ens/${s}_r$R.json" ] && continue
        python baselines.py pipeline --root "${ROOTS[@]}" --forced none \
            --eval_dir "$LARGE/$s" --refine_steps "$R" \
            --out_csv "$OUT/unseen_scc/unified_ens/${s}_r$R.csv" > "$OUT/unseen_scc/unified_ens/${s}_r$R.log" 2>&1
      done
    fi
    if [ -d "$GAP" ] && [ ! -f "$OUT/bio_ops/gap_gene/unified_r$R.json" ]; then
      python evaluate.py gap_gene --root "${ROOTS[@]}" --forced "${ROOTS[@]}" \
          --data_base "$GAP" --model both --refine_steps "$R" \
          --out_json "$OUT/bio_ops/gap_gene/unified_r$R.json" > "$OUT/bio_ops/gap_gene/unified_r$R.log" 2>&1 || true
    fi
    if [ -d "$REAL" ] && [ ! -f "$OUT/bio_ops/real_grn/unified_r$R/summary.json" ]; then
      python real_grn.py evaluate --data_dir "$REAL" --root "${ROOTS[@]}" --forced "${ROOTS[@]}" \
          --refine_steps "$R" --out_dir "$OUT/bio_ops/real_grn/unified_r$R" > "$OUT/bio_ops/real_grn/unified_r$R.log" 2>&1 || true
    fi
  done

  stage "Learn-then-Test selective deferral -> $OUT/select_unified.txt"
  python analysis.py select --log_root "$OUT/pairs_dags" --runs unified_ens \
      --alphas 0.05 0.10 0.15 0.20 --delta 0.10 --out "$OUT/select_unified" > "$OUT/select_unified.log" 2>&1

elif [ "$MODE" = "baseline" ]; then
  for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt "$RELEASE/whole.pt"; do
    [ -f "$f" ] || { echo "missing $f"; exit 1; }
  done
  for run in seed0 seed1 seed2 ensemble whole; do
    mkdir -p "$OUT/$run"
    cmd=pipeline; sets=$ALL_STD
    case "$run" in
      seed*) models=(--root "$RELEASE/root_$run.pt" --forced "$RELEASE/forced_$run.pt") ;;
      ensemble) models=(--root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt) ;;
      whole) models=(--ckpt "$RELEASE/whole.pt"); cmd=whole; sets=$PAIR_TEST ;;
    esac
    for R in 0 15; do
      for s in $sets; do
        [ -f "$OUT/$run/${s}_r$R.json" ] && continue
        python evaluate.py "$cmd" "${models[@]}" --eval_dir "$COMP/$s" --refine_steps "$R" \
            --out_csv "$OUT/$run/${s}_r$R.csv" > "$OUT/$run/${s}_r$R.log" 2>&1
      done
    done
  done
  python analysis.py select --log_root "$OUT" --runs seed0 seed1 seed2 ensemble \
      --alphas 0.05 0.10 --delta 0.10 --out "$OUT/select" > "$OUT/select.log" 2>&1
else
  echo "usage: bash jobs/evaluate.sh unified|baseline" >&2
  exit 1
fi
stage "evaluation ($MODE) finished"
