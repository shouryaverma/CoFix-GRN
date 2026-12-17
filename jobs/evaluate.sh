#!/bin/bash
# Evaluation on the composition test and calibration sets at R = 0 and 15 Newton steps per SCC, then
# the selective count and the bootstrap intervals; needs jobs/data.sh.
#
#   nohup bash jobs/evaluate.sh > logs/eval/evaluate.out 2>&1 &
#   RELEASE=work/release OUT=logs/eval_retrained nohup bash jobs/evaluate.sh > logs/eval_retrained.out 2>&1 &   # after jobs/train.sh
#
# Runs, in parallel on the GPU: seed0, seed1, seed2 (one model each) and ensemble (all three) on the
# SCC-pair and DAG sets and the gap gene networks; whole (whole-network baseline) on the SCC-pair test
# sets. Checkpoints from RELEASE (default release/). Outputs OUT/<run>/<set>_r<R>.{csv,json,log} (default logs/eval)
# and gap_gene_r<R>.json; finished files are skipped.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
COMP=$REPO/work/full/compositions
GAP=$REPO/work/full/real_grn
OUT=${OUT:-$REPO/logs/eval}
SHAPES="3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6"
DAGS="chain333 chain444 chain3333 fanout333 fanin333 diamond3333"
PAIR_TEST=$(for s in $SHAPES; do echo "test_$s"; done)
ALL_SETS=$(for s in $SHAPES; do echo "test_$s cal_$s"; done; for d in $DAGS; do echo "test_dag_$d cal_dag_$d"; done)
RUNS="seed0 seed1 seed2 ensemble whole"
stage() { echo "[$(date '+%F %T')] $*"; }

for s in $ALL_SETS; do [ -f "$COMP/$s/.done" ] || { echo "missing data set $s"; exit 1; }; done
[ -f "$GAP/gap_gene_model_b/meta.json" ] || { echo "missing gap gene networks"; exit 1; }
for f in "$RELEASE"/root_seed{0,1,2}.pt "$RELEASE"/forced_seed{0,1,2}.pt "$RELEASE/whole.pt"; do
  [ -f "$f" ] || { echo "missing $f"; exit 1; }
done
mkdir -p "$OUT"

eval_run() {
  local run=$1 cmd=pipeline sets=$ALL_SETS models R s
  case $run in
    seed*) models=(--root "$RELEASE/root_$run.pt" --forced "$RELEASE/forced_$run.pt") ;;
    ensemble) models=(--root "$RELEASE"/root_seed{0,1,2}.pt --forced "$RELEASE"/forced_seed{0,1,2}.pt) ;;
    whole) models=(--ckpt "$RELEASE/whole.pt"); cmd=whole; sets=$PAIR_TEST ;;
  esac
  mkdir -p "$OUT/$run"
  for R in 0 15; do
    for s in $sets; do
      [ -f "$OUT/$run/${s}_r$R.json" ] && continue
      python evaluate.py $cmd "${models[@]}" --eval_dir "$COMP/$s" --refine_steps $R \
          --out_csv "$OUT/$run/${s}_r$R.csv" > "$OUT/$run/${s}_r$R.log" 2>&1
    done
    if [ "$run" != whole ] && [ ! -f "$OUT/$run/gap_gene_r$R.json" ]; then
      python evaluate.py gap_gene "${models[@]}" --data_base "$GAP" --model both --refine_steps $R \
          --out_json "$OUT/$run/gap_gene_r$R.json" > "$OUT/$run/gap_gene_r$R.log" 2>&1
    fi
  done
}

stage "evaluation of $RELEASE, runs $RUNS -> $OUT/<run>/"
pids=()
for run in $RUNS; do
  eval_run "$run" > "$OUT/$run.out" 2>&1 &
  pids+=($!)
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
if [ "$status" -ne 0 ]; then
  stage "an evaluation failed; $OUT/<run>.out says which"
  exit 1
fi

stage "selective count -> $OUT/select.txt"
python analysis.py select --log_root "$OUT" --runs seed0 seed1 seed2 ensemble --alphas 0.05 0.1 --delta 0.1 \
    --out "$OUT/select" > "$OUT/select.log" 2>&1
for ref in seed0 whole; do
  stage "bootstrap, ensemble against $ref -> $OUT/bootstrap_ensemble_$ref.txt"
  python analysis.py bootstrap --log_root "$OUT" --final ensemble --reference $ref \
      --out "$OUT/bootstrap_ensemble_$ref.txt" > "$OUT/bootstrap_ensemble_$ref.log" 2>&1
done
stage "evaluation finished"
