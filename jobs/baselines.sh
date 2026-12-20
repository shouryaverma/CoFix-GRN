#!/bin/bash
# Baselines and ablations of baselines.py on the composition test sets (SCC pairs and DAGs), R = 0 and 15
# for the learned runs, then the bootstrap of the ensemble against each learned ablation; needs
# jobs/data.sh and the release.
#
#   nohup bash jobs/baselines.sh > logs/baselines/baselines.out 2>&1 &
#
# GPU, in parallel: root_only, decode_all, decode_threshold (release ensemble), and mlp (trained into
# work/train/mlp_seed0 with the root network's budget, then evaluated root-only). CPU, in parallel, 4
# threads each: prior, solver_dag_b8, solver_dag_b32, solver_whole_b8, solver_whole_b32. Outputs
# logs/eval/<run>/<set>_r<R>.{csv,json,log} (prior and solver: r0 only); finished files are skipped.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
COMP=$REPO/work/full/compositions
CACHE_A=$REPO/work/full/corpusA/cache
OUT=$REPO/logs/eval
LOG=$REPO/logs/baselines
MLP=$REPO/work/train/mlp_seed0
SHAPES="3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6"
DAGS="chain333 chain444 chain3333 fanout333 fanin333 diamond3333"
SETS=$(for s in $SHAPES; do echo "test_$s"; done; for d in $DAGS; do echo "test_dag_$d"; done)
ROOTS=("$RELEASE"/root_seed{0,1,2}.pt)
FORCED=("$RELEASE"/forced_seed{0,1,2}.pt)
stage() { echo "[$(date '+%F %T')] $*"; }

for s in $SETS; do [ -f "$COMP/$s/.done" ] || { echo "missing data set $s"; exit 1; }; done
for f in "${ROOTS[@]}" "${FORCED[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT" "$LOG" "$MLP"

learned() {   # run name, then the model arguments of baselines.py pipeline
  local run=$1 R s
  shift
  mkdir -p "$OUT/$run"
  for R in 0 15; do
    for s in $SETS; do
      [ -f "$OUT/$run/${s}_r$R.json" ] && continue
      python baselines.py pipeline "$@" --eval_dir "$COMP/$s" --refine_steps $R \
          --out_csv "$OUT/$run/${s}_r$R.csv" > "$OUT/$run/${s}_r$R.log" 2>&1
    done
  done
}

numeric() {   # run name, then the command and arguments of baselines.py prior or solver
  local run=$1 s
  shift
  mkdir -p "$OUT/$run"
  for s in $SETS; do
    [ -f "$OUT/$run/${s}_r0.json" ] && continue
    python baselines.py "$@" --eval_dir "$COMP/$s" --out_csv "$OUT/$run/${s}_r0.csv" \
        > "$OUT/$run/${s}_r0.log" 2>&1
  done
}

mlp() {
  if [ ! -f "$MLP/.done" ]; then
    python baselines.py train_mlp --cache_dir "$CACHE_A" --out_dir "$MLP" > "$LOG/train_mlp.log" 2>&1
    touch "$MLP/.done"
  fi
  learned mlp --root "$MLP/best.pt" --forced none
}

stage "baselines -> $OUT/<run>/"
pids=()
learned root_only --root "${ROOTS[@]}" --forced none > "$LOG/root_only.out" 2>&1 &
pids+=($!)
learned decode_all --root "${ROOTS[@]}" --forced "${FORCED[@]}" --decode all > "$LOG/decode_all.out" 2>&1 &
pids+=($!)
learned decode_threshold --root "${ROOTS[@]}" --forced "${FORCED[@]}" --decode threshold \
    > "$LOG/decode_threshold.out" 2>&1 &
pids+=($!)
mlp > "$LOG/mlp.out" 2>&1 &
pids+=($!)
OMP_NUM_THREADS=4 numeric prior prior --cache_dir "$CACHE_A" > "$LOG/prior.out" 2>&1 &
pids+=($!)
for scope in dag whole; do
  for b in 8 32; do
    OMP_NUM_THREADS=4 numeric "solver_${scope}_b$b" solver --scope $scope --budget $b --no_cuda \
        > "$LOG/solver_${scope}_b$b.out" 2>&1 &
    pids+=($!)
  done
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
if [ "$status" -ne 0 ]; then
  stage "a run failed; $LOG/<run>.out says which"
  exit 1
fi

for ref in root_only mlp decode_all decode_threshold; do
  stage "bootstrap, ensemble against $ref -> $OUT/bootstrap_ensemble_$ref.txt"
  python analysis.py bootstrap --log_root "$OUT" --final ensemble --reference $ref \
      --out "$OUT/bootstrap_ensemble_$ref.txt" > "$OUT/bootstrap_ensemble_$ref.log" 2>&1
done
stage "baselines finished"
