#!/bin/bash
# Homotopy-continuation baseline (HomotopyContinuation.jl, polyhedral homotopy, conservative tracking,
# one thread per process) on the timing sets of analysis.py timing.
#
#   nohup bash jobs/homotopy.sh mv    > logs/homotopy/mv.out 2>&1 &      # mixed volumes only
#   nohup bash jobs/homotopy.sh solve > logs/homotopy/solve.out 2>&1 &
#
# SPECS: set:path cap:shards. A case with more paths than the cap is recorded unsolved and its time is
# projected by evaluate.py homotopy. The cases of a set are split over its shards (one process each,
# every case on one thread). solve resumes (existing case files are skipped), then scores every set
# with evaluate.py homotopy into logs/homotopy/summary.{csv,txt}.
# Julia, its depot and its temporary files live under tools/.

set -euo pipefail
MODE=${1:?usage: bash jobs/homotopy.sh mv|solve}
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export TMPDIR=$REPO/tools/tmp JULIA_DEPOT_PATH=$REPO/tools/julia_depot PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
JULIA=$REPO/tools/julia-1.10.13/bin/julia
SPECS=${SPECS:-"test_3p3:1000000:8 test_4p4:100000:4 test_5p5:100000:4 test_6p6:100000:1"}
MAX_CASES=${MAX_CASES:-100}
COMP=$REPO/work/full/compositions
OUT=$REPO/work/homotopy
LOG=$REPO/logs/homotopy
mkdir -p "$OUT" "$LOG" "$TMPDIR"

echo "[$(date '+%F %T')] mode $MODE  specs $SPECS  max cases $MAX_CASES"
pids=()
SETS=""
for spec in $SPECS; do
  IFS=: read -r s cap shards <<< "$spec"
  SETS="$SETS $s"
  if [ "$MODE" = mv ]; then
    $JULIA --project="$REPO/src/homotopy" --threads=1 "$REPO/src/homotopy/solve_hc.jl" mv "$COMP/$s" "$OUT/$s" \
        $MAX_CASES $cap > "$LOG/mv_$s.log" 2>&1 &
    pids+=($!)
  else
    for ((k = 0; k < shards; k++)); do
      $JULIA --project="$REPO/src/homotopy" --threads=1 "$REPO/src/homotopy/solve_hc.jl" solve "$COMP/$s" "$OUT/$s" \
          $MAX_CASES $cap $k $shards > "$LOG/solve_${s}_$k.log" 2>&1 &
      pids+=($!)
    done
  fi
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "[$(date '+%F %T')] julia finished, status $status"

if [ "$MODE" = solve ] && [ "$status" -eq 0 ]; then
  python src/evaluate.py homotopy --data_root "$COMP" --hc_root "$OUT" --sets $SETS \
      --max_cases $MAX_CASES --out "$LOG/summary" > "$LOG/eval.log" 2>&1
  cat "$LOG/summary.txt"
fi
exit $status
