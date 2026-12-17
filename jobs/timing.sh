#!/bin/bash
# The timed runs, one after the other, on an otherwise idle machine: the homotopy-continuation solve
# (jobs/homotopy.sh solve), then analysis.py timing with seed 0, the ensemble, the whole-network
# baseline and the solver budgets on cuda and cpu. Checkpoints from RELEASE (default release/).
#
#   nohup bash jobs/timing.sh > logs/timing/timing.out 2>&1 &
#
# Both steps resume when rerun.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
mkdir -p logs/timing logs/homotopy

echo "[$(date '+%F %T')] 1/2 homotopy continuation -> logs/homotopy/solve.out"
bash jobs/homotopy.sh solve > logs/homotopy/solve.out 2>&1

echo "[$(date '+%F %T')] 2/2 timing -> logs/timing/timing.log"
python analysis.py timing --root "$RELEASE/root_seed0.pt" --forced "$RELEASE/forced_seed0.pt" \
    --ensemble_root "$RELEASE"/root_seed{0,1,2}.pt --ensemble_forced "$RELEASE"/forced_seed{0,1,2}.pt \
    --whole_ckpt "$RELEASE/whole.pt" --data_root work/full/compositions \
    --sets test_3p3 test_4p4 test_5p5 test_6p6 --max_cases 100 --devices cuda cpu \
    --out logs/timing/timing > logs/timing/timing.log 2>&1
cat logs/timing/timing.txt
echo "[$(date '+%F %T')] timing finished"
