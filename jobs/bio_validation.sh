#!/bin/bash
# End-to-end biological validation (phase portraits, failure dissection, controlled SCC size sweep,
# and paper figure composition) for unified CoFix-GRN checkpoints.
set -euo pipefail

REPO=${REPO:-$(cd "$(dirname "$0")/.." && pwd)}
PYTHON=${PYTHON:-python}
cd "$REPO"
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1

OUT=${OUT:-$REPO/work/validation/racipe}
RELEASE=${RELEASE:-$REPO/release}
FIGS=${FIGS:-$REPO/logs/validation/bio_validation_full}
CKPT=(--ckpts "$RELEASE"/ours_full_seed0.pt "$RELEASE"/ours_full_seed1.pt "$RELEASE"/ours_full_seed2.pt)
stage() { echo "[$(date '+%F %T')] $*"; }

mkdir -p "$FIGS"

# 1. Phase portraits (exact 2-gene SREBF1-YY1, projected 7-gene colorectal, projected 8-gene myeloid)
portrait_all() {
  local net=$1 subset=$2 label=$3; shift 3
  local dest=$FIGS/phase_portraits_v2/$net/$label
  local cache=$OUT/_tables_$subset
  stage "phase portraits: $net $label ($subset)"
  "$PYTHON" src/validation/scripts/phase_portraits.py --data_dir "$OUT/$subset" --network "$net" "${CKPT[@]}" \
      --table_cache_dir "$cache" --cases success typical failure --out_dir "$dest" "$@"
}
portrait_all shin2025 all pair
portrait_all shin2025 all scc7 --scc largest
portrait_all krumsiek2011 matched scc8

# 2. Failure analysis per fixed point on matched/ and all/ at 0.1 and 0.5 decades
for subset in matched all; do
  dest=$FIGS/failure_v2/$subset
  [ -d "$OUT/$subset" ] || continue
  stage "failure analysis, $subset -> $dest"
  "$PYTHON" src/validation/scripts/failure.py run --data_dir "$OUT/$subset" --networks krumsiek2011 shin2025 \
      "${CKPT[@]}" --out_dir "$dest" --tols 0.5 0.1
  for tol in 0.1 0.5; do
    "$PYTHON" src/validation/scripts/failure.py plot --out_dir "$dest" --tol "$tol"
  done
done

# 3. Controlled SCC size sweep (n = 2..14 random SCCs under training vs RACIPE + all biological SCC calls)
dest=$FIGS/size_sweep
stage "size sweep, synthetic SCCs (n=2..14) -> $dest"
for sizes in "2 3 4 5 6 7 8 9 10" "11 12 13 14"; do
  "$PYTHON" src/validation/scripts/size_sweep.py synthetic "${CKPT[@]}" --out_dir "$dest" \
      --sizes $sizes --graphs 60 --draws 5 --batch 25
done
stage "size sweep, biological SCCs -> $dest"
"$PYTHON" src/validation/scripts/size_sweep.py real "${CKPT[@]}" --out_dir "$dest" --data_dir "$OUT/all" \
    --table_cache_dir "$OUT/_tables_all" --networks krumsiek2011 shin2025
"$PYTHON" src/validation/scripts/size_sweep.py plot --out_dir "$dest" --tol 0.1

# 4. Generate unified Nature-style biological paper figures
stage "generate paper/figures/fig5_bio_transfer, fig6_bio_mechanistic, figS3_bio_portraits"
"$PYTHON" paper/fig5_bio_transfer.py
"$PYTHON" paper/fig6_bio_mechanistic.py
"$PYTHON" paper/figS3_bio_portraits.py
stage "DONE: $FIGS"
