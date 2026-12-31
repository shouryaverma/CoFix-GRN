#!/bin/bash
# Baselines and structural ablations of baselines.py across composition test sets (SCC pairs, DAGs,
# unseen-SCC sizes), 84 published biological GRNs, 4,000 RACIPE circuits, and interleaved GPU Pareto timing.
#
#   nohup bash jobs/baselines.sh > logs/baselines/baselines.out 2>&1 &
#
# Includes:
#   - Fair numerical external baselines (GPU float64, identical make_seeds + damped log-space relative Newton
#     + exact Jacobian stability): Random Log-Newton (Whole 16-seed, DAG 16-seed, DAG 64-seed, R=15),
#     and Adaptive ETDRK4 ODE Time-Integration (32-IC, RACIPE-style).
#   - Structural ML baselines/ablations: Compositional MLP, decode_all, decode_threshold, topology prior.
# Finished files are skipped cleanly.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
export PYTHONPATH=$REPO/src:$REPO/src/validation/scripts:$REPO PYTHONUNBUFFERED=1
RELEASE=${RELEASE:-$REPO/release}
COMP=$REPO/work/full/compositions
LARGE=$REPO/work/large_scc/benchmarks
REAL=$REPO/work/real/networks
RACIPE=$REPO/work/validation/racipe
CACHE_A=$REPO/work/full/corpusA/cache
OUT=$REPO/logs/eval
EVAL=$REPO/logs/eval_final
EXT=$EVAL/external
LOG=$REPO/logs/baselines
MLP=$REPO/work/train/mlp_seed0
SHAPES="3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6"
DAGS="chain333 chain444 chain3333 fanout333 fanin333 diamond3333"
UNSEEN_SCC="test_scc7 test_scc8 test_scc9 test_scc10 test_7p3 test_7p4 test_7p5 test_8p4 test_9p3 test_3p7 test_4p8"
SETS=$(for s in $SHAPES; do echo "test_$s"; done; for d in $DAGS; do echo "test_dag_$d"; done)
CKPTS=("$RELEASE"/ours_uniform_n6_seed{0,1,2}.pt)
OURS_FULL=("$RELEASE"/ours_full_seed{0,1,2}.pt)
stage() { echo "[$(date '+%F %T')] $*"; }

for s in $SETS; do [ -f "$COMP/$s/.done" ] || { echo "missing data set $s"; exit 1; }; done
for f in "${CKPTS[@]}"; do [ -f "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT" "$EXT" "$EXT/real_grn" "$EXT/racipe" "$LOG" "$MLP"

learned() {   # run name, then the model arguments of baselines.py pipeline
  local run=$1 R s
  shift
  mkdir -p "$OUT/$run"
  for R in 0 15; do
    for s in $SETS; do
      [ -f "$OUT/$run/${s}_r$R.json" ] && continue
      python src/baselines.py pipeline "$@" --eval_dir "$COMP/$s" --refine_steps $R \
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
    python src/baselines.py "$@" --eval_dir "$COMP/$s" --out_csv "$OUT/$run/${s}_r0.csv" \
        > "$OUT/$run/${s}_r0.log" 2>&1
  done
}

mlp() {
  if [ ! -f "$MLP/best.pt" ]; then
    python src/baselines.py train_mlp --cache_dir "$CACHE_A" --out_dir "$MLP" > "$LOG/train_mlp.log" 2>&1
    touch "$MLP/.done"
  fi
  mkdir -p "$EVAL/pairs_dags/compositional_mlp"
  for s in $SETS; do
    [ -f "$EVAL/pairs_dags/compositional_mlp/${s}_r0.json" ] && continue
    python src/baselines.py pipeline --ckpts "$MLP/best.pt" --eval_dir "$COMP/$s" --refine_steps 0 \
        --out_csv "$EVAL/pairs_dags/compositional_mlp/${s}_r0.csv" \
        > "$EVAL/pairs_dags/compositional_mlp/${s}_r0.log" 2>&1
  done
  if [ -d "$LARGE" ]; then
    mkdir -p "$EXT/unseen_scc/compositional_mlp"
    for s in $UNSEEN_SCC; do
      [ -f "$EXT/unseen_scc/compositional_mlp/${s}_r0.json" ] && continue
      python src/baselines.py pipeline --ckpts "$MLP/best.pt" --eval_dir "$LARGE/$s" --refine_steps 0 \
          --out_csv "$EXT/unseen_scc/compositional_mlp/${s}_r0.csv" \
          > "$EXT/unseen_scc/compositional_mlp/${s}_r0.log" 2>&1
    done
  fi
  if [ -d "$REAL" ] && [ ! -f "$EXT/real_grn/compositional_mlp_r0/summary.json" ]; then
    python src/baselines.py eval_real --method mlp --ckpts "$MLP/best.pt" --refine_steps 0 \
        --data_dir "$REAL" --out_dir "$EXT/real_grn/compositional_mlp_r0" \
        > "$EXT/real_grn/compositional_mlp_r0.log" 2>&1
  fi
  if [ -d "$RACIPE/all" ]; then
    for sub in all matched; do
      [ -f "$EXT/racipe/compositional_mlp_${sub}_r0/summary.json" ] && continue
      python src/baselines.py eval_racipe --method mlp --ckpts "$MLP/best.pt" --refine_steps 0 \
          --data_dir "$RACIPE/$sub" --out_dir "$EXT/racipe/compositional_mlp_${sub}_r0" \
          > "$EXT/racipe/compositional_mlp_${sub}_r0.log" 2>&1
    done
  fi
}

stage "1/3 structural baselines & ablations -> $OUT/<run>/ and $EVAL/pairs_dags/"
learned decode_all --ckpts "${CKPTS[@]}" --decode all > "$LOG/decode_all.out" 2>&1
learned decode_threshold --ckpts "${CKPTS[@]}" --decode threshold > "$LOG/decode_threshold.out" 2>&1
mkdir -p "$EVAL/pairs_dags/ours_no_count_head_ens"
for s in $SETS; do
  [ -f "$EVAL/pairs_dags/ours_no_count_head_ens/${s}_r0.json" ] && continue
  python src/baselines.py pipeline --ckpts "${CKPTS[@]}" --decode threshold --eval_dir "$COMP/$s" --refine_steps 0 \
      --out_csv "$EVAL/pairs_dags/ours_no_count_head_ens/${s}_r0.csv" \
      > "$EVAL/pairs_dags/ours_no_count_head_ens/${s}_r0.log" 2>&1
done
mlp > "$LOG/mlp.out" 2>&1
OMP_NUM_THREADS=4 numeric prior prior --cache_dir "$CACHE_A" > "$LOG/prior.out" 2>&1

stage "2/3 fair external numerical baselines (Random Log-Newton Whole/DAG & ODE 32-IC) -> $EXT/"
mkdir -p "$EXT/pairs_dags/log_newton_whole_16" "$EXT/unseen_scc/log_newton_whole_16"
for s in $SETS; do
  [ -f "$EXT/pairs_dags/log_newton_whole_16/${s}_r15.json" ] && continue
  python src/baselines.py log_newton --scope whole --budget 16 --steps 15 --eval_dir "$COMP/$s" \
      --out_csv "$EXT/pairs_dags/log_newton_whole_16/${s}_r15.csv" > "$EXT/pairs_dags/log_newton_whole_16/${s}_r15.log" 2>&1
done
if [ -d "$LARGE" ]; then
  for s in $UNSEEN_SCC; do
    [ -f "$EXT/unseen_scc/log_newton_whole_16/${s}_r15.json" ] && continue
    python src/baselines.py log_newton --scope whole --budget 16 --steps 15 --eval_dir "$LARGE/$s" \
        --out_csv "$EXT/unseen_scc/log_newton_whole_16/${s}_r15.csv" \
        > "$EXT/unseen_scc/log_newton_whole_16/${s}_r15.log" 2>&1
  done
fi
for B in 16 64; do
  for STEPS in 15 30 60 200; do
    if [ "$STEPS" -eq 15 ]; then
      TAG="log_newton_dag_${B}"
    else
      TAG="log_newton_dag_${B}_s${STEPS}"
    fi
    mkdir -p "$EXT/pairs_dags/$TAG" "$EXT/unseen_scc/$TAG" "$EXT/real_grn" "$EXT/racipe"
    for s in $SETS; do
      [ -f "$EXT/pairs_dags/$TAG/${s}_r${STEPS}.json" ] && continue
      python src/baselines.py log_newton --scope dag --budget "$B" --steps "$STEPS" --eval_dir "$COMP/$s" \
          --out_csv "$EXT/pairs_dags/$TAG/${s}_r${STEPS}.csv" > "$EXT/pairs_dags/$TAG/${s}_r${STEPS}.log" 2>&1
    done
    if [ -d "$LARGE" ]; then
      for s in $UNSEEN_SCC; do
        [ -f "$EXT/unseen_scc/$TAG/${s}_r${STEPS}.json" ] && continue
        python src/baselines.py log_newton --scope dag --budget "$B" --steps "$STEPS" --eval_dir "$LARGE/$s" \
            --out_csv "$EXT/unseen_scc/$TAG/${s}_r${STEPS}.csv" > "$EXT/unseen_scc/$TAG/${s}_r${STEPS}.log" 2>&1
      done
    fi
    if [ -d "$REAL" ] && [ ! -f "$EXT/real_grn/${TAG}_r${STEPS}/summary.json" ]; then
      python src/baselines.py eval_real --method log_newton_dag --budget "$B" --steps "$STEPS" \
          --data_dir "$REAL" --out_dir "$EXT/real_grn/${TAG}_r${STEPS}" > "$EXT/real_grn/${TAG}_r${STEPS}.log" 2>&1
    fi
    if [ -d "$RACIPE/all" ]; then
      for sub in all matched; do
        [ -f "$EXT/racipe/${TAG}_${sub}_r${STEPS}/summary.json" ] && continue
        python src/baselines.py eval_racipe --method log_newton_dag --budget "$B" --steps "$STEPS" \
            --data_dir "$RACIPE/$sub" --out_dir "$EXT/racipe/${TAG}_${sub}_r${STEPS}" > "$EXT/racipe/${TAG}_${sub}_r${STEPS}.log" 2>&1
      done
    fi
  done
done

mkdir -p "$EXT/pairs_dags/ode_32ic" "$EXT/unseen_scc/ode_32ic"
for s in $SETS; do
  [ -f "$EXT/pairs_dags/ode_32ic/${s}_r0.json" ] && continue
  python src/baselines.py ode --n_ic 32 --tau_max 50.0 --eval_dir "$COMP/$s" \
      --out_csv "$EXT/pairs_dags/ode_32ic/${s}_r0.csv" > "$EXT/pairs_dags/ode_32ic/${s}_r0.log" 2>&1
done
if [ -d "$LARGE" ]; then
  for s in $UNSEEN_SCC; do
    [ -f "$EXT/unseen_scc/ode_32ic/${s}_r0.json" ] && continue
    python src/baselines.py ode --n_ic 32 --tau_max 50.0 --eval_dir "$LARGE/$s" \
        --out_csv "$EXT/unseen_scc/ode_32ic/${s}_r0.csv" > "$EXT/unseen_scc/ode_32ic/${s}_r0.log" 2>&1
  done
fi
if [ -d "$REAL" ] && [ ! -f "$EXT/real_grn/ode_32ic_r0/summary.json" ]; then
  python src/baselines.py eval_real --method ode --n_ic 32 --tau_max 50.0 \
      --data_dir "$REAL" --out_dir "$EXT/real_grn/ode_32ic_r0" > "$EXT/real_grn/ode_32ic_r0.log" 2>&1
fi
if [ -d "$RACIPE/all" ]; then
  for sub in all matched; do
    [ -f "$EXT/racipe/ode_32ic_${sub}_r0/summary.json" ] && continue
    python src/baselines.py eval_racipe --method ode --n_ic 32 --tau_max 50.0 \
        --data_dir "$RACIPE/$sub" --out_dir "$EXT/racipe/ode_32ic_${sub}_r0" > "$EXT/racipe/ode_32ic_${sub}_r0.log" 2>&1
  done
fi

stage "3/3 interleaved GPU latency & accuracy Pareto benchmark -> $EXT/latency_pareto.json"
if [ ! -f "$EXT/latency_pareto.json" ]; then
  python src/baselines.py latency_pareto --ckpts "${OURS_FULL[@]}" \
      --targets "test_3p3=$COMP/test_3p3" "test_4p4=$COMP/test_4p4" "test_5p5=$COMP/test_5p5" \
                "test_6p6=$COMP/test_6p6" "test_dag_diamond3333=$COMP/test_dag_diamond3333" \
                "racipe_shin=$RACIPE/all/shin2025" \
      --max_cases 100 --warmup 3 --out_json "$EXT/latency_pareto.json" > "$EXT/latency_pareto.log" 2>&1
fi
stage "baselines finished"
