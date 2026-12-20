#!/bin/bash
# Every dataset from scratch. Rerunning skips finished parts (.done markers, finished shards).
#
#   nohup bash jobs/data.sh > logs/data/data.out 2>&1 &
#
# 1. Corpus A on the GPU (generate.py root, preset corpus_a), then its cache.
# 2. CPU tasks, JOBS at a time, one thread each: Corpus D (6 jobs), the composition test and
#    calibration sets of SCC pairs and of DAGs, the gap gene networks, Corpus W (500 train, 5 val
#    and 2 test shards of 2000 cases).
# 3. Corpus D and Corpus W caches.
# Data in work/full/, logs in logs/data/.

set -euo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd)
cd "$REPO"
NPROC=$(nproc)      # before OMP_NUM_THREADS is set: GNU nproc honours it
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export DATA=$REPO/work/full LOG=$REPO/logs/data
JOBS=${JOBS:-$(( NPROC / 2 > 1 ? NPROC / 2 : 1 ))}
mkdir -p "$LOG" "$DATA/compositions"
stage() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------------------- 1. Corpus A
if [ ! -f "$DATA/corpusA/cache/.done" ]; then
  stage "Corpus A -> $LOG/corpusA.log"
  python generate.py root --preset corpus_a --out_dir "$DATA/corpusA" --device cuda \
      --workers $(( NPROC > 12 ? 12 : NPROC )) > "$LOG/corpusA.log" 2>&1
  python train.py --net root --mode cache --corpus_dir "$DATA/corpusA" --cache_dir "$DATA/corpusA/cache" \
      > "$LOG/corpusA_cache.log" 2>&1
  touch "$DATA/corpusA/cache/.done"
fi

# ---------------------------------------------------------------------------- 2. CPU tasks
tasks() {
  local j=0 i=0 pair shape spec
  for pair in 3:3 3:3 3:3 3:3 2:4 4:2; do
    echo "forced $j ${pair%:*} ${pair#*:}"
    j=$(( j + 1 ))
  done
  for shape in 3p3 2p4 4p2 3p4 4p3 4p4 3p5 5p3 4p5 5p5 6p6; do
    echo "pair test_$shape $(( 3101 + i ))"
    echo "pair cal_$shape $(( 4101 + i ))"
    i=$(( i + 1 ))
  done
  i=0
  for spec in chain333:3,3,3:0-1,1-2 chain444:4,4,4:0-1,1-2 chain3333:3,3,3,3:0-1,1-2,2-3 \
              fanout333:3,3,3:0-1,0-2 fanin333:3,3,3:0-2,1-2 diamond3333:3,3,3,3:0-1,0-2,1-3,2-3; do
    IFS=: read -r shape sizes edges <<< "$spec"
    echo "dag test_dag_$shape $(( 5101 + i )) $sizes $edges"
    echo "dag cal_dag_$shape $(( 5201 + i )) $sizes $edges"
    i=$(( i + 1 ))
  done
  echo "gap"
  for ((i = 0; i < 500; i++)); do echo "whole $i train $(( 70000 + i ))"; done
  for ((i = 0; i < 5; i++)); do echo "whole $(( 500 + i )) val $(( 80000 + i ))"; done
  for ((i = 0; i < 2; i++)); do echo "whole $(( 505 + i )) test $(( 90000 + i ))"; done
}

run_task() {
  local kind=$1 cache=$DATA/corpusA/cache comp=$DATA/compositions
  case $kind in
    forced)
      local j=$2 na=$3 nb=$4
      [ -f "$DATA/corpusD/.done_$j" ] && return 0
      python generate.py forced --corpus_cache "$cache" --out_dir "$DATA/corpusD" --split train \
          --na "$na" --nb "$nb" --n_cases 10000 --shard_size 1000 --shard_offset $(( j * 1000 )) \
          --seed $(( 500 + j )) --no_cuda > "$LOG/corpusD_$j.log" 2>&1 && touch "$DATA/corpusD/.done_$j" ;;
    pair)
      local name=$2 seed=$3 shape=${2#*_}
      [ -f "$comp/$name/.done" ] && return 0
      python compositions.py pair --corpus_cache "$cache" --out_dir "$comp/$name" --split test \
          --na "${shape%p*}" --nb "${shape#*p}" --n_cases 500 --n_cross 2 --seed "$seed" --no_cuda \
          > "$LOG/$name.log" 2>&1 && touch "$comp/$name/.done" ;;
    dag)
      local name=$2 seed=$3 sizes=${4//,/ } edges=${5//,/ }
      [ -f "$comp/$name/.done" ] && return 0
      python compositions.py dag --corpus_cache "$cache" --out_dir "$comp/$name" --split test \
          --sizes $sizes --edges $edges --n_cases 500 --n_cross 2 --seed "$seed" --no_cuda \
          > "$LOG/$name.log" 2>&1 && touch "$comp/$name/.done" ;;
    gap)
      [ -f "$DATA/real_grn/gap_gene_model_b/meta.json" ] && return 0
      python compositions.py gap_gene --out_base "$DATA/real_grn" > "$LOG/gap_gene.log" 2>&1 ;;
    whole)
      local shard=$2 split=$3 seed=$4
      [ -f "$DATA/corpusW/shards/$(printf 'shard_%04d' "$shard").npz" ] && return 0
      python compositions.py whole_corpus --corpus_cache "$cache" --out_dir "$DATA/corpusW" --split "$split" \
          --shard "$shard" --n_cases 2000 --n_cross 2 --seed "$seed" --no_cuda \
          > "$LOG/corpusW_$(printf '%04d' "$shard").log" 2>&1 ;;
  esac
}
export -f run_task

stage "CPU tasks, $JOBS at a time -> $LOG/"
status=0
tasks | xargs -P "$JOBS" -L 1 bash -c 'run_task "$@"' _ || status=$?
if [ "$status" -ne 0 ]; then
  stage "a CPU task failed (xargs status $status); the logs in $LOG/ say which"
  exit "$status"
fi

# ---------------------------------------------------------------------------- 3. caches
if [ ! -f "$DATA/corpusD/cache/.done" ]; then
  stage "Corpus D cache -> $LOG/corpusD_cache.log"
  python train.py --net forced --mode cache --corpus_dir "$DATA/corpusD" --cache_dir "$DATA/corpusD/cache" \
      > "$LOG/corpusD_cache.log" 2>&1
  touch "$DATA/corpusD/cache/.done"
fi
if [ ! -f "$DATA/corpusW/cache/.done" ]; then
  stage "Corpus W cache -> $LOG/corpusW_cache.log"
  python train.py --net root --mode cache --corpus_dir "$DATA/corpusW" --cache_dir "$DATA/corpusW/cache" \
      --max_fp 32 > "$LOG/corpusW_cache.log" 2>&1
  touch "$DATA/corpusW/cache/.done"
fi

# ---------------------------------------------------------------------------- 4. Large-SCC topologies & unseen-SCC benchmark (n = 7..10)
if [ ! -f "$REPO/work/large_scc/topologies_n7_10.npz" ]; then
  stage "Large-SCC topologies (n=7..10) -> $LOG/large_scc_topos.log"
  python jobs/build_large_scc_topos.py --out "$REPO/work/large_scc/topologies_n7_10.npz" > "$LOG/large_scc_topos.log" 2>&1
fi
if [ ! -f "$REPO/work/large_scc/benchmarks/test_4p8/meta.json" ]; then
  stage "Unseen-SCC benchmarks (n=7..10) -> $LOG/unseen_scc_bench.log"
  python jobs/build_unseen_scc_bench.py \
      --topo "$REPO/work/large_scc/topologies_n7_10.npz" \
      --corpus_cache "$DATA/corpusA/cache" \
      --out_root "$REPO/work/large_scc/benchmarks" > "$LOG/unseen_scc_bench.log" 2>&1
fi
stage "data finished"