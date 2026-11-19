#!/bin/bash
# Width sweep on one node, one segment width S per GPU: sbatch -N1 --exclusive jobs/width_sweep.sh
set -uo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
mkdir -p logs
TAG=MI300A_v3
JOB="${SLURM_JOB_ID:-local}"
echo "### $(hostname) $(date -u +%Y-%m-%dT%H:%M:%SZ) tag=$TAG"
rocm-smi --showpids 2>/dev/null | sed -n '/PID/,/====/p'
./build.sh > "logs/build_$JOB.log" 2>&1 || { echo "build failed: logs/build_$JOB.log"; exit 1; }
export VCSR_MTX_CACHE="$PWD/mtxcache"
mkdir -p "$VCSR_MTX_CACHE"
NAMECOL=$(head -1 bench300/corpus300.csv | tr ',' '\n' | grep -nx name | cut -d: -f1)
tail -n +2 bench300/corpus300.csv | cut -d, -f"$NAMECOL" \
  | xargs -P 96 -I{} ./build/spmm_vcsr --cache-only --mtx "matrices300/mtx/{}.mtx" \
  | awk '{n[$1]++} END {printf "### cache: %d built, %d already cached\n", n["built"], n["cached"]}'
echo "### cache ready $(date -u +%H:%M:%SZ), $(du -sh "$VCSR_MTX_CACHE" | cut -f1)"
pids=()
gpu=0
for S in 16 32 48 64; do
  ./run.sh --gpu "$gpu" --tag "$TAG" --segw "$S" --algos "rocsparse rocsparse_fp16 vcsr_mc vcsr_mc_fp32" \
      --tileK "128 256" --O "64 128 256 512" \
      > "logs/width_sweep_${TAG}_S${S}_gpu${gpu}_$JOB.out" 2>&1 &
  pids+=($!)
  gpu=$((gpu + 1))
  sleep 2
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
echo "### done $(date -u +%Y-%m-%dT%H:%M:%SZ) status=$status"
python3 orig_table.py $(ls results300_${TAG}_S*T*_O*.csv | grep -Ev "_(raw|rerun|rerun_corpus)\.csv$") \
    > "logs/width_sweep_${TAG}_tables_$JOB.txt" 2>&1
exit $status
