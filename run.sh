#!/bin/bash
set -uo pipefail
cd "$(dirname "$0")"
export PATH=/opt/rocm/bin:$PATH

usage() {
  cat <<'EOF'
Usage: ./run.sh [options]

Runs the corpus benchmark, reruns noisy matrices, and prints the speedup tables.
Every option also reads an environment variable of the same name (in brackets),
which supplies the default. List options take space- or comma-separated values
and sweep every combination; each one writes its own CSV.

  --segw <list>           VCSR segment width S: 16 32 48 64 96 128 auto [SEGW=32]
  --tileK, --tile-cols <list>
                          output columns per block T_k: 16 32 64 128 256 512
                          (capped at O)                            [TILEK=128]
  --O <list>              dense columns of B and C                 [OS=128]
  --algos <list>          kernels, one process each                [ALGOS=rocsparse
                          rocsparse_fp16 vcsr_mc vcsr_mc_fp32]
  --rocsparse-alg <list>  rocSPARSE algorithms for the rocsparse kernels:
                          hipsparse row_split nnz_split merge_path [ROCSPARSE_ALG=all four]
  --reps <n>              fresh processes per (matrix, kernel)     [REPS=3]
  --warmup <n>            discarded launches per process           [WARMUP=3]
  --gpu <n>               HIP device; CPUs bound to that NUMA node [GPU=0]
  --tag <name>            result-file prefix                       [TAG=MI300A]
  --corpus <csv>          matrix list                              [CORPUS=bench300/corpus300.csv]
  --matrices <dir>        directory holding mtx/                   [D=./matrices300]
  --cache-dir <dir>       binary CSR cache, filled in parallel before timing;
                          "none" turns it off                      [VCSR_MTX_CACHE=./mtxcache]
  -h, --help

Results: results300_<tag>_S<S>T<T_k>_O<O>.csv   Log: logs/run_<tag>_<time>.log
EOF
}

CORPUS="${CORPUS:-bench300/corpus300.csv}"
D="${D:-$PWD/matrices300}"
TAG="${TAG:-MI300A}"
GPU="${GPU:-0}"
OS="${OS:-128}"
WARMUP="${WARMUP:-3}"
TILEK="${TILEK:-128}"
SEGW="${SEGW:-32}"
ROCSPARSE_ALG="${ROCSPARSE_ALG:-hipsparse,row_split,nnz_split,merge_path}"
ALGOS="${ALGOS:-rocsparse rocsparse_fp16 vcsr_mc vcsr_mc_fp32}"
REPS="${REPS:-3}"
VCSR_MTX_CACHE="${VCSR_MTX_CACHE:-$PWD/mtxcache}"

need() { [ $# -ge 2 ] || { echo "$1 needs a value" >&2; usage >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --segw)                need "$@"; SEGW="$2"; shift 2 ;;
    --tileK|--tile-cols)   need "$@"; TILEK="$2"; shift 2 ;;
    --O)                   need "$@"; OS="$2"; shift 2 ;;
    --algos)               need "$@"; ALGOS="$2"; shift 2 ;;
    --rocsparse-alg)       need "$@"; ROCSPARSE_ALG="$2"; shift 2 ;;
    --reps)                need "$@"; REPS="$2"; shift 2 ;;
    --warmup)              need "$@"; WARMUP="$2"; shift 2 ;;
    --gpu)                 need "$@"; GPU="$2"; shift 2 ;;
    --tag)                 need "$@"; TAG="$2"; shift 2 ;;
    --corpus)              need "$@"; CORPUS="$2"; shift 2 ;;
    --matrices)            need "$@"; D="$2"; shift 2 ;;
    --cache-dir)           need "$@"; VCSR_MTX_CACHE="$2"; shift 2 ;;
    -h|--help)             usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

# Lists: accept commas or spaces.
SEGWS=$(echo "$SEGW" | tr ',' ' ')
TILEKS=$(echo "$TILEK" | tr ',' ' ')
OS=$(echo "$OS" | tr ',' ' ')
export ALGOS=$(echo "$ALGOS" | tr ',' ' ')
ROCSPARSE_ALG=$(echo "$ROCSPARSE_ALG" | tr ' ' ',' | sed 's/,,*/,/g; s/^,//; s/,$//')
export REPS
for S in $SEGWS; do
  case "$S" in 16|32|48|64|96|128|auto) ;; *) echo "--segw must be 16, 32, 48, 64, 96, 128 or auto (got $S)" >&2; exit 2 ;; esac
done
for T in $TILEKS; do
  case "$T" in 16|32|64|128|256|512) ;; *) echo "--tileK must be 16, 32, 64, 128, 256 or 512 (got $T)" >&2; exit 2 ;; esac
done
for O in $OS; do
  case "$O" in ''|*[!0-9]*|0) echo "--O must be a positive integer (got $O)" >&2; exit 2 ;; esac
done
export HIP_VISIBLE_DEVICES="$GPU"
# spmm_vcsr reads VCSR_MTX_CACHE itself; an empty value turns the cache off.
[ "$VCSR_MTX_CACHE" = none ] && VCSR_MTX_CACHE=""
[ -n "$VCSR_MTX_CACHE" ] && VCSR_MTX_CACHE="$(mkdir -p "$VCSR_MTX_CACHE" && cd "$VCSR_MTX_CACHE" && pwd)"
export VCSR_MTX_CACHE

mkdir -p logs
NODE_CPUS=$(cat /sys/devices/system/node/node"$GPU"/cpulist 2>/dev/null)
LOG="logs/run_${TAG}_$(date -u +%Y%m%dT%H%M%SZ).log"
[ -x build/spmm_vcsr ] || { echo "build first: ./build.sh"; exit 1; }
[ -d "$D/mtx" ]        || { echo "fetch first: ./get_matrices.sh"; exit 1; }
{
  echo "### host: $(hostname)   $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "### rocm: $(cat /opt/rocm/.info/version 2>/dev/null || echo unknown)   $(hipcc --version 2>/dev/null | head -1)"
  echo "### rocsparse: $(readlink -f /opt/rocm/lib/librocsparse.so 2>/dev/null || echo unknown)"
  rocm-smi --showproductname 2>/dev/null | grep -E "Card Series|GFX Version" | head -2
  echo "### corpus: $CORPUS ($(($(wc -l < "$CORPUS")-1)) matrices)"
  echo "### protocol: repeat=10 warmup=$WARMUP, mean and median recorded; S in {$SEGWS}; T_k in {$TILEKS} (capped at O); O in {$OS}"
  echo "### kernels (one process each): $ALGOS"
  echo "### rocSPARSE algorithms: $ROCSPARSE_ALG"
  echo "### device: HIP_VISIBLE_DEVICES=$GPU, CPUs bound to NUMA node $GPU ($NODE_CPUS)"
  echo "### repetitions: $REPS per (matrix, kernel); per-matrix median reported"
  if [ -n "$NODE_CPUS" ] && taskset -c "$NODE_CPUS" true 2>/dev/null; then
    BIND=(taskset -c "$NODE_CPUS")
  else
    echo "### WARNING: cannot bind to node $GPU CPUs (run with --exclusive); unbound"
    BIND=()
  fi
  if [ -n "$VCSR_MTX_CACHE" ]; then
    # Parse every .mtx once, in parallel, so the timed processes load binary CSR.
    # Entries already present and up to date are kept.
    echo "### matrix cache: $VCSR_MTX_CACHE   $(date -u +%H:%M:%SZ)"
    NAMECOL=$(head -1 "$CORPUS" | tr -d '\r' | tr ',' '\n' | grep -nx name | cut -d: -f1)
    tail -n +2 "$CORPUS" | tr -d '\r' | cut -d, -f"$NAMECOL" \
      | xargs -P "$(( $(nproc) > 4 ? $(nproc) / 2 : 1 ))" -I{} ./build/spmm_vcsr --cache-only --mtx "$D/mtx/{}.mtx" \
      | awk '{n[$1]++} END {printf "### cache: %d built, %d already cached\n", n["built"], n["cached"]}'
  fi
  CSVS=()
  for S in $SEGWS; do
    for T in $TILEKS; do
      for O in $OS; do
        TK=$(( O < T ? O : T ))
        CSV="results300_${TAG}_S${S}T${TK}_O$O.csv"
        # Two T_k values capped to the same width are the same configuration.
        case " ${CSVS[*]-} " in *" $CSV "*) continue ;; esac
        export EXTRA="--O $O --tileK $TK --segw $S --repeat 10 --warmup $WARMUP --stat median --rocsparse-alg $ROCSPARSE_ALG"
        echo; echo "### S=$S T_k=$TK O=$O -> $CSV   $(date -u +%H:%M:%SZ)"
        time "${BIND[@]}" python3 bench300/run300.py ./build/spmm_vcsr "$CORPUS" "$D/mtx" "$CSV" > /dev/null
        echo "### rows: $(($(wc -l < "$CSV")-1))"
        CSVS+=("$CSV")
      done
    done
  done
  echo; echo "### rerunning noisy matrices   $(date -u +%H:%M:%SZ)"
  "${BIND[@]}" python3 rerun_noisy.py ./build/spmm_vcsr "$CORPUS" "$D/mtx" "${CSVS[@]}"
  echo
  python3 orig_table.py "${CSVS[@]}"
} 2>&1 | tee "$LOG"
echo "-> $LOG"
