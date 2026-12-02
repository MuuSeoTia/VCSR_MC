#!/bin/bash
# Single-command reproduction script for AMD MI300A (gfx942) vs rocSPARSE.
#
# Records ROCm/rocSPARSE/hardware provenance, builds spmm_vcsr for gfx942 with
# hipSPARSE + native rocSPARSE, verifies correctness against the FP64 CPU oracle,
# runs the matched-precision sweep, checks for zero validation failures, and prints
# both full-corpus and size-bucketed speedup tables.
#
# Usage:
#   ./reproduce_amd.sh [options]
#
# Options:
#   --matrices <dir>    directory containing mtx/ (default: ./matrices300)
#   --cache-dir <dir>   binary CSR cache directory (default: ./mtxcache, or "none")
#   --corpus <csv>      corpus CSV (default: bench300/corpus300.csv)
#   --O <list>          dense column widths to benchmark (default: "128 256 512")
#   --segw <list>       VCSR segment widths: 16 32 48 64 96 128 auto (default: "auto")
#   --tileK <list>      output tile widths: 16 32 64 128 256 512 (default: "128 256")
#   --reps <n>          fresh processes per (matrix, kernel) (default: 3)
#   --gpu <n>           GPU index if not bound by scheduler (default: 0)
#   --tag <name>        output tag (default: MI300A_repro)
#   --skip-build        reuse existing build/spmm_vcsr
#   -h, --help          show this help
set -euo pipefail
cd "$(dirname "$0")"

ROCM_PATH="${ROCM_PATH:-/opt/rocm}"
export PATH="$ROCM_PATH/bin:$PATH"

MATRICES="${D:-$PWD/matrices300}"
CACHE_DIR="${VCSR_MTX_CACHE:-$PWD/mtxcache}"
CORPUS="${CORPUS:-bench300/corpus300.csv}"
OS="${OS:-128 256 512}"
SEGW="${SEGW:-auto}"
TILEK="${TILEK:-128 256}"
REPS="${REPS:-3}"
GPU="${GPU:-0}"
TAG="${TAG:-MI300A_repro}"
SKIP_BUILD=0

usage() { sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//'; }
need() { [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --matrices)   need "$@"; MATRICES="$2"; shift 2 ;;
    --cache-dir)  need "$@"; CACHE_DIR="$2"; shift 2 ;;
    --corpus)     need "$@"; CORPUS="$2"; shift 2 ;;
    --O)          need "$@"; OS="$2"; shift 2 ;;
    --segw)       need "$@"; SEGW="$2"; shift 2 ;;
    --tileK|--tile-cols) need "$@"; TILEK="$2"; shift 2 ;;
    --reps)       need "$@"; REPS="$2"; shift 2 ;;
    --gpu)        need "$@"; GPU="$2"; shift 2 ;;
    --tag)        need "$@"; TAG="$2"; shift 2 ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

for tool in python3 cmake "$ROCM_PATH/bin/amdclang++" strings; do
  command -v "$tool" >/dev/null || { echo "missing prerequisite: $tool" >&2; exit 2; }
done
[ -f "$CORPUS" ]       || { echo "missing corpus: $CORPUS" >&2; exit 2; }
[ -d "$MATRICES/mtx" ] || { echo "missing matrix directory: $MATRICES/mtx (stage SuiteSparse matrices first)" >&2; exit 2; }

mkdir -p logs
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
PROV="logs/repro_${TAG}_${STAMP}_env.txt"
{
  echo "### VCSR-MC AMD Reproduction Provenance"
  echo "utc:        $STAMP"
  echo "host:       $(hostname)"
  echo "git_head:   $(git rev-parse HEAD 2>/dev/null || echo none)"
  echo "rocm:       $(cat "$ROCM_PATH/.info/version" 2>/dev/null || echo unknown)"
  echo "compiler:   $("$ROCM_PATH/bin/amdclang++" --version | head -1)"
  echo "rocsparse:  $(readlink -f "$ROCM_PATH/lib/librocsparse.so" 2>/dev/null || echo unknown)"
  echo "hipsparse:  $(readlink -f "$ROCM_PATH/lib/libhipsparse.so" 2>/dev/null || echo unknown)"
  echo "corpus:     $CORPUS ($(($(wc -l < "$CORPUS")-1)) matrices)"
  echo "config:     O={$OS} segw={$SEGW} tileK={$TILEK} reps=$REPS gpu=$GPU"
  echo "--- rocm-smi ---"
  rocm-smi --showproductname --showclocks --showpids 2>/dev/null || true
} | tee "$PROV"

if [ "$SKIP_BUILD" -eq 0 ]; then
  ARCH="${ARCH:-$(rocminfo 2>/dev/null | grep -oE 'gfx[0-9a-z]+' | head -1 || true)}"
  [ -n "$ARCH" ] || { echo "no AMD GPU detected (set ARCH=gfx942 to cross-build)" >&2; exit 1; }
  echo "### building for $ARCH"
  cmake -S . -B build -DGPU_ARCH="$ARCH" -DCMAKE_HIP_ARCHITECTURES="$ARCH" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_COMPILER="$ROCM_PATH/bin/amdclang++" \
        -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/amdclang++" \
        -DCMAKE_PREFIX_PATH="$ROCM_PATH"
  cmake --build build -j"${SLURM_CPUS_PER_TASK:-16}"
  grep -q "HAVE_ROCSPARSE_NATIVE" build/CMakeFiles/spmm_vcsr.dir/flags.make 2>/dev/null \
    || { echo "ERROR: built without native rocSPARSE (librocsparse-dev required)" >&2; exit 1; }
fi

# 1. CPU-oracle correctness smoke test on aligned & unaligned widths before timing.
SMOKE_MTX="$(find "$MATRICES/mtx" -maxdepth 1 -name 'enron.mtx' | head -1)"
if [ -z "$SMOKE_MTX" ]; then
  SMOKE_MTX="$(find "$MATRICES/mtx" -maxdepth 1 -name '*.mtx' | head -1)"
fi
SMOKE_CACHE=""
[ "$CACHE_DIR" != none ] && SMOKE_CACHE="$CACHE_DIR"
echo "### CPU-oracle correctness check on $(basename "$SMOKE_MTX")"
HIP_VISIBLE_DEVICES="$GPU" VCSR_MTX_CACHE="$SMOKE_CACHE" ./build/spmm_vcsr --mtx "$SMOKE_MTX" \
  --algo rocsparse,rocsparse_fp16,vcsr_mc,vcsr_mc_fp32 \
  --rocsparse-alg hipsparse,row_split,nnz_split,merge_path \
  --O 129 --segw auto --tileK 256 --repeat 2 --warmup 1 --check cpu

# 2. Run the full matched-precision benchmark via run.sh.
./run.sh --gpu "$GPU" --tag "$TAG" --corpus "$CORPUS" --matrices "$MATRICES" \
         --cache-dir "$CACHE_DIR" --segw "$SEGW" --tileK "$TILEK" --O "$OS" --reps "$REPS"

# 3. Verify zero validation failures and print size-bucketed + conversion summary.
python3 - "$CORPUS" "$TAG" <<'PY'
import csv, glob, math, collections, sys
corpus_path, tag = sys.argv[1], sys.argv[2]
corpus = {r['name']: int(r['nnz']) for r in csv.DictReader(open(corpus_path))}
csvs = sorted(p for p in glob.glob(f"results300_{tag}_S*T*_O*.csv")
              if not p.endswith(("_raw.csv", "_rerun.csv", "_rerun_corpus.csv")))
if not csvs:
    sys.exit("ERROR: no result CSVs produced")
bad = 0
def med(v): v=sorted(v); n=len(v); return v[n//2] if n%2 else 0.5*(v[n//2-1]+v[n//2])
def gm(v): return math.exp(sum(math.log(x) for x in v)/len(v)) if v else float('nan')

print("\n=== Validation & Size-Bucket Summary (median of 10 launches, median over reps) ===")
for p in csvs:
    rows = list(csv.DictReader(open(p)))
    fails = [r for r in rows if r.get('validation') != 'pass']
    bad += len(fails)
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    c = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        m = r['mtx'].split('/')[-1].replace('.mtx', '')
        t[m][r['algo']].append(float(r['ms_median']))
        c[m][r['algo']].append(float(r['convert_ms']))
    mt = {m: {a: med(v) for a, v in d.items()} for m, d in t.items()}
    mc = {m: {a: med(v) for a, v in d.items()} for m, d in c.items()}
    print(f"\n{p}: matrices={len(mt)}/{len(corpus)}, validation_fails={len(fails)}")
    for cand, rrow, rnnz, rmer in [
        ("vcsr_mc", "rocsparse_fp16_row_split", "rocsparse_fp16_nnz_split", "rocsparse_fp16_merge_path"),
        ("vcsr_mc_fp32", "rocsparse_row_split", "rocsparse_nnz_split", "rocsparse_merge_path"),
    ]:
        for bname, pred in [("all", lambda n: True), ("<100k", lambda n: n<100_000),
                            ("100k-1M", lambda n: 100_000<=n<1_000_000), (">=1M", lambda n: n>=1_000_000)]:
            ms = [m for m in mt if pred(corpus.get(m, 0)) and cand in mt[m] and rnnz in mt[m]]
            if not ms: continue
            sr = gm([mt[m][rrow]/mt[m][cand] for m in ms if rrow in mt[m]])
            sn = gm([mt[m][rnnz]/mt[m][cand] for m in ms])
            sb = gm([min(mt[m][k] for k in (rrow, rnnz, rmer) if k in mt[m])/mt[m][cand] for m in ms])
            print(f"  {cand:13s} [{bname:7s}, n={len(ms):3d}]: vs row={sr:.2f}x | vs nnz={sn:.2f}x | vs best={sb:.2f}x")
        convs = [mc[m][cand] for m in mc if cand in mc[m]]
        if convs:
            print(f"  {cand:13s} convert_ms: median={med(convs):.2f} ms, max={max(convs):.1f} ms")
if bad > 0:
    sys.exit(f"ERROR: {bad} validation failures detected")
print("\nALL VALIDATION CHECKS PASSED.")
PY
