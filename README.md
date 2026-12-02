# VCSR-MC vs rocSPARSE on AMD MI300A

VCSR-MC SpMM (sparse A * dense B = dense C) on AMD MI300A GPU

## 1. Get the matrices

```bash
./get_matrices.sh
```

This downloads the matrices listed in `bench300/corpus300.csv` from SuiteSparse into `matrices300/mtx/`.

## 2. Build

```bash
./build.sh
```

This builds `build/spmm_vcsr`. The GPU target is detected with `rocminfo`; set `ARCH=gfx942` to choose it yourself.

## 3. Run

```bash
./run.sh
```

Defaults:
- kernels `rocsparse`, `rocsparse_fp16`, `vcsr_mc` and `vcsr_mc_fp32`;
- rocSPARSE algorithms: hipSPARSE default, row_split, nnz_split and merge_path;
- S = 32 (`--segw` accepts `16 32 48 64 96 128 auto`), T_k = 128 (`--tileK` accepts `16 32 64 128 256 512`), O = 128;
- 3 warm-up launches, then the median of 10 timed launches;
- 3 fresh processes per (matrix, kernel), with noisy matrices rerun.

`./run.sh --help` lists every option.

For a single-command reproduction with ROCm/rocSPARSE provenance, FP64 CPU-oracle smoke check, strict zero-failure check, and size-bucketed + conversion-cost summary (recommended for external verification):

```bash
./reproduce_amd.sh --matrices matrices300 --O "128 256 512" --segw auto --tileK "128 256"
```

Every result is validated against hipSPARSE.

Results go to `results300_MI300A_S32T128_O128.csv`, and the log to `logs/`. At the end the script prints speedup tables (orig_table.py), all at matched precision: vcsr_mc (FP16 A and B, FP32 accumulate and C) against rocSPARSE with FP16 inputs (rocsparse_fp16), and vcsr_mc_fp32 against FP32 rocSPARSE (rocsparse). There is one table per rocSPARSE algorithm (hipSPARSE default, row_split, nnz_split, merge_path) and one against the fastest algorithm per matrix.

To time a single matrix:

```bash
build/spmm_vcsr --mtx matrices300/mtx/enron.mtx --algo vcsr_mc,rocsparse_fp16 --O 128 --segw 32 --tileK 128 --warmup 3 --stat median
```

## 4. Full sweep and charts

```bash
sbatch -N1 --exclusive jobs/width_sweep.sh
```

This runs S = 16, 32, 48, 64 (one per GPU of a 4-GPU node), T_k = 128 and 256, and O = 64, 128, 256 and 512, writing one CSV per configuration. The O = 32 results come from `./run.sh --segw "16 32 48 64" --tileK 32 --O 32`.

The measured CSVs are in `results/`. To redraw the two charts in `figures/` from them:

```bash
python3 figures/plot_speedup_bars.py results figures
```

## Files

```
build.sh, CMakeLists.txt     build
get_matrices.sh              download the corpus
run.sh                       the benchmark
bench300/run300.py           one process per (matrix, kernel) over the corpus
rerun_noisy.py               reruns matrices whose repetitions disagree
orig_table.py, analyze.py    speedup tables
jobs/width_sweep.sh          the full sweep on one 4-GPU node
figures/plot_speedup_bars.py the speedup charts in figures/
results/                     measured CSVs, one per configuration (results/README.md)
bench300/corpus300.csv       the 300 SuiteSparse matrices
src/vcsr_mc.cu               the VCSR-MC kernels (FP16, FP32) and format construction
src/kernels.cu               the rocSPARSE baselines: hipSPARSE default and native
                             row_split, nnz_split, merge_path (FP32 and FP16 inputs)
src/main.cpp                 driver: runs, times and validates the kernels
include/                     Matrix Market reader, CSR, binary CSR cache, RCM reordering,
                             format struct
reference/vcsr_tc.cu         VCSR-TC (Tensor Core CUDA)
```

## To do

* "**Conversion cost:** The conversion time from and to CSR, expressed as the number of SpMM calls it takes to recover it. This should include the copy to the host and back when the matrix is already on the device, which is the typical case for our users."
* "**Matrix size:** The speedup for the larger matrices reported separately, since the smallest ones are likely limited by kernel launch latency."
* "**FP64:** Since most of our HPC users work in double precision, it would be interesting to understand where the FP64 issues or bottlenecks are for this algorithm."
