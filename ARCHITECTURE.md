# VCSR-MC Architecture, MI300A Evaluation, and Optimizations

Evaluated on AMD Instinct MI300A (`gfx942`, 228 CUs, 64 KiB LDS/CU, 128 GB unified HBM3)
with ROCm 7.2.4 (`librocsparse.so.1.0.70204`) over all 300 SuiteSparse matrices in
`bench300/corpus300.csv` (299 at `O=512` because `italy_osm` exceeds 32-bit `M*O` indexing).

## 1. Data path and format

```text
CSR A [M, K] (row-sorted cols)               dense B [K, O] (FP16 or FP32)
       |                                              |
flat-array OpenMP converter                           |
segments of S original columns (S in {16..128}, auto) |
       |                                              |
active rows sorted by (seg_nnz desc, row asc)         |
       |                                              |
16-row groups, depth-major slots                      |
  lcol: uint8_t (0xFF = pad), val: _Float16 / float   |
       |                                              |
same-segment work items (1..32 groups, heavy first)   |
       |                                              |
       +--> one 512-thread block per (item, T_k cols) +
                       |
          prologue: stage B in B_ROWS x 128 chunks through unioned LDS
          into registers b[RT][KC] (128-bit aligned global_load_dwordx4)
                       |
          group loop: scatter packed A into rotating 16 x S LDS tile (3 buffers)
          vectorized uint4 clear of previous buffer (skipped when g+2 >= ge)
                       |
          load A fragment once -> RT x KC wave64 MFMA (FP32 accumulate)
                       |
          agent-scope relaxed atomicAdd segment partials into C
          (hipMemsetAsync(dC, 0) included in timed HIP events)
```

Each packed depth slot stores every row's `d`-th retained entry in the segment; the 16 lanes
can have different original column offsets, reconstructed in LDS via `lcol` before MFMA.
Format storage is **3 B/slot** in FP16 (`uint8_t lcol` + `_Float16 val16`) and **5 B/slot**
in FP32 (`uint8_t lcol` + `float val`).

## 2. Corrections to the earlier static `ARCHITECTURE.md`

The earlier static review predated `VCSR_MC_mono` and real MI300A measurements. Four points
were stale or understated:

1. **A storage was already 3 B/slot, but `B` was still FP32 in `vcsr_mc`.**
   The baseline `vcsr_mc` kernel took FP32 `B` (`const float*`) and converted `B` to FP16
   on-chip, paying **2x higher `B` bandwidth** than `rocsparse_fp16` (which reads
   pre-converted FP16 `B`). Passing native FP16 `B` (`dB16`) with 128-bit `uint4` loads
   removes this handicap.
2. **Occupancy at `S >= 48` and `T_k >= 256` was underestimated.**
   `Bs` is only live during the prologue and dead for the entire group loop. Unioning `Bs`
   and `As` and staging `B` in `B_ROWS`-row chunks (`32` rows for FP16 `S >= 64`, `16` rows
   for FP32) cuts LDS to **8.7–12.7 KiB**, lifting occupancy to **8 waves/SIMD (max)** for
   FP16 across **`S = 16..128`** and for FP32 across **`S = 16..64`** (zero register spills).
   At high occupancy, larger `S` (`64, 96, 128`) slashes global `C` atomics and becomes
   strictly faster than `S=32` on medium/large matrices.
3. **`T_k = 512` is feasible at 512 threads.**
   Register-blocking `RT = 1, 2, 4` tiles of 16 output columns per wavefront lets one
   512-thread workgroup cover `T_k = 128, 256, 512` while reading and scattering `A` once
   per work item without growing LDS.
4. **Why `v_smfmac` (CDNA3 2:4 sparse MFMA) does not help unstructured SuiteSparse SpMM.**
   Scanning all 300 binary CSR matrices shows that on the 47 matrices where VCSR-MC wins
   (`useful_frac >= 0.20`), **83.6% of all nonzeros** (**91.8%** on the top 15 wins) fall in
   4-column windows with 3 or 4 nonzeros (`0/47` matrices satisfy 2:4). On sparse matrices
   where 2:4 holds (`useful_frac < 0.10`), execution is bound by global `C` atomic RMW traffic
   and `B`-tile bandwidth, far below the 980.6 TFLOPS dense FP16 MFMA roofline.

## 3. Compiler resource usage (ROCm 7.2.4, `gfx942`, `T_k = 128`, 512 threads)

| `S` | Previous FP16 VGPR / LDS / Occ | New FP16 VGPR / LDS / Occ | Previous FP32 VGPR / LDS / Occ | New FP32 VGPR / LDS / Occ |
|---:|---|---|---|---|
| 16 | 34 / 6,144 B / 8w | 30 / 4,352 B / 8w | 26 / 12,672 B / 8w | 32 / 8,704 B / 8w |
| 32 | 36 / 11,904 B / 8w | 32 / 8,704 B / 8w | 30 / 24,960 B / 4w | 36 / 8,704 B / **8w** |
| 48 | 38 / 17,664 B / 6w | 34 / 13,056 B / **8w** | 34 / 37,248 B / 2w | 40 / 9,600 B / **8w** |
| 64 | 40 / 23,424 B / 4w | 36 / 8,704 B / **8w** | 38 / 49,536 B / 2w | 44 / 12,672 B / **8w** |
| 96 | — | 40 / 9,600 B / **8w** | — | 52 / 18,816 B / **6w** |
| 128 | — | 45 / 12,672 B / **8w** | — | 61 / 24,960 B / **4w** |

All instances have **0 SGPR spills** and **0 VGPR spills**. At `T_k = 256` (`RT=2`, 512
threads), both FP16 (50 VGPRs) and FP32 (62 VGPRs) at `S=32` retain full **8 waves/SIMD**.

## 4. Measured MI300A results (300 SuiteSparse matrices, ROCm 7.2.4)

All numbers are matched-precision geomean speedups (median of 10 timed launches after 3
warmups; VCSR includes `hipMemsetAsync(dC, 0)` inside HIP events; 0 validation failures).

### Full 300 matrices (`O = 128, T_k = 128` and `O = 256, T_k = 256`)

| Config | Kernel | vs Prev Best `S` | vs `row_split` | vs `nnz_split` (wins) | vs `merge_path` | vs Best rocSPARSE |
|---|---|---:|---:|---:|---:|---:|
| `O=128, T=128, S=32` | `vcsr_mc` (FP16) | 1.11x | 1.91x | 1.05x (150/300) | 2.01x | 0.83x |
| `O=128, T=128, S=64` | `vcsr_mc` (FP16) | 1.22x | 2.08x | 1.14x (160/300) | 2.20x | 0.90x |
| `O=128, T=128, S=96` | `vcsr_mc` (FP16) | 1.25x | 2.14x | 1.17x (166/300) | 2.26x | 0.93x |
| **`O=128, T=128, S=auto`** | **`vcsr_mc` (FP16)** | **1.28x** (1.35x on >=1M) | **2.19x** | **1.20x (169/300)** | **2.31x** | **0.95x** |
| **`O=128, T=128, S=auto`** | **`vcsr_mc_fp32`** | **1.15x** (1.26x on >=1M) | **1.90x** | **1.12x (157/300)** | **2.04x** | **0.87x** |
| `O=256, T=256, S=48` | `vcsr_mc` (FP16) | 1.13x | 2.32x | 0.92x (125/300) | 1.87x | 0.82x |
| `O=256, T=256, S=96` | `vcsr_mc` (FP16) | 1.17x | 2.40x | 0.96x (134/300) | 1.94x | 0.85x |
| **`O=256, T=256, S=auto`** | **`vcsr_mc` (FP16)** | **1.20x** (1.20x on >=1M) | **2.44x** | **0.97x (134/300)** | **1.97x** | **0.87x** |
| **`O=256, T=256, S=auto`** | **`vcsr_mc_fp32`** | **1.14x** (1.27x on >=1M) | **2.13x** | **1.08x (151/300)** | **1.77x** | **0.87x** |

On a 30-matrix stratified subset at `O = 512`, `vcsr_mc` (`S=48, T=256`) reaches **1.21x**
over previous `S=48, T=256` (**3.71x** vs `row_split`, **1.08x** vs `nnz_split`), and
`vcsr_mc_fp32` (`S=32, T=512` and `S=48, T=256`) reaches **1.37x** over previous `S=48, T=256`
(**2.82x** vs `row_split`, **1.10x** vs `nnz_split`).

### Where VCSR-MC wins vs loses (`useful_frac` phase transition)

Across all 300 matrices, local segment density `useful_frac = nnz / (groups * 16 * S)`
cleanly separates regimes (on `nnz >= 100k`):
- **`useful_frac >= 0.35`** (banded, FEM, blocky matrices): **100% win rate** against best
  rocSPARSE per matrix; with `S=128`, `TSOPF_RS_b2052_c1` reaches **5.24x over `nnz_split`**
  and **5.45x over `row_split`** (`0.067 ms`, nearly 2x faster than the prior `S=32` kernel).
- **`useful_frac < 0.10`** (ultra-sparse power-law graphs, ~1 nonzero per row per segment):
  segment-major atomics amplify `C` traffic by `segs_per_row` (up to 89x on `kron_g500-logn18`),
  where CSR `row_split`/`nnz_split` remain faster.

### Host conversion cost

Replacing `std::unordered_map<int, std::vector<Entry>>` with the flat-array OpenMP converter
in `src/vcsr_mc.cu` cuts pure A conversion (FP32, 300 matrices) from **296.5 ms median
(54.7 s max)** down to **17.9 ms median (0.58 s max)** — a **15x geomean** and **95x
worst-case** speedup, matching bit-for-bit the original grouping order.

## 5. Optimizations implemented

1. **Native FP16 `B` + aligned 128-bit vector loads (`global_load_dwordx4`)** for `vcsr_mc`.
2. **Unioned `B_ROWS`-tiled LDS** (`32` rows for FP16 `S>=64`, `16` rows for FP32): full
   8 waves/SIMD across FP16 `S=16..128` and FP32 `S=16..64`.
3. **Multi-tile register blocking (`RT = 1, 2, 4`)**: 512-thread blocks cover `T_k = 128,
   256, 512` with a single `A` scatter per work item and no LDS growth.
4. **Vectorized `uint4` LDS zeroing** of `As[pbuf]` (removes second global `lcol` read;
   skipped when `g + 2 >= ge`).
5. **Agent-scope relaxed FP32 atomics** (`__hip_atomic_fetch_add(..., __ATOMIC_RELAXED,
   __HIP_MEMORY_SCOPE_AGENT)`).
6. **Flat-array OpenMP CSR -> VCSR converter** exploiting sorted CSR rows.
7. **O(1) Adaptive segmentation (`--segw auto`)** selecting `S` from `(M, nnz, O, precision)`.
