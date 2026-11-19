# Results: VCSR-MC vs rocSPARSE SpMM on AMD MI300A

These are the measurements behind the two charts in `../figures/`. They cover 300 SuiteSparse matrices
(`../bench300/corpus300.csv`) on one AMD Instinct MI300A (gfx942, ROCm). They were run on the UOregon
Frank cluster, `odyssey` node, with one segment width S per GPU and all four GPUs in parallel.

## Files

`results300_<tag>_S<S>T<T_k>_O<O>.csv` holds one configuration:

- `S`: segment width (columns of A per VCSR segment). Tested values: 16, 32, 48 and 64.
- `T_k`: column tile of B/C per workgroup. It is capped at O. T_k = 512 is impossible, because it
  would need 2048 threads and the workgroup limit is 1024.
- `O`: number of columns of the dense matrices B and C.

| O | T_k | Files | Source |
|---|---|---|---|
| 32 | 32 | `results300_MI300A_S*T32_O32.csv` | First sweep, Nov 15–16 2026 |
| 64 | 64 | `results300_MI300A_v3_S*T64_O64.csv` | Sweep job 1681309, Nov 17–18 2026 |
| 128 | 128 | `results300_MI300A_v3_S*T128_O128.csv` | Job 1681309 |
| 256 | 128, 256 | `results300_MI300A_v3_S*T{128,256}_O256.csv` | Job 1681309 |
| 512 | 128, 256 | `results300_MI300A_v3_S*T{128,256}_O512.csv` | Job 1681309 |
