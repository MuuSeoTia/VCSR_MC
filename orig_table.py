#!/usr/bin/env python3
"""
Speedup tables at matched precision: FP32 VCSR-MC kernels against FP32 rocSPARSE, and
FP16-input VCSR-MC kernels against FP16-input rocSPARSE, for each rocSPARSE algorithm
and for the fastest algorithm per matrix.
"""
import csv, sys
from analyze import load, median, geo_gstd

VCSR16 = ['vcsr_mc']        # FP16 A and B, FP32 accumulate and C
VCSR32 = ['vcsr_mc_fp32']   # FP32 throughout
# Matched precision only: FP16-input kernels against rocSPARSE with FP16 A and B (FP32
# compute and C), FP32 kernels against FP32 rocSPARSE. One table per rocSPARSE algorithm,
# then the fastest algorithm per matrix (analyze.load adds rocsparse[_fp16]_best).
NAMES = {'': 'hipSPARSE default (row-split)', '_row_split': 'native row_split',
         '_nnz_split': 'native nnz_split', '_merge_path': 'native merge_path',
         '_best': 'best rocSPARSE algorithm per matrix'}
TABLES = [('rocsparse' + suf, VCSR32, f'FP32: over FP32 rocSPARSE {what}') for suf, what in NAMES.items()] + \
         [('rocsparse_fp16' + suf, VCSR16, f'FP16 inputs: over FP16-input rocSPARSE {what}') for suf, what in NAMES.items()]


def config(path):
    r = next(csv.DictReader(open(path)))
    sw = 'auto' if '_SautoT' in path else r['segw']
    return f"S{sw}/T{r['tileK']}/O{r['O']}"


HEAD = f"{'config':>14}  {'kernel':<26}{'n':>4}{'geomean':>9}{'gstd':>7}{'median':>8}{'min':>7}{'max':>8}{'wins':>9}{'max rel_l2':>12}"


def row(label, a, sp, err=None):
    gm, gs = geo_gstd(sp)
    tail = f"{err:>12.1e}" if err is not None else ""
    print(f"{label:>14}  {a:<26}{len(sp):>4}{gm:>8.2f}x{gs:>7.2f}{median(sp):>7.2f}x"
          f"{min(sp):>6.2f}x{max(sp):>7.1f}x{sum(s > 1 for s in sp):>5}/{len(sp):<3}{tail}")


for col, what in (('ms_mean', 'MEAN of 10 launches'), ('ms_median', 'MEDIAN of 10 launches')):
    loaded = {path: load(path, col) for path in sys.argv[1:]}
    for base, kernels, title in TABLES:
        printed_head = False
        pooled = {}
        for path, (_, t, e, _) in loaded.items():
            present = {a for m in t for a in t[m]}
            if base not in present:
                continue
            for a in [a for a in kernels if a in present]:
                mats = [m for m in t if t[m].get(base, 0) > 0 and t[m].get(a, 0) > 0]
                sp = [t[m][base] / t[m][a] for m in mats]
                if not sp:
                    continue
                if not printed_head:
                    print(f"\n=== Speedup {title} -- {what} ===")
                    print(HEAD)
                    printed_head = True
                pooled.setdefault(a, []).extend(sp)
                row(config(path), a, sp, max(e[m][a] for m in e if a in e[m]))
        if printed_head and len(loaded) > 1:
            for a, sp in pooled.items():
                row('all', a, sp)
print("\nPer matrix: median over repetitions (fresh processes). gstd = exp(sigma of log speedup).")
print("VCSR times include the clear of C their atomics need; rocSPARSE times are the compute call.")
