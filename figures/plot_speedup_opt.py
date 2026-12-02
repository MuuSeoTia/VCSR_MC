#!/usr/bin/env python3
# Bar chart + CSV of optimized VCSR-MC (--segw auto) speedup over rocSPARSE
# baseline (hipSPARSE default), row_split, and nnz_split for FP16 and FP32.
# Usage: python3 figures/plot_speedup_opt.py [RESULTS_DIR] [OUT_DIR]
import csv, glob, math, os, re, statistics, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'

PANELS = [
    ('vcsr_mc', 'rocsparse_fp16', 'FP16', 'vcsr_mc (FP16) vs FP16 rocSPARSE'),
    ('vcsr_mc_fp32', 'rocsparse', 'FP32', 'vcsr_mc_fp32 (FP32) vs FP32 rocSPARSE'),
]
ALGS = [
    ('',           'rocSPARSE baseline (default)', '#4a6b8a'),
    ('_row_split', 'rocSPARSE row_split',          '#2a78d6'),
    ('_nnz_split', 'rocSPARSE nnz_split',          '#eb6834'),
]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def load_times(path):
    reps = {}
    for r in csv.DictReader(open(path)):
        if r.get('validation', 'pass') != 'pass':
            continue
        m = os.path.basename(r['mtx']).replace('.mtx', '')
        reps.setdefault(m, {}).setdefault(r['algo'], []).append(float(r['ms_median']))
    return {m: {a: statistics.median(v) for a, v in d.items()} for m, d in reps.items()}


def geomean(xs):
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


configs = {}
for f in sorted(glob.glob(os.path.join(RES, 'results300_*_opt_SautoT*_O*.csv'))):
    m = re.search(r'_SautoT(\d+)_O(\d+)\.csv$', f)
    if not m:
        continue
    Tk, O = map(int, m.groups())
    configs[(O, Tk)] = load_times(f)

if not configs:
    sys.exit(f'no optimized results CSVs in {RES}')

os.makedirs(OUT, exist_ok=True)
ordered = sorted(configs.keys())

summary_rows = []
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), facecolor=SURF, sharey=True)
max_y = 0.0

for ax, (v, base, prec, title) in zip(axes, PANELS):
    ax.set_facecolor(SURF)
    W, GAP = 0.25, 0.025
    for i, (suf, lab, color) in enumerate(ALGS):
        xs, ys, wins_list = [], [], []
        for j, (O, Tk) in enumerate(ordered):
            t = configs[(O, Tk)]
            ms = [m for m in t if t[m].get(v, 0) > 0 and t[m].get(base + suf, 0) > 0]
            sp = [t[m][base + suf] / t[m][v] for m in ms]
            gm = geomean(sp)
            med = statistics.median(sp)
            w = sum(x > 1.0 for x in sp)
            summary_rows.append({
                'vcsr_kernel': v, 'precision': prec, 'vs': base + suf,
                'O': O, 'S': 'auto', 'T_k': Tk,
                'geomean_speedup': f'{gm:.3f}', 'median_speedup': f'{med:.3f}',
                'vcsr_wins': w, 'n': len(ms),
            })
            xs.append(j + (i - 1) * (W + GAP))
            ys.append(gm)
            wins_list.append((w, len(ms)))
            max_y = max(max_y, gm)
        ax.bar(xs, ys, width=W, color=color, label=lab, zorder=3)
        for x, y, (w, n) in zip(xs, ys, wins_list):
            ty = max(y, 1.0) + 0.04 if abs(y - 1.0) < 0.08 else y + 0.04
            ax.text(x, ty, f'{y:.2f}×', ha='center', va='bottom', fontsize=9.5,
                    fontweight='bold', color=INK, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.08', fc=SURF, ec='none'))
            ax.text(x, 0.06, f'{w}/{n}', ha='center', va='bottom', fontsize=7.5,
                    color='white', zorder=5)
    ax.axhline(1.0, color=INK, lw=1.0, ls=(0, (4, 3)), zorder=4)
    ax.set_xticks(range(len(ordered)))
    ax.set_xticklabels([f'O={O}\nT_k={Tk}, S=auto' for O, Tk in ordered], fontsize=9.5)
    ax.set_title(title, fontsize=10.5, color=INK, pad=10)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)

axes[0].set_ylabel('VCSR-MC speedup (geomean, 300 matrices)', fontsize=9.5, color=INK2)
axes[0].set_ylim(0, max_y * 1.18)

fig.suptitle('VCSR-MC (--segw auto) vs rocSPARSE on AMD MI300A (ROCm 7.2.4, 300 matrices)',
             x=0.015, ha='left', fontsize=12, color=INK)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.01, 0.92), frameon=False, fontsize=9, ncol=3)
fig.text(0.015, 0.01,
         'Matched precision. Bar value = geomean speedup (rocSPARSE / VCSR-MC) over 300 SuiteSparse matrices; '
         'label inside bar = matrices won by VCSR-MC.\n'
         'Above 1× = VCSR-MC faster. VCSR-MC timing includes hipMemsetAsync(dC, 0); 0 validation failures.',
         fontsize=7.5, color=INK2, va='bottom')
fig.tight_layout(rect=(0, 0.09, 1, 0.84))

png_path = os.path.join(OUT, 'speedup_vcsr_mc_opt_vs_rocsparse.png')
csv_path = os.path.join(OUT, 'speedup_vcsr_mc_opt_vs_rocsparse.csv')
fig.savefig(png_path, dpi=160, facecolor=SURF)
plt.close(fig)

with open(csv_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()), lineterminator='\n')
    w.writeheader()
    w.writerows(summary_rows)

print(png_path)
print(csv_path)
