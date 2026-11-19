#!/usr/bin/env python3
# Bar charts of VCSR-MC speedup over rocSPARSE row_split and nnz_split: python3 figures/plot_speedup_bars.py [RESULTS_DIR] [OUT_DIR]
import csv, glob, math, os, re, statistics, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = sys.argv[1] if len(sys.argv) > 1 else 'results'
OUT = sys.argv[2] if len(sys.argv) > 2 else 'figures'
KERNELS = [
    ('vcsr_mc', 'rocsparse_fp16', 'vcsr_mc (FP16 inputs) vs FP16 rocSPARSE', 'speedup_vcsr_mc_vs_rowsplit_nnzsplit'),
    ('vcsr_mc_fp32', 'rocsparse', 'vcsr_mc_fp32 vs FP32 rocSPARSE', 'speedup_vcsr_mc_fp32_vs_rowsplit_nnzsplit'),
]
ALGS = [('_row_split', 'rocSPARSE row_split', '#2a78d6'), ('_nnz_split', 'rocSPARSE nnz_split', '#eb6834')]
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'


def times(path):
    reps = {}
    for r in csv.DictReader(open(path)):
        if r.get('validation', 'pass') != 'pass':
            continue
        m = os.path.basename(r['mtx']).replace('.mtx', '')
        reps.setdefault(m, {}).setdefault(r['algo'], []).append(float(r['ms_mean']))
    return {m: {a: statistics.median(v) for a, v in d.items()} for m, d in reps.items()}


def geomean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


configs = {}
for f in glob.glob(os.path.join(RES, 'results300_*_S*T*_O*.csv')):
    if re.search(r'_(raw|rerun|rerun_corpus)\.csv$', f):
        continue
    S, Tk, O = map(int, re.search(r'_S(\d+)T(\d+)_O(\d+)\.csv$', f).groups())
    configs[(O, S, Tk)] = times(f)
if not configs:
    sys.exit(f'no results CSVs in {RES}')
OS = sorted({k[0] for k in configs})
os.makedirs(OUT, exist_ok=True)

for v, base, title, stem in KERNELS:
    best = {}
    for suf, _, _ in ALGS:
        for O in OS:
            for (o, S, Tk), t in configs.items():
                if o != O:
                    continue
                ms = [m for m in t if t[m].get(v, 0) > 0 and t[m].get(base + suf, 0) > 0]
                if not ms:
                    continue
                g = geomean([t[m][base + suf] / t[m][v] for m in ms])
                if (suf, O) not in best or g > best[(suf, O)][0]:
                    best[(suf, O)] = (g, S, Tk, sum(t[m][base + suf] > t[m][v] for m in ms), len(ms))
    Os = [O for O in OS if all((suf, O) in best for suf, _, _ in ALGS)]

    fig, ax = plt.subplots(figsize=(9, 4.8), facecolor=SURF)
    ax.set_facecolor(SURF)
    W, GAP = 0.36, 0.02
    for i, (suf, lab, color) in enumerate(ALGS):
        xs = [j + (i - 0.5) * (W + GAP) for j in range(len(Os))]
        ys = [best[(suf, O)][0] for O in Os]
        ax.bar(xs, ys, width=W, color=color, label=lab, zorder=3)
        for x, O, y in zip(xs, Os, ys):
            ty = max(y, 1.0) + 0.03 if abs(y - 1) < 0.1 else y + 0.03
            ax.text(x, ty, '%.2f×' % y, ha='center', va='bottom', fontsize=9, color=INK, zorder=5,
                    bbox=dict(boxstyle='square,pad=0.1', fc=SURF, ec='none'))
            ax.text(x, 0.04, 'S%d' % best[(suf, O)][1], ha='center', va='bottom', fontsize=8, color='white')
    ax.axhline(1, color=INK, lw=1, ls=(0, (4, 3)), zorder=4)
    tks = {O: sorted({best[(suf, O)][2] for suf, _, _ in ALGS}) for O in Os}
    ax.set_xticks(range(len(Os)))
    ax.set_xticklabels(['O=%d\nT_k=%s' % (O, '/'.join(map(str, tks[O]))) for O in Os])
    ax.set_ylim(0, max(best[(s, O)][0] for s, _, _ in ALGS for O in Os) * 1.18)
    n = max(b[4] for b in best.values())
    ax.set_ylabel(f'{v} speedup (geomean, {n} matrices)', fontsize=9.5, color=INK2)
    ax.grid(axis='y', color=GRID, lw=0.8, zorder=0)
    for s in ['top', 'right']:
        ax.spines[s].set_visible(False)
    for s in ['left', 'bottom']:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    fig.suptitle(f'{title}: speedup at the best S (AMD MI300A, {n} matrices)', x=0.01, ha='left', fontsize=12, color=INK)
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc='upper left', bbox_to_anchor=(0.005, 0.94), frameon=False, fontsize=9, ncol=2)
    fig.text(0.01, 0.005,
             'Matched precision. Label inside each bar = best segment width S for that comparison; T_k under each group = '
             'tile width of the best config(s).\nAbove 1× = VCSR faster. Speedup = geomean over matrices of rocSPARSE time / '
             'VCSR time; VCSR times include the clear of C.',
             fontsize=7.5, color=INK2, va='bottom')
    fig.tight_layout(rect=(0, 0.09, 1, 0.86))
    fig.savefig(os.path.join(OUT, stem + '.png'), dpi=160, facecolor=SURF)
    plt.close(fig)
    with open(os.path.join(OUT, stem + '.csv'), 'w') as f:
        f.write('vcsr_kernel,vs,O,S,T_k,geomean_speedup,vcsr_wins,n\n')
        for suf, _, _ in ALGS:
            for O in Os:
                g, S, Tk, w, nm = best[(suf, O)]
                f.write(f'{v},{base}{suf},{O},{S},{Tk},{g:.3f},{w},{nm}\n')
    print(os.path.join(OUT, stem + '.png'))
