#!/usr/bin/env python3
import csv, collections, os, shutil, subprocess, sys
from pathlib import Path

SPREAD, RERUN_REPS = 2.0, 5
binary, corpus, mtxdir = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
here = Path(__file__).resolve().parent
for path in map(Path, sys.argv[4:]):
    raw_path = path.with_name(path.stem + '_raw.csv')
    if not raw_path.exists():
        shutil.copy(path, raw_path)
    rows = list(csv.DictReader(raw_path.open()))
    ms = collections.defaultdict(list)
    for r in rows:
        ms[(r['mtx'].split('/')[-1][:-4], r['algo'])].append(float(r['ms']))
    noisy = sorted({m for (m, _), v in ms.items() if min(v) > 0 and max(v) / min(v) > SPREAD})
    O, tk, sw = rows[0]['O'], rows[0]['tileK'], ('auto' if '_SautoT' in path.name else rows[0]['segw'])
    print(f"{path.name}: S={sw} T_k={tk} O={O}, {len(noisy)} noisy: {' '.join(noisy)}", flush=True)
    if not noisy:
        continue
    sub = path.with_name(path.stem + '_rerun_corpus.csv')
    with sub.open('w', newline='') as fh:
        reader = csv.DictReader(corpus.open())
        w = csv.DictWriter(fh, fieldnames=reader.fieldnames)
        w.writeheader()
        w.writerows(m for m in reader if m['name'] in noisy)
    out = path.with_name(path.stem + '_rerun.csv')
    extra, rest = os.environ.get('EXTRA', '--repeat 10 --warmup 3 --stat median').split(), []
    while extra:
        tok = extra.pop(0)
        if tok in ('--O', '--tileK', '--tile-cols', '--segw'):
            extra.pop(0)
        else:
            rest.append(tok)
    env = dict(os.environ, REPS=str(RERUN_REPS), ALGOS=os.environ.get('ALGOS', 'rocsparse vcsr_mc'),
               EXTRA=' '.join(['--O', O, '--tileK', tk, '--segw', sw] + rest))
    subprocess.run([sys.executable, str(here / 'bench300/run300.py'), binary, str(sub), mtxdir, str(out)],
                   env=env, check=True, stdout=subprocess.DEVNULL)
    new = list(csv.DictReader(out.open()))
    fields = list(rows[0].keys())
    with path.open('w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(r for r in rows if r['mtx'].split('/')[-1][:-4] not in noisy)
        w.writerows(new)
    sub.unlink()
    print(f"  replaced with {len(new)} rows from {RERUN_REPS} reps -> {path.name}", flush=True)
