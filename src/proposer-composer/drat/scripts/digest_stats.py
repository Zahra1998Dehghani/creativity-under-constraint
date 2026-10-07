#!/usr/bin/env python3
"""Summarize proposer lift over the composer alone per benchmark and composer.

Prints the table and writes $DRAT_OUTPUTS/digest_stats.csv.

Usage:
    python3 drat/scripts/digest_stats.py
"""
import os, glob, collections
import numpy as np, pandas as pd

ROOT = os.environ.get('DRAT_OUTPUTS', 'drat/outputs')
MET  = {'omega':'correct','omnimath':'correct',
        'macgyver':'judge_score','creativitybench':'judge_score'}

def load(f):
    s = pd.read_excel(f, sheet_name=None)
    return s.get('per_item', list(s.values())[0])

out = []
for bench in ['omega','omnimath','macgyver','creativitybench']:
    met = MET[bench]
    names = {}
    for sub in ['final','final_mj']:
        for f in glob.glob(f'{ROOT}/{bench}/{sub}/*.xlsx'):
            names[os.path.basename(f)] = f
    rows = {}
    for nm, f in names.items():
        p = nm[:-5].split('__')
        if len(p) != 3: continue
        if p[2] == 'ce_alone': continue          # baseline-like, not a proposer
        try: x = load(f)
        except Exception: continue
        if met not in x.columns: continue
        rows[tuple(p)] = float(pd.to_numeric(x[met], errors='coerce').mean())*100

    for c in ['olmo32','qwen32']:
        conds = sorted({v for (v,cc,p) in rows if cc==c and (v,cc,'none') in rows})
        props = sorted({p for (v,cc,p) in rows if cc==c and p!='none'})
        lifts = collections.defaultdict(list)   # proposer -> lift per condition
        beat  = []                              # per condition: proposers above baseline
        cells = 0
        for v in conds:
            base = rows[(v,c,'none')]; n=0
            for p in props:
                s = rows.get((v,c,p))
                if s is None: continue
                lifts[p].append(s-base); cells += 1
                if s > base: n += 1
            beat.append(n)
        if not cells: continue
        pm = np.array([np.mean(l) for l in lifts.values()])   # per-proposer mean lift
        allc = np.concatenate([np.array(l) for l in lifts.values()])
        out.append(dict(bench=bench, composer=c,
                        n_cond=len(conds), n_prop=len(props), n_cells=cells,
                        beat_med=int(np.median(beat)),
                        cell_pos=100*float((allc>0).mean()),
                        mean=pm.mean(), median=np.median(pm),
                        p25=np.percentile(pm,25), p75=np.percentile(pm,75),
                        min=pm.min(), max=pm.max(), sd=pm.std(ddof=1)))

d = pd.DataFrame(out)
if d.empty:
    raise SystemExit(f"no scored files under {ROOT}/<bench>/final")
pd.set_option('display.width', 200)
print(d.round(2).to_string(index=False))
print(f"\ntotal cells across all benchmarks/composers: {d['n_cells'].sum()}")
print("n_cond = constraint conditions; n_prop = proposers pooled over the 3 modes;")
print("n_cells = n_cond x n_prop; mean/median/... are over the per-proposer MEAN lift.")
d.round(2).to_csv(f'{ROOT}/digest_stats.csv', index=False)
print(f"saved -> {ROOT}/digest_stats.csv")
