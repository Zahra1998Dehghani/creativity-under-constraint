"""Summarize transfer per benchmark and composer: share of conditions improved,
median number of proposers that help, and best mean lift.

Usage:
    PIPE=ce python3 drat/scripts/digest_all.py
"""
import os, glob, collections
import pandas as pd, numpy as np
ROOT = os.environ.get('DRAT_OUTPUTS', 'drat/outputs')
PIPE = os.environ.get('PIPE', 'ce')
MET = {'omega': 'correct', 'omnimath': 'correct',
       'macgyver': 'judge_score', 'creativitybench': 'judge_score'}
LBL = {'omega': '\\textsc{Omega}', 'omnimath': '\\textsc{Omni-MATH}',
       'macgyver': 'MacGyver', 'creativitybench': 'CreativityBench'}
CMP = {'olmo32': 'OLMo-2-32B', 'qwen32': 'Qwen3-32B'}

def load(f):
    s = pd.read_excel(f, sheet_name=None)
    return s.get('per_item', list(s.values())[0])

out = []
for bench in ['omega', 'omnimath', 'macgyver', 'creativitybench']:
    met = MET[bench]
    names = {}
    for sub in ['final', 'final_mj']:          # final_mj wins where it exists
        for f in glob.glob(f'{ROOT}/{bench}/{sub}/*.xlsx'):
            names[os.path.basename(f)] = f
    rows, nmj = {}, 0
    for nm, f in names.items():
        p = nm[:-5].split('__')
        if len(p) != 3: continue
        if PIPE != 'all' and p[2] != 'none' and p[2].rsplit('_', 1)[-1] != PIPE: continue
        try:
            x = load(f)
        except Exception as e:
            print('  skip', nm, e); continue
        if met not in x.columns: continue
        rows[tuple(p)] = float(pd.to_numeric(x[met], errors='coerce').mean()) * 100
        nmj += ('final_mj' in f)
    print(f'[{bench}] metric={met} cells={len(rows)} (from final_mj: {nmj})')
    for c in ['olmo32', 'qwen32']:
        vs = sorted({v for (v, cc, p) in rows if cc == c and (v, cc, 'none') in rows})
        props = sorted({p for (v, cc, p) in rows if cc == c and p != 'none'})
        counts, lifts = [], collections.defaultdict(list)
        for v in vs:
            base = rows[(v, c, 'none')]
            n = 0
            for p in props:
                s = rows.get((v, c, p))
                if s is None: continue
                lifts[p].append(s - base)
                if s > base: n += 1
            counts.append(n)
        if not counts: continue
        imp = 100.0 * sum(1 for n in counts if n > 0) / len(counts)
        A = max(float(np.mean(l)) for l in lifts.values())
        out.append((bench, c, len(counts), imp, int(np.median(counts)), len(props), A))
print()
print('| bench | composer | conds | improved | median | best lift |')
print('|---|---|---|---|---|---|')
for b, c, nv, imp, md, npz, A in out:
    print(f'| {b} | {c} | {nv} | {imp:.0f}% | {md} (of {npz}) | {A:+.1f} |')
print()
prev = None
for b, c, nv, imp, md, npz, A in out:
    nm = LBL[b] if b != prev else ''
    prev = b
    print(f'{nm:18s}& {CMP[c]:11s}& {imp:.0f}\\% & {md} & $+${A:.1f} \\\\')
