#!/usr/bin/env python3
"""Count omega items the composer gets right when only a minority of drafts are correct.

Compares scored drafts (sk_scored/) with composer responses (syn/), ignoring
the constraints, and prints totals and per-proposer counts.

Usage:
    python3 drat/scripts/count_minority_correct.py [--composer olmo32]
"""
import argparse, collections, glob, os, sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("BENCH", "omega")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

if oc.BENCH != "omega":
    raise SystemExit("count_minority_correct.py reads omega outputs; unset BENCH or set BENCH=omega")
ap = argparse.ArgumentParser()
ap.add_argument("--composer", default="olmo32")
ap.add_argument("--root", default=os.path.join(os.environ.get('DRAT_OUTPUTS', 'drat/outputs'), 'omega'))
args = ap.parse_args()
ROOT = args.root
COMPOSER = args.composer
_eq = oc.answers_match      # same answer comparison as the main grid


tot = collections.Counter()
per_prop = collections.defaultdict(collections.Counter)

for skf in sorted(glob.glob(f'{ROOT}/sk_scored/*.xlsx')):
    name = os.path.basename(skf)[:-5]          # <cond>__<prop>
    parts = name.split('__')
    if len(parts) != 2:
        continue
    cond, prop = parts
    synf = f'{ROOT}/syn/{cond}__{COMPOSER}__{prop}.xlsx'
    if not os.path.exists(synf):
        continue

    reps = pd.read_excel(skf, sheet_name='per_rep')
    syn = pd.read_excel(synf)

    keys = ['id', 'variant'] if 'variant' in reps.columns and 'variant' in syn.columns else ['id']
    # per item: number of drafts, number correct, gold answer
    g = reps.groupby(keys).agg(n_drafts=('correct', 'size'),
                               n_ok=('correct', 'sum'),
                               gold=('gold', 'first')).reset_index()
    # composer response per item (first rep)
    syn1 = syn.sort_values(keys + (['rep'] if 'rep' in syn.columns else [])) \
              .drop_duplicates(subset=keys, keep='first')
    m = g.merge(syn1[keys + ['response']], on=keys, how='inner')

    for r in m.itertuples(index=False):
        tot['items'] += 1
        if not _eq(r.response, r.gold):
            continue
        n_ok, n_dr = int(r.n_ok), int(r.n_drafts)
        if n_ok == 0:
            cat = 'composer correct, 0 drafts correct'
        elif n_ok * 2 < n_dr:
            cat = 'composer correct, MINORITY of drafts correct'
        else:
            cat = 'composer correct, majority of drafts correct'
        tot[cat] += 1
        per_prop[prop][cat] += 1

print(f'===== omega / composer {COMPOSER} =====')
for k in ['items',
          'composer correct, majority of drafts correct',
          'composer correct, MINORITY of drafts correct',
          'composer correct, 0 drafts correct']:
    print(f'  {k:<48} {tot[k]}')

key = 'composer correct, MINORITY of drafts correct'
print('\nMinority-correct by proposer config:')
for p in sorted(per_prop, key=lambda q: -per_prop[q][key]):
    if per_prop[p][key]:
        print(f'  {p:<26} {per_prop[p][key]}')