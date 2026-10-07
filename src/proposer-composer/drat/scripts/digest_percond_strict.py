#!/usr/bin/env python3
"""Print per-condition tables of the best proposer's lift over the composer alone.

Uses strict_success (judge_score on the judge benches), one column per composer
and mode, plus LaTeX rows.

Usage:
    python3 drat/scripts/digest_percond_strict.py [bench ...] [--allow-regex-method]
"""
import argparse
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

ROOT = os.environ.get('DRAT_OUTPUTS', 'drat/outputs')
MET = {'omega': 'strict_success', 'omnimath': 'strict_success',
       'macgyver': 'judge_score', 'creativitybench': 'judge_score'}
LBL = {'omega': '\\textsc{Omega}', 'omnimath': '\\textsc{Omni-MATH}',
       'macgyver': 'MacGyver', 'creativitybench': 'CreativityBench'}
MODES = ['plain', 'ssot', 'ce']
COMPOSERS = ['olmo32', 'qwen32']


def load(f):
    s = pd.read_excel(f, sheet_name=None)
    return s.get('per_item', list(s.values())[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('bench', nargs='*', default=list(MET),
                    help=f'benchmarks (default: {" ".join(MET)})')
    ap.add_argument('--root', default=ROOT, help='output root (default: $DRAT_OUTPUTS or drat/outputs)')
    ap.add_argument('--allow-regex-method', action='store_true',
                    help='use the regex prefilter (final/) for method conditions without a final_mj/ file')
    args = ap.parse_args()
    bad = [b for b in args.bench if b not in MET]
    if bad:
        ap.error(f'unknown benchmark(s) {bad}; expected from {list(MET)}')

    for bench in args.bench:
        met = MET[bench]
        names = oc.scored_files(args.root, bench, args.allow_regex_method)
        rows = {}
        for nm, f in names.items():
            p = nm[:-5].split('__')
            if len(p) != 3:
                continue
            try:
                x = load(f)
            except Exception as e:
                print('  skip', nm, e)
                continue
            if met not in x.columns:
                continue
            rows[tuple(p)] = float(pd.to_numeric(x[met], errors='coerce').mean()) * 100

        vs = sorted({v for (v, c, p) in rows
                     if all((v, c, 'none') in rows for c in COMPOSERS)})
        n_mj = sum('final_mj' in f for f in names.values())
        print(f'\n########## {bench} ##########')
        print(f'files: {len(names)} ({n_mj} from final_mj/)  cells: {len(rows)}  conditions: {len(vs)}')
        print(f"{'condition':<16}" + ''.join(f"{c[:4]+'-'+m:>12}"
                                             for c in COMPOSERS for m in MODES))
        latex = []
        for v in vs:
            cells = []
            for c in COMPOSERS:
                base = rows[(v, c, 'none')]
                for m in MODES:
                    lifts = [s - base for (vv, cc, p), s in rows.items()
                             if vv == v and cc == c and p != 'none'
                             and p.rsplit('_', 1)[-1] == m]
                    cells.append(max(lifts) if lifts else None)
            print(f'{v:<16}' + ''.join('     MISSING' if x is None else f'{x:>12.1f}'
                                       for x in cells))
            cond_lbl = v.replace('_', '\\_')
            latex.append(f'{cond_lbl:<20}& ' + ' & '.join(
                '--' if x is None else f'${"+" if x >= 0 else "-"}${abs(x):.1f}'
                for x in cells) + r' \\')
        print(f'\n=== LaTeX rows for {LBL[bench]} '
              f'(cols: OLMo plain/ssot/ce, Qwen plain/ssot/ce) ===')
        for r in latex:
            print(r)


if __name__ == '__main__':
    main()
