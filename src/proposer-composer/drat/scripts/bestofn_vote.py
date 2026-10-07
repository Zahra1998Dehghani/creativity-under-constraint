#!/usr/bin/env python3
"""Self-consistency and oracle pass@k curves from the best-of-k composer runs.

Votes are cast on the scorer's answer key among compliant reps. Writes
<root>/bestofn_curves.csv.

Usage:
    BENCH=omega python3 drat/scripts/bestofn_vote.py [--ks 1 2 3 5 10 20]
"""
import argparse
import collections
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402


def vote_key(row):
    """Grouping key of one rep: the stored answer_key, else computed from pred."""
    k = row.get("answer_key")
    if isinstance(k, str) and k:
        return k
    p = row.get("pred")
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return ""
    return oc.answer_key_str(f"\\boxed{{{p}}}")


def self_consistent(comp):
    """Return whether the majority answer of the compliant reps is correct, or None if none voted."""
    keys = [vote_key(r) for r in comp.to_dict("records")]
    voted = [(k, r) for k, r in zip(keys, comp.to_dict("records")) if k]
    if not voted:
        return None
    win = collections.Counter(k for k, _ in voted).most_common(1)[0][0]
    r = next(r for k, r in voted if k == win)
    return bool(r["correct"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("DRAT_OUTPUTS", "drat/outputs"))
    ap.add_argument("--bench", default=oc.BENCH, help="benchmark (default: $BENCH or omega)")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 5, 10, 20],
                    help="sample counts k of the curves (k above the reps of a file is skipped)")
    ap.add_argument("--allow-regex-method", action="store_true",
                    help="use final/ for method conditions without a final_mj/ file")
    args = ap.parse_args()
    if args.bench != oc.BENCH:
        raise SystemExit(f"--bench {args.bench} needs BENCH={args.bench} (omega_common reads it)")

    broot = f"{args.root}/{args.bench}"
    cb = pd.read_csv(f"{args.root}/compute_budget2_{args.bench}.csv")
    files = []
    for x in sorted(glob.glob(f"{broot}/final/*__bok.xlsx")):
        mj = f"{broot}/final_mj/" + os.path.basename(x)
        if os.path.exists(mj):
            files.append(mj)
            continue
        if oc.needs_method_judge(args.bench, os.path.basename(x)[:-5]):
            msg = f"no judged file {mj} (condition with a method constraint)"
            if not args.allow_regex_method:
                raise SystemExit(msg + "; run the method judge, or pass --allow-regex-method")
            print(f"[warn] {msg}; using the regex prefilter")
        files.append(x)
    print(f"[vote] files: {len(files)}  judged-method files: {sum('/final_mj/' in x for x in files)}")

    rows = []
    for f in files:
        v, c, _ = os.path.basename(f)[:-5].split("__")
        try:
            _x = pd.ExcelFile(f)
            _sh = "per_rep" if "per_rep" in _x.sheet_names else _x.sheet_names[0]
            d = _x.parse(_sh)
        except Exception as e:
            print("skip", f, e)
            continue
        d["id"] = d["id"].astype(str)
        d = d.sort_values(["id", "rep"])
        nrep = int(d["rep"].max()) + 1
        g = cb[(cb.composer == c) & (cb.variant == v)]
        Q = float(g.Q.mean()) if len(g) else np.nan
        Da = float(g.D_alone.mean()) if len(g) else np.nan
        for k in [k for k in args.ks if k <= nrep]:
            sub = d[d.rep < k]
            sc_ok = por = 0
            n = 0
            for _iid, gi in sub.groupby("id"):
                n += 1
                if gi.strict_success.astype(bool).any():
                    por += 1
                comp = gi[gi.ok_constraints.astype(bool)]
                if comp.empty:
                    continue
                if self_consistent(comp):
                    sc_ok += 1
            Dk = float(sub.gen_tokens.mean())
            cost = (Q + k * Dk) / (Q + Da) if np.isfinite(Q) else np.nan
            rows.append(dict(variant=v, composer=c, k=k, n=n,
                             self_consistency=100 * sc_ok / n, pass_at_k=100 * por / n,
                             mean_gen_tokens=Dk, cost_x=cost))
    if not rows:
        raise SystemExit(f"[vote] nothing to score under {broot}/final/*__bok.xlsx")
    D = pd.DataFrame(rows).sort_values(["composer", "variant", "k"])
    D.to_csv(f"{args.root}/bestofn_curves.csv", index=False)
    for c, g in D.groupby("composer"):
        print(f"\n########## {c} : self-consistency % (oracle pass@k in brackets)")
        p = g.pivot_table(index="variant", columns="k", values="self_consistency")
        q = g.pivot_table(index="variant", columns="k", values="pass_at_k")
        for v in p.index:
            cells = " ".join(f"k{k}:{p.loc[v,k]:5.1f}[{q.loc[v,k]:5.1f}]"
                             for k in p.columns if not np.isnan(p.loc[v, k]))
            print(f"  {v:15s} {cells}")
        print("  cost x:", " ".join(f"k{k}:{g[g.k==k].cost_x.mean():.1f}" for k in sorted(g.k.unique())))
    print(f"\nsaved -> {args.root}/bestofn_curves.csv")


if __name__ == "__main__":
    main()
