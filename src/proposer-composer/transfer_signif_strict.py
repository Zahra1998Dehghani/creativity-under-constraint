#!/usr/bin/env python3
"""Paired significance of the best proposer per transfer cell against the composer alone.

Exact McNemar on strict_success, sign-flip permutation on judge_score. The best
proposer is chosen on the same items, which the tests do not correct for.

Usage:
    PIPE=ce python transfer_signif_strict.py [--bench omega omnimath] [--composers ...]
"""
import argparse
import os
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "drat" / "scripts"))
import omega_common as oc  # noqa: E402

ROOT = os.environ.get("DRAT_OUTPUTS", "drat/outputs")
MET = {"omega": "strict_success", "omnimath": "strict_success",
       "macgyver": "judge_score", "creativitybench": "judge_score"}
ID_CANDIDATES = ["id", "item_id", "problem_id", "qid", "ID", "task_id"]


def mcnemar_exact_p(nb, nw):
    n = nb + nw
    if n == 0:
        return 1.0
    k = min(nb, nw)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def signflip_p(d, n_perm=10000, seed=0):
    d = np.asarray(d, dtype=float)
    d = d[~np.isnan(d)]
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    perm = np.abs((signs * d).mean(axis=1))
    return float((np.sum(perm >= obs) + 1) / (n_perm + 1))


def load(f):
    s = pd.read_excel(f, sheet_name=None)
    return s.get("per_item", list(s.values())[0])


def idcol(df):
    for c in ID_CANDIDATES:
        if c in df.columns:
            return c
    return df.columns[0]


def per_item(df, met):
    x = df.copy()
    c = idcol(x)
    x[c] = x[c].astype(str)
    if "rep" in x.columns:                      # several reps per item -> item mean
        x = x.groupby(c, as_index=False)[met].mean()
    return dict(zip(x[c], pd.to_numeric(x[met], errors="coerce")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--bench", nargs="+", default=["omega", "omnimath", "macgyver", "creativitybench"])
    ap.add_argument("--composers", nargs="+", default=["olmo32", "qwen32"])
    ap.add_argument("--out", default="drat/outputs/transfer_signif_table.csv")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0, help="seed of the sign-flip test")
    ap.add_argument("--allow-regex-method", action="store_true",
                    help="use the regex prefilter (final/) for method conditions without a final_mj/ file")
    args = ap.parse_args()
    PIPE = os.environ.get("PIPE", "ce")

    recs = []
    for bench in args.bench:
        met = MET[bench]
        names = oc.scored_files(args.root, bench, args.allow_regex_method)   # final_mj wins
        cells = {}
        for nm, f in names.items():
            p = nm[:-5].split("__")
            if len(p) != 3:
                continue
            variant, composer, prop = p
            if prop != "none" and PIPE != "all" and prop.rsplit("_", 1)[-1] not in ("plain", "ssot", PIPE):
                continue
            try:
                df = load(f)
            except Exception as e:
                print("  skip", nm, e); continue
            if met not in df.columns:
                continue
            cells[(variant, composer, prop)] = per_item(df, met)
        variants = sorted({v for v, _, _ in cells})
        for composer in args.composers:
            for variant in variants:
                alone = cells.get((variant, composer, "none"))
                if alone is None:
                    continue
                props = sorted(((p, s) for (v, c, p), s in cells.items()
                                if v == variant and c == composer and p != "none"),
                               key=lambda ps: ps[0])
                for mode in ["plain", "ssot", PIPE]:
                    cand = [(p, s) for p, s in props if p.rsplit("_", 1)[-1] == mode]
                    if not cand:
                        continue
                    # best proposer = highest mean metric; max keeps the smallest key on ties
                    best_p, best_s = max(cand, key=lambda ps: np.nanmean(list(ps[1].values())))
                    ids = sorted(set(alone) & set(best_s))
                    a = np.array([alone[i] for i in ids], dtype=float)
                    b = np.array([best_s[i] for i in ids], dtype=float)
                    d = b - a
                    n = len(d)
                    scale = 100.0 if met in ("correct", "strict_success") else 1.0
                    se = float(np.nanstd(d, ddof=1) / np.sqrt(n)) * scale if n > 1 else 0.0
                    binary = np.isin(np.concatenate([a, b]), (0.0, 1.0)).all()
                    if met in ("correct", "strict_success") and binary:
                        nb, nw = int((d > 0).sum()), int((d < 0).sum())
                        p = mcnemar_exact_p(nb, nw); test = "McNemar"
                    else:
                        nb, nw = int((d > 0).sum()), int((d < 0).sum())
                        p = signflip_p(d, args.n_perm, args.seed); test = "sign-flip perm"
                    recs.append({"bench": bench, "variant": variant, "composer": composer, "mode": mode,
                                 "best_proposer": best_p, "n": n,
                                 "alone": np.nanmean(a) * scale, "with": np.nanmean(b) * scale,
                                 "gain": np.nanmean(d) * scale, "ci95": 1.96 * se,
                                 "n_better": nb, "n_worse": nw, "test": test, "p": p})
    df = pd.DataFrame(recs)
    if df.empty:
        print("nothing found under", args.root); return
    df["sig"] = np.where(df.p < .001, "***", np.where(df.p < .01, "**", np.where(df.p < .05, "*", "")))
    pd.set_option("display.width", 250)
    fmt = {c: "{:.1f}".format for c in ("alone", "with", "ci95")}
    fmt["gain"] = "{:+.1f}".format; fmt["p"] = "{:.4f}".format
    for bench, g in df.groupby("bench", sort=False):
        print(f"\n=== {bench}: composer + best proposer vs composer alone "
              f"({'McNemar' if MET[bench] in ('correct','strict_success') else 'sign-flip permutation'}; "
              f"{'accuracy %' if MET[bench] in ('correct','strict_success') else 'judge score'}) ===")
        print(g.drop(columns=["bench", "test"]).to_string(index=False, formatters=fmt))
    df.to_csv(args.out, index=False)
    print(f"\nsaved -> {args.out}")
    ns = df[df.p >= .05]
    print(f"\ncells tested: {len(df)}   significant: {int((df.p < .05).sum())}   "
          f"not significant: {len(ns)}")
    if len(ns):
        print(ns[["bench", "variant", "composer", "mode", "gain", "p"]].to_string(index=False, formatters=fmt))


if __name__ == "__main__":
    main()