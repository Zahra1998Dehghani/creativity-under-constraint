#!/usr/bin/env python3
"""
Draw the OMEGA audit problems and write them as a sample-ids file.

Eligible problems have all N_VARIANTS applied variants; the draw is stratified
over the solver categories and reproducible from the seed.

    python make_omega_ids.py --symbolic variants5p_matched/omega_symbolic.xlsx \\
        --out ../outputs/sample_ids_omega_n200_seed42.json --n 200 --seed 42
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd

from make_omega_bench import N_VARIANTS, SOLVERS

DATASET = "omega"
DEF_SYMBOLIC = "variants5p_matched/omega_symbolic.xlsx"
DEF_N = 200
DEF_SEED = 42
DEF_OUT = f"../outputs/sample_ids_{DATASET}_n{DEF_N}_seed{DEF_SEED}.json"
VARIANT_SEP = "_variant_"


def eligible_ids(sym: pd.DataFrame, n_variants: int = N_VARIANTS,
                 subsets=None) -> dict:
    """Return {problem id: subset} for the problems with all n_variants applied variants."""
    subsets = set(SOLVERS) if subsets is None else set(subsets)
    applied = sym[sym["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])].copy()
    applied = applied[applied["subset"].astype(str).isin(subsets)]
    applied["base"] = applied["id"].astype(str).str.rsplit(VARIANT_SEP, n=1).str[0]
    counts = applied.groupby("base")["variant_idx"].nunique()
    full = set(counts[counts == n_variants].index)
    sub_of = dict(zip(applied["base"], applied["subset"].astype(str)))
    return {pid: sub_of[pid] for pid in sorted(full)}


def allocate(available: dict, n: int, rng: random.Random) -> dict:
    """Return per-category shares for a draw of n; a category's shortfall goes to categories with spare problems."""
    cats = sorted(available)
    if n > sum(available.values()):
        raise SystemExit(f"only {sum(available.values())} eligible problems, need {n}")
    take = {c: 0 for c in cats}
    left = n
    while left > 0:
        open_cats = [c for c in cats if take[c] < available[c]]
        per, extra = divmod(left, len(open_cats))
        order = list(open_cats)
        rng.shuffle(order)
        for i, c in enumerate(order):
            want = per + (1 if i < extra else 0)
            got = min(want, available[c] - take[c])
            take[c] += got
            left -= got
    return take


def draw_ids(eligible: dict, n: int, seed: int) -> list:
    """Return n ids stratified over the categories of `eligible`, sorted."""
    rng = random.Random(seed)
    by_cat: dict = {}
    for pid, sub in eligible.items():
        by_cat.setdefault(sub, []).append(pid)
    shares = allocate({c: len(v) for c, v in by_cat.items()}, n, rng)
    picked = []
    for c in sorted(by_cat):
        picked += rng.sample(sorted(by_cat[c]), shares[c])
    picked = sorted(set(picked))
    if len(picked) != n:
        raise SystemExit(f"got {len(picked)} unique ids, expected {n}")
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbolic", default=DEF_SYMBOLIC,
                    help="the variant sheet (omega_symbolic.xlsx) the problems are drawn from")
    ap.add_argument("--out", default=DEF_OUT)
    ap.add_argument("--n", type=int, default=DEF_N)
    ap.add_argument("--seed", type=int, default=DEF_SEED)
    ap.add_argument("--n-variants", type=int, default=N_VARIANTS,
                    help="applied variants a problem must have to be eligible")
    ap.add_argument("--subsets", nargs="*", default=None,
                    help="categories to draw from (default: every solver category in the sheet)")
    a = ap.parse_args()

    sym = pd.read_excel(a.symbolic)
    eligible = eligible_ids(sym, a.n_variants, a.subsets)
    if not eligible:
        raise SystemExit(f"no problem with {a.n_variants} applied variants in {a.symbolic}")
    picked = draw_ids(eligible, a.n, a.seed)

    out = {"dataset": DATASET, "n": a.n, "seed": a.seed, "ids": picked}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")

    avail = Counter(eligible.values())
    drawn = Counter(eligible[i] for i in picked)
    for sub in sorted(avail):
        print(f"  {sub:40s}  {drawn[sub]:>4} of {avail[sub]:>4} eligible")
    print(f"\n{len(picked)} ids across {len(drawn)} categories "
          f"({len(eligible)} problems with {a.n_variants} applied variants)")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
