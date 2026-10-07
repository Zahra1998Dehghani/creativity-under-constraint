#!/usr/bin/env python3
"""Accuracy on the OMEGA originals and their matched variants over repeated samples.

Prints per-sample accuracy, the paired drop from originals to variants, and decoding
variation against perturbation variation.

    python analyse_matched.py --roots ../outputs_omega_matched_s1 ../outputs_omega_matched_s2 ../outputs_omega_matched_s3 \\
        --models gpt-4.1=gpt-4.1 gpt-5.4-mini=gpt-5.4-mini_effort-low Qwen3-32B=Qwen3-32B
"""
from __future__ import annotations

import argparse
import glob
import statistics as st
from pathlib import Path

import pandas as pd

import score_omega_var5 as S


N_DEFAULT = 200     # problems of the sample-ids draw
SEED_DEFAULT = 42   # seed of the sample-ids draw


def load(root, tag, version, n=N_DEFAULT, seed=SEED_DEFAULT):
    g = glob.glob(str(Path(root) / "omega" / version / f"omega_{version}_{tag}_n{n}_seed{seed}_answers.xlsx"))
    if not g:
        return None
    d = S.score_sheet(pd.read_excel(g[0]), [], version)
    if version == "symbolic":
        if "symbolic_applied" in d.columns:
            d = d[d["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])].copy()
        d["_base"] = d["id"].astype(str).str.split("_variant_").str[0]
    else:
        d = d.copy()
        d["_base"] = d["id"].astype(str)
    return d


def _sd(values):
    return st.stdev([bool(x) for x in values]) if len(values) > 1 else 0.0


def analyse(roots, name, tag, n=N_DEFAULT, seed=SEED_DEFAULT):
    """Return a dict of the numbers reported for one model, or None if a file is missing."""
    orig = {r: load(r, tag, "original", n, seed) for r in roots}
    sym = {r: load(r, tag, "symbolic", n, seed) for r in roots}
    if any(v is None for v in list(orig.values()) + list(sym.values())):
        return None
    # variants: mean over problems of the per-problem accuracy over its variants
    vars_ = [100 * sym[r].groupby("_base")["correct"].mean().mean() for r in roots]
    # originals of the problems that have variants: the same problem set as
    # the variants, so the drop is paired
    with_var = set(sym[roots[0]]["_base"])
    paired = [100 * orig[r][orig[r]["_base"].isin(with_var)]["correct"].mean() for r in roots]
    # every original, for information (identical when every problem has variants)
    all_ = [100 * orig[r]["correct"].mean() for r in roots]
    out = {"model": name, "original_per_sample": paired, "variants_per_sample": vars_,
           "original_all_per_sample": all_,
           "original_mean": st.mean(paired), "variants_mean": st.mean(vars_),
           "original_all_mean": st.mean(all_), "n_originals_all": int(orig[roots[0]]["_base"].nunique())}
    out["drop"] = out["original_mean"] - out["variants_mean"]
    out["drop_all_originals"] = out["original_all_mean"] - out["variants_mean"]
    # decoding: the same prompt across the samples
    piv = pd.concat([orig[r].set_index("_base")["correct"].rename(str(r)) for r in roots], axis=1).dropna()
    out["item_sd_original"] = 100 * piv.apply(_sd, axis=1).mean() if len(roots) > 1 else float("nan")
    pv = pd.concat([sym[r].set_index("id")["correct"].rename(str(r)) for r in roots], axis=1).dropna()
    out["item_sd_variant"] = 100 * pv.apply(_sd, axis=1).mean() if len(roots) > 1 else float("nan")
    # perturbation: the variants of one problem within a sample
    out["sd_across_variants"] = st.mean(
        100 * sym[r].groupby("_base")["correct"].apply(_sd).mean() for r in roots)
    out["n_problems"] = int(sym[roots[0]]["_base"].nunique())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True, help="one answer folder per sample")
    ap.add_argument("--models", nargs="+", required=True,
                    help="name=tag pairs; tag is the model part of the answer file names")
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="problems of the sample-ids draw (in the file names)")
    ap.add_argument("--seed", type=int, default=SEED_DEFAULT, help="seed of the sample-ids draw (in the file names)")
    a = ap.parse_args()
    for spec in a.models:
        name, tag = spec.split("=", 1) if "=" in spec else (spec, spec)
        res = analyse(a.roots, name, tag, a.n, a.seed)
        if res is None:
            print(f"{name}: missing files")
            continue
        fmt = lambda xs: "  ".join(f"{x:5.1f}" for x in xs)
        print(f"\n=== {name}  ({res['n_problems']} problems with variants) ===")
        print(f"  original per sample : {fmt(res['original_per_sample'])}   mean {res['original_mean']:.1f}"
              f"   (originals of the problems with variants)")
        print(f"  variants per sample : {fmt(res['variants_per_sample'])}   mean {res['variants_mean']:.1f}")
        print(f"  drop (mean of samples, paired)            : {res['drop']:+.1f}")
        if res["n_originals_all"] != res["n_problems"]:
            print(f"  all {res['n_originals_all']} originals, for information    : {fmt(res['original_all_per_sample'])}"
                  f"   mean {res['original_all_mean']:.1f}   drop from it {res['drop_all_originals']:+.1f}")
        print(f"  item sd across samples, same original     : {res['item_sd_original']:5.1f}")
        print(f"  item sd across samples, same variant      : {res['item_sd_variant']:5.1f}")
        print(f"  sd across the variants of a problem       : {res['sd_across_variants']:5.1f}")


if __name__ == "__main__":
    main()
