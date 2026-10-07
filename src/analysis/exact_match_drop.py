#!/usr/bin/env python3
"""Accuracy drop on the OMEGA variants whose arithmetic profile matches the original's.

Usage:   python analysis/exact_match_drop.py [--root <project folder>] [--nperm 10000] [--seed 42]
         [--models name=tag ...] [--samples s1 s2 s3] [--file-tag _n200_seed42]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Omega-Symbolic"))
import score_omega_var5 as S  # noqa: E402
import variant_profile as V  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))

MODELS = {"gpt-4.1": "gpt-4.1",
          "gpt-5.4-mini": "gpt-5.4-mini_effort-low",
          "Qwen3-32B": "Qwen3-32B"}
SAMPLES = ["s1", "s2", "s3"]
NPERM = 10000
SEED = 42
FILE_TAG = "_n200_seed42"   # the n and sample seed of the answer-file names
PROFILE_KEYS = ("add_carries", "mul_carries", "digit_variety", "digit_count", "zeros")

add_carries, mul_carries = V.add_carries, V.mul_carries


def feats(subset, q):
    """Return the arithmetic profile of q, or None when it has none."""
    p = V.question_profile(subset, q)
    if p is None:
        return None
    return tuple(None if p[k] != p[k] else (round(p[k], 6) if isinstance(p[k], float) else p[k])
                 for k in PROFILE_KEYS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding outputs_omega_matched_s1..3 (default: BENCH_ROOT or the repo)")
    ap.add_argument("--nperm", type=int, default=NPERM, help="sign assignments of the permutation test")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--models", nargs="+", default=[f"{k}={v}" for k, v in MODELS.items()],
                    help="name=tag pairs; tag is the model part of the answer file names")
    ap.add_argument("--samples", nargs="+", default=SAMPLES, help="the matched samples (outputs_omega_matched_<s>)")
    ap.add_argument("--file-tag", default=FILE_TAG,
                    help="the _n<N>_seed<S> part of the answer-file names (default %(default)s)")
    args = ap.parse_args()
    root = Path(args.root)
    models = dict(spec.split("=", 1) if "=" in spec else (spec, spec) for spec in args.models)

    for name, tag in models.items():
        o_all, s_all = [], []
        for s in args.samples:
            base = root / f"outputs_omega_matched_{s}" / "omega"
            og = glob.glob(str(base / "original" / f"omega_original_{tag}{args.file_tag}_answers.xlsx"))[0]
            sg = glob.glob(str(base / "symbolic" / f"omega_symbolic_{tag}{args.file_tag}_answers.xlsx"))[0]
            o = S.score_sheet(pd.read_excel(og), [], "o"); o["_base"] = o["id"].astype(str); o["sample"] = s
            d = S.score_sheet(pd.read_excel(sg), [], "s")
            d = d[d["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])].copy()
            d["_base"] = d["id"].astype(str).str.split("_variant_").str[0]; d["sample"] = s
            o_all.append(o[["_base", "subset", "question", "correct", "sample"]])
            s_all.append(d[["_base", "id", "subset", "question", "correct", "sample"]])
        O, V_ = pd.concat(o_all), pd.concat(s_all)

        fo = {b: feats(sub, q) for b, sub, q in O.drop_duplicates("_base")[["_base", "subset", "question"]].values}
        V_["f"] = [feats(sub, q) for sub, q in zip(V_["subset"], V_["question"])]
        V_["exact"] = [fo.get(b) is not None and f is not None and fo[b] == f
                       for b, f in zip(V_["_base"], V_["f"])]

        ex = V_[V_["exact"]]
        obase = O.groupby("_base")["correct"].mean()
        keep = sorted(set(ex["_base"]) & set(obase.index))
        print(f"\n{name}")
        print(f"  variants identical on every measure : {len(ex)} of {len(V_)}  ({len(keep)} problems)")
        if keep:
            d_all = [100 * (obase[b] - ex[ex["_base"] == b]["correct"].mean()) for b in keep]
            mean_d = sum(d_all) / len(d_all)
            p = V.sign_flip_p(d_all, args.nperm, args.seed)
            print(f"  drop on those variants             : {mean_d:+.1f} points  (p = {p:.4f})")
        with_var = sorted(set(V_["_base"]) & set(obase.index))
        vmean = V_.groupby("_base")["correct"].mean()
        drop_all = 100 * (obase[with_var].mean() - vmean[with_var].mean())
        print(f"  drop on all variants               : {drop_all:+.1f} points  (paired, {len(with_var)} problems)")


if __name__ == "__main__":
    main()
