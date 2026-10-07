#!/usr/bin/env python3
"""Compare the arithmetic of the OMEGA variants a model fails with that of the ones it solves.

Usage:   python analysis/carry_effect.py [--root <project folder>] [--nperm 10000] [--seed 42]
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
# (profile key, label) of the measures tested, the carry count first
MEASURES = [("carries", "carries"), ("n_values", "number of values"), ("digit_count", "number of digits"),
            ("max_abs", "largest magnitude"), ("nonround_share", "share of non-round values")]

add_carries, mul_carries = V.add_carries, V.mul_carries


def carries(subset, q):
    """Return carries per pair of non-zero slot values, or None without a profile or a pair."""
    p = V.question_profile(subset, q)
    return None if p is None or p["carries"] != p["carries"] else p["carries"]


def problem_differences(rows, key):
    """Per problem, the mean of `key` over failed variants minus that over solved ones."""
    diffs = []
    for _, g in rows.dropna(subset=[key]).groupby("_base"):
        f, p_ = g[~g["correct"]], g[g["correct"]]
        if len(f) and len(p_):
            diffs.append(f[key].mean() - p_[key].mean())
    return diffs


def load_rows(root, tag, samples=SAMPLES, file_tag=FILE_TAG):
    rows = []
    for s in samples:
        g = glob.glob(str(root / f"outputs_omega_matched_{s}" / "omega" / "symbolic"
                          / f"omega_symbolic_{tag}{file_tag}_answers.xlsx"))[0]
        d = S.score_sheet(pd.read_excel(g), [], "s")
        d = d[d["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])].copy()
        d["_base"] = d["id"].astype(str).str.split("_variant_").str[0]
        profiles = [V.question_profile(sub, q) for sub, q in zip(d["subset"], d["question"])]
        for key, _ in MEASURES:
            d[key] = [None if p is None else p[key] for p in profiles]
        rows.append(d[["_base", "correct"] + [k for k, _ in MEASURES]])
    return pd.concat(rows)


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
        a = load_rows(root, tag, args.samples, args.file_tag)
        for key, label in MEASURES:
            diffs = problem_differences(a, key)
            if not diffs:
                print(f"{name:14s} {label}: no problem with both failed and solved variants")
                continue
            m = sum(diffs) / len(diffs)
            p = V.sign_flip_p(diffs, args.nperm, args.seed)
            if key == "carries":
                print(f"{name:14s} problems={len(diffs):3d}   carries(failed) - carries(solved) = {m:+.3f}   p = {p:.3f}")
            else:
                print(f"{'':14s} problems={len(diffs):3d}   {label}(failed) - (solved) = {m:+.3f}   p = {p:.3f}")


if __name__ == "__main__":
    main()
