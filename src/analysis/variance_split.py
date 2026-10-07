#!/usr/bin/env python3
"""Split the per-problem OMEGA outcome variance into a resampling part and a variant part.

Prints, per model, the within-variant and between-variant SD in points and their ratio.

Usage:   python analysis/variance_split.py [--root <project folder>] [--samples s1 s2 s3]
"""
import argparse
import glob
import os
import statistics as st
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Omega-Symbolic"))
import score_omega_var5 as S  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))

MODELS = {"gpt-4.1": "gpt-4.1",
          "gpt-5.4-mini": "gpt-5.4-mini_effort-low",
          "Qwen3-32B": "Qwen3-32B"}
SAMPLES = ["s1", "s2", "s3"]
SAMPLE_TAG = "_n200_seed42"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding outputs_omega_matched_s1..3 (default: BENCH_ROOT or the repo)")
    ap.add_argument("--samples", nargs="+", default=SAMPLES,
                    help="sample folder suffixes, outputs_omega_matched_<s> (default: s1 s2 s3)")
    ap.add_argument("--sample-tag", default=SAMPLE_TAG,
                    help=f"file-name tag of the sampled problems (default: {SAMPLE_TAG})")
    args = ap.parse_args()
    root = Path(args.root)

    for name, tag in MODELS.items():
        frames = []
        for s in args.samples:
            g = glob.glob(str(root / f"outputs_omega_matched_{s}" / "omega" / "symbolic"
                              / f"omega_symbolic_{tag}{args.sample_tag}_answers.xlsx"))
            if len(g) != 1:
                raise SystemExit(f"expected one symbolic answer file for {tag} in sample {s}, found {g}")
            d = S.score_sheet(pd.read_excel(g[0]), [], "sym")
            d = d[d["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])].copy()
            d["_base"] = d["id"].astype(str).str.split("_variant_").str[0]
            d["sample"] = s
            frames.append(d[["_base", "variant_idx", "sample", "correct"]])
        a = pd.concat(frames)

        within, between, n = [], [], 0
        for b, g in a.groupby("_base"):
            cells = g.groupby("variant_idx")["correct"]
            if cells.ngroups < 2:
                continue
            w = [st.pvariance([bool(x) for x in v]) for _, v in cells if len(v) > 1]
            means = [float(v.mean()) for _, v in cells]
            within.append(sum(w) / len(w)); between.append(st.pvariance(means)); n += 1
        W, B = sum(within) / n, sum(between) / n
        print(f"{name:14s} n={n:3d}  resampling sd {100*W**.5:5.1f}   variant sd {100*B**.5:5.1f}   "
              f"ratio {(B/W)**.5 if W else float('nan'):.2f}")


if __name__ == "__main__":
    main()
