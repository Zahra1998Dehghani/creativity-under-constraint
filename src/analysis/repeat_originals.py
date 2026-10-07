#!/usr/bin/env python3
"""Judge rating and token recall on repeated samples of the original MacGyver and CreativityBench problems.

Reports the mean over samples and three spreads: item SD, SD of the sample means, and range.

Usage:   python analysis/repeat_originals.py [--root <project folder>] [--samples 3]
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import variance_by_k as V  # noqa: E402

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))

# answer-file dataset folder -> (table label, variance_by_k dataset key)
DATASETS = {"macgyver_combo_k0": ("MacGyver", "macgyver_combo"),
            "creativitybench_combo_k1": ("CreativityBench", "creativitybench_combo")}
MODELS = ["gpt-4.1", "gpt-5.4-mini", "Qwen3-32B"]
JUDGE_COL = "judge_overall"                                   # mean of the three rubrics, 1..5


def load_sample(folder, model):
    """Return the successful rows of the answer file of `model` in `folder`."""
    fs = sorted(glob.glob(str(Path(folder) / f"*_{model}_*_answers.xlsx")))
    if len(fs) != 1:
        raise SystemExit(f"expected one answer file for model {model} in {folder}, found {len(fs)}: {fs}")
    d = pd.read_excel(fs[0])
    if JUDGE_COL not in d.columns:
        raise SystemExit(f"no {JUDGE_COL} column in {fs[0]}")
    return d[d["generation_status"].astype(str).str.strip() == "success"].copy()


def gold_lookup(root, cfg):
    """Return the dataset's fallback gold answers by id ({} if absent)."""
    path = Path(root) / cfg["fallback_gold_file"]
    if not path.exists():
        return {}
    gdf = pd.read_excel(path)
    gid = cfg["fallback_id"] if cfg["fallback_id"] in gdf.columns else gdf.columns[0]
    gsol = cfg["fallback_sol"] if cfg["fallback_sol"] in gdf.columns else gdf.columns[-1]
    return dict(zip(gdf[gid].astype(str), gdf[gsol].fillna("").astype(str)))


def per_problem(df, gl, cfg, score_col):
    """Return the per-problem score of one sample (judge rating when score_col, else token recall)."""
    s = V.row_scores(df, gl, score_col, cfg, "original")
    return s.groupby("source")["score"].mean()


def summarise(per_sample, prefix, scale=1.0):
    """Return the mean and spreads over samples, on the problems present in every sample."""
    piv = pd.concat(per_sample, axis=1).dropna() * scale
    means = piv.mean().to_numpy()
    out = {f"n_{prefix}": len(piv)}
    for i, m in enumerate(means, 1):
        out[f"{prefix}_s{i}"] = m
    out.update({f"{prefix}_mean": float(means.mean()),
                f"{prefix}_item_sd": float(piv.std(axis=1, ddof=1).mean()),
                f"{prefix}_sample_mean_sd": float(np.std(means, ddof=1)),
                f"{prefix}_spread": float(means.max() - means.min())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding the sample folders (default: BENCH_ROOT or the repo)")
    ap.add_argument("--samples", type=int, default=3, help="number of repeated samples (default: 3)")
    ap.add_argument("--sample-prefix", default="outputs_repeat_s",
                    help="sample folder name before its number (default: outputs_repeat_s)")
    ap.add_argument("--models", nargs="+", default=MODELS, help="models (default: %(default)s)")
    args = ap.parse_args()
    root = Path(args.root)

    rows = []
    for ds, (label, vkey) in DATASETS.items():
        cfg = V.DATASETS[vkey]
        gl = gold_lookup(root, cfg)
        for model in args.models:
            judge, recall = [], []
            for s in range(1, args.samples + 1):
                d = load_sample(root / f"{args.sample_prefix}{s}" / ds / "original", model)
                judge.append(per_problem(d, gl, cfg, JUDGE_COL))
                recall.append(per_problem(d, gl, cfg, None))
            j, r = summarise(judge, "judge"), summarise(recall, "recall", scale=100.0)
            print(f"  [{label}/{model}] problems per sample: judge {[len(x) for x in judge]} "
                  f"(in every sample {j['n_judge']}), recall {[len(x) for x in recall]} "
                  f"(in every sample {r['n_recall']})")
            rows.append(dict(dataset=label, model=model, **j, **r))

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))
    out = root / "repeat_originals_summary.csv"
    t.to_csv(out, index=False)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
