#!/usr/bin/env python3
"""Paired McNemar tests and mean differences with 95% CIs for the library experiment.

Compares open vs no-tool and each ban condition vs open, per model, on the same problems.

Usage:
  python Omni-Math-Constraint/lib_signif.py \\
     --notool gpt-5.4-mini=outputs/omnimath_constraint/baseline/<file>.xlsx \\
     --notool gpt-5.5=... --notool claude=... --notool kimi=...
"""
import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lib_appendix_stats as LS


def mcnemar_exact_p(nb, nw):
    n = nb + nw
    if n == 0:
        return 1.0
    k = min(nb, nw)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a, b):
    """Compare two {id: 0/1} maps and return accuracies, delta, CI, counts and p."""
    ids = sorted(set(a) & set(b))
    x = np.array([a[i] for i in ids]); y = np.array([b[i] for i in ids])
    d = y - x
    n = len(d)
    nb, nw = int((d > 0).sum()), int((d < 0).sum())
    se = float(d.std(ddof=1) / np.sqrt(n)) * 100 if n > 1 else 0.0
    return {"n": n, "acc_a": x.mean() * 100, "acc_b": y.mean() * 100,
            "delta": d.mean() * 100, "ci95": 1.96 * se,
            "n_better": nb, "n_worse": nw, "p": mcnemar_exact_p(nb, nw)}


def _unique(ids, what):
    seen, dup = set(), set()
    for i in ids:
        (dup if i in seen else seen).add(i)
    if dup:
        raise SystemExit(f"duplicate ids in {what}: {sorted(dup)[:10]}")


def score_notool(path):
    if str(path).lower().endswith(".csv"):        # id,correct csv from signif_table.py --dump-baseline
        d = pd.read_csv(path, dtype={"id": str})
        _unique(d["id"].tolist(), path)
        return dict(zip(d["id"], d["correct"].astype(int)))
    df = pd.read_excel(path).fillna("")
    _unique([str(i) for i in df["id"]], path)
    out = {}
    for r in df.to_dict("records"):
        out[str(r["id"])] = int(LS.answer_correct(r.get("model_answer", ""), r.get("answer", ""),
                                                  r.get("generation_status", "success")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-problem", default="lib_appendix/lib_per_problem.csv")
    ap.add_argument("--notool", action="append", default=[],
                    help="MODEL_SUBSTRING=path/to/baseline_answers.xlsx (repeatable)")
    ap.add_argument("--out", default="lib_appendix/lib_signif_table.csv")
    args = ap.parse_args()

    pp = pd.read_csv(args.per_problem, dtype={"id": str})
    LS.check_unique_ids(pp)
    notool = {}
    for spec in args.notool:
        m, p = spec.split("=", 1)
        notool[m] = score_notool(p)

    recs = []
    for model, g in pp.groupby("model"):
        free = g[g.run == "free"].set_index("id")
        ban = g[g.run == "banned"].set_index("id")
        f_eff = free["correct_eff"].astype(int).to_dict()
        b_eff = ban["correct_eff"].astype(int).to_dict()
        b_pen = ban["correct_pen"].astype(int).to_dict()
        rows = []
        key = next((k for k in notool if k.lower() in model.lower()), None)
        if key:
            rows.append(("open vs no-tool", paired(notool[key], f_eff)))
        else:
            print(f"[lib_signif] {model}: no --notool file given, skipping open-vs-no-tool")
        rows.append(("ban-eff vs open", paired(f_eff, b_eff)))
        rows.append(("ban-pen vs open", paired(f_eff, b_pen)))
        for name, r in rows:
            recs.append({"model": model, "comparison": name, **r})
    df = pd.DataFrame(recs)
    df["sig"] = np.where(df.p < .001, "***", np.where(df.p < .01, "**", np.where(df.p < .05, "*", "")))
    fmt = {c: "{:.1f}".format for c in ("acc_a", "acc_b", "ci95")}
    fmt["delta"] = "{:+.1f}".format; fmt["p"] = "{:.4f}".format
    print("\n=== paired significance, library experiment (acc_a = first condition, acc_b = second) ===")
    print(df.to_string(index=False, formatters=fmt))
    Path(args.out).parent.mkdir(exist_ok=True, parents=True)
    df.to_csv(args.out, index=False)
    print(f"[lib_signif] saved -> {args.out}")


if __name__ == "__main__":
    main()