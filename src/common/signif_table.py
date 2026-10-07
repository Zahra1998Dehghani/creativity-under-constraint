#!/usr/bin/env python3
"""Paired significance of each condition against the baseline for a constraint
grid, using score_constraint.py so the numbers match the accuracy tables.
Reports the mean difference with a 95% CI and the exact McNemar p.

  python common/signif_table.py --which omega --model claude-sonnet-4-6_effort-low \\
      --outputs outputs --bench bench200_all3/all_three__curated.jsonl
  python common/signif_table.py --which omnimath --model gpt-5.5 \\
      --outputs outputs --bench Omni-Math-Constraint/omnimath_bench
"""
import argparse
import importlib
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd


def mcnemar_exact_p(n_better, n_worse):
    """Two-sided exact McNemar test on the discordant pairs."""
    n = n_better + n_worse
    if n == 0:
        return 1.0
    k = min(n_better, n_worse)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def main():
    # split local flags from the ones passed to the scoring script by hand, since
    # parse_known_args reorders leftovers and breaks nargs="+" flags
    argv = sys.argv[1:]
    if "-h" in argv or "--help" in argv:
        print(__doc__); return
    which, exclude_failed, dump_baseline, rest = None, False, None, []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--which":
            which = argv[i + 1]; i += 2; continue
        if a.startswith("--which="):
            which = a.split("=", 1)[1]; i += 1; continue
        if a == "--exclude-failed":
            exclude_failed = True; i += 1; continue
        if a == "--dump-baseline":
            dump_baseline = argv[i + 1]; i += 2; continue
        rest.append(a); i += 1
    if which not in ("omega", "omnimath"):
        sys.exit("usage: signif_table.py --which omega|omnimath [--exclude-failed] [--dump-baseline PATH] "
                 "<scoring-script flags>")
    mine = argparse.Namespace(which=which, exclude_failed=exclude_failed, dump_baseline=dump_baseline)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    P = importlib.import_module("score_constraint")

    # the scoring script's own argument parser (its --report is not acted on here)
    args = P.parse_args(["--which", which] + rest + ["--report", "route_table"])
    if hasattr(P, "EXCLUDE_SUBSTRINGS"):
        P.EXCLUDE_SUBSTRINGS[:] = list(getattr(args, "exclude", None) or [])

    summary, paired, gold, scored = P.build(args)
    base = scored.get("baseline", {})
    if dump_baseline:
        # per-problem baseline correctness as the tables count it, for lib_signif.py
        bdf = pd.DataFrame({"id": list(base),
                            "correct": [int(bool(v["correct"]) and not P._row_failed(v)) for v in base.values()]})
        Path(dump_baseline).parent.mkdir(parents=True, exist_ok=True)
        bdf.to_csv(dump_baseline, index=False)
        print(f"[signif_table] baseline per-problem correctness -> {dump_baseline} "
              f"(acc {bdf.correct.mean()*100:.1f})")
    conds = [c for c in getattr(P, "NON_BASELINE", P.CONSTRAINTS) if c in scored]

    strict = P.strict_outcomes(args, gold, scored, conds)
    recs = []
    for c in conds:
        s = scored[c]
        ids = [i for i in s if i in base]
        if mine.exclude_failed:
            ids = [i for i in ids if not P._row_failed(s[i]) and not P._row_failed(base[i])]
        if not ids:
            continue
        strict_c = np.array([strict[c][i] for i in ids])
        bcorr = np.array([int(bool(base[i]["correct"]) and not P._row_failed(base[i])) for i in ids])
        d = strict_c - bcorr
        n = len(d)
        nb, nw = int((d > 0).sum()), int((d < 0).sum())
        se = float(d.std(ddof=1) / np.sqrt(n)) * 100 if n > 1 else 0.0
        recs.append({"condition": c, "n": n,
                     "baseline_acc": bcorr.mean() * 100, "cond_acc": strict_c.mean() * 100,
                     "delta": d.mean() * 100, "ci95": 1.96 * se,
                     "n_better": nb, "n_worse": nw, "mcnemar_p": mcnemar_exact_p(nb, nw)})
    df = pd.DataFrame(recs)
    if df.empty:
        print("[signif_table] nothing to report")
        return
    df["sig"] = np.where(df.mcnemar_p < 0.001, "***",
                np.where(df.mcnemar_p < 0.01, "**",
                np.where(df.mcnemar_p < 0.05, "*", "")))
    print(f"\n=== paired significance vs baseline: {mine.which} | model={args.model} ===")
    print("cond_acc = correct AND compliant (constraint conditions) or correct (appended-sentence "
          "conditions); exact two-sided McNemar on the discordant pairs; delta +/- 95% CI in points")
    fmt = {"baseline_acc": "{:.1f}".format, "cond_acc": "{:.1f}".format,
           "delta": "{:+.1f}".format, "ci95": "{:.1f}".format, "mcnemar_p": "{:.4f}".format}
    print(df.to_string(index=False, formatters=fmt))
    stem = P._table_stem(args) if hasattr(P, "_table_stem") else f"{mine.which}_{args.model}"
    out = Path(args.outputs) / f"{stem}_signif_table.csv"
    df.to_csv(out, index=False)
    print(f"[signif_table] saved -> {out}")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:          # score_constraint.MissingJudgeError
        raise SystemExit(f"[signif_table] ERROR: {e}")