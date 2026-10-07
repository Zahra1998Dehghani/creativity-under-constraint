#!/usr/bin/env python3
"""
Report symbolic accuracy (with bootstrap CI) and the drop from the original per
change level k. Answer xlsx files must already have a numeric score column.

Usage:
    python analyze_by_k.py --outputs outputs --score-col score
"""
import argparse, glob
from pathlib import Path
import numpy as np
import pandas as pd

def load_scores(pattern, score_col):
    files = glob.glob(pattern)
    if not files:
        return None
    df = pd.read_excel(sorted(files)[0])
    if score_col not in df.columns:
        raise SystemExit(
            f"Score column '{score_col}' not in {files[0]}.\n"
            f"Columns: {df.columns.tolist()}\n"
            f"Grade the answers first, or pass --score-col with the right name."
        )
    s = pd.to_numeric(df[score_col], errors="coerce").dropna()
    return s.to_numpy(dtype=float)

def bootstrap_ci(x, n_boot=2000, seed=0):
    if len(x) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--score-col", default="score")
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--n-boot", type=int, default=2000, help="bootstrap resamples for the CI")
    ap.add_argument("--boot-seed", type=int, default=0, help="seed of the bootstrap")
    args = ap.parse_args()

    rows = []
    for k in range(1, args.max_k + 1):
        base = Path(args.outputs) / f"creativitybench_k{k}"
        sym = load_scores(str(base / "symbolic" / "*_answers.xlsx"), args.score_col)
        if sym is None or len(sym) == 0:
            continue
        orig = load_scores(str(base / "original" / "*_answers.xlsx"), args.score_col)
        lo, hi = bootstrap_ci(sym, n_boot=args.n_boot, seed=args.boot_seed)
        rows.append({
            "k": k,
            "n": len(sym),
            "sym_acc": sym.mean(),
            "ci_low": lo,
            "ci_high": hi,
            "sym_std": sym.std(ddof=1) if len(sym) > 1 else 0.0,
            "orig_acc": orig.mean() if orig is not None and len(orig) else float("nan"),
        })

    if not rows:
        raise SystemExit("No graded answer files found. Run the sweep and grade first.")

    res = pd.DataFrame(rows)
    res["drop"] = res["orig_acc"] - res["sym_acc"]

    pd.set_option("display.width", 120)
    print("\nPer-change-level performance (symbolic), same source pool:\n")
    show = res.copy()
    for c in ["sym_acc", "ci_low", "ci_high", "sym_std", "orig_acc", "drop"]:
        show[c] = show[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "-")
    print(show.to_string(index=False))

    worst = res.loc[res["sym_acc"].idxmin()]
    print(f"\nWorst level: k={int(worst['k'])}  "
          f"sym_acc={worst['sym_acc']:.3f}  (n={int(worst['n'])}, "
          f"95% CI [{worst['ci_low']:.3f}, {worst['ci_high']:.3f}])")

    res.to_csv(Path(args.outputs) / "per_k_summary.csv", index=False)
    print(f"\nSaved table -> {Path(args.outputs) / 'per_k_summary.csv'}")

if __name__ == "__main__":
    main()