#!/usr/bin/env python3
"""Count problems where some method-constraint run gave an answer that is both compliant and correct.

Writes method_existence_<bench>.csv and lists the problems with no such answer.

Usage:
  python analysis/method_existence_check.py --bench omnimath --dir <dir with the judged xlsx files>
  python analysis/method_existence_check.py --bench omega --dir <dir> [--include-all] [--builder <path>]
"""
import argparse
import glob
import importlib.util
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))
BUILDERS = {"omega": Path(__file__).resolve().parents[1] / "Omega-Symbolic" / "make_omega_bench.py",
            "omnimath": Path(__file__).resolve().parents[1] / "Omni-Math-Constraint" / "make_omnimath_bench.py"}


def load_builder(path):
    spec = importlib.util.spec_from_file_location("bench_builder", path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m._answer_eq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=["omega", "omnimath"])
    ap.add_argument("--dir", required=True, nargs="+", help="directories to scan (recursive)")
    ap.add_argument("--builder", default=None,
                    help="path to make_<bench>_bench.py (for _answer_eq); default: the repo's builder")
    ap.add_argument("--include-all", action="store_true", help="also count constraint_all runs")
    ap.add_argument("--out-dir", default=str(PROJECT_ROOT),
                    help="where method_existence_<bench>.csv goes (default: BENCH_ROOT or the repo)")
    a = ap.parse_args()
    answer_eq = load_builder(a.builder or BUILDERS[a.bench])
    pats = [f"{a.bench}_constraint_method*methodjudge*.xlsx"]
    if a.include_all: pats.append(f"{a.bench}_constraint_all*methodjudge*.xlsx")
    files = sorted({f for d in a.dir for p in pats for f in glob.glob(os.path.join(d, "**", p), recursive=True)})
    if not files: sys.exit("no judged files found")
    print(f"{len(files)} judged files"); [print("  ", os.path.basename(f)) for f in files]
    rows = []
    for f in files:
        d = pd.read_excel(f)
        need = {"id", "answer", "model_answer", "method_complied"}
        if not need <= set(d.columns): print("skip (columns):", f); continue
        for r in d.itertuples(index=False):
            comp = str(r.method_complied).strip().lower() == "true"
            ok = comp and answer_eq(str(r.model_answer), str(r.answer))
            rows.append({"id": r.id, "file": os.path.basename(f), "compliant": comp, "compliant_correct": ok,
                         "forbidden_method": getattr(r, "forbidden_method", "")})
    t = pd.DataFrame(rows)
    g = t.groupby("id").agg(n_runs=("file", "nunique"), n_compliant=("compliant", "sum"),
                            n_compliant_correct=("compliant_correct", "sum"), forbidden_method=("forbidden_method", "first"))
    g["solved"] = g.n_compliant_correct > 0
    out = Path(a.out_dir) / f"method_existence_{a.bench}.csv"
    g.to_csv(out)
    n = len(g); s = int(g.solved.sum())
    print(f"\nproblems: {n}   with at least one compliant correct answer: {s} ({100*s/n:.1f}%)")
    print("by banned method (solved / total):")
    for m, gg in g.groupby("forbidden_method"):
        print(f"   {str(m)[:55]:55s} {int(gg.solved.sum()):3d} / {len(gg):3d}")
    un = g[~g.solved]
    if len(un): print(f"\nno compliant correct answer in any run ({len(un)}): {un.index.tolist()}")
    print(f"\nwritten {out}")


if __name__ == "__main__":
    main()
