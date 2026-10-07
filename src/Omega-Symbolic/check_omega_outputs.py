#!/usr/bin/env python3
"""
Check the OMEGA constraint answer files per condition and model: row counts,
empty or failed generations, boxed answers and response length.

Usage:
    python check_omega_outputs.py --dir omega_constraint --n 200
    python check_omega_outputs.py --dir omega_constraint --n 200 --model claude
    python check_omega_outputs.py --dir omega_constraint --list-models
"""
import argparse, glob, os, re
import pandas as pd

EXPECTED = ["baseline", "length", "method", "char",
            "length_method", "length_char", "method_char", "all"]

def parse_model(fname, cond):
    # filename: omega_constraint_<cond>_<model>_n<N>_seed<S>_answers.xlsx
    base = os.path.basename(fname)
    m = re.match(rf"omega_constraint_{re.escape(cond)}_(.+)_n\d+_seed\d+_answers\.xlsx", base)
    return m.group(1) if m else "UNKNOWN"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="omega_constraint")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--model", default=None,
                    help="only show files whose model string contains this (e.g. 'claude')")
    ap.add_argument("--list-models", action="store_true",
                    help="just list the distinct models found, then exit")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.dir, "*", "*_answers.xlsx")))
    if not files:
        print(f"No *_answers.xlsx under {a.dir}")
        return

    rows = []
    for f in files:
        cond  = os.path.basename(os.path.dirname(f))
        model = parse_model(f, cond)
        rows.append((cond, model, f))

    models = sorted({m for _, m, _ in rows})
    if a.list_models:
        print(f"Distinct models under {a.dir}:")
        for m in models:
            print(f"  {m}  ({sum(1 for _,mm,_ in rows if mm==m)} files)")
        return

    if a.model:
        rows = [r for r in rows if a.model in r[1]]
        if not rows:
            print(f"No files matched --model '{a.model}'. Available: {models}")
            return

    hdr = f"{'condition':15s} {'model':32s} {'rows':>5} {'ok':>5} {'empty':>6} {'err':>5} {'boxed':>6} {'len mean/max':>14}"
    print(hdr); print("-" * len(hdr))

    idsets, conds_seen, any_problem = {}, set(), False
    for cond, model, f in rows:
        conds_seen.add(cond)
        df = pd.read_excel(f)
        n = len(df)
        ans    = df.get("model_answer", pd.Series([""] * n)).fillna("").astype(str)
        status = df.get("generation_status", pd.Series([""] * n)).fillna("").astype(str)
        n_ok    = int((status == "success").sum())
        n_empty = int((ans.str.strip() == "").sum())
        n_err   = int((status == "error").sum())
        n_boxed = int(ans.str.contains(r"\\boxed", regex=True).sum())
        lens    = ans.str.len()
        idsets[cond] = set(df["id"].astype(str)) if "id" in df.columns else set()

        flag = ""
        if n != a.n:            flag += " ROWS!"
        if n_empty or n_err:    flag += " GAPS!"
        if flag: any_problem = True
        print(f"{cond:15s} {model:32s} {n:>5} {n_ok:>5} {n_empty:>6} {n_err:>5} {n_boxed:>6} "
              f"{lens.mean():>6.0f}/{lens.max():<7.0f}{flag}")

    if a.model:
        missing = [c for c in EXPECTED if c not in conds_seen]
        if missing:
            any_problem = True
            print(f"\nMISSING conditions for model '{a.model}': {missing}")

    print("\n" + ("Issues flagged: see ROWS!/GAPS! above."
                  if any_problem else
                  "All checks passed: full rows, no gaps."))

if __name__ == "__main__":
    main()