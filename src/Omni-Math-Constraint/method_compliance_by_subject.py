#!/usr/bin/env python3
"""Count method-compliant responses per Omni-MATH subject, over all rows and over completed rows.

Usage:
  python Omni-Math-Constraint/method_compliance_by_subject.py \\
      --judge  <dir>/omnimath_constraint_method_gpt-5.4-mini_..._methodjudge.xlsx \\
      --answers <dir>/omnimath_constraint_method_gpt-5.4-mini_..._answers.xlsx
"""
import argparse
import pandas as pd

SUBJECT = {"algebra": "Algebra", "combinatorics": "Combinatorics",
           "geometry": "Geometry", "number_theory": "Number theory", "number theory": "Number theory"}


def subject_of(s):
    s = str(s).lower()
    for k, v in SUBJECT.items():
        if k in s:
            return v
    return str(s)


def status_ok(v):
    return str(v).strip().lower() in ("success", "completed", "complete", "ok", "stop")


def compliant(v):
    """Return whether a verdict cell (bool, 0/1 or verdict word) means compliant."""
    s = str(v).strip().lower()
    if s in ("true", "avoided", "compliant", "yes"):
        return True
    try:
        return float(s) >= 0.5
    except ValueError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", nargs="+", required=True, help="judged xlsx file(s)")
    ap.add_argument("--answers", nargs="*", default=[], help="answers xlsx file(s), same order as --judge")
    a = ap.parse_args()
    for i, jf in enumerate(a.judge):
        j = pd.read_excel(jf)
        vcol = next(c for c in j.columns if c.lower() in ("method_complied", "complied", "compliant", "verdict"))
        comp = j[vcol].map(compliant)
        scol = next((c for c in j.columns if c.lower() in ("subset", "domain", "category", "subject")), None)
        subj = j[scol].map(subject_of) if scol else j["id"].map(subject_of)
        if "generation_status" in j.columns:
            done = j["generation_status"].map(status_ok)
        elif i < len(a.answers):
            ans = pd.read_excel(a.answers[i])
            st = dict(zip(ans["id"].astype(str), ans["generation_status"]))
            done = j["id"].astype(str).map(lambda x: status_ok(st.get(x, "")))
        else:
            raise SystemExit(f"{jf}: no generation_status column and no --answers file given")
        t = pd.DataFrame({"subject": subj, "compliant": comp, "done": done})
        print(f"\n{jf}\n  completed rows: {int(t.done.sum())} of {len(t)}")
        print(f"  {'subject':16s} {'all rows':>12s} {'completed':>12s}")
        for s, g in t.groupby("subject"):
            gc = g[g.done]
            print(f"  {s:16s} {int(g.compliant.sum()):3d}/{len(g):<3d}      {int(gc.compliant.sum()):3d}/{len(gc):<3d}")


if __name__ == "__main__":
    main()