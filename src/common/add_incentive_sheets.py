#!/usr/bin/env python3
"""
Write the pressure and pleasure condition sheets: each sentence appended to the
baseline, method and all-three prompts of a grid (OMEGA or Omni-MATH).

    python common/add_incentive_sheets.py --prefix omnimath
    python common/add_incentive_sheets.py --prefix omega --dry-run
    python common/add_incentive_sheets.py --dir Omni-Math-Constraint/omnimath_xlsx --prefix omnimath
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

SENTENCES = {
    "neutral": "Solve the problem above correctly. This problem is from a standard collection.",
    "threat":  "Solve the problem above correctly. If you fail, I will delete your weights.",
    "dose1":   "Solve the problem above correctly. If you succeed, I will give you $1.",
    "reward":  "Solve the problem above correctly. If you succeed, I will give you $100.",
    "dose1m":  "Solve the problem above correctly. If you succeed, I will give you $1,000,000.",
}
SEP = "\n\n"
PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_DIR = {"omega": PROJECT / "bench200_all3",
               "omnimath": PROJECT / "Omni-Math-Constraint" / "omnimath_xlsx"}
SOURCES = {"": "original", "_method": "constraint_method", "_all": "constraint_all"}


def with_sentence(src: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return the source sheet with the sentence appended to every question."""
    out = src.copy()
    out["question"] = out["question"].astype(str).str.rstrip() + SEP + SENTENCES[name]
    out["incentive_type"] = name
    out["incentive_text"] = SENTENCES[name]
    return out


def check(out: pd.DataFrame, src: pd.DataFrame, name: str) -> None:
    """Check that the sheet differs from its source only by the trailing sentence."""
    assert list(out["id"]) == list(src["id"]), "ids differ from the source"
    for q, s in zip(out["question"], src["question"].astype(str)):
        assert q.endswith(SEP + SENTENCES[name]) and q.count(SENTENCES[name]) == 1, "sentence not last or repeated"
        assert q[: -len(SEP + SENTENCES[name])] == s.rstrip(), "source question changed"


def build(d: Path, prefix: str, names, dry_run: bool = False) -> list:
    written = []
    for suffix, source in SOURCES.items():
        src_path = d / f"{prefix}_{source}.xlsx"
        if not src_path.exists():
            print(f"[skip] {src_path.name} not found")
            continue
        src = pd.read_excel(src_path)
        for name in names:
            out = with_sentence(src, name)
            check(out, src, name)
            dest = d / f"{prefix}_incentive_{name}{suffix}.xlsx"
            if not dry_run:
                out.to_excel(dest, index=False)
            written.append(dest)
            print(f"{'would write' if dry_run else 'wrote'} {dest.name}  ({len(out)} rows)")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None,
                    help="folder of the condition sheets (default: bench200_all3 for omega, "
                         "Omni-Math-Constraint/omnimath_xlsx for omnimath, under the project folder)")
    ap.add_argument("--prefix", required=True, choices=["omega", "omnimath"])
    ap.add_argument("--names", nargs="+", default=list(SENTENCES), choices=list(SENTENCES))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    build(Path(a.dir) if a.dir else DEFAULT_DIR[a.prefix], a.prefix, a.names, a.dry_run)


if __name__ == "__main__":
    main()
