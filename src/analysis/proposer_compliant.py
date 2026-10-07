#!/usr/bin/env python3
"""Compare compliant proposer candidates with composer accuracy per cell of the transfer grid.

Reports compliant pass@1 and pass@k of the candidates and whether the composer beats pass@k,
and keeps, per condition and composer, the proposer key with the best composer accuracy.

Usage:   python analysis/proposer_compliant.py [--root <project folder>] [--allow-regex-method]
"""
import argparse
import glob
import os
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))
LOC = str(PROJECT_ROOT / "proposer-composer" / "drat" / "outputs")
BENCHES = ["omega", "omnimath"]
COMPOSERS = ["olmo32", "qwen32"]
NICE = {"olmo32": "OLMo-2-32B", "qwen32": "Qwen3-32B"}
COND_ORDER = ["base", "char", "length", "method", "length_char", "length_method", "method_char", "all"]
# conditions whose method compliance comes from the method judge
METHOD_CONDS = {"method", "length_method", "method_char", "all"}
ALLOW_REGEX = False


def strict_per_rep(df):
    ok = pd.to_numeric(df["correct"], errors="coerce").fillna(0) > 0
    for c in ("ok_length", "ok_char", "ok_method"):
        if c in df.columns:
            ok &= pd.to_numeric(df[c], errors="coerce").fillna(0) > 0
    return ok.astype(int)


def _missing_judge(path):
    msg = f"no judged file {path} (condition with a method constraint)"
    if not ALLOW_REGEX:
        raise SystemExit(msg + "; run the method judge, or pass --allow-regex-method")
    print(f"[warn] {msg}; using the regex prefilter")


def candidates(bench, cond, prop):
    f = f"{LOC}/{bench}/sk_final_mj/{cond}__{prop}.xlsx"
    src = "judge"
    if not os.path.exists(f):
        rf = f"{LOC}/{bench}/sk_scored/{cond}__{prop}.xlsx"
        if not os.path.exists(rf):
            return None, None, None
        if cond in METHOD_CONDS:
            _missing_judge(f)
            src = "regex"
        else:
            src = "checks"
        f = rf
    x = pd.ExcelFile(f)
    d = x.parse("per_rep") if "per_rep" in x.sheet_names else x.parse(0)
    if "strict_success" in d.columns:
        s = pd.to_numeric(d["strict_success"], errors="coerce").fillna(0) > 0
        s = s.astype(int)
    else:
        s = strict_per_rep(d)
    g = pd.DataFrame({"id": d["id"].astype(str), "s": s}).groupby("id")["s"]
    return 100 * g.mean().mean(), 100 * (g.max() > 0).mean(), src


def composer_acc(bench, cond, comp, prop):
    for sub in ("final_mj", "final"):
        f = f"{LOC}/{bench}/{sub}/{cond}__{comp}__{prop}.xlsx"
        if os.path.exists(f):
            if sub == "final" and cond in METHOD_CONDS:
                _missing_judge(f"{LOC}/{bench}/final_mj/{cond}__{comp}__{prop}.xlsx")
            x = pd.ExcelFile(f)
            d = x.parse("per_item") if "per_item" in x.sheet_names else x.parse(0)
            return 100 * (d.groupby(d["id"].astype(str))["strict_success"].mean() >= 0.5).mean()
    return None


def main():
    global LOC, ALLOW_REGEX
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding proposer-composer/drat/outputs (default: BENCH_ROOT or the repo)")
    ap.add_argument("--allow-regex-method", action="store_true",
                    help="read sk_scored/ and final/ for method conditions without a judged file")
    args = ap.parse_args()
    ALLOW_REGEX = args.allow_regex_method
    LOC = str(Path(args.root) / "proposer-composer" / "drat" / "outputs")
    rows = []
    for bench in BENCHES:
        conds = sorted({os.path.basename(f)[:-5].split("__")[0]
                        for f in glob.glob(f"{LOC}/{bench}/final/*__olmo32__none.xlsx")},
                       key=lambda c: COND_ORDER.index(c) if c in COND_ORDER else 99)
        # proposer keys per composer (self-proposal keys differ between composers)
        props = sorted({os.path.basename(f)[:-5].split("__", 2)[2]
                        for comp in COMPOSERS
                        for f in glob.glob(f"{LOC}/{bench}/final/*__{comp}__*.xlsx")
                        if not f.endswith("__none.xlsx")})
        for cond in conds:
            for prop in props:
                p1, p5, src = candidates(bench, cond, prop)
                if p1 is None:
                    continue
                r = dict(bench=bench, cond=cond, proposer=prop, source=src,
                         prop_p1=round(p1, 1), prop_p5=round(p5, 1))
                for comp in COMPOSERS:
                    a = composer_acc(bench, cond, comp, prop)
                    r[f"{comp}_acc"] = None if a is None else round(a, 1)
                    r[f"{comp}_gt"] = None if a is None else int(a > p5)
                rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(f"{LOC}/proposer_compliant_all.csv", index=False)
    print(f"saved -> {LOC}/proposer_compliant_all.csv  ({len(df)} cells)")

    # summary: constrained cells where the composer beats the compliant pass@5 of its candidates
    for comp in COMPOSERS:
        for bench in BENCHES:
            s = df[(df.bench == bench) & (df.cond != "base") & df[f"{comp}_acc"].notna()]
            print(f"{NICE[comp]:11s} {bench:9s} constrained cells: {int(s[f'{comp}_gt'].sum())} of {len(s)} "
                  f"have composer accuracy > candidates' compliant pass@5")

    # table: per condition, the proposer key (any mode) that gives each composer its
    # best cell; rows are in sorted proposer order, so idxmax keeps the first key on a tie
    best = []
    for bench in BENCHES:
        for cond in [c for c in COND_ORDER if c in set(df[df.bench == bench].cond)]:
            r = dict(bench=bench, cond=cond)
            for comp in COMPOSERS:
                s = df[(df.bench == bench) & (df.cond == cond) & df[f"{comp}_acc"].notna()]
                if s.empty:
                    continue
                b = s.loc[s[f"{comp}_acc"].idxmax()]
                r[f"{comp}_prop"] = b.proposer; r[f"{comp}_p1"] = b.prop_p1
                r[f"{comp}_p5"] = b.prop_p5; r[f"{comp}_acc"] = b[f"{comp}_acc"]
            best.append(r)
    bd = pd.DataFrame(best)
    bd.to_csv(f"{LOC}/proposer_compliant_best.csv", index=False)
    print(f"saved -> {LOC}/proposer_compliant_best.csv")


if __name__ == "__main__":
    main()