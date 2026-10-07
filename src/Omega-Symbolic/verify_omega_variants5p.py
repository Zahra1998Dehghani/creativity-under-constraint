#!/usr/bin/env python3
"""
Check an OMEGA five-variant sheet set before a run: sheet loading, variants per
problem, whether --all-variants finds the variant ids, recomputed golds, duplicate
questions and the row counts a sample-ids file would give. Exits 1 on a blocker.

Usage:
    python Omega-Symbolic/verify_omega_variants5p.py
    python Omega-Symbolic/verify_omega_variants5p.py --dir Omega-Symbolic/variants5p --expect-variants 5
    python Omega-Symbolic/verify_omega_variants5p.py --sample-ids-file outputs/sample_ids_omega_n200_seed42.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd


# The only id suffixes recognised by hf_inference.py and closed_source_inference.py.
SEPS = ("_recipient_symbolic_", "_symbolic_", "_variant_")

SHEETS = {
    "original":      "omega_original.xlsx",
    "symbolic":      "omega_symbolic.xlsx",
    "noop_original": "omega_noop_original.xlsx",
    "noop_symbolic": "omega_noop_symbolic.xlsx",
}

GOLD_CANDIDATES = (
    "answer", "gold", "gold_answer", "final_answer", "ground_truth",
    "solution", "target", "label", "answer_variant", "gold_variant",
)

BLOCKERS: list[str] = []
WARNINGS: list[str] = []


def blocker(msg: str) -> None:
    BLOCKERS.append(msg)
    print(f"  [BLOCKER] {msg}")


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print(f"  [warn]    {msg}")


def ok(msg: str) -> None:
    print(f"  [ok]      {msg}")


PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))


def detect_gold_column(df: pd.DataFrame) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in GOLD_CANDIDATES:
        if cand in lower:
            return lower[cand]
    return None


def base_id_of(raw: str, sep: str) -> str:
    return raw.split(sep)[0] if sep else raw


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path,
                    default=PROJECT_ROOT / "Omega-Symbolic" / "variants5p_matched",
                    help="folder holding the four omega_*.xlsx sheets")
    ap.add_argument("--id-column", default="id")
    ap.add_argument("--question-column", default="question")
    ap.add_argument("--expect-variants", type=int, default=5,
                    help="how many variants per source problem you intended to generate")
    ap.add_argument("--expect-problems", type=int, default=200)
    ap.add_argument("--sample-ids-file", type=Path, default=None,
                    help="if given, simulate exactly what --all-variants would select")
    ap.add_argument("--same-gold-warn-pct", type=float, default=20.0,
                    help="warn when more than this share (percent) of the problems carry one gold answer "
                         "across all their variants")
    ap.add_argument("--show", type=int, default=3,
                    help="how many example problems to print in full")
    args = ap.parse_args()

    idc, qc = args.id_column, args.question_column

    print("=" * 78)
    print(f"OMEGA variant check   dir = {args.dir}")
    print("=" * 78)

    # 1. load
    print("\n[1] Files")
    frames: dict[str, pd.DataFrame] = {}
    for name, fn in SHEETS.items():
        p = args.dir / fn
        if not p.exists():
            (blocker if name in ("original", "symbolic") else warn)(
                f"{name}: MISSING {p}")
            continue
        try:
            df = pd.read_excel(p)
        except Exception as exc:
            blocker(f"{name}: unreadable ({exc})")
            continue
        frames[name] = df
        print(f"  {name:14s} {len(df):6d} rows  {len(df.columns):3d} cols  {fn}")

    if "original" not in frames or "symbolic" not in frames:
        print("\nCannot continue without both original and symbolic.")
        return 1

    orig, sym = frames["original"], frames["symbolic"]

    for name, df in frames.items():
        for col in (idc, qc):
            if col not in df.columns:
                blocker(f"{name}: no '{col}' column. Has: {df.columns.tolist()}")
    if BLOCKERS:
        return 1

    print(f"\n  original columns : {orig.columns.tolist()}")
    print(f"  symbolic columns : {sym.columns.tolist()}")

    # 2. id shape / suffix detection
    print("\n[2] Variant-id detection (this is what --all-variants depends on)")
    orig_ids = set(orig[idc].astype(str))
    raw_sym = sym[idc].astype(str)
    first = raw_sym.iloc[0]
    print(f"  first original id : {orig[idc].astype(str).iloc[0]!r}")
    print(f"  first symbolic id : {first!r}")

    # same detection as the pipelines (they only look at row 0)
    sep = ""
    if first in orig_ids:
        mode = "identical-ids"
        ok("symbolic ids are IDENTICAL to original ids "
           "(variants are repeated rows sharing one id): supported")
    else:
        for s in SEPS:
            if s in first and first.split(s)[0] in orig_ids:
                sep, mode = s, "suffixed-ids"
                ok(f"suffix {s!r} detected and its stem matches an original id: supported")
                break
        else:
            mode = "unrecognised"
            blocker(
                "symbolic id does not match an original id and carries NONE of the "
                f"three recognised suffixes {SEPS}. Both pipelines will select ZERO "
                "symbolic rows for every sampled problem. Rename the variant ids "
                "to '<original_id>_variant_<k>', or add the separator to the SEPS "
                "tuples in inference/hf_inference.py and inference/closed_source_inference.py."
            )

    # the pipelines only inspect row 0; check that every row agrees
    if mode == "identical-ids":
        strays = [r for r in raw_sym.unique() if r not in orig_ids]
        if strays:
            warn(f"{len(strays)} symbolic id(s) are not present in original at all, "
                 f"e.g. {strays[:3]}; those rows can never be sampled")
        base_ids = raw_sym
    elif mode == "suffixed-ids":
        bad = [r for r in raw_sym.unique() if sep not in r]
        if bad:
            blocker(f"detection used row 0's suffix {sep!r}, but {len(bad)} id(s) "
                    f"do not contain it, e.g. {bad[:3]}; those rows are unreachable")
        base_ids = raw_sym.map(lambda r: base_id_of(r, sep))
        orphan = sorted(set(base_ids) - orig_ids)
        if orphan:
            warn(f"{len(orphan)} variant stem(s) have no matching original id, "
                 f"e.g. {orphan[:3]}")
    else:
        return 1

    sym["_base"] = base_ids.astype(str)

    # 3. variants per problem
    print(f"\n[3] Variants per problem (expecting {args.expect_variants})")
    per = sym.groupby("_base").size()
    dist = Counter(per.values)
    for k in sorted(dist):
        flag = "  <-- expected" if k == args.expect_variants else ""
        print(f"  {dist[k]:5d} problem(s) with {k} variant(s){flag}")
    off = per[per != args.expect_variants]
    if len(off):
        warn(f"{len(off)} problem(s) do NOT have exactly {args.expect_variants} "
             f"variants, e.g. {dict(list(off.items())[:5])}. Your per-problem "
             f"std/min are then computed over different n per problem; either "
             f"drop those problems or report n per problem.")
    else:
        ok(f"every problem has exactly {args.expect_variants} variants")

    common = sorted(orig_ids & set(sym['_base']))
    print(f"  problems in original            : {len(orig_ids)}")
    print(f"  problems with >=1 variant       : {per.size}")
    print(f"  common (this is the sample pool): {len(common)}")
    if len(common) < args.expect_problems:
        blocker(f"only {len(common)} problems are usable but you want "
                f"{args.expect_problems}; --sample-n {args.expect_problems} will "
                f"silently fall back to {len(common)}")
    else:
        ok(f"pool of {len(common)} >= requested {args.expect_problems}")

    # 4. empty / duplicate questions
    print("\n[4] Question text")
    for name, df in frames.items():
        blank = df[qc].isna() | (df[qc].astype(str).str.strip() == "")
        if blank.any():
            blocker(f"{name}: {int(blank.sum())} blank question(s); "
                    f"those rows send an empty prompt")
    dup_within = 0
    ident_to_orig = 0
    omap = dict(zip(orig[idc].astype(str), orig[qc].astype(str)))
    for base, g in sym.groupby("_base"):
        texts = g[qc].astype(str).tolist()
        if len(set(texts)) != len(texts):
            dup_within += 1
        if base in omap and any(t == omap[base] for t in texts):
            ident_to_orig += 1
    if dup_within:
        warn(f"{dup_within} problem(s) contain DUPLICATE variant questions "
             f"(two variants with identical text); they inflate the apparent n "
             f"and shrink the per-problem std")
    else:
        ok("all variants of each problem have distinct question text")
    if ident_to_orig:
        warn(f"{ident_to_orig} problem(s) have a variant identical to the ORIGINAL "
             f"question; the 'variant' condition partly re-tests the baseline")
    else:
        ok("no variant is byte-identical to its original question")

    # 5. gold answers
    print("\n[5] Gold answers (did the symbolic solver recompute them?)")
    gsym = detect_gold_column(sym)
    gorig = detect_gold_column(orig)
    if gsym is None:
        blocker(f"no gold-answer column found in omega_symbolic.xlsx "
                f"(looked for {GOLD_CANDIDATES}). Exact-match scoring is impossible.")
    else:
        ok(f"symbolic gold column: '{gsym}'   (original: '{gorig}')")
        blank = sym[gsym].isna() | (sym[gsym].astype(str).str.strip() == "")
        if blank.any():
            blocker(f"{int(blank.sum())} variant row(s) have NO gold answer")
        same_gold = 0
        for base, g in sym.groupby("_base"):
            if g[gsym].astype(str).nunique() == 1:
                same_gold += 1
        pct = 100.0 * same_gold / max(per.size, 1)
        print(f"  problems where all {args.expect_variants} variants share one gold "
              f"answer: {same_gold}/{per.size} ({pct:.1f}%)")
        if pct > args.same_gold_warn_pct:
            warn("a large share of problems have an identical gold across all "
                 "variants. For a numeric-perturbation generator that usually means "
                 "the numbers were not really re-sampled, or the gold was copied "
                 "rather than recomputed by the symbolic solver. Spot-check a few "
                 "by hand before running.")
        else:
            ok("golds vary across variants as a numeric-perturbation run should")

    # 6. simulate --all-variants selection
    print("\n[6] What a run would actually produce")
    if args.sample_ids_file and args.sample_ids_file.exists():
        chosen = [str(i) for i in json.loads(
            args.sample_ids_file.read_text(encoding="utf-8"))["ids"]]
        print(f"  sample-ids file : {args.sample_ids_file}  ({len(chosen)} ids)")
    else:
        chosen = common[:args.expect_problems]
        print(f"  (no --sample-ids-file given; simulating with the first "
              f"{len(chosen)} common ids)")

    missing = [c for c in chosen if c not in orig_ids]
    if missing:
        blocker(f"{len(missing)} sampled id(s) are absent from omega_original.xlsx, "
                f"e.g. {missing[:3]}")
    groups = sym.groupby("_base").size().to_dict()
    counts = [groups.get(c, 0) for c in chosen]
    zero = sum(1 for c in counts if c == 0)
    print(f"  original rows that would run : {len(chosen) - len(missing)}")
    print(f"  symbolic rows with --all-variants : {sum(counts)}")
    print(f"  symbolic rows WITHOUT --all-variants : "
          f"{sum(1 for c in counts if c > 0)}   <-- forget the flag and this is what you get")
    if zero:
        blocker(f"{zero} sampled problem(s) would contribute ZERO variant rows")
    expected = len(chosen) * args.expect_variants
    if sum(counts) == expected:
        ok(f"total = {len(chosen)} originals + {sum(counts)} variants "
           f"({len(chosen)} x {args.expect_variants}) as intended")
    else:
        warn(f"total variant rows {sum(counts)} != {expected} "
             f"({len(chosen)} x {args.expect_variants})")

    # 7. examples
    if args.show:
        print(f"\n[7] {args.show} example problem(s)")
        for base in chosen[:args.show]:
            g = sym[sym["_base"] == base]
            print(f"\n  --- base id {base!r}  ({len(g)} variants) ---")
            if base in omap:
                print(f"    ORIGINAL : {omap[base][:160].strip()!r}")
            for _, r in g.iterrows():
                gold = f"  gold={r[gsym]!r}" if gsym else ""
                print(f"    {str(r[idc])[:44]:44s} {str(r[qc])[:110].strip()!r}{gold}")

    # summary
    print("\n" + "=" * 78)
    if BLOCKERS:
        print(f"RESULT: {len(BLOCKERS)} BLOCKER(S), {len(WARNINGS)} warning(s); "
              f"do NOT launch inference yet")
        for b in BLOCKERS:
            print(f"  - {b}")
    else:
        print(f"RESULT: no blockers, {len(WARNINGS)} warning(s); dataset is "
              f"runnable")
        for w in WARNINGS:
            print(f"  - {w}")
    print("=" * 78)
    return 1 if BLOCKERS else 0


if __name__ == "__main__":
    sys.exit(main())