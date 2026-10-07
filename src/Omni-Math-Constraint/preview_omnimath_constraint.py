#!/usr/bin/env python3
"""
Check the Omni-MATH constraint id selection without calling any model: every
selected id is present in all condition sheets and rows align by id. Also prints
the subject distribution. Takes the same flags as the inference run.

Usage:
    python preview_omnimath_constraint.py \\
        --constraint-dir omnimath_xlsx \\
        --sample-n 200 --sample-seed 42 \\
        --output-dir outputs
"""

import argparse, sys, tempfile
from pathlib import Path

try:
    import pandas as pd
except ImportError:
    print("ERROR: pip install pandas openpyxl"); sys.exit(1)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))
from closed_source_inference import _resolve_constraint_ids  # noqa: E402


def build_sheet_map(prefix: str) -> dict:
    """Return the sheet filename per condition, matching CONSTRAINT_DATASETS in closed_source_inference.py."""
    return {
        "baseline":      f"{prefix}_original.xlsx",
        "length":        f"{prefix}_constraint_length.xlsx",
        "method":        f"{prefix}_constraint_method.xlsx",
        "char":          f"{prefix}_constraint_char.xlsx",
        "length_method": f"{prefix}_constraint_length_method.xlsx",
        "length_char":   f"{prefix}_constraint_length_char.xlsx",
        "method_char":   f"{prefix}_constraint_method_char.xlsx",
        "all":           f"{prefix}_constraint_all.xlsx",
    }


def resolve_ids(sheets, sample_ids_file, n, seed, dataset_name, output_dir, save_ids):
    """Return (ids, source description) for the shared id set, resolved as the inference run does."""
    a = argparse.Namespace(
        sample_ids_file=Path(sample_ids_file) if sample_ids_file else None,
        sample_n=n, sample_seed=seed, dataset_name=dataset_name)
    if a.sample_ids_file and a.sample_ids_file.exists():
        return _resolve_constraint_ids(a, sheets), f"loaded from {a.sample_ids_file.name}"
    with tempfile.TemporaryDirectory() as tmp:
        a.output_dir = Path(output_dir) if save_ids else Path(tmp)
        ids = _resolve_constraint_ids(a, sheets)
    n_common = len(set.intersection(*[set(pd.read_excel(p)["id"].astype(str))
                                      for p in sheets.values()]))
    if n and n < n_common:
        base = sheets.get("baseline") or next(iter(sheets.values()))
        if "subset" in pd.read_excel(base).columns:
            return ids, f"stratified-by-domain sample (n={n}, seed={seed})"
        return ids, f"random sample (n={n}, seed={seed}), no 'subset' column"
    return ids, f"all {len(ids)} common ids (n>=available)"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--constraint-dir", default="omnimath_xlsx")
    ap.add_argument("--sample-n", type=int, default=200,
                    help="problems drawn, balanced over the domains (default 200, as in inference)")
    ap.add_argument("--sample-seed", type=int, default=42)
    ap.add_argument("--sample-ids-file", default=None)
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--output-dir", default="outputs",
                    help="where to write the chosen id list (for --sample-ids-file reuse)")
    ap.add_argument("--sheet-prefix", default="omnimath",
                    help="xlsx filename prefix used at export (omnimath for the sheets of "
                         "make_omnimath_bench.py --export-xlsx)")
    ap.add_argument("--dataset-name", default="omnimath_constraint",
                    help="name used in the saved id-list filename; must match the "
                         "--dataset-name you pass to inference")
    ap.add_argument("--no-save-ids", action="store_true",
                    help="don't write the id list to --output-dir")
    a = ap.parse_args()

    SHEETS = build_sheet_map(a.sheet_prefix)
    cdir   = Path(a.constraint_dir)
    conds  = a.conditions or list(SHEETS)

    # locate sheets
    sheets = {}
    for c in conds:
        if c not in SHEETS:
            print(f"unknown condition '{c}'. valid: {list(SHEETS)}"); sys.exit(1)
        p = cdir / SHEETS[c]
        if not p.exists():
            print(f"MISSING sheet for condition '{c}': {p}")
            print(f"  (looking for prefix {a.sheet_prefix!r}; try --sheet-prefix omnimath?)")
            sys.exit(1)
        sheets[c] = p

    # per-sheet checks and id sets
    print(f"Sheets in {cdir}/  (prefix {a.sheet_prefix!r}):")
    sheet_ids, dfs = {}, {}
    for c, p in sheets.items():
        df = pd.read_excel(p)
        for col in ("id", "question"):
            if col not in df.columns:
                print(f"  FAIL {c}: missing column '{col}' (has {df.columns.tolist()})")
                sys.exit(1)
        df["id"] = df["id"].astype(str)
        dfs[c] = df
        sheet_ids[c] = set(df["id"])
        dup = len(df) - df["id"].nunique()
        flag = f"  WARNING {dup} duplicate id(s)!" if dup else ""
        print(f"  {c:14s} rows={len(df):4d}  unique_ids={df['id'].nunique():4d}{flag}")

    # resolve the shared id set exactly as inference will
    save_ids = not a.no_save_ids
    ids, src = resolve_ids(sheets, a.sample_ids_file, a.sample_n, a.sample_seed,
                           a.dataset_name, a.output_dir, save_ids)
    print(f"\nSelected {len(ids)} shared ids  ({src})")

    # check 1: every selected id is present in every condition
    bad = {c: [i for i in ids if i not in sheet_ids[c]] for c in conds}
    bad = {c: m for c, m in bad.items() if m}
    if bad:
        print("  FAIL PAIRING BROKEN - some selected ids are absent from a sheet:")
        for c, m in bad.items():
            print(f"      {c:14s} missing {len(m)} (e.g. {m[:3]})")
    else:
        print(f"  OK all {len(ids)} ids present in every one of the {len(conds)} conditions (paired)")

    # check 2: rows have the same id order across conditions
    keep, order = set(ids), {i: k for k, i in enumerate(ids)}
    ordered = {}
    for c in conds:
        d = dfs[c][dfs[c]["id"].isin(keep)].copy()
        d["__o"] = d["id"].map(order)
        d = d.sort_values("__o")
        ordered[c] = d["id"].tolist()
    ref = ordered[conds[0]]
    aligned = all(ordered[c] == ref for c in conds)
    print(f"  {'OK' if aligned else 'FAIL'} rows align in identical id order across all conditions")

    # check 3: per-domain distribution of the selected ids
    base_df = dfs["baseline"] if "baseline" in dfs else dfs[conds[0]]
    if "subset" in base_df.columns:
        sub = base_df[base_df["id"].isin(keep)]
        dist = sub["subset"].astype(str).value_counts().sort_index().to_dict()
        spread = max(dist.values()) - min(dist.values()) if dist else 0
        flag = "  (well balanced)" if spread <= 1 else f"  (imbalance: spread {spread})"
        print(f"  per-domain distribution: {dist}{flag}")
    else:
        print("  (no 'subset' column - cannot report category balance)")

    print(f"\n  -> {len(conds)} conditions x {len(ids)} ids = "
          f"{len(conds) * len(ids)} inference calls")

    # one example id under every condition
    ex = ids[0]
    print(f"\n  example id {ex} - same problem, different constraint text:")
    for c in conds:
        d = dfs[c]
        row = d[d["id"] == ex]
        if row.empty:
            print(f"    [{c:14s}] (id not found in this sheet!)")
            continue
        q = str(row["question"].iloc[0]).replace("\n", " ")
        print(f"    [{c:14s}] {q[:150]}...")

    # id list for an exact re-run, written by _resolve_constraint_ids
    if save_ids and not (a.sample_ids_file and Path(a.sample_ids_file).exists()):
        idf = Path(a.output_dir) / f"sample_ids_{a.dataset_name}_n{len(ids)}_seed{a.sample_seed}.json"
        print(f"\n  id list saved -> {idf}")
        print(f"  To LOCK these exact ids into the run, add:  --sample-ids-file {idf}")

    ok = (not bad) and aligned
    print(f"\n  {'ALL CHECKS PASSED: safe to run inference.' if ok else 'CHECKS FAILED: resolve the issues above before running.'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()