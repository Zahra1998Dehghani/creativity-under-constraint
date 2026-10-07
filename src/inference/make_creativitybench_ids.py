#!/usr/bin/env python3
"""
Check the CreativityBench combination variants and optionally write a shared
sample-ids file so every k and every model score the same tasks.

Usage:
    python inference/make_creativitybench_ids.py                 # inspect only
    python inference/make_creativitybench_ids.py --write-ids     # also save the shared ids
"""
from __future__ import annotations

import argparse
import datetime as dt
import difflib
import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd

# Change levels of the CreativityBench study.
KS = [1, 2, 3, 4]
DEFAULT_SAMPLE_N = 200
DEFAULT_SEED = 42
_TOK = re.compile(r"\w+|\S")
_NORM = re.compile(r"[^a-z0-9]")


def load_cs(path=Path(__file__).resolve().parent / "closed_source_inference.py"):
    spec = importlib.util.spec_from_file_location("_cs", str(path))
    m = importlib.util.module_from_spec(spec)
    sys.modules["_cs"] = m
    spec.loader.exec_module(m)
    return m


def strip_suffix(raw: str) -> str:
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in raw:
            return raw.split(sep)[0]
    return re.sub(r"_(?:combo_)?k\d+(?:_c\d+)?$", "", raw)


def diff_pairs(a: str, b: str):
    ta, tb = _TOK.findall(str(a)), _TOK.findall(str(b))
    sm = difflib.SequenceMatcher(a=ta, b=tb, autojunk=False)
    out, n = [], 0
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        n += 1
        out.append(f"{' '.join(ta[i1:i2]) or '(none)'} -> {' '.join(tb[j1:j2]) or '(none)'}")
    return " | ".join(out), n


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-ids", action="store_true")
    ap.add_argument("--sample-n", type=int, default=DEFAULT_SAMPLE_N,
                    help=f"source ids to sample (default {DEFAULT_SAMPLE_N})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"seed of the id sample (default {DEFAULT_SEED})")
    ap.add_argument("--ks", type=int, nargs="+", default=KS,
                    help="change levels k whose combo files are checked and must all hold "
                         "a sampled id (default: 1 2 3 4)")
    ap.add_argument("--outputs", type=Path, default=Path("outputs"))
    return ap


def main() -> None:
    a = build_parser().parse_args()

    cs = load_cs()
    cfg1 = cs.DATASET_CONFIGS["creativitybench_combo_k1"]
    orig_path = Path(cfg1["original"]["input_file"])
    idc = cfg1["id_column"]
    pcol_o = cfg1["original"]["problem_column"]

    print("=" * 78)
    print(f"id column      : {idc}")
    print(f"original file  : {orig_path}")
    print(f"  exists       : {orig_path.exists()}")
    if not orig_path.exists():
        print("\n*** original file missing; inference will fail. Check _CB_ORIGINAL in "
              "closed_source_inference.py (PROJECT_ROOT / BENCH_ROOT). ***")
    print("=" * 78)

    if not orig_path.exists():
        return

    odf = pd.read_excel(orig_path)
    print(f"original rows  : {len(odf)}   columns: {odf.columns.tolist()[:12]}")
    if pcol_o not in odf.columns:
        print(f"*** problem column '{pcol_o}' NOT in the original file ***")
        return
    o_ids = odf[idc].astype(str)
    o_prob = dict(zip(o_ids, odf[pcol_o].fillna("").astype(str)))
    print(f"original ids   : {o_ids.nunique()} unique\n")

    rows, idsets = [], []
    for k in a.ks:
        cfg = cs.DATASET_CONFIGS[f"creativitybench_combo_k{k}"]
        f = Path(cfg["symbolic"]["input_file"])
        pcol = cfg["symbolic"]["problem_column"]
        print(f"-- k{k}: {f}")
        if not f.exists():
            print("     *** MISSING ***\n")
            rows.append({"k": k, "status": "MISSING"})
            continue
        df = pd.read_excel(f)
        if pcol not in df.columns:
            print(f"     *** problem column '{pcol}' missing; has {df.columns.tolist()[:12]}\n")
            continue

        raw = df[idc].astype(str)
        base = raw.map(strip_suffix)
        suffixed = int((raw != base).sum())
        matched = base.isin(set(o_ids))
        idsets.append(set(base[matched]))

        # diff each variant against its source problem
        n_changes, identical, degenerate = [], 0, 0
        for b, p in zip(base, df[pcol].fillna("").astype(str)):
            op = o_prob.get(b)
            if op is None:
                continue
            _, n = diff_pairs(op, p)
            n_changes.append(n)
            if n == 0:
                identical += 1
            elif _NORM.sub("", op.lower()) == _NORM.sub("", p.lower()):
                degenerate += 1

        nb = base[matched].nunique()
        rows.append({
            "k": k, "rows": len(df), "unique_sources": nb,
            "variants_per_source": round(len(df) / max(nb, 1), 2),
            "ids_suffixed": suffixed,
            "ids_not_in_original": int((~matched).sum()),
            "identical_to_original": identical,
            "degenerate_only": degenerate,
            "mean_changes": round(float(pd.Series(n_changes).mean()), 2) if n_changes else None,
            "dup_variant_text": int(df[pcol].duplicated().sum()),
            "columns": len(df.columns),
        })
        print(f"     rows={len(df)}  sources={nb}  per_source={len(df)/max(nb,1):.2f}  "
              f"identical={identical}  degenerate={degenerate}\n")

    if rows:
        print("=" * 78)
        print(pd.DataFrame(rows).to_string(index=False))
        print("=" * 78)

    # shared id set across every k and the original
    if idsets:
        common = sorted(set.intersection(*idsets) & set(o_ids))
        print(f"\nsources present at EVERY k and in the original: {len(common)}")
        n = min(a.sample_n, len(common))
        import random
        chosen = sorted(random.Random(a.seed).sample(common, n))
        print(f"would sample {n} (seed {a.seed})")
        if a.write_ids:
            a.outputs.mkdir(parents=True, exist_ok=True)
            out = a.outputs / f"sample_ids_creativitybench_combo_n{n}_seed{a.seed}.json"
            out.write_text(json.dumps(
                {"dataset": "creativitybench_combo", "n": n, "seed": a.seed,
                 "ids": chosen}, indent=2), encoding="utf-8")
            print(f"wrote {out}")
        else:
            print("(re-run with --write-ids to save this list)")

    # existing outputs
    print("\n" + "=" * 78)
    print("existing CreativityBench outputs")
    print("=" * 78)
    found = sorted(a.outputs.glob("creativitybench*/*/*_answers.xlsx"))
    if not found:
        print("  none")
    for p in found:
        ts = dt.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        try:
            d = pd.read_excel(p)
            st = d["generation_status"].fillna("").astype(str).value_counts().to_dict()
            info = f"{len(d):>5} rows {st}"
        except Exception as exc:
            info = f"unreadable: {exc}"
        print(f"  {ts}  {info}")
        print(f"              {p}")


if __name__ == "__main__":
    main()