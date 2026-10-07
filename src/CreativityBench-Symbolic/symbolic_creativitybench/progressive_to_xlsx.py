#!/usr/bin/env python3
"""
Convert the progressive changes_k*.jsonl files into per-k xlsx files for the
inference scripts. task_id holds the source id; the variant id goes in variant_id.

Usage:
    python progressive_to_xlsx.py [--src-dir generated/progressive] [--out-dir generated/progressive/xlsx]
"""
import argparse
import json
import re
from pathlib import Path

import pandas as pd

# Separators a variant id might use to encode its source prefix (longest first).
SEPS = ["_recipient_symbolic_", "_progressive_", "_symbolic_", "_variant_", "_change_"]


def source_id(row, vid):
    # 1) explicit source field, if present
    for key in ("source_task_id", "base_task_id", "original_task_id", "src_task_id"):
        v = row.get(key)
        if v:
            return str(v)
    # 2) progressive variant ids are "{source}_k{level}"; strip the trailing _k<N>
    stripped = re.sub(r"_k\d+$", "", vid)
    if stripped != vid:
        return stripped
    # 3) otherwise strip a known multi-slot suffix from the variant id
    for sep in SEPS:
        if sep in vid:
            return vid.split(sep)[0]
    return vid  # assume it is already the source id


def problem_text(row):
    for key in ("problem", "problem_variant", "Problem", "task"):
        v = row.get(key)
        if isinstance(v, str) and v.strip():
            return v
    return ""


def convert(src_dir, out_dir):
    """Write one xlsx per changes_k*.jsonl file and return {k: n_rows}."""
    src_dir, out_dir = Path(src_dir), Path(out_dir)
    files = sorted(src_dir.glob("changes_k*.jsonl"))
    if not files:
        raise SystemExit(f"No changes_k*.jsonl found in {src_dir.resolve()}")
    out_dir.mkdir(parents=True, exist_ok=True)

    counts = {}
    for fp in files:
        k = int(re.search(r"changes_k(\d+)\.jsonl$", fp.name).group(1))
        with open(fp, encoding="utf-8") as fh:
            rows = [json.loads(l) for l in fh if l.strip()]
        recs = []
        for r in rows:
            vid = str(r.get("task_id", ""))
            recs.append({
                "task_id":     source_id(r, vid),
                "variant_id":  vid,
                "problem":     problem_text(r),
                "num_changes": k,
            })
        out = out_dir / f"creativitybench_symbolic_k{k:02d}.xlsx"
        pd.DataFrame(recs).to_excel(out, index=False)
        counts[k] = len(recs)
        print(f"  k={k:2d}: {len(recs):5d} rows -> {out.name}")
    print(f"\nDone. {sum(counts.values())} variants across {len(files)} levels written to {out_dir.resolve()}")
    return counts


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--src-dir", type=Path, default=Path("generated/progressive"))
    p.add_argument("--out-dir", type=Path, default=None,
                   help="default: <src-dir>/xlsx")
    args = p.parse_args()
    convert(args.src_dir, args.out_dir or args.src_dir / "xlsx")


if __name__ == "__main__":
    main()
