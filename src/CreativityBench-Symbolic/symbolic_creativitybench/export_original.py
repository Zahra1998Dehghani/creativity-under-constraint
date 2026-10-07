#!/usr/bin/env python3
"""
Export the original CreativityBench problems to the xlsx read by the inference
scripts, with the rendered problem text and items/solution as JSON strings.

Usage:
    python export_original.py --out ../creativitybench/CreativityBench.xlsx
    python export_original.py --input creativitybench.jsonl --out ...   # offline
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from creativitybench_common import build_problem, load_source_examples, DATASET_NAME


def export_rows(rows):
    """Return flat row dicts for the source records in ``rows``."""
    out = []
    for ex in rows:
        out.append({
            "task_id":     ex.get("task_id"),
            "scenario":    ex.get("scenario"),
            "task":        ex.get("task"),
            "environment": ex.get("environment"),
            "problem":     build_problem(ex),
            "items":       json.dumps(ex.get("items", []), ensure_ascii=False),
            "solution":    json.dumps(ex.get("solution", {}), ensure_ascii=False),
        })
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=None,
                   help="local .json/.jsonl export of the dataset (default: download "
                        f"{DATASET_NAME} from Hugging Face)")
    p.add_argument("--out", type=Path, default=Path("../creativitybench/CreativityBench.xlsx"))
    args = p.parse_args()

    rows = export_rows(load_source_examples(args.input))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(args.out, index=False)
    print(f"Saved {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
