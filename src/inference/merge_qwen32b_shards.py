#!/usr/bin/env python3
"""
Merge sharded OMEGA-Constraint answer files of one model (default Qwen3-32B) into
the single-file layout that common/score_constraint.py reads. Duplicate ids keep the first row.

Usage (from src/):
    python inference/merge_qwen32b_shards.py
    python inference/merge_qwen32b_shards.py --dry-run
"""

import argparse, glob, re
from pathlib import Path
import pandas as pd

CONDITIONS = ["baseline", "length", "method", "char",
              "length_method", "length_char", "method_char", "all"]

MODEL = "Qwen3-32B"
N_SHARDS = 4
N_PER_SHARD = 50
N_TOTAL = N_SHARDS * N_PER_SHARD
SEED = 42


def find_shards(outputs, cond, model=MODEL, n_shards=N_SHARDS, per_shard=N_PER_SHARD, seed=SEED):
    """Return the shard xlsx paths for a condition, in shard order."""
    pat = str(Path(outputs) / cond / f"shard*of{n_shards}" / "omega_constraint" /
              cond / f"omega_constraint_{cond}_{model}_n{per_shard}_seed{seed}_answers.xlsx")
    files = glob.glob(pat)

    def shard_idx(p):
        m = re.search(rf"shard(\d+)of{n_shards}", p)
        return int(m.group(1)) if m else 999

    return sorted(files, key=shard_idx)


def merge_condition(outputs, cond, dry_run=False, model=MODEL, n_shards=N_SHARDS,
                    per_shard=N_PER_SHARD, seed=SEED):
    shards = find_shards(outputs, cond, model, n_shards, per_shard, seed)
    if not shards:
        print(f"[{cond}] no shards found - SKIPPED")
        return False
    if len(shards) != n_shards:
        print(f"[{cond}] WARNING: expected {n_shards} shards, found {len(shards)}:")
        for s in shards:
            print(f"        {s}")

    frames, total = [], 0
    for s in shards:
        df = pd.read_excel(s)
        total += len(df)
        frames.append(df)
        idx = re.search(rf"shard(\d+)of{n_shards}", s).group(1)
        print(f"[{cond}] shard{idx}: {len(df):>4} rows")

    merged = pd.concat(frames, ignore_index=True)

    # drop duplicate ids in case shards overlap (keep the first)
    if "id" in merged.columns:
        before = len(merged)
        merged = merged.drop_duplicates(subset="id", keep="first")
        if len(merged) != before:
            print(f"[{cond}] dropped {before - len(merged)} duplicate id rows")

    out_dir = Path(outputs) / "omega_constraint" / cond
    out_name = f"omega_constraint_{cond}_{model}_n{n_shards * per_shard}_seed{seed}_answers.xlsx"
    out_path = out_dir / out_name

    print(f"[{cond}] merged total: {len(merged)} rows  ->  {out_path}"
          + ("  (dry-run)" if dry_run else ""))

    if not dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)
        merged.to_excel(out_path, index=False)
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs", default="outputs")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--conditions", nargs="+", default=CONDITIONS)
    ap.add_argument("--model", default=MODEL, help="model part of the file names")
    ap.add_argument("--n-shards", type=int, default=N_SHARDS)
    ap.add_argument("--per-shard", type=int, default=N_PER_SHARD, help="problems per shard (the n of the shard files)")
    ap.add_argument("--seed", type=int, default=SEED, help="seed of the file names")
    args = ap.parse_args()

    ok = 0
    for cond in args.conditions:
        if merge_condition(args.outputs, cond, args.dry_run, args.model, args.n_shards,
                           args.per_shard, args.seed):
            ok += 1
        print()
    print(f"done: {ok}/{len(args.conditions)} conditions merged"
          + (" (dry-run, nothing written)" if args.dry_run else ""))


if __name__ == "__main__":
    main()