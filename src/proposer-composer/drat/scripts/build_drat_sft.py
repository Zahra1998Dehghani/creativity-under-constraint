#!/usr/bin/env python3
"""Build the DRAT SFT set (drat/data/drat_sft.jsonl) from proposer answers.

Each answer is cut to --max-nouns nouns; answers with fewer than --min-nouns
nouns, repeated noun sets and answers past --max-per-item per puzzle are dropped.

Usage:  python drat/scripts/build_drat_sft.py --input drat/outputs/propose_train.xlsx
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd

SYSTEM = ("You are a divergent-thinking engine. Given 4 anchor words, you produce "
          "many nouns that are maximally different from each other, each of which "
          "could be metaphorically applied to all four anchors.")

RULES = ["cut to --max-nouns", "dropped, fewer than --min-nouns", "dropped, duplicate answer",
         "dropped, over --max-per-item"]


def user_msg(anchors, n):
    a = ", ".join(f'"{x}"' for x in anchors)
    return (f"Given 4 remote anchors ({a}), generate {n} nouns that are maximally "
            f"different from each other and each of which could be metaphorically "
            f"applied to all of the anchors.\n"
            f"Reply with ONLY the {n} nouns as a comma-separated list, lowercase, "
            f"nothing else.")


def select_answers(samples, max_nouns, min_nouns, max_per_item, counts):
    """Return the kept noun lists of one puzzle and update the rule counts."""
    kept, seen_sets = [], set()
    counts["answers read"] += len(samples)
    for k, nouns in enumerate(samples):
        nouns = [w for w in nouns if w]
        if len(nouns) > max_nouns:
            counts["cut to --max-nouns"] += 1
        nouns = nouns[:max_nouns]
        if len(nouns) < min_nouns:
            counts["dropped, fewer than --min-nouns"] += 1
            continue
        key = tuple(sorted(nouns))
        if key in seen_sets:
            counts["dropped, duplicate answer"] += 1
            continue
        seen_sets.add(key)
        if len(kept) >= max_per_item:
            counts["dropped, over --max-per-item"] += len(samples) - k
            break
        kept.append(nouns)
    counts["kept"] += len(kept)
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("drat/outputs/propose_train.xlsx"))
    ap.add_argument("--out", type=Path, default=Path("drat/data/drat_sft.jsonl"))
    ap.add_argument("--n-targets", type=int, default=10,
                    help="number of nouns the training prompt asks for")
    ap.add_argument("--max-nouns", type=int, default=None,
                    help="cut every answer to its first N nouns (default: --n-targets)")
    ap.add_argument("--min-nouns", type=int, default=6,
                    help="drop answers with fewer than this many nouns")
    ap.add_argument("--max-per-item", type=int, default=3,
                    help="keep at most this many distinct answers per puzzle")
    args = ap.parse_args()
    max_nouns = args.max_nouns if args.max_nouns is not None else args.n_targets

    df = pd.read_excel(args.input)
    counts = dict.fromkeys(["answers read", *RULES, "kept"], 0)
    rows, no_samples = [], 0
    for r in df.itertuples():
        anchors = [str(r.a1), str(r.a2), str(r.a3), str(r.a4)]
        samples = json.loads(r.samples) if isinstance(r.samples, str) else []
        if not samples:
            no_samples += 1
        for nouns in select_answers(samples, max_nouns, args.min_nouns, args.max_per_item, counts):
            rows.append({"messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": user_msg(anchors, args.n_targets)},
                {"role": "assistant", "content": ", ".join(nouns)},
            ]})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"puzzles read: {len(df)} ({no_samples} without answers)")
    for name, n in counts.items():
        print(f"{name}: {n}")
    print(f"examples written: {len(rows)} -> {args.out}")
    if rows:
        print("example target:", rows[0]["messages"][-1]["content"][:120])


if __name__ == "__main__":
    main()
