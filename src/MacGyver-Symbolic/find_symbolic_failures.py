#!/usr/bin/env python3
"""
List MacGyver items scored high on the original problem but low on the
symbolic variant, ranked by the score drop.

Usage:
    python find_symbolic_failures.py \\
        --model gpt-4.1 \\
        --orig-hi 4.0 --sym-lo 3.0 \\
        --top 5
"""
import argparse
import json
import os
import re

import pandas as pd

# outputs/macgyver sits next to the MacGyver-Symbolic directory
DEFAULT_OUTPUTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "macgyver"
)

# overall_mean is the mean of tool_use, step_quality and goal_achievement
SCORE_KEY = "overall_mean"

# Sample size and seed as they appear in the run file names
DEFAULT_N = 200
DEFAULT_SEED = 42


def _resolve(directory, filename):
    """Return the path of filename in directory, also trying the gpt_4_1 spelling of the model name."""
    exact = os.path.join(directory, filename)
    if os.path.exists(exact):
        return exact
    stem, ext = os.path.splitext(filename)
    prefix = "GPTOSS_DETAIL_" if stem.startswith("GPTOSS_DETAIL_") else ""
    alt = os.path.join(directory, prefix + re.sub(r"[.\-]", "_", stem[len(prefix):]) + ext)
    if os.path.exists(alt):
        return alt
    raise FileNotFoundError(f"{exact} (also tried {alt})")


def load_judge(version, model, outputs=DEFAULT_OUTPUTS, n=DEFAULT_N, seed=DEFAULT_SEED):
    """Load judge items for 'original' or 'symbolic' as {id: item}."""
    path = _resolve(
        os.path.join(outputs, version, "GPTOSS_JUDGE"),
        f"GPTOSS_DETAIL_macgyver_{version}_{model}_n{n}_seed{seed}_answers.json",
    )
    items = json.load(open(path))
    # ids are stored as int in some files and str in others
    return {str(x["id"]): x for x in items}


def load_answers(version, model, outputs=DEFAULT_OUTPUTS, n=DEFAULT_N, seed=DEFAULT_SEED):
    """Load the answers sheet for 'original' or 'symbolic', indexed by ID."""
    path = _resolve(
        os.path.join(outputs, version),
        f"macgyver_{version}_{model}_n{n}_seed{seed}_answers.xlsx",
    )
    df = pd.read_excel(path)
    df["ID"] = df["ID"].astype(str)
    return df.set_index("ID")


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--orig-hi", type=float, default=4.0,
                    help="original overall_mean must be >= this (correct)")
    ap.add_argument("--sym-lo", type=float, default=3.0,
                    help="symbolic overall_mean must be <= this (wrong)")
    ap.add_argument("--top", type=int, default=5,
                    help="how many examples to print (0 = all)")
    ap.add_argument("--out", default=None,
                    help="optional path to save the report as JSON")
    ap.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS,
                    help="directory holding <version>/..._answers.xlsx and "
                         "<version>/GPTOSS_JUDGE/ (default: ../outputs/macgyver)")
    ap.add_argument("--n", type=int, default=DEFAULT_N,
                    help="sample size in the run file names (..._n<N>_seed<S>_answers)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help="sample seed in the run file names")
    args = ap.parse_args()

    run = dict(n=args.n, seed=args.seed)
    o_judge = load_judge("original", args.model, args.outputs_dir, **run)
    s_judge = load_judge("symbolic", args.model, args.outputs_dir, **run)
    o_ans = load_answers("original", args.model, args.outputs_dir, **run)
    s_ans = load_answers("symbolic", args.model, args.outputs_dir, **run)

    rows = []
    for _id in sorted(set(o_judge) & set(s_judge)):
        o, s = o_judge[_id], s_judge[_id]
        o_score, s_score = fnum(o.get(SCORE_KEY)), fnum(s.get(SCORE_KEY))
        if o_score >= args.orig_hi and s_score <= args.sym_lo:
            rows.append({
                "id": _id,
                "orig_score": o_score,
                "sym_score": s_score,
                "drop": o_score - s_score,
                "problem": s_ans.loc[_id, "Problem"] if _id in s_ans.index else o_ans.loc[_id, "Problem"],
                "problem_variant": s_ans.loc[_id, "Problem_variant"] if _id in s_ans.index else "",
                "gold_solution": o.get("gold_solution", ""),
                "orig_answer": o.get("answer", ""),
                "sym_answer": s.get("answer", ""),
                "orig_scores": {
                    "tool_use": o.get("tool_use_score"),
                    "step_quality": o.get("step_quality_score"),
                    "goal_achievement": o.get("goal_achievement_score"),
                    "overall_mean": o_score,
                },
                "sym_scores": {
                    "tool_use": s.get("tool_use_score"),
                    "step_quality": s.get("step_quality_score"),
                    "goal_achievement": s.get("goal_achievement_score"),
                    "overall_mean": s_score,
                },
                "sym_tool_use_reasoning": s.get("tool_use_reasoning", ""),
                "sym_step_quality_reasoning": s.get("step_quality_reasoning", ""),
            })

    rows.sort(key=lambda r: r["drop"], reverse=True)

    print(f"Model: {args.model}")
    print(f"Criteria: original {SCORE_KEY} >= {args.orig_hi}  AND  "
          f"symbolic {SCORE_KEY} <= {args.sym_lo}")
    print(f"Matches: {len(rows)} of {len(set(o_judge) & set(s_judge))} items\n")

    to_show = rows if args.top == 0 else rows[: args.top]
    for i, r in enumerate(to_show, 1):
        print("=" * 100)
        print(f"[{i}] id={r['id']}   original={r['orig_score']:.3f}   "
              f"symbolic={r['sym_score']:.3f}   drop={r['drop']:.3f}")
        print("-" * 100)
        print("ORIGINAL PROBLEM:\n ", r["problem"])
        print("\nSYMBOLIC VARIANT:\n ", r["problem_variant"])
        print("\nGOLD SOLUTION:\n ", r["gold_solution"])
        print(f"\nMODEL ANSWER (original)  scores={r['orig_scores']}:\n ", r["orig_answer"])
        print(f"\nMODEL ANSWER (symbolic)  scores={r['sym_scores']}:\n ", r["sym_answer"])
        print("\nJUDGE (symbolic) solution_quality reasoning:\n ",
              r["sym_solution_quality_reasoning"])
        print("JUDGE (symbolic) step_correctness reasoning:\n ",
              r["sym_step_correctness_reasoning"])
        print()

    if args.out:
        json.dump(rows, open(args.out, "w"), indent=2, ensure_ascii=False)
        print(f"Saved {len(rows)} matches -> {args.out}")


if __name__ == "__main__":
    main()
