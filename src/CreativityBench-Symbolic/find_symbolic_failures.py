#!/usr/bin/env python3
"""
Find CreativityBench items with a high judge score on the original problem and a
low score on its symbolic variant, ranked by the drop.

Usage:
    python find_symbolic_failures.py \\
        --model gpt-4.1 \\
        --orig-hi 4.0 --sym-lo 3.0 \\
        --top 5 --out out/symbolic_failures_gpt-4.1.json
"""
import argparse
import json
import os
import re

import pandas as pd

# Default: outputs/creativitybench lives next to this CreativityBench-Symbolic directory.
DEFAULT_OUTPUTS = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs", "creativitybench"
)

SCORE_KEY = "overall_mean"

# Sample size and seed of the inference runs, as they appear in the file names.
DEFAULT_N = 200
DEFAULT_SEED = 42

# Symbolic ids are "<base>_recipient_symbolic_<num>"; the original id is <base>.
SYM_SUFFIX = re.compile(r"_(recipient|donor)_symbolic_\d+$")

# Rubric names differ between judge versions (solution_quality /
# step_correctness / object_identification, or tool_selection / method_quality /
# constraint_respect); every "<rubric>_score" field a DETAIL item carries is read.
def rubric_scores(item):
    return {k[:-len("_score")]: item.get(k)
            for k in item.keys() if k.endswith("_score")}


def base_id(_id):
    return SYM_SUFFIX.sub("", str(_id))


def _resolve(directory, filename):
    """Return the path of ``filename`` in ``directory``, also trying the underscored model name."""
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
    """Return {base_id: judge_item} for the original or symbolic run."""
    path = _resolve(
        os.path.join(outputs, version, "GPTOSS_JUDGE"),
        f"GPTOSS_DETAIL_creativitybench_{version}_{model}_n{n}_seed{seed}_answers.json",
    )
    items = json.load(open(path))
    out = {}
    for x in items:
        out[base_id(x["id"])] = x
    return out


def load_answers(version, model, outputs=DEFAULT_OUTPUTS, n=DEFAULT_N, seed=DEFAULT_SEED):
    """Return {base_id: answer row} for the original or symbolic run."""
    path = _resolve(
        os.path.join(outputs, version),
        f"creativitybench_{version}_{model}_n{n}_seed{seed}_answers.xlsx",
    )
    df = pd.read_excel(path)
    df["_base"] = df["task_id"].apply(base_id)
    return {r["_base"]: r for _, r in df.iterrows()}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def problem_text(row):
    """Return the problem text from an answers row."""
    if row is None:
        return ""
    for col in ("problem", "prompt_used", "task"):
        if col in row and isinstance(row[col], str) and row[col].strip():
            return row[col]
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt-4.1")
    ap.add_argument("--orig-hi", type=float, default=4.0,
                    help="original overall_mean must be >= this (good)")
    ap.add_argument("--sym-lo", type=float, default=3.0,
                    help="symbolic overall_mean must be <= this (bad)")
    ap.add_argument("--top", type=int, default=5,
                    help="how many examples to print (0 = all)")
    ap.add_argument("--out", default=None,
                    help="optional path to save the report as JSON")
    ap.add_argument("--outputs-dir", default=DEFAULT_OUTPUTS,
                    help="directory holding <version>/..._answers.xlsx and "
                         "<version>/GPTOSS_JUDGE/ (default: ../outputs/creativitybench)")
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
    for bid in sorted(set(o_judge) & set(s_judge)):
        o, s = o_judge[bid], s_judge[bid]
        o_score, s_score = fnum(o.get(SCORE_KEY)), fnum(s.get(SCORE_KEY))
        if o_score >= args.orig_hi and s_score <= args.sym_lo:
            rows.append({
                "base_id": bid,
                "orig_score": o_score,
                "sym_score": s_score,
                "drop": o_score - s_score,
                "problem_original": problem_text(o_ans.get(bid)),
                "problem_symbolic": problem_text(s_ans.get(bid)),
                "gold_solution": o.get("gold_solution", ""),
                "orig_answer": o.get("answer", ""),
                "sym_answer": s.get("answer", ""),
                "orig_scores": {**rubric_scores(o), "overall_mean": o_score},
                "sym_scores": {**rubric_scores(s), "overall_mean": s_score},
                "sym_reasoning": {k[:-len("_reasoning")]: s.get(k)
                                  for k in s.keys() if k.endswith("_reasoning")},
            })

    rows.sort(key=lambda r: r["drop"], reverse=True)

    print(f"Model: {args.model}")
    print(f"Criteria: original {SCORE_KEY} >= {args.orig_hi}  AND  "
          f"symbolic {SCORE_KEY} <= {args.sym_lo}")
    print(f"Matches: {len(rows)} of {len(set(o_judge) & set(s_judge))} items\n")

    to_show = rows if args.top == 0 else rows[: args.top]
    for i, r in enumerate(to_show, 1):
        print("=" * 100)
        print(f"[{i}] base_id={r['base_id']}")
        print(f"    original={r['orig_score']:.3f}  symbolic={r['sym_score']:.3f}  "
              f"drop={r['drop']:.3f}")
        print("-" * 100)
        print("ORIGINAL PROBLEM:\n ", r["problem_original"])
        print("\nSYMBOLIC PROBLEM:\n ", r["problem_symbolic"])
        print("\nGOLD SOLUTION:\n ", r["gold_solution"])
        print(f"\nMODEL ANSWER (original)  scores={r['orig_scores']}:\n ", r["orig_answer"])
        print(f"\nMODEL ANSWER (symbolic)  scores={r['sym_scores']}:\n ", r["sym_answer"])
        for metric, reason in r.get("sym_reasoning", {}).items():
            print(f"\nJUDGE (symbolic) {metric} reasoning:\n ", reason)
        print()

    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(rows, open(args.out, "w"), indent=2, ensure_ascii=False)
        print(f"Saved {len(rows)} matches -> {args.out}")


if __name__ == "__main__":
    main()
