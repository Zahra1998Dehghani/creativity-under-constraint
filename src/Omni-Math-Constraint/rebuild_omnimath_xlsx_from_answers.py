#!/usr/bin/env python3
"""
Rebuild the Omni-MATH-Constraint condition sheets from the input columns of a
finished run's answer sheets, so later runs get the same questions and gold answers.

Usage:
    python rebuild_omnimath_xlsx_from_answers.py \\
        --answers-root outputs/omnimath_constraint --model gpt-4.1 --out omnimath_xlsx_answered
"""
from __future__ import annotations
import argparse
import glob
import re
from pathlib import Path

import pandas as pd

# Output file per condition; must match CONSTRAINT_DATASETS['omnimath_constraint']
COND_FILES = {
    "baseline":      "omnimath_original.xlsx",
    "length":        "omnimath_constraint_length.xlsx",
    "method":        "omnimath_constraint_method.xlsx",
    "char":          "omnimath_constraint_char.xlsx",
    "length_method": "omnimath_constraint_length_method.xlsx",
    "length_char":   "omnimath_constraint_length_char.xlsx",
    "method_char":   "omnimath_constraint_method_char.xlsx",
    "all":           "omnimath_constraint_all.xlsx",
}

# Input columns are kept; everything else is model output and is dropped
INPUT_BASE = ["id", "subset", "level", "difficulty", "split", "question", "answer"]
INPUT_CONSTRAINT = [
    "length_limit_words", "gold_length_words", "gold_length_chars",
    "gold_length_sentences", "gold_length_tokens", "gold_math_operations",
    "length_limit_words_combo",
    "forbidden_method", "method_alternative_for_judge", "method_detected_via",
    "method_fingerprints",
    "forbidden_char", "forbidden_char_freq", "forbidden_char_source",
]
DROP_ALWAYS = {
    "prompt_used", "model_answer", "model_name", "dataset_name", "eval_version",
    "generation_status", "error_message", "generation_seconds",
    "reasoning", "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens",
    "tools_used", "tool_log", "n_tool_calls", "n_steps", "hit_max_steps",
    "finish_reason", "libraries_used", "violated_libs",
    "answer_for_judge", "answer_source", "reasoning_for_judge",
    "method_complied", "judge_verdict", "regex_prefilter", "includes_reasoning",
}

_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _find_sheet(answers_root: Path, cond: str, model: str) -> Path | None:
    folder = answers_root / cond
    hits = [f for f in glob.glob(str(folder / "*_answers.xlsx")) if model in Path(f).name]
    pref = [f for f in hits if re.search(r"_n\d+_seed", f)] or hits
    return Path(pref[0]) if pref else None


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        df[c] = df[c].map(lambda v: _ILLEGAL_XLSX_RE.sub("", v) if isinstance(v, str) else v)
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers-root", type=Path, required=True,
                    help="dir holding <condition>/<...>_answers.xlsx (e.g. outputs/omnimath_constraint)")
    ap.add_argument("--model", default="gpt-4.1",
                    help="the model whose answer sheets hold the questions and golds (a complete run)")
    ap.add_argument("--out", type=Path, required=True,
                    help="output dir for the reconstructed condition sheets")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Reconstructing Omni-MATH condition sheets from '{args.model}' answers")
    print(f"  source: {args.answers_root}")
    print(f"  out   : {args.out}\n")

    n_ids_ref = None
    for cond, fname in COND_FILES.items():
        src = _find_sheet(args.answers_root, cond, args.model)
        if src is None:
            print(f"  [{cond:14s}] no answer sheet for model '{args.model}': skipped")
            continue
        df = pd.read_excel(src)

        if "question" not in df.columns or "answer" not in df.columns:
            print(f"  [{cond:14s}] {src.name}: no question/answer column: skipped")
            continue

        keep = [c for c in (INPUT_BASE + INPUT_CONSTRAINT)
                if c in df.columns and c not in DROP_ALWAYS]
        out_df = _clean(df[keep].copy())

        # every row needs a non-empty question and gold answer
        bad_q = out_df["question"].isna().sum() + (out_df["question"].astype(str).str.strip() == "").sum()
        bad_a = out_df["answer"].isna().sum()
        out_path = args.out / fname
        out_df.to_excel(out_path, index=False)

        n = len(out_df)
        n_ids_ref = n_ids_ref if n_ids_ref is not None else n
        flag = "" if n == n_ids_ref else f"  [!] row count {n} != {n_ids_ref}"
        warn = ""
        if bad_q:
            warn += f"  [!] {bad_q} blank questions"
        if bad_a:
            warn += f"  [!] {bad_a} null golds"
        print(f"  [{cond:14s}] {n:3d} rows -> {fname}   cols={len(keep)}{flag}{warn}")

    print(f"\nDone. Pass --constraint-dir {args.out} to the inference scripts.")


if __name__ == "__main__":
    main()