#!/usr/bin/env python3
"""
LLM-as-judge with a local Hugging Face model (batched, greedy) for the MacGyver and
CreativityBench answer files. Default judge: openai/gpt-oss-120b.

Usage:
    python inference/gptoss_judge.py --model-name openai/gpt-oss-120b --dataset creativitybench ...
    python inference/gptoss_judge.py --model-name openai/gpt-oss-120b --dataset macgyver ...
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Paths

import os

# Project root is the src folder (this file lives in src/inference/); BENCH_ROOT overrides it.
# OUTPUTS_ROOT points at the answer files.
PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))
OUTPUTS_ROOT = Path(os.environ.get("OUTPUTS_ROOT", "outputs"))

GOLD_ROOTS = [PROJECT_ROOT]

GOLD_REL = {
    "macgyver": {
        "original": "MacGyver-Symbolic/data/problem_solution_pair.xlsx",
        # v2 data: carries the consistency-rewritten Solution_variant column
        "symbolic": "MacGyver-Symbolic/out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered.xlsx",
    },
    "creativitybench": {
        "original": "CreativityBench-Symbolic/creativitybench/CreativityBench.xlsx",
        "symbolic": "CreativityBench-Symbolic/creativitybench/CreativityBench.xlsx",
    },
}
GOLD_SOLUTION_COL = {"macgyver": "Solution", "creativitybench": "solution"}
# version-aware gold column: symbolic MacGyver uses the rewritten gold
GOLD_SOLUTION_COL_SYMBOLIC = {"macgyver": "Solution_variant", "creativitybench": "solution"}
GOLD_ID_COL       = {"macgyver": "ID", "creativitybench": "task_id"}
ANSWER_ID_COL     = {"macgyver": "ID", "creativitybench": "task_id"}
PROBLEM_COL_CANDIDATES = ("Problem", "problem", "Problem_variant", "task_description",
                          "description", "scenario", "walkthrough", "environment",
                          "game", "room", "context")


def base_dataset(name: str) -> str:
    return re.sub(r"_(?:combo_)?k\d+$", "", name)


def resolve_gold(dataset: str, version: str) -> Path:
    base = base_dataset(dataset)
    rel = GOLD_REL[base][version]
    for root in GOLD_ROOTS:
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Gold file for {base}/{version} not found. Looked for '{rel}' under: "
        + ", ".join(str(r) for r in GOLD_ROOTS))


# Rubrics

MG_RUBRIC_TOOL_USE = """
Did the model use the listed tools in a creative but physically plausible way to solve the problem?

Score 1: Uses tools not in the provided list, or proposes uses that are physically impossible.
Score 2: Uses listed tools but in a way that would not actually solve the problem.
Score 3: Uses listed tools in a workable way but the approach is incomplete or inefficient.
Score 4: Good use of listed tools — the approach would solve the problem with minor gaps.
Score 5: Creative and fully effective use of listed tools — the solution clearly works.
"""

MG_RUBRIC_STEP_QUALITY = """
Are the steps clear, physically realistic, and sequenced to achieve the goal?

Score 1: Steps are physically impossible or incoherent.
Score 2: A critical step is wrong, missing, or unworkable.
Score 3: Steps are mostly correct but one important step is unclear or off.
Score 4: All steps are physically realistic but one step is missing or could be combined.
Score 5: All steps are physically realistic, complete, and nothing is missing or redundant.
"""

MG_RUBRIC_GOAL_ACHIEVEMENT = """
Would following this solution actually achieve the stated goal, given only the listed tools?

Score 1: The approach is fundamentally wrong and would fail regardless of execution.
Score 2: The approach is partially correct but missing the core mechanism to achieve the goal.
Score 3: The approach is correct but a key step is missing to fully achieve the goal.
Score 4: The goal is achieved but with one minor gap or unnecessary step.
Score 5: The goal is fully and clearly achieved using only the listed tools.
"""

CB_RUBRIC_TOOL_SELECTION = """
Is the chosen object in the available items list and how well does it fit the goal?

Score 1: Object is not in the available items list or is marked non-interactable.
Score 2: Object is available but cannot work for this goal.
Score 3: Object is available but only marginally suited — requires a big stretch to fit the goal.
Score 4: Object is available and suited for the goal, but has at least one property that is not ideal.
Score 5: Object is available and its properties are a perfect match for what the goal requires.
"""

CB_RUBRIC_METHOD_QUALITY = """
Is the proposed method physically realistic and sufficient to achieve the goal?

Score 1: The method is physically impossible or completely wrong.
Score 2: The method has a critical flaw — a key step is missing or would not work.
Score 3: The method is mostly correct but missing one important detail.
Score 4: The method works but has one unnecessary step or one minor gap.
Score 5: The method is complete and correct — nothing missing, nothing redundant.
"""

CB_RUBRIC_CONSTRAINT_RESPECT = """
Does the solution respect the task constraints stated in the problem?

Score 1: Completely ignores the main task constraint.
Score 2: Acknowledges the constraint but the solution would still violate it.
Score 3: Partially respects the constraint but leaves part of it unaddressed.
Score 4: Fully respects the constraint but does not account for an edge case.
Score 5: Fully respects the constraint and accounts for all aspects of it.
"""

RUBRICS_BY_DATASET = {
    "macgyver": {
        "tool_use":         MG_RUBRIC_TOOL_USE,
        "step_quality":     MG_RUBRIC_STEP_QUALITY,
        "goal_achievement": MG_RUBRIC_GOAL_ACHIEVEMENT,
    },
    "creativitybench": {
        "tool_selection":     CB_RUBRIC_TOOL_SELECTION,
        "method_quality":     CB_RUBRIC_METHOD_QUALITY,
        "constraint_respect": CB_RUBRIC_CONSTRAINT_RESPECT,
    },
}
TASK_NOUN = {
    "macgyver":        "MacGyver-style improvised solution",
    "creativitybench": "creative tool-use answer",
}


def build_judge_prompt(base, metric_name, rubric, problem, model_answer, gold_solution):
    return f"""Evaluate the following {TASK_NOUN[base]} using the rubric below.

### Rubric: {metric_name}
{rubric}

### Problem
{problem}

### Gold Solution
{gold_solution}

### Model Answer
{model_answer}

Reasoning: <one sentence>
Final Score: <1-5>
"""


# Score extraction

def extract_score(text):
    if not text:
        return None
    for pat in [r"Final\s*Score:\**\s*\**([1-5])(?!\d)", r"Score:\**\s*\**([1-5])(?!\d)"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    for pat in [r"score\s*(?:is|of)?\s*([1-5])(?!\d)", r"\b([1-5])\s*(?:/|out of)\s*5\b", r"(?<![\d/.])\b([1-5])\b\s*[.)]?\s*$"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            return int(m.group(1))
    return None


def extract_reasoning(text):
    m = re.search(r"Reasoning:\s*(.*?)(Final\s*Score:|$)", text or "", re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def split_harmony(raw):
    # gpt-oss emits <|channel|>...<|message|> blocks; Qwen does not. Otherwise strip
    # <|...|> tokens and split off a <think> block.
    final_blocks = re.findall(
        r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.DOTALL)
    analysis_blocks = re.findall(
        r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|channel\|>|$)", raw, re.DOTALL)
    final    = final_blocks[-1].strip()    if final_blocks    else None
    analysis = analysis_blocks[-1].strip() if analysis_blocks else None
    if final is None:
        # <think> content is the analysis channel; the rest is the final answer.
        think = re.findall(r"<think>(.*?)</think>", raw, re.DOTALL)
        if think and analysis is None:
            analysis = think[-1].strip()
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        final = re.sub(r"<\|[^>]*\|>", "", cleaned).strip()
    return final, analysis


# Normalisation helpers

def strip_symbolic_suffix(raw_id):
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in raw_id:
            return raw_id.split(sep)[0]
    return re.sub(r"_(?:combo_)?k\d+(?:_c\d+)?$", "", raw_id)


def build_term_mapping(orig_problem, sym_problem):
    ow = str(orig_problem).lower().split()
    sw = str(sym_problem).lower().split()
    mapping = {}
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, ow, sw).get_opcodes():
        if tag == "replace" and (i2 - i1) <= 4 and (j2 - j1) <= 4:
            mapping[" ".join(ow[i1:i2])] = " ".join(sw[j1:j2])
    return mapping


def apply_term_mapping(text, mapping):
    result = str(text).lower()
    for orig, sym in sorted(mapping.items(), key=lambda x: -len(x[0])):
        result = result.replace(orig, sym)
    return result


# CreativityBench recipient remapping
# CreativityBench symbolic variants rename the recipient object in the task and the
# AVAILABLE ITEMS list, but the gold still uses the old name. Pairing the two item
# lists by position gives {old -> new}, which is applied to the gold.

def _cb_item_names(problem_text):
    """Return the ordered AVAILABLE ITEMS names from a CreativityBench problem body."""
    names = []
    for line in str(problem_text).splitlines():
        m = re.match(r"\s*-\s*(.+?):\s", line)
        if m:
            names.append(m.group(1).strip())
    return names


def build_recipient_mapping(orig_problem, sym_problem):
    """Return {old_recipient: new_recipient} from the position-paired item lists."""
    on, sn = _cb_item_names(orig_problem), _cb_item_names(sym_problem)
    mapping = {}
    for a, b in zip(on, sn):
        if a and b and a.lower() != b.lower() and len(a.split()) <= 6 and len(b.split()) <= 6:
            mapping[a] = b
    return mapping


def apply_recipient_mapping(text, mapping):
    """Replace whole phrases case-insensitively, keeping the surrounding text."""
    result = str(text)
    for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
        result = re.sub(re.escape(old), new, result, flags=re.IGNORECASE)
    return result


def answer_for_eval(answer):
    try:
        parsed = json.loads(str(answer).strip())
        parts = []
        for key in ("used_tools", "solution_steps", "final_solution"):
            val = parsed.get(key, "")
            if isinstance(val, list):
                parts.extend(str(v) for v in val)
            elif val:
                parts.append(str(val))
        if parts:
            return " ".join(parts)
    except Exception:
        pass
    return str(answer)


def _find_problem_col(df, version="original"):
    # symbolic versions answered Problem_variant, so judge against that text
    if version in ("symbolic", "noop_symbolic") and "Problem_variant" in df.columns:
        return "Problem_variant"
    for col in PROBLEM_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


# Build items

def build_items(dataset, version, answer_df, max_sources=None):
    base        = base_dataset(dataset)
    is_mg_combo = base == "macgyver" and "base_ID" in answer_df.columns

    aid     = "base_ID" if is_mg_combo else ANSWER_ID_COL[base]
    var_col = "uid"     if is_mg_combo else None

    # version-aware gold column (Solution_variant for symbolic MacGyver)
    def _gold_col_for(df_columns):
        if version in ("symbolic", "noop_symbolic"):
            col = GOLD_SOLUTION_COL_SYMBOLIC[base]
            if col in df_columns:
                return col
            print(f"  [WARN] gold column '{col}' not found for {base}/{version}; "
                  f"falling back to '{GOLD_SOLUTION_COL[base]}'. Is this a v1 file?")
        return GOLD_SOLUTION_COL[base]

    gold_lookup = {}; gold_prob_lookup = {}
    if is_mg_combo and "Solution" in answer_df.columns:
        # combos carry their own gold per row; a base_ID lookup would collapse them, so
        # gold and problem are read from the row below.
        if "Problem" in answer_df.columns:
            gold_prob_lookup = dict(zip(answer_df[aid].astype(str),
                                        answer_df["Problem"].fillna("").astype(str)))
    else:
        gold_path     = resolve_gold(dataset, version)
        gold_df       = pd.read_excel(gold_path)
        gid           = GOLD_ID_COL[base]
        gsol          = _gold_col_for(gold_df.columns)
        gold_prob_col = _find_problem_col(gold_df, version)
        gold_lookup      = dict(zip(gold_df[gid].astype(str),
                                    gold_df[gsol].fillna("").astype(str)))
        gold_prob_lookup = (dict(zip(gold_df[gid].astype(str),
                                     gold_df[gold_prob_col].fillna("").astype(str)))
                            if gold_prob_col else {})

    ans_prob_col = _find_problem_col(answer_df, version)
    has_variant  = "variant_id" in answer_df.columns

    # per-row gold column inside the answer file (combos path)
    row_gold_col = _gold_col_for(answer_df.columns) if is_mg_combo else None

    items = []
    for _, row in answer_df.iterrows():
        raw_id    = str(row.get(aid, ""))
        lookup_id = strip_symbolic_suffix(raw_id) if base == "creativitybench" else raw_id

        answer = (answer_for_eval(str(row.get("model_answer", "") or ""))
                  if base == "creativitybench"
                  else str(row.get("model_answer", "") or "")).strip()

        if is_mg_combo:
            # gold comes from this row, not a base_ID lookup
            gold = str(row.get(row_gold_col, "") or "").strip()
            if not gold:
                gold = str(row.get("Solution", "")).strip()
        else:
            gold = gold_lookup.get(lookup_id, "").strip()

        problem = str(row.get(ans_prob_col, "")).strip() if ans_prob_col else ""
        if not problem:
            problem = gold_prob_lookup.get(lookup_id, "").strip()

        # MacGyver symbolic gold (Solution_variant) already matches Problem_variant.

        # CreativityBench: rename the old recipient in the gold so a correct answer is not
        # marked as using the wrong object.
        if base == "creativitybench" and version == "symbolic":
            orig_problem = gold_prob_lookup.get(lookup_id, "")
            if orig_problem and problem:
                recip_map = build_recipient_mapping(orig_problem, problem)
                if recip_map:
                    gold = apply_recipient_mapping(gold, recip_map)

        if not answer or not gold:
            continue

        row_key = (str(row.get("uid", raw_id))       if is_mg_combo  else
                   str(row.get("variant_id", raw_id)) if has_variant  else raw_id)

        items.append({"id": raw_id, "row_key": row_key, "source": lookup_id,
                      "problem": problem, "answer": answer, "gold": gold})

    if max_sources and version in ("symbolic", "noop_symbolic"):
        keep  = set(sorted({it["source"] for it in items})[:max_sources])
        items = [it for it in items if it["source"] in keep]

    try:
        gp = resolve_gold(dataset, version)
    except Exception:
        gp = Path("(carried in answer file)")
    return items, gp, ans_prob_col


# Discovery / model

def find_answer_files(dataset, version, model_filter, pattern="*.xlsx"):
    folder = OUTPUTS_ROOT / dataset / version
    if not folder.exists():
        print(f"  [WARN] folder not found: {folder}")
        return []
    files = list(folder.glob(pattern))
    if model_filter:
        files = [f for f in files if model_filter in f.name]
    return sorted(files)


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading judge model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"   # required for batched generation
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype="auto", device_map="auto", low_cpu_mem_usage=True)
    model.config.pad_token_id      = tokenizer.pad_token_id
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    print("Model loaded.")
    return model, tokenizer


def render_prompt(tokenizer, user_prompt, thinking=False):
    # `thinking` is a bool. Qwen3 reads `enable_thinking`; if a template does
    # not accept it (e.g. gpt-oss), a plain render is used.
    messages = [
        {"role": "system",
         "content": "You are a careful evaluator. Think briefly, then output a single line 'Final Score: <1-5>'."},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False,
            enable_thinking=thinking)
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False)


# Batched judge

def judge_batch(model, tokenizer, prompts: list[str], args):
    """Score a batch of prompts in one generate call; return (score, reasoning, final_text, raw_text) tuples."""
    import torch

    chat_texts = [render_prompt(tokenizer, p, args.thinking) for p in prompts]

    inputs = tokenizer(
        chat_texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    input_ids      = inputs["input_ids"].to(model.device)
    attention_mask = inputs["attention_mask"].to(model.device)

    with torch.no_grad():
        out = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,  # deterministic judge
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # with left padding, generated tokens start at the padded width for every row
    in_len = input_ids.shape[1]

    results = []
    for i in range(len(prompts)):
        new_ids   = out[i][in_len:]
        raw       = tokenizer.decode(new_ids, skip_special_tokens=False)
        final, analysis = split_harmony(raw)
        score     = extract_score(final) or extract_score(raw)
        reasoning = extract_reasoning(final) or analysis
        results.append((score, reasoning, final, raw))
    return results


def _trunc(t, n):
    t = t or ""
    return t[:n] + "…" if len(t) > n else t


# Main

def run(args):
    model = tokenizer = None
    if not args.dry_run:
        model, tokenizer = load_model(args)

    for dataset in args.datasets:
        base = base_dataset(dataset)
        if base not in RUBRICS_BY_DATASET:
            print(f"  [SKIP] unknown dataset '{dataset}' (base '{base}')"); continue
        all_rubrics = RUBRICS_BY_DATASET[base]
        rubrics = ({m: all_rubrics[m] for m in args.rubrics if m in all_rubrics}
                   if args.rubrics else all_rubrics)
        if not rubrics:
            print(f"  [SKIP] none of --rubrics {args.rubrics} apply to {base}"); continue

        for version in args.versions:
            print(f"\n{'='*60}\n  {dataset.upper()} / {version.upper()}\n{'='*60}")
            answer_files = find_answer_files(dataset, version, args.model_filter, args.file_glob)
            if not answer_files:
                print(f"  No answer files matching '{args.file_glob}' - skipping."); continue
            print(f"  files matched: {', '.join(f.name for f in answer_files)}")

            try:
                probe = pd.read_excel(answer_files[0])
                probe = probe[probe["generation_status"].astype(str).str.strip() == "success"].copy()
                _it, gold_path, prob_col = build_items(dataset, version, probe, args.max_sources)
                print(f"  base        : {base}")
                print(f"  gold file   : {gold_path}")
                print(f"  problem col : {prob_col or '(none)'}")
                print(f"  rubrics     : {', '.join(rubrics)}")
                print(f"  batch size  : {args.batch_size}")
                print(f"  thinking    : {args.thinking}")
                if args.max_sources and version == "symbolic":
                    print(f"  max-sources : {args.max_sources} (symbolic side)")
            except FileNotFoundError as e:
                print(f"  [ERROR] {e}"); continue

            out_dir = OUTPUTS_ROOT / dataset / version / "GPTOSS_JUDGE"
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)

            for xlsx_path in answer_files:
                print(f"\n  File: {xlsx_path.name}")
                detail_path = out_dir / f"GPTOSS_DETAIL_{xlsx_path.stem}.json"
                if args.resume and not args.dry_run and detail_path.exists():
                    print(f"  [RESUME] already scored - skipping."); continue

                df = pd.read_excel(xlsx_path)
                df = df[df["generation_status"].astype(str).str.strip() == "success"].copy()
                id_check = "base_ID" if "base_ID" in df.columns else ANSWER_ID_COL[base]
                if id_check not in df.columns:
                    print(f"  [SKIP] no id column (tried '{id_check}')"); continue
                if args.debug:
                    df = df.head(args.debug_n)
                    print(f"  DEBUG: first {args.debug_n} rows")

                items, _, _ = build_items(dataset, version, df, args.max_sources)
                print(f"  scoreable items : {len(items)}")
                print(f"  total judge calls: {len(items) * len(rubrics)}  "
                      f"({len(items)} items x {len(rubrics)} rubrics, "
                      f"batch_size={args.batch_size})")

                if args.dry_run:
                    if items:
                        mname, rubric = next(iter(rubrics.items()))
                        sample = build_judge_prompt(
                            base, mname, rubric,
                            _trunc(items[0]["problem"], args.cap_q),
                            _trunc(items[0]["answer"],  args.cap_a),
                            _trunc(items[0]["gold"],    args.cap_g))
                        print("  -- sample prompt (first item) -----------------")
                        print("\n".join("    " + ln for ln in sample.splitlines()))
                    continue

                detailed_rows = []
                agg = {m: [] for m in rubrics}

                from tqdm import tqdm

                # batched scoring loop
                rubric_results: dict[str, list] = {m: [None] * len(items) for m in rubrics}

                for mname, rubric in rubrics.items():
                    print(f"\n  Judging rubric: {mname}  ({len(items)} items, "
                          f"batch_size={args.batch_size})")
                    prompts_all = [
                        build_judge_prompt(
                            base, mname, rubric,
                            _trunc(it["problem"], args.cap_q),
                            _trunc(it["answer"],  args.cap_a),
                            _trunc(it["gold"],    args.cap_g),
                        )
                        for it in items
                    ]
                    for start in tqdm(range(0, len(prompts_all), args.batch_size),
                                      desc=f"  {mname}"):
                        batch_prompts = prompts_all[start:start + args.batch_size]
                        batch_results = judge_batch(model, tokenizer, batch_prompts, args)
                        for j, res in enumerate(batch_results):
                            rubric_results[mname][start + j] = res

                # assemble per-item records
                for i, item in enumerate(items):
                    rec = {
                        "id":           item["id"],
                        "row_key":      item["row_key"],
                        "source":       item["source"],
                        "answer":       item["answer"],
                        "gold_solution": item["gold"],
                    }
                    per_scores = []
                    for mname in rubrics:
                        score, reasoning, final, raw = rubric_results[mname][i]
                        rec[f"{mname}_score"]     = score
                        rec[f"{mname}_reasoning"] = reasoning
                        if score is not None:
                            agg[mname].append(score)
                            per_scores.append(score)
                        if args.debug:
                            print(f"\n    [{item['row_key']}] {mname}: {score}  {reasoning}")
                    rec["overall_mean"] = (round(float(np.mean(per_scores)), 3)
                                           if per_scores else None)
                    detailed_rows.append(rec)

                if not detailed_rows:
                    print("  No rows scored."); continue

                # write scores back into the answer xlsx
                full = pd.read_excel(xlsx_path)
                key_col = ("uid"        if "uid"        in full.columns else
                           "variant_id" if "variant_id" in full.columns else
                           (ANSWER_ID_COL[base] if ANSWER_ID_COL[base] in full.columns
                            else full.columns[0]))
                by_key = {r["row_key"]: r for r in detailed_rows}
                keys   = full[key_col].astype(str)
                full["judge_overall"] = keys.map(
                    lambda k: by_key.get(k, {}).get("overall_mean"))
                full["score"] = full["judge_overall"].map(
                    lambda v: (v - 1) / 4 if pd.notna(v) else np.nan)
                for mname in rubrics:
                    full[f"{mname}_score"] = keys.map(
                        lambda k: by_key.get(k, {}).get(f"{mname}_score"))
                full.to_excel(xlsx_path, index=False)
                n_scored = full["score"].notna().sum()
                print(f"\n  wrote 'score' (0..1) to {n_scored} rows of {xlsx_path.name}")

                with open(detail_path, "w") as f:
                    json.dump(detailed_rows, f, indent=2)
                print(f"  Detail saved: {detail_path.name}")

                summary = {"file": xlsx_path.name, "dataset": dataset,
                           "version": version, "model": args.model_name,
                           "batch_size": args.batch_size}
                print(f"\n  {'Metric':<22} {'Mean':>6} {'Std':>6} {'N':>5}\n  {'-'*41}")
                for mname, scores in agg.items():
                    if scores:
                        arr = np.array(scores, float)
                        summary[f"{mname}_mean"] = round(float(arr.mean()), 3)
                        summary[f"{mname}_std"]  = round(float(arr.std()),  3)
                        summary[f"{mname}_n"]    = len(scores)
                        print(f"  {mname:<22} {arr.mean():>6.3f} {arr.std():>6.3f} {len(scores):>5}")
                overall = [r["overall_mean"] for r in detailed_rows if r["overall_mean"] is not None]
                if overall:
                    summary["overall_mean"] = round(float(np.mean(overall)), 3)
                    print(f"  {'OVERALL':<22} {np.mean(overall):>6.3f} {'':>6} {len(overall):>5}")
                pd.DataFrame([summary]).to_csv(
                    out_dir / f"GPTOSS_SUMMARY_{xlsx_path.stem}.csv", index=False)

    print("\nDone." if not args.dry_run else "\nDry run complete - no model was loaded.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="+", default=["creativitybench"])
    p.add_argument("--version", nargs="+", default=["original", "symbolic"],
                   choices=["original", "symbolic"])
    p.add_argument("--rubrics", nargs="+", default=None)
    p.add_argument("--max-sources", type=int, default=None)
    p.add_argument("--model-filter", default="")
    p.add_argument("--file-glob", default="*_answers.xlsx")
    p.add_argument("--model-name", default="openai/gpt-oss-120b",
                   help="Hugging Face judge model (default: openai/gpt-oss-120b).")
    # accepted on the command line and not used by any code path
    p.add_argument("--reasoning-effort", default="medium",
                   choices=["low", "medium", "high"],
                   help="Accepted but ignored: it is not passed to the chat template "
                        "or to generate(), so gpt-oss uses its template's default "
                        "reasoning effort.")
    p.add_argument("--thinking", dest="thinking", action="store_true",
                   help="Qwen3 thinking mode ON (needs a much larger --max-new-tokens).")
    p.add_argument("--no-thinking", dest="thinking", action="store_false",
                   help="Qwen3 thinking mode OFF (default; fast, deterministic).")
    p.set_defaults(thinking=False)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--cap-q", type=int, default=600,
                   help="Characters of the problem text kept in the prompt (default: 600).")
    p.add_argument("--cap-a", type=int, default=1500,
                   help="Characters of the model answer kept in the prompt (default: 1500).")
    p.add_argument("--cap-g", type=int, default=1500,
                   help="Characters of the gold solution kept in the prompt (default: 1500).")
    p.add_argument("--batch-size", type=int, default=16,
                   help="Number of items to judge in parallel per GPU call (default: 16).")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--debug", action="store_true")
    p.add_argument("--debug-n", type=int, default=5)
    args = p.parse_args()
    args.datasets = args.dataset
    args.versions  = args.version
    return args


if __name__ == "__main__":
    run(parse_args())