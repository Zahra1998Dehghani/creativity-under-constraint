#!/usr/bin/env python3
"""
LLM-as-judge over an OpenAI-compatible API gateway, with the same rubrics and item
construction as gptoss_judge.py.

Usage:
    python -u inference/api_judge.py --dataset macgyver_combo_k0 --version original
    python -u inference/api_judge.py --dataset macgyver_combo_k1 macgyver_combo_k2 \\
                           macgyver_combo_k3 macgyver_combo_k4 --version symbolic
    python -u inference/api_judge.py --dataset creativitybench_combo_k1 --version symbolic
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from tqdm import tqdm

try:
    from openai import OpenAI
except ImportError:
    sys.exit("openai package not found. pip install 'openai>=1.0.0'")


# Paths

# Project root is the src folder (this file lives in src/inference/); BENCH_ROOT overrides it.
PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))


def _bench_root() -> Path:
    return PROJECT_ROOT


BENCH = PROJECT_ROOT

GOLD_ROOTS = [PROJECT_ROOT]

DEFAULT_BASE_URL = os.environ.get("LLMAPI_BASE_URL", "")

GOLD_REL = {
    "macgyver": {
        "original": "MacGyver-Symbolic/data/problem_solution_pair.xlsx",
        "symbolic": "MacGyver-Symbolic/out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered.xlsx",
    },
    "creativitybench": {
        "original": "CreativityBench-Symbolic/creativitybench/CreativityBench.xlsx",
        "symbolic": "CreativityBench-Symbolic/creativitybench/CreativityBench.xlsx",
    },
}

GOLD_ID_COL   = {"macgyver": "ID", "creativitybench": "task_id"}
ANSWER_ID_COL = {"macgyver": "ID", "creativitybench": "task_id"}

# per-row gold columns in the answer file, in priority order
ROW_GOLD_COLS = {
    ("macgyver", "original"):        ["Solution"],
    # symbolic rows use the rewritten gold, which names the substituted objects
    ("macgyver", "symbolic"):        ["Solution_variant", "Solution"],
    ("creativitybench", "original"): ["solution", "Solution"],
    ("creativitybench", "symbolic"): ["solution", "Solution"],
}
# gold-file column for the id lookup, used only when the answer file has no
# ROW_GOLD_COLS (CreativityBench combination files, MacGyver files without `Solution`)
GOLD_FILE_COL = {
    ("macgyver", "original"):        "Solution",
    ("macgyver", "symbolic"):        "Solution_variant",
    ("creativitybench", "original"): "solution",
    ("creativitybench", "symbolic"): "solution",
}

PROBLEM_COL_CANDIDATES = ("Problem", "problem", "Problem_variant", "task_description",
                          "description", "scenario", "walkthrough", "environment",
                          "game", "room", "context")


def base_dataset(name: str) -> str:
    return re.sub(r"_(?:combo_)?k\d+$", "", name)


def resolve_gold(dataset: str, version: str) -> Path:
    base = base_dataset(dataset)
    rel = GOLD_REL[base]["symbolic" if version.endswith("symbolic") else "original"]
    for root in GOLD_ROOTS:
        p = root / rel
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Gold file for {base}/{version} not found ('{rel}') under: "
        + ", ".join(str(r) for r in GOLD_ROOTS))


# Rubrics (same text as gptoss_judge.py)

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

JUDGE_SYSTEM = ("You are a careful evaluator. Think briefly, then output a single "
                "line 'Final Score: <1-5>'.")
JUDGE_SYSTEM_COMBINED = ("You are a careful evaluator. Score each rubric independently "
                         "and reply with ONLY a JSON object. No prose, no code fences.")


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


def build_combined_prompt(base, rubrics, problem, model_answer, gold_solution):
    blocks = "\n".join(f"### Rubric: {n}\n{r}" for n, r in rubrics.items())
    schema = ",\n  ".join(f'"{n}": {{"reasoning": "<one sentence>", "score": <1-5>}}'
                          for n in rubrics)
    return f"""Evaluate the following {TASK_NOUN[base]} against EVERY rubric below.

{blocks}

### Problem
{problem}

### Gold Solution
{gold_solution}

### Model Answer
{model_answer}

Reply with ONLY this JSON object:
{{
  {schema}
}}
"""


# Parsing

def split_harmony(raw: str):
    """Split gpt-oss <|channel|>analysis / final blocks; plain models have none."""
    final_blocks = re.findall(
        r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.DOTALL)
    analysis_blocks = re.findall(
        r"<\|channel\|>analysis<\|message\|>(.*?)(?:<\|end\|>|<\|channel\|>|$)", raw, re.DOTALL)
    final    = final_blocks[-1].strip()    if final_blocks    else None
    analysis = analysis_blocks[-1].strip() if analysis_blocks else None
    if final is None:
        think = re.findall(r"<think>(.*?)</think>", raw, re.DOTALL)
        if think and analysis is None:
            analysis = think[-1].strip()
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        final = re.sub(r"<\|[^>]*\|>", "", cleaned).strip()
    return final, analysis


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
    m = re.search(r"Reasoning:\s*(.*?)(Final\s*Score:|$)", text or "",
                  re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def parse_combined(text, rubric_names):
    """Return {name: (score, reasoning)} from a JSON reply, allowing code fences."""
    t = (text or "").strip()
    if t.startswith("```"):
        parts = t.split("```")
        if len(parts) >= 2:
            t = parts[1]
            if t.startswith("json"):
                t = t[4:]
    m = re.search(r"\{.*\}", t, re.DOTALL)
    if not m:
        return {n: (None, None) for n in rubric_names}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {n: (None, None) for n in rubric_names}
    out = {}
    for n in rubric_names:
        v = obj.get(n) or {}
        if isinstance(v, dict):
            s = v.get("score")
            r = v.get("reasoning")
        else:
            s, r = v, None
        try:
            s = int(s)
            if not 1 <= s <= 5:
                s = None
        except Exception:
            s = None
        out[n] = (s, r)
    return out


# CreativityBench recipient remapping (as in gptoss_judge.py)

def _cb_item_names(problem_text):
    names = []
    for line in str(problem_text).splitlines():
        m = re.match(r"\s*-\s*(.+?):\s", line)
        if m:
            names.append(m.group(1).strip())
    return names


def build_recipient_mapping(orig_problem, sym_problem):
    on, sn = _cb_item_names(orig_problem), _cb_item_names(sym_problem)
    mapping = {}
    for a, b in zip(on, sn):
        if a and b and a.lower() != b.lower() and len(a.split()) <= 6 and len(b.split()) <= 6:
            mapping[a] = b
    return mapping


def apply_recipient_mapping(text, mapping):
    result = str(text)
    for old, new in sorted(mapping.items(), key=lambda x: -len(x[0])):
        result = re.sub(re.escape(old), new, result, flags=re.IGNORECASE)
    return result


def strip_symbolic_suffix(raw_id):
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in raw_id:
            return raw_id.split(sep)[0]
    return re.sub(r"_(?:combo_)?k\d+(?:_c\d+)?$", "", raw_id)


def answer_for_eval(answer):
    """Flatten a CreativityBench JSON answer to the parts worth judging."""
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
    if version.endswith("symbolic") and "Problem_variant" in df.columns:
        return "Problem_variant"
    for col in PROBLEM_COL_CANDIDATES:
        if col in df.columns:
            return col
    return None


# Item construction

def build_items(dataset, version, answer_df):
    base = base_dataset(dataset)
    aid = "base_ID" if "base_ID" in answer_df.columns else ANSWER_ID_COL[base]

    row_gold_cols = [c for c in ROW_GOLD_COLS.get((base, version), [])
                     if c in answer_df.columns]

    gold_lookup: Dict[str, str] = {}
    gold_prob_lookup: Dict[str, str] = {}
    gold_path: Any = "(per-row, from the answer file)"
    if not row_gold_cols:
        gold_path = resolve_gold(dataset, version)
        gdf = pd.read_excel(gold_path)
        gid = GOLD_ID_COL[base]
        gcol = GOLD_FILE_COL[(base, version)]
        if gcol not in gdf.columns:
            gcol = GOLD_FILE_COL[(base, "original")]
        gold_lookup = dict(zip(gdf[gid].astype(str), gdf[gcol].fillna("").astype(str)))
        gpc = _find_problem_col(gdf, "original")
        if gpc:
            gold_prob_lookup = dict(zip(gdf[gid].astype(str),
                                        gdf[gpc].fillna("").astype(str)))
    elif base == "creativitybench" and version.endswith("symbolic"):
        # the original problem text is needed for the recipient mapping
        try:
            gdf = pd.read_excel(resolve_gold(dataset, "original"))
            gpc = _find_problem_col(gdf, "original")
            if gpc:
                gold_prob_lookup = dict(zip(gdf[GOLD_ID_COL[base]].astype(str),
                                            gdf[gpc].fillna("").astype(str)))
        except Exception:
            pass

    ans_prob_col = _find_problem_col(answer_df, version)

    items = []
    for _, row in answer_df.iterrows():
        raw_id = str(row.get(aid, ""))
        lookup_id = strip_symbolic_suffix(raw_id) if base == "creativitybench" else raw_id

        answer = (answer_for_eval(str(row.get("model_answer", "") or ""))
                  if base == "creativitybench"
                  else str(row.get("model_answer", "") or "")).strip()

        gold = ""
        for c in row_gold_cols:
            gold = str(row.get(c, "") or "").strip()
            if gold:
                break
        if not gold:
            gold = gold_lookup.get(lookup_id, "").strip()

        problem = str(row.get(ans_prob_col, "")).strip() if ans_prob_col else ""
        if not problem:
            problem = gold_prob_lookup.get(lookup_id, "").strip()

        if base == "creativitybench" and version.endswith("symbolic"):
            orig_problem = gold_prob_lookup.get(lookup_id, "")
            if orig_problem and problem:
                rmap = build_recipient_mapping(orig_problem, problem)
                if rmap:
                    gold = apply_recipient_mapping(gold, rmap)

        if not answer or not gold:
            continue

        row_key = str(row.get("uid", row.get("variant_id", raw_id)))
        items.append({"id": raw_id, "row_key": row_key, "source": lookup_id,
                      "problem": problem, "answer": answer, "gold": gold})

    return items, gold_path, ans_prob_col


# Gateway client

_tls = threading.local()


def get_client(args) -> OpenAI:
    if not hasattr(_tls, "client"):
        key = os.environ.get(args.api_key_env)
        if not key:
            sys.exit(f"${args.api_key_env} is not set. export {args.api_key_env}='...'")
        _tls.client = OpenAI(base_url=args.base_url, api_key=key,
                             timeout=args.timeout, max_retries=0)
    return _tls.client


def call_judge(args, system: str, prompt: str) -> str:
    """Make one gateway call with backoff and return the raw text ('' on failure)."""
    client = get_client(args)
    body: Dict[str, Any] = {
        "model": args.model_name,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": args.max_output_tokens,
    }
    if args.reasoning_effort not in (None, "", "none"):
        body["extra_body"] = {"reasoning_effort": args.reasoning_effort}

    last = None
    for attempt in range(args.retry_attempts):
        try:
            r = client.chat.completions.create(**body)
            return (r.choices[0].message.content or "")
        except Exception as exc:
            last = exc
            msg = str(exc)
            # gateway rejected an unsupported parameter: drop it and retry
            if "reasoning_effort" in msg and "extra_body" in body:
                body.pop("extra_body")
                continue
            if "max_tokens" in msg and "max_completion_tokens" not in body:
                body["max_completion_tokens"] = body.pop("max_tokens")
                continue
            time.sleep(args.retry_base_delay * (2 ** attempt))
    print(f"\n  [judge error] {type(last).__name__}: {str(last)[:160]}")
    return ""


def _trunc(t, n):
    t = t or ""
    return t[:n] + "…" if len(t) > n else t


# Scoring one file

def score_file(xlsx_path: Path, dataset: str, version: str, rubrics: dict, args):
    base = base_dataset(dataset)
    full = pd.read_excel(xlsx_path)
    df = full[full["generation_status"].astype(str).str.strip() == "success"].copy()
    if args.limit:
        df = df.head(args.limit)

    items, gold_path, prob_col = build_items(dataset, version, df)
    print(f"    gold        : {gold_path}")
    print(f"    problem col : {prob_col or '(none)'}")
    print(f"    items       : {len(items)}")
    if not items:
        print("    nothing scoreable - skipping.")
        return None

    # item-level resume from the scores already in the sheet
    key_col = ("uid" if "uid" in full.columns else
               "variant_id" if "variant_id" in full.columns else
               (ANSWER_ID_COL[base] if ANSWER_ID_COL[base] in full.columns
                else ("base_ID" if "base_ID" in full.columns else full.columns[0])))
    existing: Dict[str, Dict[str, Any]] = {}
    if args.resume:
        for m in rubrics:
            col = f"{m}_score"
            if col in full.columns:
                for k, v in zip(full[key_col].astype(str), full[col]):
                    if pd.notna(v):
                        existing.setdefault(k, {})[m] = int(v)

    results: Dict[str, Dict[str, Any]] = {
        it["row_key"]: {"item": it, "scores": {}, "reasons": {}} for it in items}
    for rk, done in existing.items():
        if rk in results:
            results[rk]["scores"].update(done)

    # build the work list
    jobs = []
    if args.combined:
        for it in items:
            if all(m in results[it["row_key"]]["scores"] for m in rubrics):
                continue
            jobs.append((it, None))
    else:
        for it in items:
            for m in rubrics:
                if m in results[it["row_key"]]["scores"]:
                    continue
                jobs.append((it, m))

    print(f"    calls       : {len(jobs)}"
          f"{'  (combined: all rubrics per call)' if args.combined else ''}"
          f"{'  [resumed]' if existing else ''}")
    if args.dry_run:
        if jobs:
            it, m = jobs[0]
            p = (build_combined_prompt(base, rubrics, _trunc(it['problem'], args.cap_q),
                                       _trunc(it['answer'], args.cap_a), _trunc(it['gold'], args.cap_g))
                 if args.combined else
                 build_judge_prompt(base, m, rubrics[m], _trunc(it['problem'], args.cap_q),
                                    _trunc(it['answer'], args.cap_a), _trunc(it['gold'], args.cap_g)))
            print("    -- sample prompt " + "-" * 40)
            print("\n".join("      " + l for l in p.splitlines()[:40]))
        return None

    def work(job):
        it, m = job
        if args.combined:
            prompt = build_combined_prompt(
                base, rubrics, _trunc(it["problem"], args.cap_q),
                _trunc(it["answer"], args.cap_a), _trunc(it["gold"], args.cap_g))
            raw = call_judge(args, JUDGE_SYSTEM_COMBINED, prompt)
            final, _ = split_harmony(raw)
            return it["row_key"], parse_combined(final, list(rubrics))
        prompt = build_judge_prompt(
            base, m, rubrics[m], _trunc(it["problem"], args.cap_q),
            _trunc(it["answer"], args.cap_a), _trunc(it["gold"], args.cap_g))
        raw = call_judge(args, JUDGE_SYSTEM, prompt)
        final, analysis = split_harmony(raw)
        score = extract_score(final) or extract_score(raw)
        reason = extract_reasoning(final) or analysis
        return it["row_key"], {m: (score, reason)}

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(work, j) for j in jobs]
        for f in tqdm(as_completed(futs), total=len(futs), desc="    judging"):
            try:
                rk, per = f.result()
            except Exception as exc:
                print(f"\n    [worker error] {exc}")
                continue
            for m, (s, r) in per.items():
                if s is not None:
                    results[rk]["scores"][m] = s
                if r:
                    results[rk]["reasons"][m] = r

    # assemble and write back
    detail, agg = [], {m: [] for m in rubrics}
    for rk, rec in results.items():
        it = rec["item"]
        per = [rec["scores"][m] for m in rubrics if m in rec["scores"]]
        row = {"id": it["id"], "row_key": rk, "source": it["source"],
               "answer": it["answer"], "gold_solution": it["gold"]}
        for m in rubrics:
            row[f"{m}_score"] = rec["scores"].get(m)
            row[f"{m}_reasoning"] = rec["reasons"].get(m)
            if m in rec["scores"]:
                agg[m].append(rec["scores"][m])
        row["overall_mean"] = round(float(np.mean(per)), 3) if per else None
        detail.append(row)

    by_key = {r["row_key"]: r for r in detail}
    keys = full[key_col].astype(str)
    full["judge_overall"] = keys.map(lambda k: by_key.get(k, {}).get("overall_mean"))
    full["score"] = full["judge_overall"].map(lambda v: (v - 1) / 4 if pd.notna(v) else np.nan)
    for m in rubrics:
        full[f"{m}_score"] = keys.map(lambda k: by_key.get(k, {}).get(f"{m}_score"))
    full.to_excel(xlsx_path, index=False)
    print(f"    wrote 'score' (0..1) to {int(full['score'].notna().sum())} rows")

    out_dir = xlsx_path.parent / args.judge_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"JUDGE_DETAIL_{xlsx_path.stem}.json").write_text(
        json.dumps(detail, indent=2), encoding="utf-8")

    summary = {"file": xlsx_path.name, "dataset": dataset, "version": version,
               "judge_model": args.model_name, "mode": "combined" if args.combined else "per_rubric"}
    print(f"\n    {'Metric':<22} {'Mean':>6} {'Std':>6} {'N':>6}")
    print("    " + "-" * 42)
    for m, s in agg.items():
        if s:
            a = np.array(s, float)
            summary[f"{m}_mean"] = round(float(a.mean()), 3)
            summary[f"{m}_std"] = round(float(a.std()), 3)
            summary[f"{m}_n"] = len(s)
            print(f"    {m:<22} {a.mean():>6.3f} {a.std():>6.3f} {len(s):>6}")
    ov = [r["overall_mean"] for r in detail if r["overall_mean"] is not None]
    if ov:
        summary["overall_mean"] = round(float(np.mean(ov)), 3)
        print(f"    {'OVERALL':<22} {np.mean(ov):>6.3f} {'':>6} {len(ov):>6}")
    pd.DataFrame([summary]).to_csv(out_dir / f"JUDGE_SUMMARY_{xlsx_path.stem}.csv", index=False)
    return summary


# Main

def run(args):
    all_sum = []
    for dataset in args.datasets:
        base = base_dataset(dataset)
        if base not in RUBRICS_BY_DATASET:
            print(f"[SKIP] unknown dataset '{dataset}' (base '{base}')")
            continue
        all_r = RUBRICS_BY_DATASET[base]
        rubrics = ({m: all_r[m] for m in args.rubrics if m in all_r}
                   if args.rubrics else all_r)
        if not rubrics:
            print(f"[SKIP] no rubrics of {args.rubrics} apply to {base}")
            continue

        for version in args.versions:
            folder = args.outputs_root / dataset / version
            print(f"\n{'='*70}\n  {dataset} / {version}   rubrics={list(rubrics)}\n{'='*70}")
            if not folder.exists():
                print(f"  folder not found: {folder}")
                continue
            files = sorted(folder.glob(args.file_glob))
            if args.model_filter:
                files = [f for f in files if args.model_filter in f.name]
            if not files:
                print(f"  no files matching '{args.file_glob}'")
                continue
            for f in files:
                print(f"\n  File: {f.name}")
                if args.skip_scored and not args.resume:
                    d = pd.read_excel(f, nrows=1)
                    if "score" in d.columns:
                        print("    already has a 'score' column - skipping "
                              "(use --resume to top up, or drop --skip-scored)")
                        continue
                s = score_file(f, dataset, version, rubrics, args)
                if s:
                    all_sum.append(s)

    if all_sum:
        out = args.outputs_root / "JUDGE_SUMMARY_ALL.csv"
        pd.DataFrame(all_sum).to_csv(out, index=False)
        print(f"\ncombined summary -> {out}")
    print("\nDone." if not args.dry_run else "\nDry run complete - no calls made.")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", nargs="+", required=True,
                   help="e.g. macgyver_combo_k0 macgyver_combo_k1 ...")
    p.add_argument("--version", nargs="+", default=["symbolic"],
                   choices=["original", "symbolic", "noop_original", "noop_symbolic"])
    p.add_argument("--outputs-root", type=Path, default=Path("outputs"))
    p.add_argument("--file-glob", default="*_answers.xlsx")
    p.add_argument("--model-filter", default="",
                   help="only score answer files whose name contains this")
    p.add_argument("--rubrics", nargs="+", default=None)
    p.add_argument("--judge-dir", default="API_JUDGE")

    # gateway
    p.add_argument("--model-name", default="gpt-oss-120b")
    p.add_argument("--base-url", default=DEFAULT_BASE_URL,
                   help="OpenAI-compatible endpoint (default: $LLMAPI_BASE_URL)")
    p.add_argument("--api-key-env", default="LLMAPI_KEY")
    p.add_argument("--reasoning-effort", default="low",
                   choices=["none", "low", "medium", "high"])
    p.add_argument("--max-output-tokens", type=int, default=512)
    p.add_argument("--cap-q", type=int, default=12000)
    p.add_argument("--cap-a", type=int, default=6000)
    p.add_argument("--cap-g", type=int, default=6000)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--retry-attempts", type=int, default=5)
    p.add_argument("--retry-base-delay", type=float, default=2.0)

    p.add_argument("--combined", dest="combined", action="store_true",
                   help="one call per item for ALL rubrics (3x fewer calls).")
    p.add_argument("--per-rubric", dest="combined", action="store_false",
                   help="one call per (item, rubric), as in gptoss_judge.py (default).")
    p.set_defaults(combined=False)

    p.add_argument("--resume", action="store_true",
                   help="skip (row, rubric) pairs that already have a score.")
    p.add_argument("--skip-scored", action="store_true",
                   help="skip any file that already has a 'score' column.")
    p.add_argument("--limit", type=int, default=0, help="only first N rows (testing)")
    p.add_argument("--dry-run", action="store_true")

    a = p.parse_args()
    if not a.base_url and not a.dry_run:
        p.error("set LLMAPI_BASE_URL or pass --base-url")
    a.datasets = a.dataset
    a.versions = a.version
    return a


if __name__ == "__main__":
    run(parse_args())