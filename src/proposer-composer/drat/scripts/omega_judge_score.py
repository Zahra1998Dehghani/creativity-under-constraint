#!/usr/bin/env python3
"""Score creativitybench / macgyver responses with a local LLM judge.

Each response gets three 1-5 rubric scores, averaged and rescaled to 0-1;
writes per_rep and per_item sheets like omega_score.py.

Usage:
    BENCH=macgyver python drat/scripts/omega_judge_score.py \\
        --responses drat/outputs/macgyver/syn/<cond>.xlsx --out drat/outputs/macgyver/final/<cond>.xlsx
"""
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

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
    "macgyver": {"tool_use": MG_RUBRIC_TOOL_USE,
                 "step_quality": MG_RUBRIC_STEP_QUALITY,
                 "goal_achievement": MG_RUBRIC_GOAL_ACHIEVEMENT},
    "creativitybench": {"tool_selection": CB_RUBRIC_TOOL_SELECTION,
                        "method_quality": CB_RUBRIC_METHOD_QUALITY,
                        "constraint_respect": CB_RUBRIC_CONSTRAINT_RESPECT},
}
TASK_NOUN = {"macgyver": "MacGyver-style improvised solution",
             "creativitybench": "creative tool-use answer"}
COMPONENTS = ["correct", "correct_loose", "has_boxed",
              "ok_length", "ok_char", "ok_char_literal", "ok_method",
              "ok_constraints", "strict_success", "strict_success_literal"]
CB_ORDER = ["prepare_recipient", "prepare_use_condition",
            "prepare_environment_condition", "apply_affordance"]
NOTE_RE = re.compile(r"\s*\((?:Note|NOTE|note):[^()]*\)")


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


def split_harmony(raw):
    final_blocks = re.findall(
        r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.DOTALL)
    final = final_blocks[-1].strip() if final_blocks else None
    if final is None:
        cleaned = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)
        final = re.sub(r"<\|[^>]*\|>", "", cleaned).strip()
    return final


def render_gold(bench, answer):
    """Render the gold solution as plain text, dropping '(Note: ...)' grader hints."""
    s = str(answer)
    if bench == "creativitybench":
        try:
            d = json.loads(s)
        except Exception:
            return NOTE_RE.sub("", s).strip()
        parts = []
        for k in CB_ORDER:
            v = str(d.get(k, "")).strip()
            if v.strip(".").lower() in ("", "na", "n/a", "none", "nan"):
                continue
            parts.append(f"{k.replace('_', ' ').title()}: {NOTE_RE.sub('', v).strip()}")
        return "\n".join(parts)
    return s.replace("<br>", "\n").strip()


def _trunc(t, n):
    t = t or ""
    return t[:n] + "…" if len(t) > n else t


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--thinking", action="store_true",
                    help="enable_thinking=True in the chat template of hybrid "
                         "models (needs a far larger token cap)")
    ap.add_argument("--cap-q", type=int, default=600,
                    help="characters of the question shown to the judge")
    ap.add_argument("--cap-a", type=int, default=1500,
                    help="characters of the response shown to the judge")
    ap.add_argument("--cap-g", type=int, default=1500,
                    help="characters of the gold solution shown to the judge")
    ap.add_argument("--max-reps", type=int, default=0,
                    help="judge only reps 0..N-1 (0 = every rep present)")
    ap.add_argument("--expect-items", type=int, default=oc.N_ITEMS_EXPECTED)
    ap.add_argument("--allow-partial", action="store_true")
    return ap


def main():
    args = build_parser().parse_args()

    if oc.SCORER != "judge":
        raise SystemExit(f"BENCH={oc.BENCH} uses the deterministic scorer; "
                         f"use omega_score.py instead")
    base = oc.BENCH
    rubrics = RUBRICS_BY_DATASET[base]

    resp = pd.read_excel(args.responses)
    for c in ("id", "variant", "rep", "response"):
        if c not in resp.columns:
            raise KeyError(f"{args.responses}: missing column {c!r}")
    resp["id"] = resp["id"].astype(str)
    resp["response"] = resp["response"].fillna("").astype(str)
    tags = set(resp["variant"].astype(str))
    if len(tags) != 1:
        raise ValueError(f"{args.responses}: mixed variants {tags}")
    tag = tags.pop()

    items = oc.load_variant(tag, args.omega_dir).copy()
    items["id"] = items["id"].astype(str)
    items = items.set_index("id")
    missing = set(resp["id"]) - set(items.index)
    if missing:
        raise ValueError(f"{args.responses}: {len(missing)} ids not in "
                         f"{oc.FILES[tag]}, e.g. {sorted(missing)[:3]}")
    if args.allow_partial:
        print(f"[judge] !! --allow-partial: {len(set(resp['id']))}/{len(items)} "
              f"items. NOT a valid condition.")
        args.expect_items = 0
    elif len(set(resp["id"])) != len(items):
        raise ValueError(f"{args.responses}: covers {len(set(resp['id']))} items "
                         f"but {oc.FILES[tag]} has {len(items)} -- incomplete run")
    if args.expect_items and len(set(resp["id"])) != args.expect_items:
        raise ValueError(f"expected {args.expect_items} items, got "
                         f"{len(set(resp['id']))}")
    if args.max_reps:
        resp = resp[resp["rep"] < args.max_reps]

    work = list(resp.itertuples())
    live = [i for i, r in enumerate(work) if r.response.strip()]
    print(f"[judge] {Path(args.responses).name} bench={base} variant={tag} "
          f"rows={len(work)} empty={len(work)-len(live)} "
          f"calls={len(live)*len(rubrics)}", flush=True)

    scores = {i: {} for i in range(len(work))}
    if live:
        tok = AutoTokenizer.from_pretrained(args.judge_model)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.judge_model, torch_dtype="auto", device_map="auto",
            low_cpu_mem_usage=True)
        model.config.pad_token_id = tok.pad_token_id
        model.generation_config.pad_token_id = tok.pad_token_id
        model.eval()

        jobs = [(i, m) for m in rubrics for i in live]
        texts = []
        for i, m in jobs:
            row = items.loc[work[i].id]
            texts.append(build_judge_prompt(
                base, m, rubrics[m],
                _trunc(str(row["question"]), args.cap_q),
                _trunc(work[i].response, args.cap_a),
                _trunc(render_gold(base, row["answer"]), args.cap_g)))

        def render(t):
            msgs = [{"role": "system", "content": "You are a careful evaluator. "
                     "Think briefly, then output a single line 'Final Score: <1-5>'."},
                    {"role": "user", "content": t}]
            try:
                return tok.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=False,
                    enable_thinking=args.thinking)
            except TypeError:
                return tok.apply_chat_template(
                    msgs, add_generation_prompt=True, tokenize=False)

        chat = [render(t) for t in texts]
        nfail = 0
        for s in range(0, len(chat), args.batch_size):
            chunk = chat[s:s + args.batch_size]
            enc = tok(chunk, return_tensors="pt", padding=True, truncation=True)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(**enc, do_sample=False,
                                     max_new_tokens=args.max_new_tokens,
                                     pad_token_id=tok.pad_token_id,
                                     eos_token_id=tok.eos_token_id)
            wid = enc["input_ids"].shape[1]
            for j in range(len(chunk)):
                raw = tok.decode(out[j][wid:], skip_special_tokens=False)
                sc = extract_score(split_harmony(raw)) or extract_score(raw)
                i, m = jobs[s + j]
                if sc is None:
                    nfail += 1
                scores[i][m] = sc
            print(f"[judge]   {min(s+len(chunk), len(chat))}/{len(chat)}", flush=True)
        if nfail:
            print(f"[judge] !! {nfail} unparsed verdicts (of {len(chat)})")

    per_rep = []
    for i, r in enumerate(work):
        vals = [v for v in scores[i].values() if v is not None]
        if not r.response.strip():
            jm, js = 1.0, 0.0          # empty answer gets the lowest score
        elif vals:
            jm = float(np.mean(vals)); js = (jm - 1.0) / 4.0
        else:
            jm = js = float("nan")
        gt = getattr(r, "gen_tokens", None)
        hc = getattr(r, "hit_cap", None)
        rec = {"id": r.id, "subset": items.loc[r.id]["subset"], "variant": tag,
               "rep": r.rep, "char_clash": False,
               "n_words": len(r.response.split()),
               "judge_mean_1_5": jm, "judge_score": js,
               "correct": js, "correct_loose": js, "has_boxed": 1.0,
               "ok_length": 1.0, "ok_char": 1.0, "ok_char_literal": 1.0,
               "ok_method": 1.0, "ok_constraints": 1.0,
               "strict_success": js, "strict_success_literal": js,
               "gen_tokens": -1 if gt is None or pd.isna(gt) else int(gt),
               "hit_cap": False if hc is None or pd.isna(hc) else bool(hc)}
        rec.update({f"{m}_score": scores[i].get(m) for m in rubrics})
        per_rep.append(rec)
    prdf = pd.DataFrame(per_rep)

    cols = (COMPONENTS + ["judge_score", "judge_mean_1_5"]
            + [f"{m}_score" for m in rubrics])
    pi = (prdf.groupby(["id", "subset", "variant", "char_clash"])[cols]
          .mean().reset_index())
    pi["n_reps"] = prdf.groupby("id")["rep"].count().reindex(pi["id"]).values
    pi["mean_words"] = prdf.groupby("id")["n_words"].mean().reindex(pi["id"]).values
    pi["hit_cap"] = prdf.groupby("id")["hit_cap"].mean().reindex(pi["id"]).values

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        prdf.to_excel(xw, sheet_name="per_rep", index=False)
        pi.to_excel(xw, sheet_name="per_item", index=False)

    print(f"[judge] {Path(args.responses).name} variant={tag} items={len(pi)} "
          f"reps={int(pi['n_reps'].iloc[0])}")
    for c in ["judge_score", "judge_mean_1_5"] + [f"{m}_score" for m in rubrics]:
        print(f"   {c:24s} {pi[c].mean():.4f}")
    print(f"[judge] wrote {args.out}")


if __name__ == "__main__":
    main()
