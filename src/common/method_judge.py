#!/usr/bin/env python3
"""
Method-compliance judge for the OMEGA and Omni-MATH constraint grids, run with
transformers on a GPU node. Writes AVOIDED/VIOLATED verdicts per row plus DETAIL
json and SUMMARY csv files per condition.

Usage:
  python common/method_judge.py --which omega \\
    --bench bench200_all3/all_three__curated.jsonl --outputs-root outputs \\
    --model Qwen3-32B --model-name openai/gpt-oss-120b --batch-size 8
  python common/method_judge.py --which omega --bench ... --dry-run
"""

from __future__ import annotations
import argparse
import copy
import glob
import re
from pathlib import Path

import method_judge_common as C


# gpt-oss harmony format and batched generation

def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"Loading judge model: {args.model_name}")
    tok = AutoTokenizer.from_pretrained(args.model_name)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, torch_dtype="auto", device_map="auto", low_cpu_mem_usage=True)
    model.config.pad_token_id = tok.pad_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()
    print("Model loaded.")
    return model, tok


def render_prompt(tok, user_prompt, effort):
    messages = [
        {"role": "system", "content": C.JUDGE_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    try:
        return tok.apply_chat_template(messages, add_generation_prompt=True,
                                       tokenize=False, reasoning_effort=effort)
    except TypeError:
        return tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def judge_batch(model, tok, prompts, args):
    """Return {verdict, reason, raw, error} for each prompt in a batch, in order."""
    import torch
    chat = [render_prompt(tok, p, args.reasoning_effort) for p in prompts]
    inp = tok(chat, return_tensors="pt", padding=True, truncation=True)
    ids = inp["input_ids"].to(model.device)
    mask = inp["attention_mask"].to(model.device)
    in_len = ids.shape[1]   # left padding: generated tokens start at the padded width
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask,
                             max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    res = []
    for i in range(len(prompts)):
        new = out[i][in_len:]
        raw = tok.decode(new, skip_special_tokens=False)
        final = C.strip_harmony(raw)
        verdict = C.extract_verdict(final) or C.extract_verdict(raw)
        res.append({"verdict": verdict, "reason": C.extract_reason(final),
                    "raw": final[:4000], "error": "" if verdict else "unparsed verdict"})
    return res


def find_answer_file(cond, outputs_root, file_glob, grid, model=""):
    """Return the answer file of `model` for this condition, preferring a full run."""
    folder = Path(outputs_root) / grid.grid_dir / cond
    fs = sorted(f for f in glob.glob(str(folder / file_glob))
                if "methodjudge" not in Path(f).name and (not model or model in Path(f).name))
    full = [f for f in fs if re.search(r"_n\d+_seed", f)]
    fs = full or fs
    return fs[0] if fs else None


def run(args, grid=None, model=None, tok=None):
    """Judge the conditions of one outputs root and return the per-condition summaries."""
    grid = grid or C.get_grid(args.which)
    bench = C.load_bench(args.bench)
    if not args.dry_run and model is None:
        model, tok = load_model(args)
    summaries = []

    for cond in args.conditions:
        f = find_answer_file(cond, args.outputs_root, args.file_glob, grid, args.model)
        print(f"\n{'=' * 64}\n  CONDITION: {cond}" + (f"   MODEL: {args.model}" if args.model else "")
              + f"\n{'=' * 64}")
        if not f:
            print(f"  [SKIP] no answer file under {Path(args.outputs_root) / grid.grid_dir / cond}")
            continue
        print(f"  answers: {Path(f).name}")
        if not args.allow_self_judge and C.is_self_judged(args.model_name, f, model_tag=args.model):
            print(f"  [SKIP] the solver of {Path(f).name} is the judge model {args.model_name}: "
                  f"judge it with a substitute judge (--model-name), or pass --allow-self-judge")
            continue
        stem = Path(f).stem
        out_dir = Path(args.outputs_root) / grid.grid_dir / cond / grid.judge_subdir
        detail_path = out_dir / f"DETAIL_{stem}.json"
        if args.resume and not args.dry_run and detail_path.exists():
            print(f"  [RESUME] already judged -> skipping ({detail_path.name})")
            continue
        items = C.build_method_items(f, bench, grid, include_nonsuccess=args.include_nonsuccess,
                                     model_tag=args.model)
        if args.limit and len(items) > args.limit:
            items = items[:args.limit]
            print(f"  [limit] judging only the first {args.limit} applicable row(s)")
        n = len(items)
        to_judge = [it for it in items if it["prefilter"] == "UNDECIDED"] if args.only_needs_judge else items
        C.print_item_counts(items, to_judge, args.only_needs_judge)

        if args.dry_run:
            if items:
                p = C.item_prompt(items[0], args.max_problem_chars, args.max_answer_chars)
                print("  -- sample prompt (first item) --")
                print("\n".join("    " + ln for ln in p.splitlines()))
            continue

        from tqdm import tqdm
        verdicts = {}
        prompts = [C.item_prompt(it, args.max_problem_chars, args.max_answer_chars) for it in to_judge]
        for s in tqdm(range(0, len(prompts), args.batch_size), desc=f"  {cond}"):
            for j, r in enumerate(judge_batch(model, tok, prompts[s:s + args.batch_size], args)):
                verdicts[to_judge[s + j]["id"]] = r

        detail, _ = C.assemble_detail(items, verdicts, args.only_needs_judge, grid)
        summary = {"condition": cond, "model": args.model, "judge_model": args.model_name,
                   **C.summary_counts(items, detail, to_judge)}
        C.print_compliance(summary)
        C.write_outputs(f, out_dir, stem, detail, summary, in_place=args.in_place)
        summaries.append(summary)

    print("\nDone." if not args.dry_run else "\nDry run complete: no model loaded.")
    return summaries


def run_ablation(args):
    """Judge every token-budget run under --ablation-root with one loaded judge model."""
    grid = C.get_grid(args.which)
    runs = C.discover_ablation_runs(args.ablation_root, grid, args.ablation_default_model,
                                    args.ablation_models, args.ablation_budgets)
    if not runs:
        print(f"[ablation] no runs under {args.ablation_root}")
        return []
    print(f"[ablation] {len(runs)} run(s) under {args.ablation_root}:")
    for d, model, budget in runs:
        print(f"   - {d.name:34}  model={model:34}  budget={budget}")
    model = tok = None
    if not args.dry_run:
        model, tok = load_model(args)
    rows = []
    for d, run_model, budget in runs:
        print("\n" + "#" * 64 + f"\n#  ABLATION RUN: {d.name}   (model={run_model}, budget={budget})\n" + "#" * 64)
        ra = copy.copy(args)
        ra.outputs_root, ra.model = d, run_model
        for s in run(ra, grid, model, tok) or []:
            rows.append({**s, "budget": budget, "ablation_run": d.name})
    if rows and not args.dry_run:
        C.write_ablation_rollup(args.ablation_root, rows)
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--which", required=True, choices=C.GRID_NAMES,
                   help="the constraint grid: omega or omnimath")
    p.add_argument("--bench", required=True,
                   help="OMEGA: the curated bench jsonl; Omni-MATH: the bench folder (one jsonl per domain)")
    p.add_argument("--conditions", nargs="+", default=C.METHOD_CONDITIONS)
    p.add_argument("--outputs-root", type=Path, default=Path("outputs"),
                   help="root holding <grid>/<condition>/ (default: outputs)")
    p.add_argument("--model", default="",
                   help="substring of the answer file name selecting the inference model "
                        "(e.g. gpt-5.5, Qwen3-32B, moonshotai_kimi-k2-thinking)")
    p.add_argument("--file-glob", default="*_answers.xlsx")
    p.add_argument("--model-name", default="openai/gpt-oss-120b", help="the judge model")
    p.add_argument("--reasoning-effort", default="medium", choices=["low", "medium", "high"])
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-problem-chars", type=int, default=20000)
    p.add_argument("--max-answer-chars", type=int, default=60000,
                   help="middle-truncate combined reasoning+answer to this many chars.")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0,
                   help="judge at most N applicable rows per condition (smoke test; 0 = all)")
    p.add_argument("--only-needs-judge", action="store_true",
                   help="judge only regex-undecided rows; count regex hits as violations (cheaper).")
    p.add_argument("--include-nonsuccess", action="store_true",
                   help="also judge rows whose generation did not finish.")
    p.add_argument("--in-place", action="store_true",
                   help="also write verdict columns back into the original answers xlsx.")
    p.add_argument("--resume", action="store_true",
                   help="skip a condition whose DETAIL_*.json already exists.")
    p.add_argument("--ablation-root", type=Path, default=None,
                   help="judge every <model>_budget_<N> run under this folder instead of --outputs-root")
    p.add_argument("--ablation-default-model", default="moonshotai_kimi-k2-thinking",
                   help="model of the bare budget_<N> run folders")
    p.add_argument("--ablation-models", nargs="+", default=None, help="model substrings to keep")
    p.add_argument("--ablation-budgets", nargs="+", type=int, default=None, help="budgets to keep")
    p.add_argument("--allow-self-judge", action="store_true",
                   help="also judge answer files whose solver is the judge model itself")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.ablation_root:
        run_ablation(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
