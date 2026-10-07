#!/usr/bin/env python3
"""
Time the hf_inference.py generation path on Omni-MATH constraint problems and
estimate the run time per condition and for one job over all conditions. Timing
on the unconstrained sheet gives an upper bound.

Usage:
    python time_estimate_omnimath_constraint.py \\
        --model-name Qwen/Qwen3-8B \\
        --input omnimath_xlsx/omnimath_original.xlsx \\
        --problem-col question \\
        --batch-size 4 --max-new-tokens 2048 --temperature 0.8
"""

import argparse
import math
import time
import json
import statistics
from pathlib import Path

import torch
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer

# omnimath_constraint conditions
CONDITIONS = [
    "baseline", "length", "method", "char",
    "length_method", "length_char", "method_char", "all",
]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="Qwen/Qwen3-8B")
    p.add_argument(
        "--input",
        default="omnimath_xlsx/omnimath_original.xlsx",
        help="A constraint sheet to draw real problems from for timing. "
             "Use the baseline (omnimath_original.xlsx) for a conservative estimate.",
    )
    p.add_argument("--problem-col", default="question",
                   help="Column with the prompt text (omnimath sheets use 'question').")
    p.add_argument("--n", type=int, default=200,
                   help="Rows per condition (default 200).")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--batch-size", type=int, default=1,
                   help="Batch size (match what you plan to use in hf_inference.py).")
    p.add_argument("--dtype", default="bfloat16",
                   choices=["bfloat16", "float16", "float32"])
    p.add_argument("--temperature", type=float, default=0.8,
                   help="Match your benchmark run (0.8 for the gpt-4.1/claude/Qwen runs).")
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--n-warmup", type=int, default=2,
                   help="Warmup batches (not timed).")
    p.add_argument("--n-measure", type=int, default=8,
                   help="Batches to time.")
    p.add_argument("--buffer", type=float, default=0.15,
                   help="Safety margin for SLURM time recommendation.")
    return p.parse_args()


def fmt_time(seconds):
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0: return f"{h}h {m}m {s}s"
    if m > 0: return f"{m}m {s}s"
    return f"{s}s"


def get_dtype(name):
    return {"bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32}[name]


def build_prompt(problem: str) -> str:
    # The Omni-MATH question already contains its full instruction
    return problem


def make_chat_text(tokenizer, prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )


def run_batch(problems, tokenizer, model, args):
    """Generate one batch the same way as generate_batch() in hf_inference.py."""
    prompts    = [build_prompt(p) for p in problems]
    chat_texts = [make_chat_text(tokenizer, p) for p in prompts]

    model_inputs = tokenizer(
        chat_texts, return_tensors="pt", padding=True, truncation=True,
    )
    model_inputs = {k: v.to(model.device) for k, v in model_inputs.items()}

    do_sample = args.temperature > 0
    gen_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = args.temperature
        gen_kwargs["top_p"]       = args.top_p

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        generated_ids = model.generate(**model_inputs, **gen_kwargs)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    dt = time.time() - t0

    n_new_tokens = []
    for i in range(len(chat_texts)):
        input_len  = model_inputs["attention_mask"][i].sum().item()
        output_ids = generated_ids[i][input_len:]
        n_new_tokens.append(int(output_ids.shape[0]))

    return dt, n_new_tokens


def main():
    args = parse_args()

    total_rows_all = args.n * len(CONDITIONS)

    # layout table
    print(f"\n{'='*65}")
    print("  EXPERIMENT LAYOUT  (Omni-MATH constraint-variant inference)")
    print(f"{'='*65}")
    print(f"  {'condition':>16}  {'rows':>7}")
    print(f"  {'-'*16}  {'-'*7}")
    for c in CONDITIONS:
        print(f"  {c:>16}  {args.n:>7}")
    print(f"\n  Conditions         : {len(CONDITIONS)}")
    print(f"  Rows per condition : {args.n}")
    print(f"  Total rows         : {total_rows_all}")

    # GPU / model info
    print(f"\n{'='*65}")
    print("  HF INFERENCE TIMING  (Omni-MATH - real problems, same code path)")
    print(f"{'='*65}")
    print(f"  Model          : {args.model_name}")
    print(f"  Timing input   : {args.input}")
    print(f"  Max new tokens : {args.max_new_tokens}")
    print(f"  Batch size     : {args.batch_size}")
    print(f"  dtype          : {args.dtype}")
    print(f"  temperature    : {args.temperature}  top_p: {args.top_p}")
    if torch.cuda.is_available():
        pr = torch.cuda.get_device_properties(0)
        print(f"  GPU            : {torch.cuda.get_device_name(0)} "
              f"({pr.total_memory/1e9:.1f} GB)")
    else:
        print("  WARNING: no CUDA GPU - timing will not be representative")
    print()

    # load model
    t0 = time.time()
    print(f"Loading tokenizer: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model: {args.model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        dtype=get_dtype(args.dtype),
        device_map="auto",
    )
    model.config.pad_token_id             = tokenizer.pad_token_id
    model.generation_config.pad_token_id  = tokenizer.pad_token_id
    model.eval()
    load_time = time.time() - t0
    print(f"  Model loaded in {fmt_time(load_time)}\n")

    # load real problems
    in_path = Path(args.input)
    if not in_path.exists():
        raise SystemExit(f"Timing input not found: {in_path}")
    df = pd.read_excel(in_path)
    if args.problem_col not in df.columns:
        raise SystemExit(
            f"Column '{args.problem_col}' not in {in_path.name}. "
            f"Available: {df.columns.tolist()}"
        )
    problems = df[args.problem_col].dropna().astype(str).tolist()
    print(f"  Loaded {len(problems)} problems from {in_path.name}")

    n_needed = (args.n_warmup + args.n_measure) * args.batch_size
    problems_pool = []
    while len(problems_pool) < n_needed:
        problems_pool.extend(problems)
    problems_pool = problems_pool[:n_needed]

    def get_batch(idx):
        start = idx * args.batch_size
        return problems_pool[start:start + args.batch_size]

    # warmup
    print(f"  Running {args.n_warmup} warmup batch(es)...")
    for i in range(args.n_warmup):
        run_batch(get_batch(i), tokenizer, model, args)

    # measure
    print(f"  Measuring {args.n_measure} batch(es)...")
    times, all_n_new = [], []
    for i in range(args.n_measure):
        dt, n_new = run_batch(get_batch(args.n_warmup + i), tokenizer, model, args)
        times.append(dt)
        all_n_new.extend(n_new)
        per_row = dt / args.batch_size
        print(f"    batch {i+1}: {dt:.2f}s total  "
              f"({per_row:.2f}s/row)  gen tokens: {n_new}")

    total_rows_measured = args.n_measure * args.batch_size
    per_row_sec = sum(times) / total_rows_measured

    # estimates
    print(f"\n{'='*65}")
    print("  TIME ESTIMATES")
    print(f"{'='*65}")
    print(f"  Avg per row        : {per_row_sec:.2f}s  "
          f"(throughput: {1/per_row_sec:.2f} rows/s, batch_size={args.batch_size})")
    print(f"  Gen tokens         : mean {statistics.mean(all_n_new):.0f}, "
          f"median {statistics.median(all_n_new):.0f}, max {max(all_n_new)}")
    if max(all_n_new) >= args.max_new_tokens:
        print(f"  WARNING: some rows hit the {args.max_new_tokens}-token cap - "
              f"answers may be truncated. Consider a larger --max-new-tokens.")
    print(f"\n  NOTE: measured on '{in_path.name}'. If that is the baseline "
          f"(unconstrained),\n        constrained conditions will be FASTER, so this "
          f"is an upper bound.\n")

    # one parallel job per condition
    infer_per_cond = args.n * per_row_sec
    job_per_cond   = load_time + infer_per_cond
    buf_per_cond   = job_per_cond * (1 + args.buffer)
    slurm_cond_h   = max(1, math.ceil(buf_per_cond / 3600))

    print(f"  PER CONDITION ({args.n} rows) - one parallel job each:")
    print(f"    inference     : {fmt_time(infer_per_cond)}")
    print(f"    + model load  : {fmt_time(job_per_cond)}")
    print(f"    + {int(args.buffer*100)}% buffer  : {fmt_time(buf_per_cond)}  "
          f"-> SLURM --time {slurm_cond_h:02d}:00:00")

    # all conditions in one job, model loaded once
    infer_all = total_rows_all * per_row_sec
    job_all   = load_time + infer_all
    buf_all   = job_all * (1 + args.buffer)
    slurm_all_h = max(1, math.ceil(buf_all / 3600))

    print(f"\n  WHOLE dataset in ONE job ({total_rows_all} rows, load once):")
    print(f"    inference     : {fmt_time(infer_all)}")
    print(f"    + model load  : {fmt_time(job_all)}")
    print(f"    + {int(args.buffer*100)}% buffer  : {fmt_time(buf_all)}  "
          f"-> SLURM --time {slurm_all_h:02d}:00:00")
    print(f"{'='*65}\n")

    result = {
        "model": args.model_name,
        "dataset": "omnimath_constraint",
        "timing_input": str(args.input),
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "dtype": args.dtype,
        "temperature": args.temperature,
        "per_row_seconds": round(per_row_sec, 3),
        "gen_tokens_mean": round(statistics.mean(all_n_new), 1),
        "gen_tokens_max": int(max(all_n_new)),
        "load_time_seconds": round(load_time, 2),
        "rows_per_condition": args.n,
        "conditions": CONDITIONS,
        "total_rows": total_rows_all,
        "per_condition_inference_seconds": round(infer_per_cond, 0),
        "per_condition_slurm_hours": slurm_cond_h,
        "whole_dataset_inference_seconds": round(infer_all, 0),
        "whole_dataset_with_buffer_seconds": round(buf_all, 0),
        "whole_dataset_slurm_hours": slurm_all_h,
    }
    out = Path(f"time_estimate_omnimath_constraint_{Path(args.model_name).name}.json")
    out.write_text(json.dumps(result, indent=2))
    print(f"  Saved -> {out}\n")


if __name__ == "__main__":
    main()