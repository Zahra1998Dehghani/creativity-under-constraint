#!/usr/bin/env python3
"""Proposer (sketch) stage: a small LM samples --n-sketches noun lists per DRAT item.

Variants: plain, --ssot, --adapter <LoRA dir>, --base (completion prompt), --thinking.

Usage:
    python drat/scripts/drat_slm20.py --model Qwen/Qwen3-1.7B --out drat/outputs/pipe_sk_slm.xlsx
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DRAT_SYSTEM = ("You are a divergent-thinking engine. Given 4 anchor words, you produce "
               "many nouns that are maximally different from each other, each of which "
               "could be metaphorically applied to all four anchors.")

SSOT_INSTRUCTION = (
    "Before answering, first generate a random string, and manipulate "
    "it to generate one diverse response."
)

def drat_user(anchors, n):
    a = ", ".join(f'"{x}"' for x in anchors)
    return (f"Given 4 remote anchors ({a}), generate {n} nouns that are maximally "
            f"different from each other and each of which could be metaphorically "
            f"applied to all of the anchors.\n"
            f"Reply with ONLY the {n} nouns as a comma-separated list, lowercase, "
            f"nothing else.")

def build_prompt(tok, system, user, base, thinking):
    """Chat template for instruct models; plain completion for base models."""
    if base:
        return f"{system}\n\n{user}\n\nAnswer:"
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    # some tokenizers reject the enable_thinking argument
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--input", default="drat/data/drat_eval_paper.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sketches", type=int, default=20)
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--max-new-ssot", type=int, default=320,
                    help="minimum budget under --ssot (the random string uses part of it)")
    ap.add_argument("--max-new-thinking", type=int, default=512,
                    help="minimum budget under --thinking (the reasoning trace uses part of it)")
    ap.add_argument("--max-chars", type=int, default=4000, help="characters kept per sketch")
    ap.add_argument("--ssot", action="store_true")
    ap.add_argument("--base", action="store_true",
                    help="treat --model as a base (non-instruct) checkpoint: "
                         "use a plain completion prompt instead of a chat template")
    ap.add_argument("--thinking", action="store_true",
                    help="enable reasoning (enable_thinking=True) with the --max-new-thinking budget")
    args = ap.parse_args()
    print(f"[config] model={args.model} adapter={args.adapter} temperature={args.temperature} "
          f"top_p={args.top_p} n_sketches={args.n_sketches} ssot={args.ssot} base={args.base} "
          f"thinking={args.thinking}", flush=True)

    df = pd.read_csv(args.input)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    if args.ssot:
        print("SSoT variant: instruction prepended", flush=True)
        args.max_new = max(args.max_new, args.max_new_ssot)
    if args.thinking:
        print("thinking variant: reasoning enabled", flush=True)
        args.max_new = max(args.max_new, args.max_new_thinking)

    print(f"[config] max_new={args.max_new}", flush=True)
    rows = []
    for i, r in enumerate(df.itertuples()):
        anchors = [r.a1, r.a2, r.a3, r.a4]
        user = drat_user(anchors, args.n_targets)
        if args.ssot:
            user = SSOT_INSTRUCTION + "\n\n" + user
        prompt = build_prompt(tok, DRAT_SYSTEM, user, args.base, args.thinking)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        sketches, remaining = [], args.n_sketches
        while remaining > 0:
            k = min(args.chunk, remaining)
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=True, temperature=args.temperature,
                                     top_p=args.top_p, max_new_tokens=args.max_new,
                                     num_return_sequences=k, pad_token_id=tok.eos_token_id)
            for seq in out:
                _t = tok.decode(seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                _t = re.sub(r"<think>.*?(</think>|$)", "", _t, flags=re.S).strip()
                sketches.append(_t[:args.max_chars])
            remaining -= k
        rows.append({"id": r.id, "a1": r.a1, "a2": r.a2, "a3": r.a3, "a4": r.a4,
                     "sketches": json.dumps(sketches)})
        if (i + 1) % 15 == 0:
            print(f"  {i+1}/{len(df)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(args.out, index=False)
    print("saved ->", args.out, flush=True)

if __name__ == "__main__":
    main()
