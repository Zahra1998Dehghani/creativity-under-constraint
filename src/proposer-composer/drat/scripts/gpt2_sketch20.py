#!/usr/bin/env python3
"""Sketch stage for base models without a chat template (GPT-2, SmolLM-135M).

Samples --n-sketches candidate lines per DRAT item from the plain-text
fine-tuning prompt; output has the same schema as drat_slm20.py.

Usage:  python drat/scripts/gpt2_sketch20.py --model gpt2 --out drat/outputs/pipe_sk_gpt2.xlsx
"""
import argparse, json
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SSOT_TXT = ("Generate a random string, and manipulate it to generate "
            "one diverse response.\n")

def keep_text(txt, keep="first-line"):
    """Return the first line of a stripped completion, or all of it if keep is 'all'."""
    txt = txt.strip()
    if keep == "all" or not txt:
        return txt
    return txt.splitlines()[0]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", default="drat/data/drat_eval_paper.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sketches", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--keep", choices=["first-line", "all"], default="first-line",
                    help="part of each completion kept as the sketch")
    ap.add_argument("--chunk", type=int, default=20)
    ap.add_argument("--ssot", action="store_true")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model,
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto")
    model.eval()

    rows = []
    for i, r in enumerate(df.itertuples()):
        base = f"Anchors: {r.a1}, {r.a2}, {r.a3}, {r.a4}\nTen nouns:"
        prompt = (SSOT_TXT + base) if args.ssot else base
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        sketches, remaining = [], args.n_sketches
        while remaining > 0:
            k = min(args.chunk, remaining)
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=True, temperature=args.temperature,
                                     top_p=args.top_p, max_new_tokens=args.max_new,
                                     num_return_sequences=k, pad_token_id=tok.eos_token_id)
            for seq in out:
                txt = tok.decode(seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                sketches.append(keep_text(txt, args.keep))
            remaining -= k
        rows.append({"id": r.id, "a1": r.a1, "a2": r.a2, "a3": r.a3, "a4": r.a4,
                     "sketches": json.dumps(sketches)})
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(df)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(args.out, index=False)
    print("saved ->", args.out, flush=True)

if __name__ == "__main__":
    main()