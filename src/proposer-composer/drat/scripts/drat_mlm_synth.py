#!/usr/bin/env python3
"""Composer stage: a large chat model answers each DRAT item, optionally after
reading proposer sketches. Writes id, a1-a4 and samples (one noun list per rep).

Usage:
    python drat/scripts/drat_mlm_synth.py --model Qwen/Qwen3-32B --sketches drat/outputs/pipe_sk_slm.xlsx --out drat/outputs/pipe_mlm_slm.xlsx
"""
import argparse, json, re
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import os
ATTR = "These candidate answers were produced by a model " if os.environ.get("DRAT_FRAMING")=="neutral" else "A small brainstorming model produced these candidate answers "

DRAT_SYSTEM = ("You are a divergent-thinking engine. Given 4 anchor words, you produce "
               "many nouns that are maximally different from each other, each of which "
               "could be metaphorically applied to all four anchors.")

SSOT_INSTRUCTION = (
    "Before answering, first generate a random string, and manipulate "
    "it to generate one diverse response."
)

def task_sentence(anchors, n):
    a = ", ".join(f'"{x}"' for x in anchors)
    return (f"Given 4 remote anchors ({a}), generate {n} nouns that are maximally "
            f"different from each other and each of which could be metaphorically "
            f"applied to all of the anchors.")

def _clean_token(w):
    return w.replace('_',' ').strip().strip('*`"\'').strip().strip('.').strip().lower()

def _nounish(w):
    if not w or len(w) > 30: return False
    if any(c.isdigit() for c in w): return False
    if len(w.split()) > 3: return False
    return any(c.isalpha() for c in w)

def parse_nouns(text, n):
    """Return the nouns of the last line with at least 6 noun-like comma-separated tokens."""
    text = re.sub(r"<random_string>.*?(</random_string>|$)", " ", text, flags=re.S)
    best = []
    for l in text.strip().splitlines():
        if "," not in l: continue
        toks = [_clean_token(w) for w in l.split(",")]
        toks = [w for w in toks if _nounish(w)]
        if len(toks) >= 6:
            best = toks
    if not best:
        lines = [l for l in text.strip().splitlines() if "," in l]
        if lines:
            best = [w for w in ( _clean_token(x) for x in lines[-1].split(",") ) if _nounish(w)]
    return best[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--input", default="drat/data/drat_eval_paper.csv")
    ap.add_argument("--sketches", default=None)
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter dir to merge into --model (fine-tuned composer-alone run)")
    ap.add_argument("--ssot", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-new-ssot", type=int, default=768,
                    help="minimum budget under --ssot (the random string uses part of it)")
    ap.add_argument("--sketch-chars", type=int, default=220,
                    help="characters of each sketch shown to the composer")
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    sk_map = {}
    if args.sketches:
        sdf = pd.read_excel(args.sketches)
        sk_map = {r.id: json.loads(r.sketches) for r in sdf.itertuples()}
        print(f"loaded sketches for {len(sk_map)} items from {args.sketches}", flush=True)
    if args.ssot:
        args.max_new = max(args.max_new, args.max_new_ssot)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
        print(f"[config] merged adapter: {args.adapter}", flush=True)
    model.eval()

    rows = []
    for i, r in enumerate(df.itertuples()):
        anchors = [r.a1, r.a2, r.a3, r.a4]
        parts = []
        if args.ssot:
            parts.append(SSOT_INSTRUCTION)
        parts.append(task_sentence(anchors, args.n_targets))
        if sk_map:
            sk = sk_map.get(r.id, [])
            sk_txt = "\n".join(f"{j+1}. {s[:args.sketch_chars]}" for j, s in enumerate(sk))
            parts.append(ATTR + 
                         "(quality varies - use them as inspiration, judge them with your "
                         "own knowledge, and produce your own best answer):\n<sketches>\n"
                         + sk_txt + "\n</sketches>")
        parts.append(f"Now give YOUR final answer. Reply with ONLY the {args.n_targets} "
                     f"nouns as a comma-separated list, lowercase, nothing else.")
        msgs = [{"role": "system", "content": DRAT_SYSTEM},
                {"role": "user", "content": "\n\n".join(parts)}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, do_sample=True, temperature=args.temperature,
                                 top_p=args.top_p, max_new_tokens=args.max_new,
                                 num_return_sequences=args.reps, pad_token_id=tok.eos_token_id)
        samples = []
        for seq in out:
            txt = tok.decode(seq[inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            samples.append(parse_nouns(txt, args.n_targets))
        rows.append({"id": r.id, "a1": r.a1, "a2": r.a2, "a3": r.a3, "a4": r.a4,
                     "samples": json.dumps(samples)})
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(df)}", flush=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(args.out, index=False)
    avg = sum(len(s) for row in rows for s in json.loads(row["samples"])) / (len(rows) * args.reps)
    print(f"saved -> {args.out} | avg nouns/response: {avg:.2f}", flush=True)

if __name__ == "__main__":
    main()
