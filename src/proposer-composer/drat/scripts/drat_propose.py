#!/usr/bin/env python3
"""DRAT proposer: sample noun lists for each item and report their diversity.

Diversity uses sentence-transformer embeddings, within a response and across
the reps of an item.

Usage:
    python drat/scripts/drat_propose.py --model Qwen/Qwen3-1.7B --out drat/outputs/propose_base.xlsx
"""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from sentence_transformers import SentenceTransformer


DRAT_SYSTEM = ("You are a divergent-thinking engine. Given 4 anchor words, you produce "
               "many nouns that are maximally different from each other, each of which "
               "could be metaphorically applied to all four anchors.")


def drat_prompt(anchors, n):
    a = ", ".join(f'"{x}"' for x in anchors)
    return (f"Given 4 remote anchors ({a}), generate {n} nouns that are maximally "
            f"different from each other and each of which could be metaphorically "
            f"applied to all of the anchors.\n"
            f"Reply with ONLY the {n} nouns as a comma-separated list, lowercase, "
            f"nothing else.")


def parse_nouns(text, n):
    """Return up to n unique lowercase first words of the comma/newline-separated pieces."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    parts = re.split(r"[,\n;]+", text)
    out = []
    for p in parts:
        w = re.sub(r"[^a-zA-Z\- ]", "", p).strip().lower()
        w = w.split()[0] if w.split() else ""
        if w and w not in out:
            out.append(w)
    return out[:n]


def make_chat(tok, prompt):
    msgs = [{"role": "system", "content": DRAT_SYSTEM},
            {"role": "user", "content": prompt}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(tok, model, prompts, max_new, temperature, top_p):
    enc = tok(prompts, return_tensors="pt", padding=True, truncation=True)
    enc = {k: v.to(model.device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new, do_sample=temperature > 0,
                             temperature=temperature if temperature > 0 else None,
                             top_p=top_p, pad_token_id=tok.pad_token_id,
                             eos_token_id=tok.eos_token_id)
    new = out[:, enc["input_ids"].shape[1]:]
    return tok.batch_decode(new, skip_special_tokens=True)


def mean_pairwise_dist(vecs):
    if len(vecs) < 2:
        return 0.0
    ds = [1.0 - float(vecs[i] @ vecs[j]) for i, j in combinations(range(len(vecs)), 2)]
    return float(np.mean(ds))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--adapter", default="", help="optional LoRA adapter path")
    ap.add_argument("--input", type=Path, default=Path("drat/data/drat_eval_paper.csv"))
    ap.add_argument("--out", type=Path, default=Path("drat/outputs/propose_base.xlsx"))
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--reps", type=int, default=5, help="samples per item (for stable diversity)")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=80)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.input)
    if args.limit:
        df = df.head(args.limit)
    print(f"items: {len(df)} | reps: {args.reps} | n_targets: {args.n_targets} | temp: {args.temperature}", flush=True)

    print("CUDA:", torch.cuda.is_available(),
          "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.adapter:
        from peft import PeftModel
        print("loading adapter:", args.adapter, flush=True)
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    embedder = SentenceTransformer(args.embed_model)
    print("model + embedder loaded", flush=True)

    # build all (item, rep) prompts
    items = list(df.itertuples())
    texts, owner = [], []
    for i, r in enumerate(items):
        anchors = [str(r.a1), str(r.a2), str(r.a3), str(r.a4)]
        ct = make_chat(tok, drat_prompt(anchors, args.n_targets))
        for _ in range(args.reps):
            texts.append(ct); owner.append(i)

    raw = [""] * len(texts)
    for s in range(0, len(texts), args.batch_size):
        outs = generate(tok, model, texts[s:s+args.batch_size],
                        args.max_new_tokens, args.temperature, args.top_p)
        for j, o in enumerate(outs):
            raw[s+j] = o
        print(f"  {min(s+args.batch_size, len(texts))}/{len(texts)}", flush=True)

    # group by item, parse, score
    rows = []
    for i, r in enumerate(items):
        reps_raw = [raw[k] for k in range(len(texts)) if owner[k] == i]
        reps_nouns = [parse_nouns(t, args.n_targets) for t in reps_raw]
        # within-sample: mean pairwise distance among a rep's nouns, averaged over reps
        within = []
        all_nouns_per_rep = []
        for nouns in reps_nouns:
            if len(nouns) >= 2:
                v = embedder.encode(nouns, normalize_embeddings=True)
                within.append(mean_pairwise_dist(v))
            all_nouns_per_rep.append(nouns)
        within_div = float(np.mean(within)) if within else 0.0
        # across-sample: unique nouns over all nouns of the item's reps
        flat = [w for nn in all_nouns_per_rep for w in nn]
        uniq_across = len(set(flat))
        across_ratio = uniq_across / max(len(flat), 1)
        avg_count = float(np.mean([len(nn) for nn in all_nouns_per_rep]))
        rows.append({
            "id": r.id, "a1": r.a1, "a2": r.a2, "a3": r.a3, "a4": r.a4,
            "within_diversity": round(within_div, 4),
            "across_diversity": round(across_ratio, 4),
            "unique_across_reps": uniq_across,
            "avg_nouns": round(avg_count, 2),
            "samples": json.dumps(all_nouns_per_rep),
            "raw": json.dumps(reps_raw),
        })

    res = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    res.to_excel(args.out, index=False)
    print("\n===== DRAT PROPOSER DIVERSITY =====")
    print(f"model: {args.model}{' + '+args.adapter if args.adapter else ''}")
    print(f"within-sample diversity (avg): {res['within_diversity'].mean():.4f}  (how different the {args.n_targets} nouns are)")
    print(f"across-sample diversity (avg): {res['across_diversity'].mean():.4f}  (how much repeated samples vary)")
    print(f"avg nouns produced / response : {res['avg_nouns'].mean():.2f} / {args.n_targets}")
    print(f"saved -> {args.out}")


if __name__ == "__main__":
    main()