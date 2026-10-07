#!/usr/bin/env python3
"""Proposer stage: a small model writes candidate solutions for each transfer item.

Usage:
    python drat/scripts/omega_sketch.py --dataset char --model Qwen/Qwen3-1.7B \\
        --out drat/outputs/omega/sk/char__q17_plain.xlsx --n-sketch 5
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

# A complete boxed solution gives the composer a concrete result to check against.
SYS_PLAIN = (
    "You are helping another model solve a constrained math problem. "
    "Write one complete solution: show your working, carry it through to a "
    "final result, and put that result in \\boxed{}. "
    "Obey every constraint in the problem."
)

SYS_SSOT = (
    "You are helping another model solve a constrained math problem. "
    "Before answering, first generate a random string, and manipulate it to "
    "generate one diverse response. "
    "Write one complete solution: show your working, carry it through to a "
    "final result, and put that result in \\boxed{}. "
    "Obey every constraint in the problem."
)

BASE_TMPL = (
    "Problem:\n{q}\n\nFull solution, ending in \\boxed{{}}, respecting "
    "every constraint:\n"
)


def build_prompt(tok, question, args):
    # a base model gets BASE_TMPL whether or not --ssot is set
    if args.base:
        return BASE_TMPL.format(q=question)
    sys_msg = SYS_SSOT if args.ssot else SYS_PLAIN
    msgs = [{"role": "system", "content": sys_msg},
            {"role": "user", "content": question}]
    kw = {}
    if args.thinking is not None:
        kw["enable_thinking"] = bool(args.thinking)
    try:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, **kw)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True)


def strip_think(text: str):
    """Remove closed <think> blocks; return (visible_text, was_truncated).

    An unclosed <think> block is kept as the sketch and flagged as truncated.
    """
    if "<think>" not in text:
        return text.strip(), False
    closed = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    # a leftover "<think>" means the block was never closed
    if "<think>" not in closed and closed.strip():
        return closed.strip(), False
    salvaged = re.sub(r"</?think>", " ", text, flags=re.S).strip()
    return salvaged, True


def clean_sketch(text, max_chars):
    """Return (visible text cut to max_chars, salvaged_from_unclosed_think); 0 means no cut."""
    vis, trunc = strip_think(text)
    if max_chars > 0:
        vis = vis[:max_chars]
    return vis.strip(), trunc


def gen_budget(max_new_tokens, ctx):
    """Return the generation budget clamped to half the context window."""
    return min(max_new_tokens or 2048, ctx // 2)


def build_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(oc.FILES))
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-sketch", type=int, default=5)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=2048,
                    help="generation budget per sketch, clamped to half the "
                         "model context (0 = 2048)")
    ap.add_argument("--max-sketch-chars", type=int, default=2000,
                    help="each sketch is cut to its first N characters "
                         "(0 = no cut)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--base", action="store_true",
                    help="raw LM, no chat template")
    ap.add_argument("--ssot", action="store_true",
                    help="SSoT system prompt (chat models only; with --base "
                         "the prompt is BASE_TMPL either way)")
    ap.add_argument("--thinking", type=int, default=0,
                    help="1 = enable_thinking, 0 = disable (default). Qwen3 "
                         "and SmolLM3 templates enable thinking unless told "
                         "otherwise and can spend the whole token budget "
                         "inside <think>.")
    ap.add_argument("--adapter", default="",
                    help="LoRA adapter directory, merged into --model. "
                         "--model must be the base the adapter was trained "
                         "against.")
    ap.add_argument("--limit", type=int, default=0,
                    help="debug: only first N items")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--suppress-added-specials", action="store_true",
                    help="ban every added-vocab special token except EOS "
                         "during generation. For bases whose <PAD>/<BOS>/tag "
                         "tokens are separate from EOS and would otherwise be "
                         "emitted without end, leaving an empty sketch after "
                         "skip_special_tokens.")
    ap.add_argument("--allow-empty-frac", type=float, default=0.25,
                    help="max fraction of items with no usable sketch "
                         "before aborting. Raise above 1.0 to keep a "
                         "weak proposer's partial output.")
    return ap


def main():
    args = build_parser().parse_args()
    if not args.max_new_tokens:
        # same budget as the composer; clamped to the context window below
        args.max_new_tokens = 2048

    torch.manual_seed(args.seed)
    df = oc.load_variant(args.dataset, args.omega_dir)
    if args.limit:
        df = df.head(args.limit)
    n_expected = len(df)
    print(f"[sketch] dataset={args.dataset} items={n_expected} "
          f"model={args.model} n_sketch={args.n_sketch}", flush=True)

    # Prefer the adapter's tokenizer, which may carry added tokens or a chat template.
    _op = __import__("os").path
    tok_src = args.model
    if args.adapter and _op.exists(_op.join(args.adapter, "tokenizer_config.json")):
        tok_src = args.adapter
        print(f"[sketch] tokenizer from adapter: {tok_src}", flush=True)
    tok = AutoTokenizer.from_pretrained(tok_src, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=False)
    if args.adapter:
        from peft import PeftModel
        print(f"[sketch] adapter: {args.adapter}", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    # Above 20B parameters the KV cache for batch_size * n_sketch sequences
    # does not fit on an 80 GB card, so the batch is reduced.
    n_par = sum(p.numel() for p in model.parameters())
    if n_par > 20e9 and args.batch_size > 2:
        print(f"[sketch] {n_par / 1e9:.0f}B params: batch_size "
              f"{args.batch_size} -> 2 (KV cache)", flush=True)
        args.batch_size = 2

    ctx = getattr(model.config, "max_position_embeddings", 2048) or 2048
    # prompt and completion share the position table, so the completion gets at most half
    if gen_budget(args.max_new_tokens, ctx) < args.max_new_tokens:
        print(f"[sketch] max_new_tokens {args.max_new_tokens} -> {ctx // 2} "
              f"(model context is {ctx})", flush=True)
        args.max_new_tokens = gen_budget(args.max_new_tokens, ctx)
    max_prompt = max(256, ctx - args.max_new_tokens - 8)

    prompts = [build_prompt(tok, q, args) for q in df["question"]]
    all_sketches = [[] for _ in range(len(prompts))]
    sup_ids = None
    if args.suppress_added_specials:
        keep = {tok.eos_token_id, tok.pad_token_id}
        sup_ids = sorted(i for i in tok.get_added_vocab().values()
                         if i not in keep) or None
        print(f"[sketch] suppressing {sup_ids}", flush=True)
    n_trunc = [0]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out + ".ckpt.json"
    if _op.exists(ckpt_path):
        try:
            _ck = json.load(open(ckpt_path))
        except Exception as _e:
            print(f"[sketch] checkpoint unreadable ({_e}), starting fresh",
                  flush=True)
            _ck = {}
        if (_ck.get("n_sketch") == args.n_sketch
                and _ck.get("n_items") == len(prompts)):
            for _k, _v in _ck["sketches"].items():
                all_sketches[int(_k)] = _v
            print(f"[sketch] resuming from checkpoint: "
                  f"{len(_ck['sketches'])}/{len(prompts)} items already done",
                  flush=True)
        else:
            print("[sketch] checkpoint shape mismatch, ignoring it", flush=True)
    _done = {i: sk for i, sk in enumerate(all_sketches)
             if sk and len(sk) == args.n_sketch}
    pending = [i for i in range(len(prompts)) if i not in _done]
    print(f"[sketch] {len(pending)}/{len(prompts)} items still to generate",
          flush=True)
    for start in range(0, len(pending), args.batch_size):
        idxs = pending[start:start + args.batch_size]
        chunk = [prompts[i] for i in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_prompt).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=args.temperature,
                top_p=args.top_p,
                num_return_sequences=args.n_sketch,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tok.pad_token_id,
                suppress_tokens=sup_ids,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for i in range(len(chunk)):
            block = texts[i * args.n_sketch:(i + 1) * args.n_sketch]
            cleaned = []
            for t in block:
                vis, trunc = clean_sketch(t, args.max_sketch_chars)
                n_trunc[0] += int(trunc)
                cleaned.append(vis)
            all_sketches[idxs[i]] = cleaned
            _done[idxs[i]] = cleaned
        _tmp = ckpt_path + ".tmp"
        with open(_tmp, "w") as _fh:
            json.dump({"n_sketch": args.n_sketch, "n_items": len(prompts),
                       "sketches": {str(k): v for k, v in _done.items()}}, _fh)
            _fh.flush()
            os.fsync(_fh.fileno())
        os.replace(_tmp, ckpt_path)
        done = min(start + args.batch_size, len(pending))
        print(f"  {done}/{len(pending)} pending "
              f"({len(_done)}/{len(prompts)} total)", flush=True)

    assert len(all_sketches) == n_expected, "row count changed during generation"
    bad = [i for i, s in enumerate(all_sketches) if len(s) != args.n_sketch]
    assert not bad, f"{len(bad)} items did not get {args.n_sketch} sketches"
    n_empty = sum(1 for s in all_sketches if not any(x.strip() for x in s))
    n_gen = n_expected * args.n_sketch
    print(f"[sketch] items with all-empty sketches: {n_empty}/{n_expected}")
    print(f"[sketch] generations salvaged from an unclosed <think>: "
          f"{n_trunc[0]}/{n_gen}")
    mean_chars = (sum(len(x) for s in all_sketches for x in s) / max(1, n_gen))
    print(f"[sketch] mean sketch length: {mean_chars:.0f} chars")

    # a mostly-empty sketch file would quietly turn into the composer-alone baseline
    if n_empty > args.allow_empty_frac * n_expected:
        raise SystemExit(
            f"[sketch] ABORT: {n_empty}/{n_expected} items have no usable "
            f"sketch at all. Nothing written. Usual cause: the model spent the "
            f"whole {args.max_new_tokens}-token budget inside <think>. Re-run "
            f"with --thinking 0, or with a larger --max-new-tokens if this "
            f"model is supposed to think.")
    if n_trunc[0] > 0.5 * n_gen:
        print(f"[sketch] WARNING: {n_trunc[0]}/{n_gen} generations never "
              f"closed <think>; sketches are reasoning traces, not answers. "
              f"Consider raising --max-new-tokens.")

    outdf = df[["id", "subset", "question", "answer", "variant"]].copy()
    outdf["n_sketch"] = args.n_sketch
    outdf["sketches"] = [json.dumps(s) for s in all_sketches]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    _otmp = args.out + ".part.xlsx"
    outdf.to_excel(_otmp, index=False)
    os.replace(_otmp, args.out)
    if _op.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"[sketch] wrote {args.out}  rows={len(outdf)}")


if __name__ == "__main__":
    main()
