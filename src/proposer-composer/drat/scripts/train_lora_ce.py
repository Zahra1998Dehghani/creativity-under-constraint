#!/usr/bin/env python3
"""Cross-entropy LoRA fine-tune of a chat model on a DRAT SFT set.

The loss covers only the assistant completion; prompt tokens are masked.

Usage:
    python drat/scripts/train_lora_ce.py --model Qwen/Qwen3-1.7B --out drat/models/qwen3_1.7b_drat_ce_lora
    python drat/scripts/train_lora_ce.py --model Qwen/Qwen3-32B --data drat/data/drat_sft_qwen32.jsonl \\
        --out drat/models/qwen3_32b_drat_ce_lora --batch-size 1 --grad-accum 8 --grad-checkpointing
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def load_jsonl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def split_prompt_completion(tok, messages):
    """Split a conversation into (prompt, completion) that join to its full chat-template rendering."""
    full = tok.apply_chat_template(messages, tokenize=False)
    prompt = tok.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    if not full.startswith(prompt):
        raise ValueError("the chat template does not render the prompt as a prefix of the conversation")
    return prompt, full[len(prompt):]


def target_modules(model):
    names = {n.split(".")[-1] for n, _ in model.named_modules()}
    return TARGET_MODULES if all(m in names for m in TARGET_MODULES) else "all-linear"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=Path("drat/data/drat_sft.jsonl"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=1, help="gradient accumulation steps (8 for the 32B models)")
    ap.add_argument("--grad-checkpointing", action="store_true", help="gradient checkpointing (the 32B models on one GPU)")
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup as a fraction of the training steps")
    args = ap.parse_args()

    print("CUDA:", torch.cuda.is_available(),
          "| GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows = []
    for ex in load_jsonl(args.data):
        prompt, completion = split_prompt_completion(tok, ex["messages"])
        rows.append({"prompt": prompt, "completion": completion})
    ds = Dataset.from_list(rows).shuffle(seed=args.seed)
    n_val = max(1, int(len(ds) * args.val_frac))
    val, train = ds.select(range(n_val)), ds.select(range(n_val, len(ds)))

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    if args.grad_checkpointing:
        model.config.use_cache = False
        model.enable_input_require_grads()
    tm = target_modules(model)
    print(f"model={args.model} | target_modules={tm} | loss=cross-entropy on the completion | "
          f"train {len(train)} / val {len(val)}", flush=True)

    lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=tm)
    # warmup fraction: `warmup_ratio` up to transformers 4.x, a fractional `warmup_steps` from 5.x
    warmup = ({"warmup_ratio": args.warmup} if "warmup_ratio" in inspect.signature(SFTConfig.__init__).parameters
              else {"warmup_steps": args.warmup})
    cfg = SFTConfig(
        output_dir=str(args.out),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.grad_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        **warmup,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        bf16=torch.cuda.is_available(),
        report_to="none",
        completion_only_loss=True,
        max_length=args.max_length,
        seed=args.seed,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=val,
                         peft_config=lora, processing_class=tok)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    print("saved CE LoRA adapter ->", args.out, flush=True)


if __name__ == "__main__":
    main()
