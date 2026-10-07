#!/usr/bin/env python3
"""Fully fine-tune a base LM without a chat template (GPT-2, SmolLM-135M) on the DRAT SFT set.

Chat examples become "Anchors: a, b, c, d\\nTen nouns:" prompts; the loss covers
the completion tokens only.

Usage:  python drat/scripts/train_gpt2_drat.py --out drat/models/gpt2_drat_ce
"""
import argparse, json, re
from pathlib import Path
import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer, Trainer,
                          TrainingArguments)

ANCH_RE = re.compile(r'\(([^)]*)\)')

def to_plain(example):
    user = next(m["content"] for m in example["messages"] if m["role"] == "user")
    asst = next(m["content"] for m in example["messages"] if m["role"] == "assistant")
    m = ANCH_RE.search(user)
    anchors = [w.strip().strip('"') for w in m.group(1).split(",")][:4]
    prompt = f"Anchors: {', '.join(anchors)}\nTen nouns:"
    completion = " " + asst.strip()
    return prompt, completion

class DratDS(Dataset):
    def __init__(self, examples, tok, max_len=96):
        self.items = []
        for e in examples:
            p, c = to_plain(e)
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ci = tok(c, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
            ids = (pi + ci)[:max_len]
            labels = ([-100] * len(pi) + ci)[:max_len]
            self.items.append({"input_ids": ids, "labels": labels})
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]

def collate(batch, pad_id):
    L = max(len(b["input_ids"]) for b in batch)
    ids, labs, att = [], [], []
    for b in batch:
        n = L - len(b["input_ids"])
        ids.append(b["input_ids"] + [pad_id] * n)
        labs.append(b["labels"] + [-100] * n)
        att.append([1] * len(b["input_ids"]) + [0] * n)
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labs),
            "attention_mask": torch.tensor(att)}

class CompletionTrainer(Trainer):
    """Fine-tune all weights with cross-entropy on the completion tokens."""
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.logits[:, :-1, :]
        labels = labels[:, 1:]
        mask = labels != -100
        fl = logits[mask]; fy = labels[mask]
        loss = torch.nn.functional.cross_entropy(fl, fy)
        return (loss, outputs) if return_outputs else loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--data", default="drat/data/drat_sft.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--loss", choices=["ce"], default="ce")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-length", type=int, default=96, help="tokens of prompt plus completion")
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup ratio")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model)

    ex = [json.loads(l) for l in open(args.data) if l.strip()]
    import random; random.Random(args.seed).shuffle(ex)
    n_val = max(1, int(len(ex) * args.val_frac))
    val, train = DratDS(ex[:n_val], tok, args.max_length), DratDS(ex[n_val:], tok, args.max_length)
    print(f"loss={args.loss} | train {len(train)} / val {len(val)}", flush=True)

    targs = TrainingArguments(output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr, lr_scheduler_type="cosine", warmup_ratio=args.warmup,
        logging_steps=10, eval_strategy="epoch", save_strategy="no",
        bf16=torch.cuda.is_available(), report_to="none", seed=args.seed)
    tr = CompletionTrainer(model=model, args=targs, train_dataset=train, eval_dataset=val,
                    data_collator=lambda b: collate(b, tok.pad_token_id))
    tr.train()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.out); tok.save_pretrained(args.out)
    print("saved ->", args.out, flush=True)

if __name__ == "__main__":
    main()