#!/usr/bin/env python3
"""Composer stage: the large model answers each item, optionally given proposer drafts.

Usage:
    python drat/scripts/omega_synth.py --dataset char --model Qwen/Qwen3-32B \\
        --out drat/outputs/omega/syn/char__qwen32__none.xlsx
"""
from __future__ import annotations
import os

import argparse
import csv
import io
import json
import re
import sys
import time
import traceback
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

SYSTEM = (
    "You are a careful mathematician. Solve the problem and obey every "
    "constraint stated in it exactly. Do not restate the constraints. "
    "Put your final answer in \\boxed{}."
)
# no length instruction here; length limits come only from the question text

SKETCH_BLOCK = os.environ.get("SKETCH_BLOCK_OVERRIDE") or (
    "\n\n---\n"
    "A smaller model produced these draft attempts. They may be wrong, "
    "incomplete, or may themselves violate the constraints. Use them only as "
    "raw material; your own response must satisfy every constraint above.\n"
    "{drafts}\n"
    "---\n"
    "Now give your own response."
)


def strip_think(text: str) -> str:
    """Remove closed <think> blocks; an unclosed one is kept without its tags."""
    if "<think>" not in text:
        return text.strip()
    closed = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    if "<think>" not in closed and closed.strip():
        return closed.strip()
    return re.sub(r"</?think>", " ", text, flags=re.S).strip()


def build_user(question: str, sketches, tok=None, per_sketch=0):
    if not sketches:
        return question
    if tok is not None and per_sketch > 0:
        trimmed = []
        for s in sketches:
            ids = tok(str(s), add_special_tokens=False)["input_ids"]
            trimmed.append(tok.decode(ids[:per_sketch]) if len(ids) > per_sketch
                           else str(s))
        sketches = trimmed
    drafts = "\n".join(f"[{i+1}] {s.strip()}" for i, s in enumerate(sketches)
                       if str(s).strip())
    if not drafts:
        return question
    return question + SKETCH_BLOCK.format(drafts=drafts)


def prompt_budget(ctx, max_new_tokens, args):
    """Return the (max_prompt, per_draft) token budgets for context length ctx."""
    max_prompt = max(256, min(args.max_prompt_tokens, ctx - max_new_tokens - 8))
    per_draft = max(args.min_draft_tokens,
                    (max_prompt - args.prompt_reserve) // max(1, args.n_drafts))
    return max_prompt, per_draft


def load_sketch_map(path, df, dataset):
    """Read a sketch file and check that it matches these items."""
    if not path or path == "-":
        print("[synth] no sketches -- composer-alone baseline", flush=True)
        return {}
    skdf = pd.read_excel(path)
    sk_ids = set(skdf["id"].astype(str))
    want = set(df["id"].astype(str))
    missing = want - sk_ids
    assert not missing, (f"sketch file {path} is missing {len(missing)} of "
                         f"{len(want)} ids, e.g. {sorted(missing)[:3]}")
    if "variant" in skdf.columns:
        got = set(skdf["variant"].astype(str))
        assert got == {dataset}, (
            f"sketch file was built on variant(s) {got}, not {dataset!r} "
            f"-- wrong file wired in the manifest")
    sk_map = {}
    for _id, raw in zip(skdf["id"].astype(str), skdf["sketches"]):
        try:
            sk_map[_id] = json.loads(raw) if isinstance(raw, str) else []
        except json.JSONDecodeError:
            sk_map[_id] = [str(raw)]
    print(f"[synth] sketches from {path} ({len(sk_map)} ids, {dataset})",
          flush=True)
    return sk_map


def run_condition(model, tok, df, dataset, sketches, out_path, reps, args):
    """Generate and write one condition; raise on any integrity failure."""
    n_items = len(df)
    sk_map = load_sketch_map(sketches, df, dataset)
    # same token budget for every variant; hit_cap records truncation
    mnt = args.max_new_tokens or 2048
    # each draft gets an equal share of the prompt budget, minus a reserve for the question
    _ctx = getattr(model.config, "max_position_embeddings", 4096) or 4096
    max_prompt, per_sketch = prompt_budget(_ctx, mnt, args)
    print(f"[synth] ctx={_ctx} max_new={mnt} max_prompt={max_prompt} "
          f"per_sketch={per_sketch}", flush=True)
    # HF rejects temperature=0 with do_sample=True; greedy runs use reps=1
    if args.temperature and args.temperature > 0:
        gen_kw = dict(do_sample=True, temperature=args.temperature, top_p=args.top_p)
    else:
        gen_kw = dict(do_sample=False)
        if reps != 1:
            print(f"[synth] greedy: reps {reps} -> 1 (copies otherwise)",
                  flush=True)
            reps = 1
    print(f"[synth] dataset={dataset} items={n_items} reps={reps} "
          f"max_new={mnt} -> {out_path}", flush=True)

    prompts = []
    for _, r in df.iterrows():
        user = build_user(r["question"], sk_map.get(str(r["id"]), []),
                          tok=tok, per_sketch=per_sketch)
        msgs = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": user}]
        try:
            p = tok.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True,
                                        enable_thinking=bool(args.thinking))
        except TypeError:
            p = tok.apply_chat_template(msgs, tokenize=False,
                                        add_generation_prompt=True)
        prompts.append(p)

    responses = [[] for _ in range(n_items)]
    ntoks = [[] for _ in range(n_items)]
    ckpt_path = str(out_path) + ".ckpt.json"
    if os.path.exists(ckpt_path):
        try:
            _ck = json.load(open(ckpt_path))
        except Exception as _e:
            print(f"[synth] checkpoint unreadable ({_e}), starting fresh",
                  flush=True)
            _ck = {}
        if _ck.get("n_items") == n_items and _ck.get("reps") == reps:
            for _k, _v in _ck["responses"].items():
                responses[int(_k)] = _v
            for _k, _v in _ck["ntoks"].items():
                ntoks[int(_k)] = _v
            print(f"[synth] resuming from checkpoint: "
                  f"{len(_ck['responses'])}/{n_items} items already done",
                  flush=True)
        else:
            print("[synth] checkpoint shape mismatch, ignoring it", flush=True)
    _have = {i for i in range(n_items) if len(responses[i]) == reps}
    pending = [i for i in range(n_items) if i not in _have]
    t0 = time.time()
    for start in range(0, len(pending), args.batch_size):
        idxs = pending[start:start + args.batch_size]
        chunk = [prompts[i] for i in idxs]
        enc = tok(chunk, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_prompt).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                **gen_kw,
                num_return_sequences=reps,
                max_new_tokens=mnt,
                pad_token_id=tok.pad_token_id,
            )
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        # tokens produced per sequence, to tell truncation apart from a wrong answer
        pad = tok.pad_token_id
        if pad is None:
            lens = [int(gen.shape[1])] * int(gen.shape[0])
        else:
            lens = (gen != pad).sum(dim=1).tolist()
        for i in range(len(chunk)):
            block = texts[i * reps:(i + 1) * reps]
            responses[idxs[i]] = [strip_think(t) for t in block]
            ntoks[idxs[i]] = [int(x) for x in lens[i * reps:(i + 1) * reps]]
        _ok = [j for j in range(n_items) if len(responses[j]) == reps]
        _tmp = ckpt_path + ".tmp"
        with open(_tmp, "w") as _fh:
            json.dump({"n_items": n_items, "reps": reps,
                       "responses": {str(j): responses[j] for j in _ok},
                       "ntoks": {str(j): ntoks[j] for j in _ok}}, _fh)
            _fh.flush()
            os.fsync(_fh.fileno())
        os.replace(_tmp, ckpt_path)
        done = min(start + args.batch_size, len(pending))
        el = time.time() - t0
        eta = el / max(1, done) * (len(pending) - done)
        print(f"  {done}/{len(pending)} pending ({len(_ok)}/{n_items} total)"
              f"  [{el/60:.1f} min elapsed, {eta/60:.1f} min left]", flush=True)

    bad = [i for i, r in enumerate(responses) if len(r) != reps]
    assert not bad, f"{len(bad)} items did not get {reps} reps"

    flat = [t for rr in responses for t in rr]
    n_blank = sum(1 for t in flat if not t.strip())
    mean_w = sum(len(t.split()) for t in flat) / max(1, len(flat))
    print(f"[synth] blank responses: {n_blank}/{len(flat)}  "
          f"mean length: {mean_w:.1f} words", flush=True)
    if n_blank > 0.25 * len(flat):
        raise RuntimeError(
            f"ABORT: {n_blank}/{len(flat)} responses are empty. Nothing "
            f"written. This would score as a near-total failure that is an "
            f"artefact of generation, not of the model's ability.")

    rows = []
    for (_, r), rr, nn in zip(df.iterrows(), responses, ntoks):
        for k, text in enumerate(rr):
            nt = nn[k] if k < len(nn) else -1
            rows.append({"id": r["id"], "subset": r["subset"],
                         "variant": r["variant"], "rep": k,
                         "gen_tokens": nt, "hit_cap": bool(nt >= mnt),
                         "response": text[:args.max_response_chars]})
    n_cap = sum(1 for row in rows if row["hit_cap"])
    print(f"[synth] hit the {mnt}-token cap: {n_cap}/{len(rows)}"
          f" ({100.0 * n_cap / max(1, len(rows)):.1f}%)", flush=True)
    if n_cap > 0.10 * len(rows):
        print("[synth] !! more than 10% of responses were cut off at the cap. "
              "`correct` and `has_boxed` are biased low for this condition; "
              "check gen_tokens before quoting either number.", flush=True)
    outdf = pd.DataFrame(rows)
    assert len(outdf) == n_items * reps, (
        f"expected {n_items * reps} rows, got {len(outdf)}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    # write to a ".part" file and rename, so a killed job leaves no partial *.xlsx
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        outdf.to_excel(xw, index=False)
    tmp = Path(str(out_path) + ".part")
    tmp.write_bytes(buf.getvalue())
    tmp.replace(out_path)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print(f"[synth] wrote {out_path}  rows={len(outdf)} "
          f"({n_items} items x {reps} reps)  in {(time.time()-t0)/60:.1f} min",
          flush=True)


def load_model(model_id, adapter=None):
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto",
        trust_remote_code=True)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
        print(f"[synth] merged adapter: {adapter}", flush=True)
    model.eval()
    print(f"[synth] model loaded in {time.time()-t0:.1f} s from {model_id}",
          flush=True)
    return model, tok


def read_manifest(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def build_parser():
    ap = argparse.ArgumentParser()
    # single-condition mode
    ap.add_argument("--dataset", default=None, choices=list(oc.FILES))
    ap.add_argument("--model", default=None)
    ap.add_argument("--adapter", default=None,
                    help="LoRA adapter to merge into the composer")
    ap.add_argument("--sketches", default=None,
                    help="omit for the `none` baseline")
    ap.add_argument("--out", default=None)
    # group mode
    ap.add_argument("--manifest", default=None,
                    help="omega_synth_manifest.tsv: run a whole group of "
                         "conditions on a single model load")
    ap.add_argument("--group", default=None,
                    help="value of the manifest's `group` column")
    ap.add_argument("--model-path", default=None,
                    help="group mode: load from here (e.g. a staged copy on "
                         "node-local disk) instead of the manifest's model id")
    # shared
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--reps", type=int, default=1)
    # 0.0 means greedy decoding with reps forced to 1
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95,
                    help="nucleus mass when --temperature > 0")
    ap.add_argument("--max-new-tokens", type=int, default=2048,
                    help="generation budget on every variant (0 = 2048)")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096,
                    help="upper cap of the prompt length in tokens")
    ap.add_argument("--n-drafts", type=int, default=5,
                    help="number of drafts the prompt budget is split over")
    ap.add_argument("--prompt-reserve", type=int, default=256,
                    help="prompt tokens kept for the question and instructions "
                         "before the split")
    ap.add_argument("--min-draft-tokens", type=int, default=64,
                    help="floor of the per-draft token budget")
    ap.add_argument("--max-response-chars", type=int, default=30000,
                    help="responses are stored up to this many characters")
    # sized for a 32B bf16 model on an 80 GB card
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--thinking", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    # single condition
    if not args.manifest:
        if not (args.dataset and args.model and args.out):
            ap.error("single-condition mode needs --dataset --model --out")
        df = oc.load_variant(args.dataset, args.omega_dir)
        if args.limit:
            df = df.head(args.limit)
        model, tok = load_model(args.model, args.adapter)
        run_condition(model, tok, df, args.dataset, args.sketches, args.out,
                      args.reps, args)
        return

    # group
    if not args.group:
        ap.error("--manifest requires --group")
    rows = [r for r in read_manifest(args.manifest) if r["group"] == args.group]
    if not rows:
        raise SystemExit(f"[synth] no rows with group={args.group!r} in "
                         f"{args.manifest}")

    models = {r["composer_model"] for r in rows}
    assert len(models) == 1, (f"group {args.group} spans several models "
                              f"{models} -- the manifest builder is wrong")
    datasets = {r["dataset"] for r in rows}
    assert len(datasets) == 1, (f"group {args.group} spans several datasets "
                                f"{datasets} -- the manifest builder is wrong")
    model_id = args.model_path or models.pop()
    dataset = datasets.pop()

    todo = [r for r in rows if not Path(r["out_xlsx"]).exists()]
    print(f"[synth] group={args.group} dataset={dataset} "
          f"conditions={len(rows)} todo={len(todo)} "
          f"(skipping {len(rows) - len(todo)} already generated)", flush=True)

    # a condition whose sketch file never got written is skipped, not fatal
    runnable, skipped = [], []
    for r in todo:
        sk = r["sketches"]
        if sk != "-" and not Path(sk).exists():
            skipped.append((r["proposer_key"], f"sketch file missing: {sk}"))
        else:
            runnable.append(r)
    for pk, why in skipped:
        print(f"[synth] SKIP {pk}: {why}", flush=True)

    if not runnable:
        print("[synth] nothing left to do for this group.", flush=True)
        return

    df = oc.load_variant(dataset, args.omega_dir)
    if args.limit:
        df = df.head(args.limit)
    model, tok = load_model(model_id, args.adapter)

    done, failed = [], []
    for n, r in enumerate(runnable, 1):
        cond = Path(r["out_xlsx"]).stem
        print(f"\n########## [{n}/{len(runnable)}] {cond} ##########",
              flush=True)
        try:
            run_condition(model, tok, df, dataset, r["sketches"],
                          r["out_xlsx"], int(r["reps"]), args)
            done.append(cond)
        except Exception as e:                             # noqa: BLE001
            failed.append((cond, f"{type(e).__name__}: {e}"))
            traceback.print_exc()
            print(f"[synth] CONDITION FAILED: {cond}", flush=True)
            # two failures and no success usually means a model or setup problem
            if len(failed) >= 2 and not done:
                print("[synth] first two conditions both failed - aborting "
                      "the group rather than repeating the same error 20 "
                      "more times.", flush=True)
                break

    print(f"\n[synth] group {args.group}: {len(done)} ok, "
          f"{len(failed)} failed, {len(skipped)} skipped")
    for cond, why in failed:
        print(f"   FAILED  {cond}: {why}")
    for pk, why in skipped:
        print(f"   SKIPPED {pk}: {why}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
