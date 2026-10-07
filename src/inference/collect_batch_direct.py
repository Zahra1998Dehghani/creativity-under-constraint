#!/usr/bin/env python3
"""
Collect a finished OpenAI batch for the 'omega' dataset without the full inference script.
Checks that each row's submitted prompt matches the rebuilt question before writing anything.

Usage:
    python inference/collect_batch_direct.py \\
        --batch-info-file outputs_omega_var5_tok2048/batch_info_omega_gpt-5.4-mini_effort-low.json

    python inference/collect_batch_direct.py --batch-info-file ... --no-verify
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

_ILLEGAL_XLSX_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_XLSX_CELL_CAP = 32000
SEPS = ("_recipient_symbolic_", "_symbolic_", "_variant_")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# Project root is the src folder (this file lives in src/inference/); BENCH_ROOT overrides it.
PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))


def bench_root() -> Path:
    return PROJECT_ROOT


def save_xlsx(df: pd.DataFrame, path: Path) -> None:
    clean = df.copy()
    for col in clean.columns:
        clean[col] = clean[col].map(
            lambda v: _ILLEGAL_XLSX_RE.sub("", v) if isinstance(v, str) else v)
    path.parent.mkdir(parents=True, exist_ok=True)
    clean.to_excel(path, index=False)


# row-order replication (must match closed_source_inference.load_version)

def build_sym_id_map(sym_ids, orig_ids):
    first = sym_ids.iloc[0]
    if first in orig_ids:
        return None, ""
    for sep in SEPS:
        if sep in first and first.split(sep)[0] in orig_ids:
            m: dict = {}
            for raw in sym_ids:
                m.setdefault(raw.split(sep)[0], []).append(raw)
            return m, sep
    return None, ""


def select_rows(df, chosen_ids, seed, keep_all, sym_id_map):
    """Select rows by position exactly as load_version() does."""
    rng = random.Random(seed)
    ids = df["id"].astype(str)
    groups: dict = {}
    for pos, val in enumerate(ids):
        groups.setdefault(val, []).append(pos)

    positions = []
    for cid in chosen_ids:
        if sym_id_map is not None:
            cand = []
            for raw in sym_id_map.get(cid, []):
                cand.extend(groups.get(raw, []))
        else:
            cand = groups.get(cid, [])
        if not cand:
            continue
        if keep_all:
            positions.extend(cand)
        else:
            positions.append(rng.choice(cand))
    return df.iloc[positions].reset_index(drop=True)


# download helpers

def fetch_file(client, file_id: str, dest: Path, label: str) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        log(f"{label}: cached ({dest.stat().st_size/1e6:.1f} MB) -> {dest.name}")
        return dest
    log(f"{label}: downloading {file_id} ...")
    t0 = time.time()
    content = client.files.content(file_id)
    data = content.read() if hasattr(content, "read") else content.content
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    log(f"{label}: {len(data)/1e6:.1f} MB in {time.time()-t0:.1f}s -> {dest.name}")
    return dest


def parse_jsonl(path: Path) -> dict:
    out = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                r = json.loads(line)
                out[r["custom_id"]] = r
    return out


def strip_fence(text: str) -> str:
    """Remove a code fence that wraps the whole answer, or a leading ```json block (its content is the answer); any other fence is left as is."""
    text = (text or "").strip()
    if not text.startswith("```"):
        return text
    parts = text.split("```")
    if len(parts) < 3:
        return text
    block = parts[1]
    first, nl, rest = block.partition("\n")
    tag = first.strip()
    if re.fullmatch(r"[A-Za-z0-9_+-]*", tag):            # a bare language tag line
        body = rest if nl else ""
    elif re.match(r"json(?![A-Za-z0-9])", block, re.I):   # ```json{...} on one line
        tag, body = "json", block[4:]
    else:
        tag, body = "", block
    whole = len(parts) == 3 and parts[2].strip() == ""
    if whole or tag.lower() == "json":
        return body.strip()
    return text


# main

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-info-file", type=Path, required=True)
    ap.add_argument("--variants-dir", type=Path,
                    default=bench_root() / "Omega-Symbolic" / "variants5p_matched",
                    help="folder with omega_original.xlsx / omega_symbolic.xlsx; must be "
                         "the one the batch was submitted from (see omega_variants_dir "
                         "in the batch info)")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--no-verify", action="store_true",
                    help="skip downloading the input file for alignment checking")
    ap.add_argument("--cache-dir", type=Path, default=None,
                    help="where to keep the downloaded jsonl (default: next to batch info)")
    args = ap.parse_args()

    info = json.loads(args.batch_info_file.read_text(encoding="utf-8"))
    if info.get("omega_variants_dir") and "--variants-dir" not in " ".join(sys.argv[1:]):
        args.variants_dir = bench_root() / "Omega-Symbolic" / info["omega_variants_dir"]
    cache = args.cache_dir or args.batch_info_file.parent / "batch_cache"
    log(f"batch    : {info['batch_id']}")
    log(f"model    : {info['model']}")
    log(f"versions : {info.get('versions')}")

    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        print("[ERROR] OPENAI_API_KEY is not set"); return 1
    client = OpenAI(api_key=key, timeout=args.timeout, max_retries=0)

    log("retrieving batch ...")
    batch = client.batches.retrieve(info["batch_id"])
    log(f"status={batch.status}  counts={batch.request_counts}")
    if batch.status != "completed":
        print(f"[ERROR] batch is {batch.status}, not completed"); return 1

    results = parse_jsonl(fetch_file(client, batch.output_file_id,
                                     cache / f"{info['batch_id']}_output.jsonl",
                                     "output"))
    log(f"parsed {len(results)} result rows")

    inputs = {}
    if not args.no_verify and info.get("file_id"):
        inputs = parse_jsonl(fetch_file(client, info["file_id"],
                                        cache / f"{info['batch_id']}_input.jsonl",
                                        "input"))
        log(f"parsed {len(inputs)} input rows (for alignment check)")

    # rebuild the source frames in submit-time order
    log("rebuilding source rows ...")
    orig_df = pd.read_excel(args.variants_dir / "omega_original.xlsx")
    sym_df = pd.read_excel(args.variants_dir / "omega_symbolic.xlsx")
    orig_ids = set(orig_df["id"].astype(str))
    sym_map, sep = build_sym_id_map(sym_df["id"].astype(str), orig_ids)
    log(f"variant id suffix: {sep!r}" if sep else "variant ids identical to originals")

    ids_file = info.get("sample_ids_file")
    if not ids_file or not Path(ids_file).exists():
        print(f"[ERROR] sample ids file from batch info not found: {ids_file}"); return 1
    chosen = [str(i) for i in json.loads(Path(ids_file).read_text())["ids"]]
    n_used = info.get("sample_n") or len(chosen)
    chosen = chosen[:n_used]
    seed = info.get("sample_seed", 42)
    log(f"{len(chosen)} sampled ids, seed={seed}")

    all_variants = info.get("all_variants", True)
    frames = {}
    for v in info["versions"]:
        src = orig_df if v == "original" else sym_df
        keep_all = all_variants and v in ("symbolic", "noop_symbolic")
        smap = sym_map if v in ("symbolic", "noop_symbolic") else None
        frames[v] = select_rows(src, chosen, seed, keep_all, smap)
        log(f"  {v:10s} {len(frames[v])} rows")

    # alignment verification
    if inputs:
        log("verifying alignment (prompt sent == question at that index) ...")
        bad = 0
        for v, df in frames.items():
            for idx, row in df.iterrows():
                req = inputs.get(f"{v}__idx{idx}")
                if req is None:
                    continue
                sent = req["body"]["messages"][-1]["content"]
                if str(sent).strip() != str(row["question"]).strip():
                    bad += 1
                    if bad <= 3:
                        print(f"  MISMATCH {v} idx={idx} id={row['id']}")
                        print(f"    sent : {str(sent)[:110]!r}")
                        print(f"    sheet: {str(row['question'])[:110]!r}")
        if bad:
            print(f"\n[ABORT] {bad} row(s) misaligned. Nothing was written.")
            print("The rebuilt row order does not match what was submitted, so answers")
            print("would be attached to the wrong questions.")
            return 1
        log("alignment OK - every prompt matches its row")
    else:
        log("alignment check SKIPPED (no input file id / --no-verify)")

    # write sheets
    for v, df in frames.items():
        out_path = Path(info["output_files"][v])
        n_ok = n_empty = n_err = 0
        cols = {c: [] for c in ("prompt_used", "model_answer", "generation_status",
                                "error_message", "reasoning", "input_tokens",
                                "output_tokens", "reasoning_tokens", "total_tokens")}
        for idx in range(len(df)):
            r = results.get(f"{v}__idx{idx}")
            prompt = ""
            if inputs:
                req = inputs.get(f"{v}__idx{idx}")
                if req:
                    prompt = req["body"]["messages"][-1]["content"]
            if not prompt:
                prompt = str(df.at[idx, "question"])

            if r is None or r.get("error"):
                cols["model_answer"].append("")
                cols["generation_status"].append("error")
                cols["error_message"].append(str(r.get("error") if r else "missing"))
                for k in ("reasoning",):
                    cols[k].append("")
                for k in ("input_tokens", "output_tokens", "reasoning_tokens", "total_tokens"):
                    cols[k].append(0)
                n_err += 1
            else:
                body = r["response"]["body"]
                msg = body["choices"][0]["message"]
                text = strip_fence(msg.get("content") or "")
                usage = body.get("usage", {}) or {}
                det = usage.get("completion_tokens_details", {}) or {}
                has = bool(text.strip())
                cols["model_answer"].append(text)
                cols["generation_status"].append("success" if has else "empty")
                cols["error_message"].append("" if has else "empty model_answer")
                cols["reasoning"].append(str(msg.get("reasoning")
                                              or msg.get("reasoning_content") or "")[:_XLSX_CELL_CAP])
                cols["input_tokens"].append(usage.get("prompt_tokens", 0))
                cols["output_tokens"].append(usage.get("completion_tokens", 0))
                cols["reasoning_tokens"].append(det.get("reasoning_tokens", 0))
                cols["total_tokens"].append(usage.get("total_tokens", 0))
                n_ok += has
                n_empty += (not has)
            cols["prompt_used"].append(prompt)

        for c, vals in cols.items():
            df[c] = vals
        df["model_name"] = info["model"]
        df["dataset_name"] = "omega"
        df["eval_version"] = v
        df["generation_seconds"] = 0.0

        save_xlsx(df, out_path)
        log(f"{v:10s} success={n_ok} empty={n_empty} error={n_err} -> {out_path}")

    log("done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())