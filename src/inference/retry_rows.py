#!/usr/bin/env python3
"""
Re-run selected rows (blank, error or capped) of finished answer files through an
API and write the answers back in place, in real time or via the OpenAI Batch API.

Usage (from src):
    python inference/retry_rows.py --files "outputs/omnimath_constraint/*/*_gpt-5.5_n200_seed42_answers.xlsx" \\
        --model-name gpt-5.5 --rows blank --max-output-tokens 8192 --batch submit
    python inference/retry_rows.py --files "outputs_replication_2048/deepseekv4/omnimath_constraint/*/*_answers.xlsx" \\
        --model-name deepseek-ai/DeepSeek-V4-Flash --provider gateway --rows error
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import closed_source_inference as cs  # noqa: E402

KEY_ENV_DEFAULT = {"openai": "OPENAI_API_KEY", "openrouter": "OPENROUTER_API_KEY",
                   "gateway": "LLMAPI_KEY"}
TOKEN_PARAM_DEFAULT = {"openai": "max_completion_tokens", "gateway": "max_tokens",
                       "openrouter": "both"}
# output cap of the retry that wrote a row's model_answer (read by
# common/score_constraint.py)
RETRY_CAP_COLUMN = "retry_max_output_tokens"


# row selection

def _blank(series: pd.Series) -> pd.Series:
    return series.isna() | (series.astype(str).str.strip() == "")


def select_rows(df: pd.DataFrame, args) -> List[int]:
    """Return row indices to redo, by the --rows criteria (union)."""
    mask = pd.Series(False, index=df.index)
    if "blank" in args.rows:
        mask |= _blank(df[args.answer_column]) if args.answer_column in df.columns \
            else pd.Series(True, index=df.index)
    if "error" in args.rows:
        mask |= df["generation_status"].astype(str).str.strip() == "error"
    if "capped" in args.rows:
        capped = df[args.capped_column] == True if args.capped_column in df.columns \
            else pd.Series(False, index=df.index)
        prev = df[args.answer_column] if args.answer_column in df.columns \
            else pd.Series([None] * len(df), index=df.index)
        mask |= capped & _blank(prev)
    return df.index[mask].tolist()


def load_todo(args) -> Dict[str, Tuple[pd.DataFrame, List[int]]]:
    files: List[str] = []
    for g in args.files:
        files.extend(sorted(glob.glob(g)))
    if not files:
        sys.exit(f"no files match {args.files}")
    todo = {}
    for f in files:
        df = pd.read_excel(f).reset_index(drop=True)
        idx = [i for i in select_rows(df, args)
               if not _blank(pd.Series([df.at[i, "prompt_used"]])).iloc[0]]
        skipped = len(select_rows(df, args)) - len(idx)
        label = os.path.basename(os.path.dirname(f))
        print(f"{label:32s} rows to redo: {len(idx)}"
              + (f"  (skipped {skipped} without prompt_used)" if skipped else ""))
        if idx:
            todo[f] = (df, idx)
    print(f"\n{sum(len(v[1]) for v in todo.values())} rows in {len(todo)} files")
    return todo


# request building

def request_body(args, prompt: str) -> dict:
    body = cs.build_api_kwargs(args, prompt)
    n = body.pop("max_completion_tokens", None)
    body.pop("max_tokens", None)
    if args.token_param in ("max_tokens", "both"):
        body["max_tokens"] = n
    if args.token_param in ("max_completion_tokens", "both"):
        body["max_completion_tokens"] = n
    return body


def make_client(args) -> OpenAI:
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"${args.api_key_env} is not set")
    if args.provider == "openai":
        return OpenAI(api_key=key)
    return OpenAI(base_url=args.base_url, api_key=key)


def backup(f: str, args) -> None:
    if args.no_backup:
        return
    bak = f + ".bak"
    if not os.path.exists(bak):
        shutil.copy(f, bak)


def _prep_columns(df: pd.DataFrame, args) -> None:
    for c in (args.answer_column, "model_answer", "generation_status", "error_message"):
        if c in df.columns:
            df[c] = df[c].astype(object)
        elif c == args.answer_column:
            df[c] = pd.Series([pd.NA] * len(df), dtype=object)
    if args.answer_column == "model_answer":
        df[RETRY_CAP_COLUMN] = (df[RETRY_CAP_COLUMN].astype(object) if RETRY_CAP_COLUMN in df.columns
                                else pd.Series([pd.NA] * len(df), dtype=object))
    if "generation_seconds" in df.columns:
        df["generation_seconds"] = pd.to_numeric(
            df["generation_seconds"], errors="coerce").astype(float)
    if args.answer_column != "model_answer":
        for c in ("retry_finish", f"completion_tokens_{args.token_tag}",
                  f"reasoning_tokens_{args.token_tag}"):
            df[c] = df[c].astype(object) if c in df.columns \
                else pd.Series([pd.NA] * len(df), dtype=object)


def write_row(df: pd.DataFrame, i: int, text: str, args, secs=None,
              completion_tokens=None, reasoning_tokens=None) -> None:
    """Write one answer back, in place or into a separate --answer-column."""
    if args.answer_column == "model_answer":
        df.at[i, "model_answer"] = text
        df.at[i, "generation_status"] = "success" if text else "empty"
        df.at[i, RETRY_CAP_COLUMN] = args.max_output_tokens
        if "error_message" in df.columns:
            df.at[i, "error_message"] = ""
        if secs is not None and "generation_seconds" in df.columns:
            df.at[i, "generation_seconds"] = round(secs, 2)
        return
    df.at[i, args.answer_column] = text if text else pd.NA
    df.at[i, f"completion_tokens_{args.token_tag}"] = completion_tokens
    df.at[i, f"reasoning_tokens_{args.token_tag}"] = reasoning_tokens
    df.at[i, "retry_finish"] = (f"resubmitted_{args.max_output_tokens}" if text
                                else f"empty_{args.max_output_tokens}")


def finish_file(df: pd.DataFrame, f: str, args) -> None:
    if RETRY_CAP_COLUMN in df.columns:
        df[RETRY_CAP_COLUMN] = pd.to_numeric(df[RETRY_CAP_COLUMN], errors="coerce").astype("Int64")
    if args.answer_column != "model_answer":
        for c in (f"completion_tokens_{args.token_tag}", f"reasoning_tokens_{args.token_tag}"):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    cs._save_xlsx(df, Path(f))


# real-time path

def run_realtime(args, todo) -> None:
    client = make_client(args)
    for f, (df, idx) in todo.items():
        label = os.path.basename(os.path.dirname(f))
        backup(f, args)
        _prep_columns(df, args)

        def one(i):
            t0 = time.time()
            res = cs.call_with_retry(client, request_body(args, str(df.at[i, "prompt_used"])), args)
            return i, res, time.time() - t0

        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(one, i): i for i in idx}
            for fut in as_completed(futs):
                i = futs[fut]
                try:
                    i, res, secs = fut.result()
                except Exception as exc:
                    if args.answer_column == "model_answer":
                        df.at[i, "generation_status"] = "error"
                        if "error_message" in df.columns:
                            df.at[i, "error_message"] = str(exc)
                    print(f"  {label} idx{i}: still error ({str(exc)[:100]})")
                    continue
                text = res["answer"]
                write_row(df, i, text, args, secs=secs,
                          completion_tokens=res.get("output_tokens"),
                          reasoning_tokens=res.get("reasoning_tokens"))
                print(f"  {label} idx{i}: {'success' if text else 'empty'} "
                      f"({secs:.0f}s, {len(text.split())} words)")
        finish_file(df, f, args)
        left = int((df["generation_status"].astype(str) == "error").sum())
        print(f"{label}: saved, {left} error rows left\n")


# OpenAI Batch API path

def batch_submit(args, todo) -> None:
    reqs, files = [], {}
    for k, (f, (df, idx)) in enumerate(todo.items()):
        files[f"f{k}"] = f
        for i in idx:
            reqs.append({"custom_id": f"f{k}__idx{i}", "method": "POST",
                         "url": "/v1/chat/completions",
                         "body": request_body(args, str(df.at[i, "prompt_used"]))})
    print("MODEL:", args.model_name, "MAX_TOKENS:", args.max_output_tokens, "TOTAL:", len(reqs))
    if not reqs:
        print("nothing to do"); return
    if args.dry_run:
        print(json.dumps(reqs[0], indent=2)[:1500]); return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.batch_tag}_{args.model_name.replace('/', '_')}"
    jsonl = args.output_dir / f"{tag}_input.jsonl"
    with open(jsonl, "w", encoding="utf-8") as fh:
        for r in reqs:
            fh.write(json.dumps(r) + "\n")
    client = make_client(args)
    up = client.files.create(file=open(jsonl, "rb"), purpose="batch")
    b = client.batches.create(input_file_id=up.id, endpoint="/v1/chat/completions",
                              completion_window="24h")
    info_path = args.batch_info or args.output_dir / f"batch_info_{tag}.json"
    json.dump({"batch_id": b.id, "file_id": up.id, "model": args.model_name,
               "max_output_tokens": args.max_output_tokens, "rows": args.rows,
               "answer_column": args.answer_column, "token_tag": args.token_tag,
               "files": files,
               "counts": {f: len(idx) for f, (_, idx) in todo.items()}},
              open(info_path, "w"), indent=2)
    print("submitted:", b.id, "\ninfo:", info_path)


def _load_info(args) -> dict:
    if not args.batch_info or not Path(args.batch_info).exists():
        sys.exit("--batch-info FILE (written by --batch submit) is required")
    return json.load(open(args.batch_info))


def batch_status(args) -> None:
    info = _load_info(args)
    b = make_client(args).batches.retrieve(info["batch_id"])
    print("MODEL:", info["model"], "| batch:", info["batch_id"])
    print(b.status, b.request_counts)


def batch_collect(args) -> None:
    info = _load_info(args)
    # the output cap the batch was submitted with (recorded with the answers)
    args.max_output_tokens = info.get("max_output_tokens", args.max_output_tokens)
    client = make_client(args)
    b = client.batches.retrieve(info["batch_id"])
    print("status:", b.status, b.request_counts)
    if b.status != "completed":
        print("not completed yet; wait and rerun collect"); return
    results = {}
    for line in client.files.content(b.output_file_id).text.splitlines():
        if line.strip():
            r = json.loads(line); results[r["custom_id"]] = r
    by_file: Dict[str, Dict[int, dict]] = {}
    for cid, r in results.items():
        k, i = cid.split("__idx")
        by_file.setdefault(info["files"][k], {})[int(i)] = r
    for f, rows in by_file.items():
        df = pd.read_excel(f).reset_index(drop=True)
        backup(f, args)
        _prep_columns(df, args)
        wrote = empty = errored = 0
        for i, r in rows.items():
            resp = r.get("response") or {}
            if r.get("error") or resp.get("status_code") != 200:
                errored += 1; continue
            body = resp.get("body") or {}
            ch = (body.get("choices") or [{}])[0]
            text = cs._strip_code_fence((ch.get("message") or {}).get("content") or "")
            u = body.get("usage") or {}
            ct = u.get("completion_tokens")
            rt = (u.get("completion_tokens_details") or {}).get("reasoning_tokens")
            if args.answer_column == "model_answer":
                if not text:  # still capped: row stays as it was
                    empty += 1; continue
                write_row(df, i, text, args)
            else:
                cur = df.at[i, "model_answer"]
                if not _blank(pd.Series([cur])).iloc[0]:
                    continue  # the in-place answer arrived meanwhile
                write_row(df, i, text, args, completion_tokens=ct, reasoning_tokens=rt)
                if not text:
                    empty += 1; continue
            wrote += 1
        finish_file(df, f, args)
        print(f"  [{os.path.basename(os.path.dirname(f))}] wrote={wrote} "
              f"still_empty={empty} errored={errored}")


# CLI

def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", nargs="+", required=True,
                   help="glob(s) of answer xlsx files to update in place")
    p.add_argument("--model-name", required=True)
    p.add_argument("--provider", choices=["openai", "openrouter", "gateway"], default="openai",
                   help="openai = native API (batch available); openrouter; gateway = an "
                        "OpenAI-compatible endpoint (--base-url)")
    p.add_argument("--base-url", default=None,
                   help="endpoint for --provider gateway (default $LLMAPI_BASE_URL); "
                        "OpenRouter uses its own URL")
    p.add_argument("--api-key-env", default=None,
                   help="env var holding the key (default OPENAI_API_KEY / "
                        "OPENROUTER_API_KEY / LLMAPI_KEY by provider)")
    p.add_argument("--rows", nargs="+", choices=["blank", "error", "capped"], default=["blank"],
                   help="which rows to redo: blank answer column, generation_status=='error', "
                        "or capped (--capped-column true and answer column blank)")
    p.add_argument("--answer-column", default="model_answer",
                   help="column that receives the answer. model_answer (default) also "
                        "updates generation_status; another name (e.g. "
                        "model_answer_retry8192) is filled alongside retry_finish and "
                        "completion_tokens_<tag> / reasoning_tokens_<tag>")
    p.add_argument("--capped-column", default="truncated_at_2048")
    p.add_argument("--token-tag", default=None,
                   help="<tag> of the token columns for a separate --answer-column "
                        "(default: digits in the column name, else --max-output-tokens)")
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--reasoning-effort", default="low",
                   choices=["none", "minimal", "low", "medium", "high", "xhigh"])
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--token-param", choices=["auto", "max_tokens", "max_completion_tokens", "both"],
                   default="auto",
                   help="name of the output-cap field (auto: max_completion_tokens for "
                        "openai, max_tokens for gateway, both for openrouter)")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--retry-attempts", type=int, default=4)
    p.add_argument("--retry-base-delay", type=float, default=5.0)
    p.add_argument("--no-backup", action="store_true", help="do not keep a .bak copy")
    p.add_argument("--dry-run", action="store_true",
                   help="list the rows (and one request body) and send nothing")
    p.add_argument("--batch", choices=["submit", "status", "collect"], default=None,
                   help="OpenAI Batch API instead of real-time calls (provider openai)")
    p.add_argument("--batch-info", type=Path, default=None,
                   help="batch-info JSON (written by submit, read by status/collect)")
    p.add_argument("--batch-tag", default="retry",
                   help="prefix of the request JSONL / batch-info filenames")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"),
                   help="where the batch JSONL and batch-info JSON are written")
    a = p.parse_args()

    a.api_key_env = a.api_key_env or KEY_ENV_DEFAULT[a.provider]
    if a.provider == "gateway":
        a.base_url = a.base_url or os.environ.get("LLMAPI_BASE_URL")
        if not a.base_url:
            p.error("--provider gateway: set LLMAPI_BASE_URL or pass --base-url")
    elif a.provider == "openrouter":
        a.base_url = a.base_url or "https://openrouter.ai/api/v1"
    if a.token_param == "auto":
        a.token_param = TOKEN_PARAM_DEFAULT[a.provider]
    if a.token_tag is None:
        digits = "".join(ch for ch in a.answer_column if ch.isdigit())
        a.token_tag = digits or str(a.max_output_tokens)
    if a.batch and a.provider != "openai":
        p.error("--batch needs --provider openai (OpenAI Batch API)")
    # fields build_api_kwargs / call_with_retry read
    a._provider = "openrouter" if a.provider == "openrouter" else "openai"
    a.reasoning_max_tokens = 0
    a.system_prompt = None
    a.system_role = "system"
    return a


def main() -> None:
    args = parse_args()
    if args.batch == "status":
        batch_status(args); return
    if args.batch == "collect":
        batch_collect(args); return
    todo = load_todo(args)
    if args.batch == "submit":
        batch_submit(args, todo); return
    if args.dry_run:
        for f, (df, idx) in todo.items():
            print(json.dumps(request_body(args, str(df.at[idx[0], "prompt_used"])), indent=2)[:1500])
            break
        print("dry run; nothing sent"); return
    run_realtime(args, todo)


if __name__ == "__main__":
    main()
