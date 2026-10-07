#!/usr/bin/env python3
"""
Method-compliance judge for the OMEGA and Omni-MATH constraint grids over an
OpenAI-compatible API with concurrent requests. Picks the answer sheet with the
most answered rows per condition and writes the same outputs as method_judge.py.

Usage:
    python common/method_judge_api.py --which omega --list-files --conditions auto
    python common/method_judge_api.py --which omnimath \\
      --bench Omni-Math-Constraint/omnimath_bench --outputs-root outputs --model-pattern gpt-5.5
    python common/method_judge_api.py --which omega --bench ... --model-pattern claude --dry-run
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

import method_judge_common as C

try:
    from openai import OpenAI
    from openai import BadRequestError, RateLimitError
except ImportError:                # pragma: no cover
    print("[ERROR] openai package not found. Run: pip install 'openai>=1.0.0'")
    sys.exit(1)


OUTPUTS_ROOT = Path("outputs")
METHOD_CONDITIONS = C.METHOD_CONDITIONS
JUDGE_SYSTEM_PROMPT = C.JUDGE_SYSTEM_PROMPT

# Judge and scorer output files in a condition folder; never read as answer files.
_NOT_AN_ANSWER_FILE = re.compile(
    r"(_methodjudge|_judge|_scored|_rubric|^DETAIL_|^SUMMARY_|^~\$)", re.IGNORECASE)


# answer-file discovery and classification

_CLASS_ORDER = {"RESULTS": 3, "PARTIAL": 2, "EMPTY": 1, "NO-ANSWER": 0, "UNREADABLE": -1}


_BLANKISH = ("", "nan", "none", "<na>", "nat", "null")


def _nonempty(series: pd.Series) -> int:
    """Return the number of cells that hold text."""
    s = series.fillna("").astype(str).str.strip().str.lower()
    return int((~s.isin(_BLANKISH)).sum())


def inspect_answer_file(path: Path) -> dict:
    """Read one candidate sheet and classify it, without raising."""
    info: Dict[str, Any] = {
        "path": str(path), "name": path.name, "stem": path.stem,
        "mtime": path.stat().st_mtime if path.exists() else 0.0,
        "size_kb": round(path.stat().st_size / 1024, 1) if path.exists() else 0.0,
        "n_rows": 0, "n_answered": 0, "n_success": 0, "n_empty": 0, "n_error": 0,
        "n_reasoning": 0, "model": "", "klass": "UNREADABLE", "note": "",
    }
    try:
        df = pd.read_excel(path)
    except Exception as exc:
        info["note"] = f"unreadable: {exc}"
        return info

    info["n_rows"] = int(len(df))
    if "model_answer" not in df.columns:
        info["klass"] = "NO-ANSWER"
        info["note"] = "no 'model_answer' column: this is a source/condition sheet, not a run"
        return info

    info["n_answered"] = _nonempty(df["model_answer"])
    if "reasoning" in df.columns:
        info["n_reasoning"] = _nonempty(df["reasoning"])
    if "generation_status" in df.columns:
        st = df["generation_status"].astype(str).str.strip().str.lower()
        info["n_success"] = int((st == "success").sum())
        info["n_empty"] = int((st == "empty").sum())
        info["n_error"] = int((st == "error").sum())
    for col in ("model_name", "model"):
        if col in df.columns:
            vals = [v for v in df[col].astype(str).str.strip().unique()
                    if v and v.lower() not in ("nan", "none", "")]
            if vals:
                info["model"] = vals[0] if len(vals) == 1 else f"{vals[0]} (+{len(vals)-1} more)"
                break

    has_status = "generation_status" in df.columns
    if info["n_rows"] == 0:
        info["klass"] = "EMPTY"
        info["note"] = "zero rows"
    elif info["n_answered"] == 0:
        info["klass"] = "EMPTY"
        info["note"] = ("no answered rows: batch submitted but never collected, or the "
                        "run never started" if info["n_error"] == 0
                        else f"no answered rows, {info['n_error']} error row(s)")
    elif has_status and info["n_success"] == 0:
        info["klass"] = "PARTIAL"
        info["note"] = ("text present but NO row has generation_status=success "
                        f"({info['n_error']} error, {info['n_empty']} empty): stale/failed run")
    elif info["n_answered"] < info["n_rows"] or (has_status and info["n_success"] < info["n_rows"]):
        info["klass"] = "PARTIAL"
        gaps = []
        if info["n_answered"] < info["n_rows"]:
            gaps.append(f"{info['n_rows'] - info['n_answered']} unanswered")
        if has_status and info["n_empty"]:
            gaps.append(f"{info['n_empty']} status=empty (budget spent on reasoning)")
        if has_status and info["n_error"]:
            gaps.append(f"{info['n_error']} status=error")
        info["note"] = f"{info['n_rows']} rows: " + ", ".join(gaps)
    else:
        info["klass"] = "RESULTS"
        info["note"] = "complete: every row answered and successful"
    return info


def discover_conditions(outputs_root: Path, wanted: Optional[List[str]], grid: C.Grid) -> List[str]:
    """Resolve --conditions; 'auto' finds the method-bearing condition folders."""
    folder = outputs_root / grid.grid_dir
    present = sorted(p.name for p in folder.iterdir() if p.is_dir()) if folder.exists() else []
    if not wanted or wanted == ["auto"] or wanted == ["AUTO"]:
        if not present:
            print(f"  [warn] no condition folders under {folder}: falling back to the core four")
            return list(METHOD_CONDITIONS)
        auto = [c for c in present if "method" in c or re.search(r"(^|_)all$", c)]
        return auto or list(METHOD_CONDITIONS)
    return list(wanted)


def candidate_answer_files(outputs_root: Path, cond: str, file_glob: str, grid: C.Grid) -> List[Path]:
    folder = outputs_root / grid.grid_dir / cond
    if not folder.is_dir():
        return []
    out = []
    for p in sorted(folder.glob(file_glob)):
        if p.is_dir() or _NOT_AN_ANSWER_FILE.search(p.name):
            continue
        out.append(p)
    return out


def matches_pattern(stem: str, pattern: Optional[str]) -> bool:
    """Return True if a pattern matches the file stem as a substring or regex, ignoring case."""
    if not pattern:
        return True
    p = pattern.lower()
    s = stem.lower()
    if p in s:
        return True
    try:
        return re.search(p, s) is not None
    except re.error:
        return False


def pick_answer_file(infos: List[dict], prefer: Optional[str] = None) -> Tuple[Optional[dict], List[dict]]:
    """Return (chosen, skipped), ranking by --prefer, class, successful rows, answered rows and mtime."""
    usable = [i for i in infos if i["klass"] in ("RESULTS", "PARTIAL")]
    if not usable:
        return None, infos
    def key(i):
        return (1 if (prefer and matches_pattern(i["stem"], prefer)) else 0,
                _CLASS_ORDER[i["klass"]], i["n_success"], i["n_answered"], i["mtime"])
    ranked = sorted(usable, key=key, reverse=True)
    chosen = ranked[0]
    skipped = [i for i in infos if i["path"] != chosen["path"]]
    return chosen, skipped


def _fmt_row(i: dict) -> str:
    return (f"    [{i['klass']:<9}] {i['n_answered']:>4}/{i['n_rows']:<4} answered  "
            f"ok={i['n_success']:<4} empty={i['n_empty']:<4} err={i['n_error']:<4} "
            f"cot={i['n_reasoning']:<4}  {i['name']}\n"
            f"                 {i['note']}"
            + (f"  | model_name={i['model']}" if i["model"] else ""))


def list_files_report(args, grid: C.Grid) -> None:
    """Print the class of every candidate sheet per condition and save a CSV manifest."""
    conds = discover_conditions(args.outputs_root, args.conditions, grid)
    patterns = args.model_pattern or [None]
    rows: List[dict] = []
    print(f"\nScanning {args.outputs_root / grid.grid_dir}")
    print(f"conditions ({len(conds)}): {', '.join(conds)}\n")
    for cond in conds:
        cands = candidate_answer_files(args.outputs_root, cond, args.file_glob, grid)
        cands = [c for c in cands if any(matches_pattern(c.stem, p) for p in patterns)]
        print(f"{'='*78}\n  {cond}   ({len(cands)} candidate file(s))\n{'='*78}")
        if not cands:
            print("    (none)")
            continue
        infos = [inspect_answer_file(p) for p in cands]
        chosen, _ = pick_answer_file(infos, args.prefer)
        for i in sorted(infos, key=lambda x: (-_CLASS_ORDER[x["klass"]], x["name"])):
            mark = " <-- WOULD JUDGE" if chosen and i["path"] == chosen["path"] else ""
            print(_fmt_row(i) + mark)
            rows.append({"condition": cond, "chosen": bool(chosen and i["path"] == chosen["path"]),
                         **{k: v for k, v in i.items() if k != "path"}, "path": i["path"]})
        print()
    if rows:
        args.outputs_root.mkdir(parents=True, exist_ok=True)
        out = args.outputs_root / "ANSWER_FILE_MANIFEST.csv"
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"manifest -> {out}")
    print("\nLegend: RESULTS = every row answered | PARTIAL = some rows answered | "
          "EMPTY = nothing answered (uncollected batch / never ran) | "
          "NO-ANSWER = not a run sheet")


# judge backend: OpenAI-compatible chat completions

_EFFORT_DISABLED = threading.Event()   # set after the server rejects the effort param
_WARN_LOCK = threading.Lock()


def build_judge_client(args) -> OpenAI:
    base = args.base_url or os.environ.get("LLMAPI_BASE_URL") or os.environ.get("OPENAI_BASE_URL")
    key = os.environ.get(args.api_key_env, "")
    if not key:
        if base and re.search(r"localhost|127\.0\.0\.1|0\.0\.0\.0", base):
            key = "EMPTY"   # self-hosted vLLM ignores the key
            print(f"  [note] ${args.api_key_env} unset; using placeholder key for {base}")
        else:
            print(f"[ERROR] ${args.api_key_env} is not set. "
                  f"export {args.api_key_env}='...' (or pass --api-key-env).")
            sys.exit(1)
    kwargs: Dict[str, Any] = {"api_key": key, "max_retries": 0,
                              "timeout": args.request_timeout}
    if base:
        kwargs["base_url"] = base
        print(f"  endpoint : {base}")
    else:
        print("  endpoint : https://api.openai.com/v1 (default: pass --base-url for another endpoint)")
    return OpenAI(**kwargs)


def _effort_kwargs(args) -> dict:
    """Return the request kwargs that set the reasoning effort for this endpoint.
    vLLM gpt-oss uses chat_template_kwargs, OpenAI a top-level field, OpenRouter extra_body['reasoning']."""
    eff = args.reasoning_effort
    if eff in ("none", "", None) or _EFFORT_DISABLED.is_set():
        return {}
    mode = args.effort_mode
    if mode == "auto":
        name = args.judge_model.lower()
        if "gpt-oss" in name:
            mode = "chat_template"
        elif re.search(r"(^|/)(o[1345]|gpt-5)", name):
            mode = "field"
        elif "qwen" in name or "deepseek" in name:
            mode = "chat_template"
        else:
            mode = "off"
    if mode == "chat_template":
        return {"extra_body": {"chat_template_kwargs": {"reasoning_effort": eff}}}
    if mode == "field":
        return {"reasoning_effort": eff}
    if mode == "reasoning_obj":
        return {"extra_body": {"reasoning": {"effort": eff}}}
    return {}


def build_request(args, user_prompt: str) -> dict:
    kwargs: Dict[str, Any] = {
        "model": args.judge_model,
        "messages": [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                     {"role": "user", "content": user_prompt}],
        "max_tokens": args.max_tokens,
    }
    if args.temperature is not None:
        kwargs["temperature"] = args.temperature
    if args.top_p is not None:
        kwargs["top_p"] = args.top_p
    eff = _effort_kwargs(args)
    for k, v in eff.items():
        if k == "extra_body":
            kwargs.setdefault("extra_body", {}).update(v)
        else:
            kwargs[k] = v
    return kwargs


def _message_texts(msg) -> Tuple[str, str]:
    """Return (content, reasoning_content) of a chat message."""
    content = (getattr(msg, "content", None) or "")
    extra = getattr(msg, "model_extra", None) or {}
    reasoning = getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None)
    if reasoning is None and isinstance(extra, dict):
        reasoning = extra.get("reasoning_content") or extra.get("reasoning")
    return str(content), str(reasoning or "")


def judge_one(client: OpenAI, item: dict, args) -> dict:
    """Judge one row and return {verdict, reason, raw, error, latency}, without raising."""
    prompt = C.item_prompt(item, args.max_problem_chars, args.max_answer_chars)
    last_exc = None
    t0 = time.time()
    for attempt in range(args.retry_attempts):
        used_effort = False
        try:
            req = build_request(args, prompt)
            used_effort = bool(_effort_kwargs(args))
            resp = client.chat.completions.create(**req)
            msg = resp.choices[0].message
            content, reasoning = _message_texts(msg)
            final = C.strip_harmony(content).strip()
            verdict = C.extract_verdict(final)
            if verdict is None and reasoning:
                # no final channel within max_tokens, so read the verdict from the trace
                verdict = C.extract_verdict(reasoning)
                final = final or reasoning
            return {"verdict": verdict, "reason": C.extract_reason(final),
                    "raw": final[:4000], "error": "" if verdict else "unparsed verdict",
                    "latency": round(time.time() - t0, 2)}
        except BadRequestError as exc:
            txt = str(exc).lower()
            # retry whenever this request carried the effort parameter, even if
            # another thread has already disabled it
            if (used_effort
                    and re.search(r"reasoning|chat_template|effort|unexpected keyword|extra", txt)):
                if not _EFFORT_DISABLED.is_set():
                    _EFFORT_DISABLED.set()
                    with _WARN_LOCK:
                        print(f"\n  [note] endpoint rejected the reasoning-effort parameter "
                              f"({exc}); continuing without it for the rest of the run. "
                              f"Pass --effort-mode field|reasoning_obj|off to control this.")
                continue
            last_exc = exc
            break                                   # other bad request: no retry
        except RateLimitError as exc:
            last_exc = exc
            time.sleep(args.retry_base_delay * (2 ** attempt))
        except Exception as exc:
            last_exc = exc
            time.sleep(args.retry_base_delay * (2 ** attempt))
    return {"verdict": None, "reason": None, "raw": "", "error": f"{type(last_exc).__name__}: {last_exc}",
            "latency": round(time.time() - t0, 2)}


# cache (an interrupted API run resumes mid-condition)

def load_cache(path: Path) -> Dict[str, dict]:
    if not path.exists():
        return {}
    out: Dict[str, dict] = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("verdict"):                    # only reuse parseable verdicts
                out[str(r["id"])] = r
    return out


class CacheWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(path, "a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, rec: dict) -> None:
        with self._lock:
            self._fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


# main

def resolve_answer_file(args, cond: str, pattern: Optional[str], grid: C.Grid):
    """Return (chosen_info or None, all_infos) after --model-pattern and --answer-file."""
    if args.answer_file:
        p = Path(args.answer_file)
        return (inspect_answer_file(p) if p.exists() else None), []
    cands = candidate_answer_files(args.outputs_root, cond, args.file_glob, grid)
    cands = [c for c in cands if matches_pattern(c.stem, pattern)]
    if not cands:
        return None, []
    infos = [inspect_answer_file(p) for p in cands]
    chosen, skipped = pick_answer_file(infos, args.prefer)
    return chosen, infos


def judge_condition(cond: str, info: dict, bench: dict, client, args, model_tag: str,
                    grid: C.Grid) -> Optional[dict]:
    """Judge one condition's answer file and return a summary dict or None."""
    f = Path(info["path"])
    # A --limit run gets tagged outputs so --resume does not treat it as finished;
    # the verdict cache keeps the plain stem and is reused by the full run.
    if not getattr(args, "allow_self_judge", False) and C.is_self_judged(
            args.judge_model, f, model_tag=model_tag if model_tag != "all-models" else ""):
        print(f"  [SKIP] the solver of {f.name} is the judge model {args.judge_model}: "
              f"judge it with a substitute --judge-model, or pass --allow-self-judge")
        return None
    stem = f.stem if not args.limit else f"LIMIT{args.limit}_{f.stem}"
    out_dir = args.outputs_root / grid.grid_dir / cond / grid.judge_subdir
    detail_path = out_dir / f"DETAIL_{stem}.json"
    if args.resume and not args.dry_run and detail_path.exists():
        print(f"  [RESUME] already judged -> skipping ({detail_path.name})")
        return None

    items = C.build_method_items(f, bench, grid, include_nonsuccess=args.include_nonsuccess,
                                 model_tag=model_tag if model_tag != "all-models" else "")
    n = len(items)
    if args.limit:
        items = items[:args.limit]
        print(f"  [limit] judging only the first {len(items)} of {n} applicable rows")
        n = len(items)
    to_judge = [it for it in items if it["prefilter"] == "UNDECIDED"] if args.only_needs_judge else items
    C.print_item_counts(items, to_judge, args.only_needs_judge)

    if args.dry_run:
        if items:
            p = C.item_prompt(items[0], args.max_problem_chars, args.max_answer_chars)
            req = build_request(args, "<PROMPT>")
            print("  -- exact request (messages elided) --")
            for ln in json.dumps({k: v for k, v in req.items() if k != "messages"},
                                 indent=2).splitlines():
                print("    " + ln)
            print("  -- sample prompt (first item) --")
            print("\n".join("    " + ln for ln in p.splitlines()))
        return None

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / f"CACHE_{f.stem}.jsonl"
    cache = load_cache(cache_path) if args.resume else {}
    if cache:
        print(f"  [cache] reusing {len(cache)} verdict(s) from {cache_path.name}")
    pending = [it for it in to_judge if it["id"] not in cache]
    writer = CacheWriter(cache_path)

    verdicts: Dict[str, dict] = dict(cache)
    t0 = time.time()
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(pending), desc=f"  {cond}")
    except ImportError:                              # pragma: no cover
        bar = None

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = {ex.submit(judge_one, client, it, args): it for it in pending}
            for fut in as_completed(futs):
                it = futs[fut]
                res = fut.result()
                verdicts[it["id"]] = res
                writer.write({"id": it["id"], **res})
                if bar:
                    bar.update(1)
    finally:
        if bar:
            bar.close()
        writer.close()
    elapsed = time.time() - t0

    detail, _ = C.assemble_detail(items, verdicts, args.only_needs_judge, grid)
    counts = C.summary_counts(items, detail, to_judge)
    C.print_compliance(counts, extra=f"   [{elapsed:.0f}s, {len(pending)} API call(s)]")
    if counts["unparsed_verdicts"]:
        errs: Dict[str, int] = {}
        for d in detail:
            if d["judge_verdict"] is None and d["judge_error"]:
                errs[d["judge_error"][:80]] = errs.get(d["judge_error"][:80], 0) + 1
        for e, c in sorted(errs.items(), key=lambda kv: -kv[1])[:5]:
            print(f"         {c:>4}x  {e}")

    summary = {
        "condition": cond, "model": model_tag, "model_tag": model_tag,
        "answer_file": f.name, "answer_file_class": info["klass"],
        "answered_rows": info["n_answered"], "file_rows": info["n_rows"],
        "judge_model": args.judge_model, "judge_endpoint": args.base_url or "openai-default",
        "reasoning_effort": args.reasoning_effort,
        **counts,
        "api_calls_made": len(pending),
        "elapsed_seconds": round(elapsed, 1),
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    C.write_outputs(f, out_dir, stem, detail, summary, in_place=args.in_place)
    return summary


# The plan: which file is judged for which condition. It is printed before any
# judging and can be saved (--save-plan), edited and replayed (--plan-file).

def _plan_entry(tag: str, cond: str, info: dict, alternatives: List[dict]) -> dict:
    return {
        "tag": tag, "condition": cond, "answer_file": info["path"],
        "file_name": info["name"], "class": info["klass"],
        "rows": info["n_rows"], "answered": info["n_answered"],
        "success": info["n_success"], "model_name": info["model"],
        "not_chosen": [f"{a['name']}  [{a['klass']}, {a['n_answered']}/{a['n_rows']} answered]"
                       for a in alternatives if a["path"] != info["path"]],
    }


def build_runs(args, grid: C.Grid) -> List[dict]:
    """Return the (tag, condition, answer file) triples to judge."""
    if args.plan_file:
        plan = json.loads(Path(args.plan_file).read_text(encoding="utf-8"))
        runs = []
        print(f"\n  plan file  : {args.plan_file}  ({len(plan.get('runs', []))} entries)")
        for e in plan.get("runs", []):
            p = Path(e["answer_file"])
            if not p.exists():
                print(f"  [ERROR] plan entry points at a missing file: {p}")
                sys.exit(1)
            info = inspect_answer_file(p)
            if info["klass"] not in ("RESULTS", "PARTIAL"):
                print(f"  [ERROR] plan entry is not judgeable ({info['klass']}: {info['note']}): {p.name}")
                sys.exit(1)
            runs.append({"tag": e.get("tag", "plan"), "condition": e["condition"], "info": info})
        return runs

    conds = discover_conditions(args.outputs_root, args.conditions, grid)
    print(f"  conditions : {', '.join(conds)}")
    if args.answer_file and len(conds) != 1:
        print(f"[ERROR] --answer-file pins ONE sheet, so it needs exactly one condition; "
              f"got {len(conds)} ({', '.join(conds)}). Pass --conditions <one>, or use "
              f"--save-plan/--plan-file to pin a file per condition.")
        sys.exit(1)
    patterns: List[Optional[str]] = list(args.model_pattern) if args.model_pattern else [None]
    runs: List[dict] = []
    ambiguous: List[str] = []

    for pattern in patterns:
        tag = pattern or "all-models"
        print(f"\n{'#'*78}\n#  MODEL FILTER: {tag}\n{'#'*78}")
        for cond in conds:
            print(f"\n{'='*72}\n  CONDITION: {cond}\n{'='*72}")
            chosen, infos = resolve_answer_file(args, cond, pattern, grid)
            usable = [i for i in infos if i["klass"] in ("RESULTS", "PARTIAL")]
            if infos:
                for i in sorted(infos, key=lambda x: (-_CLASS_ORDER[x["klass"]], x["name"])):
                    mark = " <-- WILL JUDGE" if chosen and i["path"] == chosen["path"] else " (not chosen)"
                    print(_fmt_row(i) + mark)
            if chosen is None:
                where = args.outputs_root / grid.grid_dir / cond
                print(f"  [SKIP] no usable answers file matching '{tag}' under {where}")
                continue
            if len(usable) > 1 and not args.all_matching:
                print(f"  [!] {len(usable)} usable file(s) matched '{tag}': auto-picked the one "
                      f"marked above (most successful rows, newest wins ties).")
                if args.strict_select:
                    ambiguous.append(
                        f"    {cond} / '{tag}':\n" +
                        "".join(f"      --answer-file {i['path']}\n" for i in usable))
            targets = [chosen]
            if args.all_matching:
                targets = usable
                print(f"  [--all-matching] judging {len(targets)} file(s) for this condition")
            for info in targets:
                runs.append({"tag": tag, "condition": cond, "info": info,
                             "alternatives": infos})

    if ambiguous:
        print(f"\n{'='*72}\n  STOPPED: --strict-select and the selection is ambiguous\n{'='*72}")
        print("  More than one usable answers file matched, so nothing was judged.\n"
              "  Disambiguate with --prefer <pattern>, a narrower --model-pattern, "
              "--all-matching,\n  or pin the file explicitly:\n")
        for a in ambiguous:
            print(a)
        sys.exit(2)
    return runs


def print_plan(runs: List[dict]) -> None:
    print(f"\n{'='*72}\n  PLAN: {len(runs)} file(s) will be judged\n{'='*72}")
    for r in runs:
        i = r["info"]
        print(f"  {r['tag']:<10} {r['condition']:<26} {i['klass']:<8} "
              f"{i['n_answered']:>4}/{i['n_rows']:<4} answered  {i['name']}")


def save_plan(args, runs: List[dict]) -> None:
    plan = {
        "generated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "outputs_root": str(args.outputs_root),
        "note": "Edit 'answer_file' on any entry, delete entries you don't want, then "
                "re-run with --plan-file <this file>. 'not_chosen' lists the candidates "
                "that were rejected for that condition. Only 'condition' and "
                "'answer_file' drive the run; 'tag' is just the label printed in the "
                "combined summary (rename it if you repoint an entry at another model).",
        "runs": [_plan_entry(r["tag"], r["condition"], r["info"], r.get("alternatives", []))
                 for r in runs],
    }
    p = Path(args.save_plan)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    print(f"\n  plan saved -> {p}\n"
          f"  Review/edit it, then run:  --plan-file {p} --bench <bench.jsonl>")


def run(args, grid: Optional[C.Grid] = None, client=None) -> List[dict]:
    """Judge the planned answer files of one outputs root and return the summaries."""
    grid = grid or C.get_grid(args.which)
    if args.list_files:
        list_files_report(args, grid)
        return []

    need_bench = not (args.save_plan or args.plan_only)
    if need_bench and not args.bench:
        print("[ERROR] --bench is required (the bench jsonl or folder). "
              "Use --list-files or --plan-only if you only want to inspect the answer files.")
        sys.exit(1)

    runs = build_runs(args, grid)
    print_plan(runs)

    if args.save_plan:
        save_plan(args, runs)
        return []
    if args.plan_only:
        print("\n  --plan-only: nothing judged.")
        return []
    if not runs:
        print("\n  Nothing to judge.")
        return []
    if args.confirm and not args.dry_run:
        try:
            if input("\n  Judge these files? [y/N] ").strip().lower() not in ("y", "yes"):
                print("  aborted.")
                return []
        except EOFError:
            print("  no tty for --confirm; aborting. Drop --confirm for unattended runs.")
            return []

    bench = C.load_bench(args.bench)
    print(f"\n  bench rows : {len(bench)}")
    if client is None and not args.dry_run:
        client = build_judge_client(args)
    if not args.dry_run:
        print(f"  judge model: {args.judge_model}  "
              f"(effort={args.reasoning_effort}, mode={args.effort_mode}, "
              f"concurrency={args.concurrency})")

    all_summaries: List[dict] = []
    for r in runs:
        info, cond, tag = r["info"], r["condition"], r["tag"]
        print(f"\n{'='*72}\n  CONDITION: {cond}   [{tag}]\n{'='*72}")
        print(f"  answers: {Path(info['path']).name}")
        s = judge_condition(cond, info, bench, client, args, tag, grid)
        if s:
            all_summaries.append(s)

    if all_summaries:
        out = (args.outputs_root / grid.grid_dir /
               f"SUMMARY_METHODJUDGE_ALL_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv")
        pd.DataFrame(all_summaries).to_csv(out, index=False)
        print(f"\n{'='*72}\n  COMBINED SUMMARY\n{'='*72}")
        for s in all_summaries:
            print(f"  {s['model_tag']:<12} {s['condition']:<26} "
                  f"{s['method_compliance_pct']:>5.1f}%  "
                  f"({s['complied']}/{s['n_applicable']})   {s['answer_file']}")
        print(f"\n  -> {out}")

    print("\nDone." if not args.dry_run else "\nDry run complete: no API calls made.")
    return all_summaries


def run_ablation(args) -> List[dict]:
    """Judge every token-budget run under --ablation-root with one judge client."""
    grid = C.get_grid(args.which)
    runs = C.discover_ablation_runs(args.ablation_root, grid, args.ablation_default_model,
                                    args.ablation_models, args.ablation_budgets)
    if not runs:
        print(f"[ablation] no runs under {args.ablation_root}")
        return []
    print(f"[ablation] {len(runs)} run(s) under {args.ablation_root}:")
    for d, model, budget in runs:
        print(f"   - {d.name:34}  model={model:34}  budget={budget}")
    client = None if args.dry_run else build_judge_client(args)
    rows: List[dict] = []
    for d, run_model, budget in runs:
        print("\n" + "#" * 64 + f"\n#  ABLATION RUN: {d.name}   (model={run_model}, budget={budget})\n" + "#" * 64)
        ra = copy.copy(args)
        ra.outputs_root, ra.model_pattern = d, [run_model]
        for s in run(ra, grid, client) or []:
            rows.append({**s, "budget": budget, "ablation_run": d.name})
    if rows and not args.dry_run:
        C.write_ablation_rollup(args.ablation_root, rows)
    return rows


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description="METHOD-compliance judge over an OpenAI-compatible API.")

    # what to judge
    p.add_argument("--which", required=True, choices=C.GRID_NAMES,
                   help="the constraint grid: omega or omnimath")
    p.add_argument("--bench", help="OMEGA: the curated bench jsonl; Omni-MATH: the bench folder. "
                                   "Required unless --list-files.")
    p.add_argument("--conditions", nargs="+", default=["auto"],
                   help="'auto' (default) = every method-bearing condition folder found, "
                        f"or an explicit list. Core four: {' '.join(METHOD_CONDITIONS)}")
    p.add_argument("--outputs-root", type=Path, default=OUTPUTS_ROOT,
                   help="root holding <grid>/<condition>/ (default: outputs)")
    p.add_argument("--file-glob", default="*_answers.xlsx")
    p.add_argument("--model-pattern", nargs="+", default=None,
                   help="substring or regex matched against the answer-file stem; one "
                        "judging pass per pattern. e.g. --model-pattern claude qwen")
    p.add_argument("--prefer", default=None,
                   help="tie-breaker pattern when several usable files match "
                        "(e.g. 'effort-low' to prefer the native-Anthropic run).")
    p.add_argument("--answer-file", default=None,
                   help="judge exactly this xlsx (bypasses discovery; use with a single --conditions).")
    p.add_argument("--all-matching", action="store_true",
                   help="judge EVERY usable matching file per condition instead of auto-picking one.")
    p.add_argument("--list-files", action="store_true",
                   help="scan and classify the answer files, write ANSWER_FILE_MANIFEST.csv, and exit.")

    # explicit selection
    p.add_argument("--plan-only", action="store_true",
                   help="print the condition -> answer-file plan and exit without judging.")
    p.add_argument("--save-plan", default=None, metavar="PATH",
                   help="write the plan to a JSON file you can edit, then replay with "
                        "--plan-file. Nothing is judged.")
    p.add_argument("--plan-file", default=None, metavar="PATH",
                   help="judge EXACTLY the files listed in this plan JSON (no pattern "
                        "matching, no auto-pick).")
    p.add_argument("--strict-select", action="store_true",
                   help="refuse to auto-pick: if more than one usable file matches a "
                        "condition, stop and print the --answer-file commands instead.")
    p.add_argument("--confirm", action="store_true",
                   help="ask for y/N confirmation after printing the plan (interactive only).")
    p.add_argument("--include-nonsuccess", action="store_true",
                   help="also judge rows whose generation did not finish.")
    p.add_argument("--ablation-root", type=Path, default=None,
                   help="judge every <model>_budget_<N> run under this folder instead of --outputs-root")
    p.add_argument("--ablation-default-model", default="moonshotai_kimi-k2-thinking",
                   help="model of the bare budget_<N> run folders")
    p.add_argument("--ablation-models", nargs="+", default=None, help="model substrings to keep")
    p.add_argument("--ablation-budgets", nargs="+", type=int, default=None, help="budgets to keep")
    p.add_argument("--limit", type=int, default=0, help="judge only the first N rows (smoke test).")
    p.add_argument("--allow-self-judge", action="store_true",
                   help="also judge answer files whose solver is the judge model itself")

    # endpoint
    p.add_argument("--base-url", default=None,
                   help="OpenAI-compatible endpoint "
                        "(default: $LLMAPI_BASE_URL, then $OPENAI_BASE_URL).")
    p.add_argument("--api-key-env", default="LLMAPI_KEY",
                   help="env var holding the API key (default: LLMAPI_KEY).")
    p.add_argument("--judge-model", default="openai/gpt-oss-120b",
                   help="model id as the endpoint names it (e.g. 'openai/gpt-oss-120b', "
                        "'gpt-oss-120b').")
    p.add_argument("--reasoning-effort", default="medium",
                   choices=["none", "low", "medium", "high"])
    p.add_argument("--effort-mode", default="auto",
                   choices=["auto", "chat_template", "field", "reasoning_obj", "off"],
                   help="how the effort is transmitted: chat_template_kwargs (vLLM gpt-oss), "
                        "a top-level reasoning_effort field (OpenAI), a reasoning object "
                        "(OpenRouter-style), or off. 'auto' guesses from the model name and "
                        "self-disables if the server rejects it.")
    p.add_argument("--temperature", type=float, default=0.0,
                   help="0.0 = deterministic judging (default). Pass -1 to omit the field.")
    p.add_argument("--top-p", type=float, default=None)
    p.add_argument("--max-tokens", type=int, default=700,
                   help="judge output cap; raise for high reasoning effort.")
    p.add_argument("--concurrency", type=int, default=8,
                   help="parallel in-flight requests (replaces the GPU --batch-size).")
    p.add_argument("--request-timeout", type=float, default=300.0)
    p.add_argument("--retry-attempts", type=int, default=5)
    p.add_argument("--retry-base-delay", type=float, default=2.0)

    # prompt sizing
    p.add_argument("--max-problem-chars", type=int, default=20000)
    p.add_argument("--max-answer-chars", type=int, default=60000,
                   help="middle-truncate combined reasoning+answer to this many chars.")

    # behaviour
    p.add_argument("--only-needs-judge", action="store_true",
                   help="judge only regex-undecided rows; count regex hits as violations (cheaper).")
    p.add_argument("--in-place", action="store_true",
                   help="also write verdict columns back into the original answers xlsx.")
    p.add_argument("--resume", action="store_true",
                   help="skip a condition whose DETAIL_*.json exists, and reuse cached "
                        "per-row verdicts from CACHE_*.jsonl.")
    p.add_argument("--dry-run", action="store_true",
                   help="no API calls: print counts, the exact request payload and a sample prompt.")

    a = p.parse_args(argv)
    if a.temperature is not None and a.temperature < 0:
        a.temperature = None
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.ablation_root:
        run_ablation(args)
    else:
        run(args)


if __name__ == "__main__":
    main()