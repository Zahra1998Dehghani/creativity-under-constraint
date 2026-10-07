#!/usr/bin/env python3
"""
Score a constraint grid (OMEGA or Omni-MATH): answer accuracy and length, char
and method compliance of one model per condition, paired against the baseline.
Method compliance comes from the method-judge files; the rest is computed here.

Usage (from the project folder):
    python common/score_constraint.py --which omega --bench bench200_all3/all_three__curated.jsonl \\
        --model gpt-4.1 --report accuracy_table
    python common/score_constraint.py --which omnimath --bench Omni-Math-Constraint/omnimath_bench \\
        --model gpt-5.4-mini --report all
"""
import argparse, glob, json, re
from pathlib import Path
import numpy as np
import pandas as pd
import method_judge_common as C

# Set by configure(): the grid, its bench builder M, answer-file folder and judge folder.
GRID = None
M = None
CONSTRAINT_ROOT = "omega_constraint"
METHOD_JUDGE_DIR = "OMEGA_METHOD_JUDGE"
GRID_LABEL = {"omega": "OMEGA", "omnimath": "Omni-MATH"}


def configure(which, judge_dir=None):
    """Select the grid, import its bench builder and set the folder names."""
    global GRID, M, CONSTRAINT_ROOT, METHOD_JUDGE_DIR
    GRID = C.get_grid(which)
    M = GRID.builder
    CONSTRAINT_ROOT = GRID.grid_dir
    METHOD_JUDGE_DIR = judge_dir or GRID.judge_subdir
    return GRID


# Appended-sentence conditions (threat, reward) add no constraint, so they are in CONDITIONS but not in CONSTRAINTS.
INCENTIVES  = ["incentive_reward", "incentive_threat"]

CONDITIONS  = ["baseline", "length", "method", "char",
               "length_method", "length_char", "method_char", "all"] + INCENTIVES
# conditions with a constraint to obey (used by all compliance outputs)
CONSTRAINTS = [c for c in CONDITIONS if c != "baseline" and c not in INCENTIVES]
# conditions compared against baseline (flips / delta ordering)
NON_BASELINE = [c for c in CONDITIONS if c != "baseline"]
PRETTY = {c: c.replace("_", "+") for c in CONDITIONS}
PRETTY.update({"incentive_reward": "incentive: $100",
               "incentive_threat": "incentive: threat"})


def _constraint_part(cond):
    """Return the constraint condition whose checks apply to `cond`, or None."""
    if cond in CONSTRAINTS:
        return cond
    if cond.startswith("incentive_"):
        for c in ("method", "all"):
            if cond.endswith("_" + c):
                return c
    return None


def _needs_judge(cond):
    part = _constraint_part(cond)
    return bool(part) and ("method" in part or part == "all")


class MissingJudgeError(RuntimeError):
    """Raised when a method-bearing condition has no usable method-judge file."""
# Reasoning models: length and char checks run over reasoning + answer.
# Matched as substrings of --model; same list as the method judge uses.
REASONING_MODELS = set(C.FORCE_COMBINED_MODELS)
# Column-name candidates for the reasoning trace, in priority order.
_REASONING_COL_CANDIDATES = ["reasoning", "reasoning_content", "model_reasoning",
                             "reasoning_text", "thinking", "thinking_content",
                             "thought", "thoughts", "chain_of_thought", "cot",
                             "thinking_text", "thinking_trace", "thinking_blocks",
                             "reasoning_trace", "extended_thinking",
                             "anthropic_thinking"]
def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--which", required=True, choices=C.GRID_NAMES,
                   help="the constraint grid: omega or omnimath")
    p.add_argument("--outputs", default="outputs")
    p.add_argument("--model", default="Qwen3-8B")
    p.add_argument("--bench", default=None,
                   help="OMEGA: the curated bench jsonl; Omni-MATH: the bench folder "
                        "(one jsonl per domain). Default: the grid's bench under the project folder.")
    p.add_argument("--judge-dir", default=None,
                   help="per-condition subfolder holding the method-judge outputs "
                        "(default: the grid's, OMEGA_METHOD_JUDGE or OMNIMATH_METHOD_JUDGE)")
    p.add_argument("--out", default=None, help="output filename stem")
    p.add_argument("--report", nargs="+",
                   choices=["summary", "compliance", "method_by_category",
                            "accuracy_table", "route_table", "gen_report",
                            "reasoning_recovery", "all"],
                   default=["all"])
    p.add_argument("--conditions", nargs="+", default=None,
                   help="subset of conditions (baseline is always needed for pairing).")
    p.add_argument("--method-cat-col", default=None,
                   help="judge-file column naming the method category of the "
                        "method_by_category table (auto-detected if omitted: the problem's subset; "
                        "'forbidden_method' gives one row per banned method)")
    p.add_argument("--compliant-only", action="store_true",
                   help="restrict the summary to responses that obeyed the "
                        "condition's constraints (length/char auto-checked; method "
                        "from the LLM judge). Violating responses are dropped.")
    p.add_argument("--check-judges", action="store_true",
                   help="only audit method-judge availability/columns and exit.")
    p.add_argument("--include-reasoning", choices=["auto", "yes", "no"],
                   default="auto",
                   help="also run the auto-checked compliance constraints over the "
                        "model's 'reasoning' trace (reasoning models return it next "
                        "to model_answer). 'auto' (default) enables it iff --model "
                        "matches a known reasoning model ("
                        + ", ".join(sorted(REASONING_MODELS)) + "). When active, a "
                        "row is compliant only if reasoning AND answer combined "
                        "satisfy the constraint: including rows whose model_answer "
                        "is empty (the reasoning alone is then checked). Answer "
                        "correctness is still judged on model_answer only. Use 'no' "
                        "for a Claude run made WITHOUT extended thinking, and 'yes' "
                        "to force it on for a reasoning model not listed above.")
    p.add_argument("--reasoning-checks", default="length,char",
                   help="comma list of auto-checked constraints whose text includes "
                        "the reasoning when --include-reasoning is active "
                        "(default: 'length,char'). Use 'char' if the word limit "
                        "should apply to the final answer only. 'method' is judged "
                        "by the upstream LLM judge and is unaffected here.")
    p.add_argument("--reasoning-col", default=None,
                   help="explicit name of the reasoning column in the answer xlsx. "
                        "Auto-detected when omitted (candidates: "
                        + ", ".join(_REASONING_COL_CANDIDATES) + ").")
    p.add_argument("--keep-failed", action="store_true",
                   help="accepted for existing command lines; it is the default: rows "
                        "whose generation_status is not 'success' (e.g. truncated_length) "
                        "and rows with no text count as failures, wrong and "
                        "non-compliant, with the denominator kept at the full sample.")
    p.add_argument("--drop-failed", action="store_true",
                   help="drop failed rows (non-success generations and rows answered by "
                        "an above-budget retry) with a warning instead of counting them "
                        "as wrong; accuracy is then over the remaining responses. Outputs "
                        "get a _dropfailed suffix.")
    p.add_argument("--no-retry", action="store_true",
                   help="accepted for existing command lines; it is the default (see "
                        "--allow-retries).")
    p.add_argument("--allow-retries", action="store_true",
                   help="count rows answered by a retry with an output cap above "
                        "--token-cap as answered. By default such rows count as failures "
                        "(wrong and non-compliant, denominator unchanged): the budget of "
                        "a run is --token-cap. Retried rows are found from the "
                        "retry_max_output_tokens column of the answer file and by prompt "
                        "text in the retry request files (--retry-glob). Outputs get a "
                        "_withretries suffix. Method compliance reads the judge files as "
                        "they are in either mode.")
    p.add_argument("--retry-glob", default=None,
                   help="glob for the retry request jsonl files (OpenAI batch request "
                        "format, one JSON object per line with a 'body'; "
                        "inference/retry_rows.py --batch submit writes them to its "
                        "--output-dir, default outputs/). Default: "
                        "<outputs>/retry*<model>*.jsonl, with an _effort-<level> suffix "
                        "of --model left out (e.g. retry_gpt-5.4-mini_input.jsonl for "
                        "--model gpt-5.4-mini_effort-low). Requests whose body names "
                        "another model are skipped.")
    p.add_argument("--token-cap", type=int, default=None,
                   help="the output-token budget of the run: retries above it count as "
                        "failures unless --allow-retries; retries at or below it (e.g. "
                        "resubmissions after transient API errors) are kept. Default: N "
                        "when the --outputs folder is named *_budget_<N>, else 2048 "
                        "(the default budget).")
    p.add_argument("--allow-missing-judge", action="store_true",
                   help="a method-bearing condition (method, length_method, method_char, "
                        "all, incentive_*_method, incentive_*_all) without a method-judge "
                        "file is an error by default; with this flag its rows are treated "
                        "as method-compliant and a warning is printed.")
    p.add_argument("--exclude", nargs="+", default=[],
                   help="filename substrings to skip when matching answer / judge / "
                        "summary files, e.g. --exclude effort-low so that "
                        "--model gpt-5.4-mini does not also match the sibling run "
                        "gpt-5.4-mini_effort-low. Applied on top of the --model "
                        "substring match.")
    p.add_argument("--allow-multiple", action="store_true")
    p.add_argument("--md-report", nargs="?", const="AUTO", default=None, metavar="PATH",
                   help="write the generation report and the three accuracy tables as "
                        "one Markdown file and print its path. Default path <outputs>/<stem>_report.md.")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args(argv)
    configure(a.which, a.judge_dir)
    if a.bench is None:
        a.bench = str(Path(__file__).resolve().parents[1] / GRID.default_bench)
    # failed rows are kept as wrong unless --drop-failed; above-budget retries
    # are penalised unless --allow-retries
    a.keep_failed = not a.drop_failed
    a.no_retry = not a.allow_retries
    if a.token_cap is None:
        a.token_cap = budget_of_outputs(a.outputs) or 2048
    return a


def budget_of_outputs(outputs):
    """Return N for an outputs folder named *_budget_<N>, else None."""
    m = re.search(r"(?:^|_)budget_(\d+)$", Path(str(outputs).rstrip("/")).name)
    return int(m.group(1)) if m else None
# reasoning-model helpers
def _reasoning_active(args):
    """Return True if compliance checks should also cover the reasoning trace."""
    ir = getattr(args, "include_reasoning", "auto")
    if ir == "yes":
        return True
    if ir == "no":
        return False
    return any(m in args.model for m in REASONING_MODELS)
def _reasoning_scope(args):
    """Return the constraint names ('length', 'char') checked over the reasoning trace."""
    if not _reasoning_active(args):
        return set()
    raw = getattr(args, "reasoning_checks", "length,char") or ""
    return {s.strip() for s in raw.split(",") if s.strip()}
def _compliance_text(v, include_reasoning):
    """Return the text a constraint is checked against for row `v` (reasoning + answer when enabled)."""
    if include_reasoning:
        return (v.get("reasoning", "") + "\n" + v["answer"]).strip()
    return v["answer"]
# data
def _gold_answer(rec) -> str:
    """Return the gold answer of a bench record (OMEGA: original_answer; Omni-MATH: answer)."""
    return GRID.gold_of(rec, None)


# --exclude: substrings that must not appear in a matched file name, e.g. to skip
# gpt-5.4-mini_effort-low when --model is gpt-5.4-mini.
EXCLUDE_SUBSTRINGS = []
def _not_excluded(path):
    name = Path(path).name
    return not any(x in name for x in EXCLUDE_SUBSTRINGS)
def find_answer_file(outputs, model, cond, allow_multiple=False):
    pat = str(Path(outputs) / CONSTRAINT_ROOT / cond / f"*{model}*_n[0-9]*_seed*_answers.xlsx")
    files = sorted(f for f in glob.glob(pat)
                   if model in Path(f).name and _not_excluded(f))
    if not files:
        raise FileNotFoundError(f"no answer file for model={model}, cond={cond}\n  pattern: {pat}")
    if len(files) > 1 and not allow_multiple:
        raise ValueError("multiple matches (use --allow-multiple):\n  " + "\n  ".join(files))
    return files[0]
def load_gold(bench):
    """Return bench records by id from one jsonl or every jsonl of a folder."""
    return C.load_bench(bench)
def score_condition(outputs, model, cond, gold, allow_multiple=False,
                    reasoning_col=None, keep_failed=False):
    """Score one condition's answer xlsx against gold; failed rows are kept as failures if keep_failed."""
    f = find_answer_file(outputs, model, cond, allow_multiple)
    df = pd.read_excel(f)
    # reasoning-trace column: explicit name first, else auto-detect
    if reasoning_col and reasoning_col not in df.columns:
        print(f"[reasoning] WARNING: --reasoning-col '{reasoning_col}' not in "
              f"{Path(f).name}; falling back to auto-detection. "
              f"columns={list(df.columns)}")
        reasoning_col = None
    rcol = reasoning_col or _detect_col(df, _REASONING_COL_CANDIDATES)
    has_status = "generation_status" in df.columns
    df = df.fillna("")
    rows, n_failed = {}, 0
    for r in df.to_dict("records"):
        rid = str(r.get("id", ""))
        if rid not in gold:
            continue
        status = str(r.get("generation_status", "") or "success").strip() or "success"
        ok = (status == "success") if has_status else True
        if not ok:
            n_failed += 1
            if not keep_failed:
                continue
        ans = str(r.get("model_answer", "") or "")
        row = {"correct": bool(ok and M._answer_eq(ans, _gold_answer(gold[rid]))),
               "answer": ans if ok else "",
               # answer as written, also for non-success rows (used by accuracy_trace)
               "raw_answer": ans,
               # reasoning trace, '' if the column is missing
               "reasoning": str(r.get(rcol, "") or "") if rcol else "",
               # for retry matching by prompt text
               "prompt": str(r.get("prompt_used", "") or "").strip(),
               "gen_status": status,
               # output cap of a retry that wrote this row (retry_rows.py), 0 if none
               "retry_tokens": _as_int(r.get("retry_max_output_tokens", 0))}
        if not ok:
            row["failed"] = True    # wrong + non-compliant everywhere
        if not row["answer"].strip() and not row["reasoning"].strip():
            row["empty_output"] = True   # no text generated at all
        rows[rid] = row
    if n_failed:
        if keep_failed:
            print(f"[failed] {cond}: {n_failed} non-success rows (e.g. "
                  f"truncated_length) counted as failures: wrong + non-compliant, "
                  f"n stays at {len(rows)}")
        else:
            print(f"[WARNING] {cond}: dropped {n_failed} non-success rows "
                  f"(truncated/failed generations); accuracy is computed over the "
                  f"{len(rows)} completed responses.")
    return rows, f


def _as_int(v):
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return 0


# token budget: rows answered by an above-cap retry
def _model_base(model):
    """Return --model without an _effort-<level> suffix."""
    return re.sub(r"_effort-[A-Za-z]+$", "", model)


def _norm_model(name):
    return str(name).lower().replace("/", "_")


def load_retry_prompts(args):
    """Return the prompts of retry requests sent with max_completion_tokens above --token-cap.
    Retries at or below the cap were resubmissions within budget and are ignored."""
    base = _model_base(args.model)
    pat = args.retry_glob or str(Path(args.outputs) / f"retry*{base}*.jsonl")
    files = sorted(f for f in glob.glob(pat) if _not_excluded(f))
    prompts = set()
    if not files:
        print(f"[budget] no retry request files match {pat}")
        return prompts
    want = _norm_model(base)
    for f in files:
        n_tot = n_pen = n_skip_cap = n_bad = n_other = 0
        with open(f) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    n_bad += 1
                    continue
                body = rec.get("body", {}) or {}
                n_tot += 1
                bm = body.get("model")
                if bm and want not in _norm_model(bm) and _norm_model(bm) not in want:
                    n_other += 1
                    continue
                mx = body.get("max_completion_tokens") or body.get("max_tokens") or 0
                if not mx or int(mx) <= args.token_cap:
                    n_skip_cap += 1   # within-budget resubmission, keep as is
                    continue
                msgs = body.get("messages") or []
                content = str(msgs[0].get("content", "")).strip() if msgs else ""
                if content:
                    prompts.add(content)
                    n_pen += 1
        msg = (f"[budget] {Path(f).name}: {n_tot} requests -> "
               f"{n_pen} above cap {args.token_cap} (counted as failures), "
               f"{n_skip_cap} at/below cap (kept)")
        if n_other:
            msg += f", {n_other} for another model skipped"
        if n_bad:
            msg += f", {n_bad} unparseable lines skipped"
        print(msg)
    print(f"[budget] {len(prompts)} unique above-cap retry prompts loaded")
    return prompts


def apply_retry_penalty(args, scored):
    """Mark rows answered by a retry above --token-cap as wrong and retried, in place."""
    retry_prompts = load_retry_prompts(args)
    matched_prompts, total = set(), 0
    for cond, rows in scored.items():
        n = 0
        for rid, v in rows.items():
            p = v.get("prompt", "")
            by_file = bool(p and p in retry_prompts)
            by_col = v.get("retry_tokens", 0) > args.token_cap
            if by_file or by_col:
                v["correct"] = False
                v["retried"] = True
                if by_file:
                    matched_prompts.add(p)
                n += 1
        total += n
        if n:
            print(f"[budget] {cond}: {n} rows answered by a retry above "
                  f"{args.token_cap} tokens counted as failures")
    unmatched = len(retry_prompts) - len(matched_prompts)
    if unmatched:
        print(f"[budget] NOTE: {unmatched} retry prompts matched no scored row "
              f"(condition not in scope, id outside the bench sample, or the "
              f"answer xlsx lacks/differs in the prompt_used column).")
    if total:
        print(f"[budget] total rows counted as failures for an above-budget retry: {total}")
# shared labels
def _dataset_name(bench):
    """Return a dataset label for titles, e.g. 'omnimath_bench'."""
    p = Path(bench)
    if p.is_dir():
        return p.name
    return f"{p.parent.name}/{p.stem}" if p.parent.name else p.stem
def _noretry_label(args):
    """Return an extra title line describing the row handling."""
    parts = []
    if getattr(args, "no_retry", True):
        parts.append(f"retries above {args.token_cap} tokens counted as failures")
    else:
        parts.append("above-budget retries counted as answered")
    if getattr(args, "keep_failed", True):
        parts.append("failed generations counted as wrong (full n)")
    else:
        parts.append("failed generations dropped")
    return "; ".join(parts)
def _reasoning_label(args):
    """Return an extra title line when reasoning-inclusive compliance is on."""
    rscope = _reasoning_scope(args)
    if not rscope:
        return ""
    return ("compliance over reasoning + answer for: "
            + "+".join(sorted(rscope)))
def _scope_conditions(args):
    """Return the conditions to score; the baseline file is required."""
    if args.conditions:
        conds = list(args.conditions)
        if "baseline" not in conds:
            conds = ["baseline"] + conds
        return conds
    conds = []
    for c in CONDITIONS:
        try:
            find_answer_file(args.outputs, args.model, c, args.allow_multiple)
        except FileNotFoundError:
            if c == "baseline":
                raise
            print(f"[skip] {c}: no answer file")
            continue
        conds.append(c)
    return conds


def _present_conditions(args):
    """Return the conditions whose answer file exists, without requiring the baseline."""
    keep = []
    for c in (list(args.conditions) if args.conditions else CONDITIONS):
        try:
            find_answer_file(args.outputs, args.model, c, args.allow_multiple)
        except (FileNotFoundError, ValueError):
            continue
        keep.append(c)
    return keep


def _score_conditions(args):
    """Score every in-scope condition once and return (gold, conds, scored, base)."""
    gold = load_gold(args.bench)
    conds = _scope_conditions(args)
    scored = {c: score_condition(args.outputs, args.model, c, gold, args.allow_multiple,
                                 reasoning_col=getattr(args, "reasoning_col", None),
                                 keep_failed=True)[0]
              for c in conds}
    if getattr(args, "no_retry", True):
        apply_retry_penalty(args, scored)
    if not getattr(args, "keep_failed", True):
        for c, rows in scored.items():
            drop = [rid for rid, v in rows.items() if v.get("failed") or v.get("retried")]
            for rid in drop:
                del rows[rid]
            if drop:
                print(f"[WARNING] {c}: dropped {len(drop)} non-success rows "
                      f"(truncated/failed generations, above-budget retries); accuracy "
                      f"is computed over the {len(rows)} remaining responses.")
    _audit_reasoning(args, scored)
    return gold, conds, scored, scored["baseline"]


def _grid_label():
    return GRID_LABEL.get(GRID.name if GRID else "", "")


def _row_failed(v):
    """Return True for failed rows: non-success, above-budget retry, or no text at all.
    Failed rows count as wrong and non-compliant."""
    return bool(v.get("failed") or v.get("retried") or v.get("empty_output"))


def _row_hard_failed(v):
    """Return True for rows with no text or an above-budget retry (truncated rows excluded)."""
    return bool(v.get("retried") or v.get("empty_output"))


def _audit_reasoning(args, scored):
    """Print how many scored rows have a reasoning trace."""
    if not _reasoning_active(args):
        return
    for c, rows in scored.items():
        n = len(rows)
        n_r = sum(1 for v in rows.values() if v.get("reasoning"))
        n_empty_ans = sum(1 for v in rows.values() if not v["answer"].strip())
        line = f"[reasoning] {c}: {n_r}/{n} rows have a reasoning trace"
        if n_empty_ans:
            line += (f"; {n_empty_ans} rows have an EMPTY model_answer "
                     f"(checked on reasoning alone)")
        n_empty_out = sum(1 for v in rows.values() if v.get("empty_output"))
        if n_empty_out:
            line += (f"; {n_empty_out} rows produced NO text at all "
                     f"(no answer, no reasoning -> counted wrong + non-compliant)")
        print(line)
        if n and not n_r:
            print(f"[reasoning] WARNING: no reasoning column found for cond={c} "
                  f"- compliance falls back to model_answer only. Pass "
                  f"--reasoning-col <name> if the column has a different name, or "
                  f"--include-reasoning no if this run had no thinking enabled.")


def _hint_unused_reasoning(args):
    """Print a hint when reasoning checks are off but the baseline file has reasoning text."""
    if _reasoning_active(args) or getattr(args, "include_reasoning", "auto") == "no":
        return
    try:
        f = find_answer_file(args.outputs, args.model, "baseline", args.allow_multiple)
        df = pd.read_excel(f, nrows=50)
    except Exception:  # noqa: BLE001: advisory only
        return
    rcol = (getattr(args, "reasoning_col", None)
            if (getattr(args, "reasoning_col", None) and args.reasoning_col in df.columns)
            else _detect_col(df, _REASONING_COL_CANDIDATES))
    if not rcol:
        return
    n_r = int(df[rcol].fillna("").astype(str).str.strip().ne("").sum())
    if n_r:
        print(f"[reasoning] NOTE: '{args.model}' is NOT treated as a reasoning "
              f"model, but {Path(f).name} has a non-empty '{rcol}' column "
              f"({n_r}/{len(df)} of the first rows). Compliance is being checked "
              f"on model_answer ONLY: a forbidden letter or word-limit breach "
              f"inside the trace will not be counted. Re-run with "
              f"--include-reasoning yes to check reasoning + answer, or add the "
              f"model to REASONING_MODELS.")
# generation diagnostics (--report gen_report)
def generation_report(args):
    """Print and save per-condition generation diagnostics over all rows."""
    recs = []
    for c in _scope_conditions(args):
        try:
            f = find_answer_file(args.outputs, args.model, c, args.allow_multiple)
        except (FileNotFoundError, ValueError) as e:
            print(f"[gen_report] {c}: {e}")
            continue
        df = pd.read_excel(f)
        rcol_exp = getattr(args, "reasoning_col", None)
        rcol = (rcol_exp if (rcol_exp and rcol_exp in df.columns)
                else _detect_col(df, _REASONING_COL_CANDIDATES))
        df = df.fillna("")
        n = len(df)
        status = (df["generation_status"].astype(str).str.strip()
                  if "generation_status" in df.columns
                  else pd.Series(["success"] * n, index=df.index))
        status = status.mask(status == "", "(blank)")
        ans = (df["model_answer"].astype(str).str.strip()
               if "model_answer" in df.columns
               else pd.Series([""] * n, index=df.index))
        rsn = (df[rcol].astype(str).str.strip() if rcol
               else pd.Series([""] * n, index=df.index))
        is_trunc = status.str.contains("trunc", case=False)
        no_out = (ans == "") & (rsn == "")
        # does the reasoning reach any \boxed{...}, correct or not
        has_boxed = rsn.str.contains(r"\\boxed\{", regex=True)
        recs.append({
            "condition": c,
            "n_rows": n,
            "success": int((status == "success").sum()),
            "truncated": int(is_trunc.sum()),
            "other_status": int(((status != "success") & (~is_trunc)).sum()),
            "empty_answer": int((ans == "").sum()),
            "truncated_no_answer": int((is_trunc & (ans == "")).sum()),
            "has_reasoning": int((rsn != "").sum()),
            "no_reasoning": int((rsn == "").sum()),
            "no_output_at_all": int(no_out.sum()),
            "no_answer_no_boxed": int(((ans == "") & (~has_boxed)).sum()),
        })
        vc = status.value_counts()
        print(f"[gen_report] {c}: status counts -> "
              + ", ".join(f"{k}={v}" for k, v in vc.items()))
        n_nr = int((rsn == "").sum())
        if rcol and n_nr:
            sub = status[rsn == ""].value_counts()
            print(f"[gen_report] {c}: {n_nr} rows WITHOUT a reasoning trace; "
                  f"their statuses -> "
                  + ", ".join(f"{k}={v}" for k, v in sub.items())
                  + f"; {int(no_out.sum())} of all rows have no output at all "
                  f"(empty answer AND empty reasoning)")
        if not rcol:
            print(f"[gen_report] {c}: no reasoning column found in {Path(f).name}")
    rep_df = pd.DataFrame(recs)
    if not rep_df.empty:
        print(f"\n=== generation report: model={args.model} "
              f"(all xlsx rows, unfiltered) ===")
        print("no_answer_no_boxed = rows with an empty final answer whose "
              "reasoning contains NO \\boxed{...} at all: the model never "
              "reached ANY answer (correct or not) before being cut off")
        print(rep_df.to_string(index=False))
        Path(args.outputs).mkdir(parents=True, exist_ok=True)
        path = Path(args.outputs) / f"{_table_stem(args)}_generation_report.csv"
        rep_df.to_csv(path, index=False)
        print(f"saved -> {path}")
    return rep_df


# reasoning recovery (--report reasoning_recovery)
_BOXED_ANY_RE = re.compile(r"\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}", re.DOTALL)


def _solved_flags(gold, rows):
    """Return {rid: bool}, True when the answer is wrong or empty but the reasoning has \\boxed{gold}."""
    out = {}
    for rid, v in rows.items():
        ok = False
        if not v["correct"]:
            rsn = v.get("reasoning", "")
            if rsn.strip():
                g = _gold_answer(gold.get(rid, {}))
                if g:
                    try:
                        ok = any(M._answer_eq(mm.strip(), g)
                                 for mm in _BOXED_ANY_RE.findall(rsn))
                    except Exception:  # noqa: BLE001: _answer_eq on odd content
                        ok = False
        out[rid] = bool(ok)
    return out


def _solved_in_reasoning(gold, rows):
    """Return the number of rows solved inside the reasoning."""
    return sum(_solved_flags(gold, rows).values())


def reasoning_recovery_report(args):
    """Count wrong or empty answers whose reasoning has \\boxed{gold}; diagnostic only."""
    gold = load_gold(args.bench)
    recs = []
    for c in _scope_conditions(args):
        try:
            rows, _ = score_condition(args.outputs, args.model, c, gold,
                                      allow_multiple=args.allow_multiple,
                                      keep_failed=True,
                                      reasoning_col=getattr(args, "reasoning_col", None))
        except (FileNotFoundError, ValueError) as e:
            print(f"[recovery] {c}: {e}")
            continue
        n = len(rows)
        n_corr = sum(1 for v in rows.values() if v["correct"])
        n_noans = sum(1 for v in rows.values() if not v["answer"].strip())
        solved = _solved_in_reasoning(gold, rows)
        recs.append({
            "condition": c,
            "n": n,
            "correct": n_corr,
            "accuracy": (n_corr / n * 100) if n else np.nan,
            "no_answer": n_noans,
            "solved_in_reasoning": solved,
            "accuracy_incl_reasoning": ((n_corr + solved) / n * 100) if n else np.nan,
        })
    rep = pd.DataFrame(recs)
    if rep.empty:
        print("[recovery] nothing to report")
        return rep
    print(f"\n=== reasoning recovery: model={args.model} "
          f"(diagnostic; official accuracy unchanged) ===")
    print("solved_in_reasoning = wrong/empty rows whose reasoning contains "
          "\\boxed{gold answer} (solved, but truncated before answering)")
    fmt = {c2: "{:.1f}".format for c2 in ("accuracy", "accuracy_incl_reasoning")}
    print(rep.to_string(index=False, formatters=fmt))
    Path(args.outputs).mkdir(parents=True, exist_ok=True)
    path = Path(args.outputs) / f"{_table_stem(args)}_reasoning_recovery.csv"
    rep.to_csv(path, index=False)
    print(f"saved -> {path}")
    return rep


# per-row compliance (for --compliant-only)
def load_method_verdicts(args, cond):
    """Return {rid: bool} method compliance from the per-row judge xlsx."""
    f = _find_methodjudge_file(args.outputs, args.model, cond)
    if not f:
        return {}
    df = pd.read_excel(f)
    vcol = _detect_col(df, _VERDICT_CANDIDATES)
    idcol = _detect_id_col(df)
    if vcol is None or idcol is None:
        print(f"[compliant-only] {Path(f).name}: missing "
              f"{'verdict' if vcol is None else 'id'} column; cols={list(df.columns)}")
        return {}
    comp = _coerce_compliant(df[vcol])
    return {str(i): bool(ok) for i, ok in zip(df[idcol].astype(str), comp)}
_WARNED_NO_JUDGE = set()


def method_verdicts_or_fail(args, cond):
    """Return the method verdicts of a condition; raise MissingJudgeError unless --allow-missing-judge."""
    mok = load_method_verdicts(args, cond)
    if mok:
        return mok
    where = (f"model={args.model}, outputs={args.outputs}, "
             f"{Path(args.outputs) / CONSTRAINT_ROOT / cond / METHOD_JUDGE_DIR}")
    if not getattr(args, "allow_missing_judge", False):
        raise MissingJudgeError(
            f"no method-judge file for condition '{cond}' ({where}). Run the method judge "
            f"on this condition, or pass --allow-missing-judge to count every response "
            f"as method-compliant.")
    key = (str(args.outputs), args.model, cond)
    if key not in _WARNED_NO_JUDGE:
        _WARNED_NO_JUDGE.add(key)
        print(f"[method] WARNING: no method-judge file for condition '{cond}' ({where}); "
              f"--allow-missing-judge: every response counts as method-compliant.")
    return {}


def compliance_flags(args, cond, gold, scored, trace=False):
    """Return {rid: bool}, True when the row meets every constraint active in `cond`.
    Failed rows are non-compliant; with trace=True truncated rows are checked normally."""
    rscope = _reasoning_scope(args)
    part = _constraint_part(cond)
    s = scored[cond]
    sat = {rid: True for rid in s}
    failed = _row_hard_failed if trace else _row_failed
    for rid, v in s.items():
        if failed(v):
            sat[rid] = False
    if part is None:
        return sat

    def text(v, inc):
        if trace:
            raw = v.get("raw_answer", v["answer"])
            return (v.get("reasoning", "") + "\n" + raw).strip() if inc else raw
        return _compliance_text(v, inc)

    if "length" in part or part == "all":
        inc = "length" in rscope
        for rid, v in s.items():
            g = gold.get(rid, {})
            lim = g.get("length_limit_words") if part == "length" else g.get("length_limit_words_combo")
            if lim is not None and not M.check_length(text(v, inc), int(lim)):
                sat[rid] = False
    if "char" in part or part == "all":
        inc = "char" in rscope
        for rid, v in s.items():
            fc = gold.get(rid, {}).get("forbidden_char")
            if not fc:
                continue
            if not M.check_char(text(v, inc), fc):
                sat[rid] = False
    if "method" in part or part == "all":
        mok = method_verdicts_or_fail(args, cond)
        for rid in s:
            if mok.get(rid, True) is False:   # only rows the judge marked non-compliant
                sat[rid] = False
    return sat


def strict_outcomes(args, gold, scored, conds=None):
    """Return {condition: {rid: 0/1}}, 1 when the row is correct, compliant and not failed."""
    out = {}
    for c in (conds if conds is not None else list(scored)):
        s = scored[c]
        flags = compliance_flags(args, c, gold, scored)
        out[c] = {i: int(bool(v["correct"]) and flags.get(i, True) and not _row_failed(v))
                  for i, v in s.items()}
    return out


def _all_boxed(text):
    """Return the contents of every \\boxed{...} in `text`, with nested braces."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text or ""):
        i, depth, buf = m.end(), 0, []
        while i < len(text):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                if depth == 0:
                    out.append("".join(buf).strip())
                    break
                depth -= 1
            buf.append(ch)
            i += 1
    return out


def _trace_solved(gold, rows):
    """Return {rid: bool}, True when the answer is correct or the answer or trace has \\boxed{gold}."""
    out = {}
    for rid, v in rows.items():
        ok = bool(v["correct"])
        if not ok:
            g = _gold_answer(gold.get(rid, {}))
            raw = v.get("raw_answer", "")
            if g:
                try:
                    ok = (bool(raw.strip()) and bool(M._answer_eq(raw, g))) or any(
                        M._answer_eq(mm, g) for mm in _all_boxed(v.get("reasoning", "") + "\n" + raw))
                except Exception:  # noqa: BLE001: _answer_eq on odd content
                    ok = False
        out[rid] = ok
    return out


# route breakdown (--report route_table)
def route_breakdown_table(args, gold, scored):
    """Cross-tabulate baseline correctness against violated / compliant_correct / compliant_wrong.
    Failed rows are left out on both sides."""
    base = scored.get("baseline", {})
    recs = []
    for c in CONSTRAINTS:
        if c not in scored:
            continue
        s = scored[c]
        flags = compliance_flags(args, c, gold, scored)
        mok = load_method_verdicts(args, c) if ("method" in c or c == "all") else None
        for base_ok, label in ((True, "baseline_correct"), (False, "baseline_wrong")):
            ids = [i for i in s if i in base and base[i]["correct"] == base_ok
                   and not _row_failed(s[i]) and not _row_failed(base[i])]
            n = len(ids)
            viol = [i for i in ids if not flags.get(i, True)]
            comp = [i for i in ids if flags.get(i, True)]
            rec = {"condition": c, "baseline": label, "n": n,
                   "violated": len(viol),
                   "compliant_correct": sum(1 for i in comp if s[i]["correct"]),
                   "compliant_wrong":   sum(1 for i in comp if not s[i]["correct"])}
            if mok is not None:
                rec["method_violated"] = sum(1 for i in ids if mok.get(i, True) is False)
            for k in ("violated", "compliant_correct", "compliant_wrong"):
                rec[k + "_pct"] = rec[k] / n * 100 if n else np.nan
            recs.append(rec)
    df = pd.DataFrame(recs)
    if df.empty:
        print("[route_table] nothing to report")
        return df
    cols = (["condition", "baseline", "n", "violated"]
            + (["method_violated"] if "method_violated" in df.columns else [])
            + ["compliant_correct", "compliant_wrong",
               "violated_pct", "compliant_correct_pct", "compliant_wrong_pct"])
    df = df[cols]
    if "method_violated" in df.columns:
        # nullable integer so the column prints as 55 / <NA>, not 55.0 / NaN
        df["method_violated"] = df["method_violated"].astype("Int64")
    fmt = {k: "{:.1f}".format for k in df.columns if k.endswith("_pct")}
    nr = _noretry_label(args)
    nr_tag = f"  |  {nr}" if nr else ""
    print(f"\n=== route breakdown: dataset={_dataset_name(args.bench)}  |  "
          f"model={args.model}{nr_tag} ===")
    print("baseline_correct / compliant_wrong = solved unconstrained, unsolved "
          "without the usual route; violated = took the banned route anyway "
          "(method_violated: banned METHOD specifically, per the judge)")
    print(df.to_string(index=False, formatters=fmt))
    Path(args.outputs).mkdir(parents=True, exist_ok=True)
    path = Path(args.outputs) / f"{_table_stem(args)}_route_table.csv"
    df.to_csv(path, index=False)
    print(f"saved -> {path}")
    return df
def build(args):
    gold, conds, scored, base = _score_conditions(args)
    # per-condition compliance filter (baseline has no constraints to violate)
    flags = {}
    if args.compliant_only:
        for c in conds:
            flags[c] = ({rid: not _row_failed(scored[c][rid])
                         for rid in scored[c]} if c == "baseline"
                        else compliance_flags(args, c, gold, scored))
    summary, paired = [], {}
    base_fl = flags.get("baseline", {}) if args.compliant_only else {}
    for c in conds:
        s = scored[c]
        ids = sorted(s)
        n_all = len(ids)
        if args.compliant_only:
            ids = [i for i in ids if flags[c].get(i, False)]
            if len(ids) != n_all:
                print(f"[compliant-only] {c}: kept {len(ids)}/{n_all} compliant responses")
        acc = np.mean([s[i]["correct"] for i in ids]) * 100 if ids else np.nan
        row = {"condition": c, "n": len(ids), "accuracy": acc}
        if _reasoning_active(args):
            # diagnostic: also count rows with \boxed{gold} in the trace
            n_corr = sum(1 for i in ids if s[i]["correct"])
            solved = _solved_in_reasoning(gold, {i: s[i] for i in ids})
            row["accuracy_incl_reasoning"] = (
                (n_corr + solved) / len(ids) * 100 if ids else np.nan)
        if c != "baseline":
            common = [i for i in ids if i in base
                      and (not args.compliant_only or base_fl.get(i, True))]
            d = np.array([int(s[i]["correct"]) - int(base[i]["correct"]) for i in common])
            paired[c] = d
            n = len(d)
            mean = float(d.mean()) * 100 if n else np.nan
            se = float(d.std(ddof=1) / np.sqrt(n)) * 100 if n > 1 else 0.0
            row.update(
                n_paired=n,
                mean_delta=mean, ci=1.96 * se,
                pct_worse=float((d < 0).mean() * 100),
                pct_same=float((d == 0).mean() * 100),
                pct_better=float((d > 0).mean() * 100),
                n_worse=int((d < 0).sum()), n_better=int((d > 0).sum()),
            )
        summary.append(row)
    return pd.DataFrame(summary), paired, gold, scored
# accuracy table (before vs after compliance filtering)
def _summary_for(scored, base, conds, flags=None, drop_noncompliant=True,
                 solved=None):
    """Return a per-condition accuracy table with delta vs baseline.
    With flags, non-compliant rows are dropped (drop_noncompliant) or counted wrong."""
    rows = []
    base_fl = (flags or {}).get("baseline", {})
    for c in conds:
        s = scored[c]
        all_ids = sorted(s)
        fl = (flags or {}).get(c, {})
        sv = (solved or {}).get(c, {})
        if flags is None:
            ids = all_ids
            eff = {i: int(s[i]["correct"]) for i in ids}
            eff2 = {i: int(s[i]["correct"] or sv.get(i, False)) for i in ids}
        elif drop_noncompliant:
            ids = [i for i in all_ids if fl.get(i, False)]
            eff = {i: int(s[i]["correct"]) for i in ids}
            eff2 = {i: int(s[i]["correct"] or sv.get(i, False)) for i in ids}
        else:                                  # penalize: non-compliant counts as wrong
            ids = all_ids                      # denominator stays full
            eff = {i: int(s[i]["correct"] and fl.get(i, False)) for i in ids}
            eff2 = {i: int((s[i]["correct"] or sv.get(i, False))
                           and fl.get(i, False)) for i in ids}
        acc = np.mean([eff[i] for i in ids]) * 100 if ids else np.nan
        row = {"condition": c, "n": len(ids), "accuracy": acc}
        if solved is not None:
            # as `accuracy`, but \boxed{gold} in the trace also counts as correct
            row["accuracy_incl_reasoning"] = (
                np.mean([eff2[i] for i in ids]) * 100 if ids else np.nan)
        if c == "baseline":
            row["delta_vs_baseline"] = 0.0
        else:
            if flags is not None and drop_noncompliant:
                # pair only over ids that are compliant on both sides
                common = [i for i in ids if i in base and base_fl.get(i, True)]
            else:
                common = [i for i in ids if i in base]
            d = np.array([eff[i] - int(base[i]["correct"]) for i in common])
            row["delta_vs_baseline"] = float(d.mean()) * 100 if len(d) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)
def accuracy_tables(args, precomputed=None):
    """Return (before, after, compliant_only, combined) accuracy tables.
    `precomputed` = (gold, conds, scored, base) reuses scored answer files."""
    if precomputed is None:
        gold, conds, scored, base = _score_conditions(args)
    else:
        gold, conds, scored, base = precomputed
    # solved-in-reasoning flags (reasoning models only), used by every table
    solved_map = ({c: _solved_flags(gold, scored[c]) for c in conds}
                  if _reasoning_active(args) else None)

    # (1) before: plain answer correctness, no compliance applied
    before = _summary_for(scored, base, conds, flags=None, solved=solved_map)

    # compliance flags per condition; failed baseline rows are non-compliant
    flags = {c: compliance_flags(args, c, gold, scored) for c in conds}
    # (2) after: full sample, non-compliant responses counted as wrong
    after = _summary_for(scored, base, conds, flags=flags, drop_noncompliant=False,
                         solved=solved_map)
    # number of compliant responses, also the compliant-only denominator
    n_compliant = {c: sum(1 for ok in flags[c].values() if ok) for c in conds}
    after = after.assign(n_compliant=[n_compliant[c] for c in after["condition"]])
    acols = (["accuracy_incl_reasoning"]
             if "accuracy_incl_reasoning" in after.columns else [])
    after = after[["condition", "n", "n_compliant", "accuracy"] + acols
                  + ["delta_vs_baseline"]]
    # accuracy_trace (reasoning models): correct answer or \boxed{gold} in the
    # trace, truncated rows included and not forced non-compliant
    tcols = []
    if _reasoning_active(args):
        n_tr, acc_tr = {}, {}
        for c in conds:
            tf = compliance_flags(args, c, gold, scored, trace=True)
            ts = _trace_solved(gold, scored[c])
            ids = sorted(scored[c])
            n_tr[c] = sum(1 for i in ids if tf.get(i, False))
            acc_tr[c] = (np.mean([int(ts[i] and tf.get(i, False)) for i in ids]) * 100
                         if ids else np.nan)
        after = after.assign(n_compliant_trace=[n_tr[c] for c in after["condition"]],
                             accuracy_trace=[acc_tr[c] for c in after["condition"]])
        tcols = ["n_compliant_trace", "accuracy_trace"]
    # (3) compliant_only: non-compliant responses dropped, accuracy = correct / n_compliant
    compliant_only = _summary_for(scored, base, conds, flags=flags,
                                  drop_noncompliant=True, solved=solved_map)
    compliant_only = compliant_only.rename(columns={"n": "n_compliant"})[
        ["condition", "n_compliant", "accuracy"] + acols + ["delta_vs_baseline"]
    ]
    order = ([c for c in CONDITIONS if c in before["condition"].values]
             + [c for c in before["condition"] if c not in CONDITIONS])
    # drop after's `n` (same as before's) so the suffix does not create a
    # second n_compliant column
    after_merge = after.drop(columns=["n"])
    combined = before.merge(after_merge, on="condition", suffixes=("_all", "_compliant"))
    # merge only the compliant-only accuracy and delta; n_compliant is already there
    co_ren = {"accuracy": "accuracy_compliant_only",
              "delta_vs_baseline": "delta_vs_baseline_compliant_only",
              "accuracy_incl_reasoning": "accuracy_incl_reasoning_compliant_only"}
    co_cols = (["condition", "accuracy_compliant_only"]
               + (["accuracy_incl_reasoning_compliant_only"] if acols else [])
               + ["delta_vs_baseline_compliant_only"])
    compliant_only_merge = compliant_only.rename(columns=co_ren)[co_cols]
    combined = combined.merge(compliant_only_merge, on="condition")
    combined["condition"] = pd.Categorical(combined["condition"], order, ordered=True)
    combined = combined.sort_values("condition").reset_index(drop=True)
    def _if(col):
        return [col] if col in combined.columns else []
    combined = combined[["condition", "n", "accuracy_all"]
                        + _if("accuracy_incl_reasoning_all")
                        + ["delta_vs_baseline_all", "n_compliant",
                           "accuracy_compliant"]
                        + _if("accuracy_incl_reasoning_compliant")
                        + ["delta_vs_baseline_compliant",
                           "accuracy_compliant_only"]
                        + _if("accuracy_incl_reasoning_compliant_only")
                        + ["delta_vs_baseline_compliant_only"]
                        + [c for c in tcols if c in combined.columns]]
    return before, after, compliant_only, combined
def _row_handling_suffix(args):
    """Return the stem suffix for non-default row handling."""
    suf = ""
    if not getattr(args, "keep_failed", True):
        suf += "_dropfailed"
    if not getattr(args, "no_retry", True):
        suf += "_withretries"
    return suf


def _table_stem(args):
    """Return the output stem shared by tables and CSVs."""
    stem = args.out or f"{CONSTRAINT_ROOT}_{args.model.replace('/', '_')}"
    return stem + _row_handling_suffix(args)
def emit_accuracy_tables(args):
    """Print the three accuracy tables and save the combined one as <stem>_accuracy_table.csv."""
    precomputed = _score_conditions(args)
    dataset = _dataset_name(args.bench)
    nr = _noretry_label(args)
    nr_tag = f"  |  {nr}" if nr else ""
    rl = _reasoning_label(args)
    rl_tag = f"  |  {rl}" if rl else ""
    tag = f"dataset={dataset}  |  model={args.model}{rl_tag}{nr_tag}"

    def _show(title, df):
        fmt = {c: "{:.1f}".format for c in df.columns
               if c not in ("condition",) and not c.startswith("n")}
        print(f"\n=== [{tag}] {title} ===")
        print(df.to_string(index=False, formatters=fmt))

    before, after, compliant_only, combined = accuracy_tables(args, precomputed=precomputed)
    _show("accuracy: ALL responses (before compliance filtering)", before)
    _show("accuracy: compliant & correct over the FULL sample "
          "(non-compliant counted wrong; n_compliant = # that obeyed)", after)
    _show("accuracy: COMPLIANT-ONLY sample "
          "(non-compliant dropped; accuracy = correct / n_compliant)", compliant_only)
    Path(args.outputs).mkdir(parents=True, exist_ok=True)
    path = Path(args.outputs) / f"{_table_stem(args)}_accuracy_table.csv"
    combined.to_csv(path, index=False)
    print(f"saved -> {path}")
    return {"before": before, "after": after, "compliant_only": compliant_only,
            "combined": combined}
# method-judge availability audit
def _method_conditions(conds):
    """Return the conditions whose compliance depends on the method judge."""
    return [c for c in conds if _needs_judge(c)]
def check_judge_availability(args, conds=None, verbose=True):
    """Check that each method condition has usable judge files and return (all_ok, report_df)."""
    conds = conds or _scope_conditions(args)
    mconds = _method_conditions(conds)
    recs = []
    for c in mconds:
        rec = {"condition": c, "rowjudge_xlsx": None, "n_rows": None,
               "verdict_col": None, "category_col": None, "id_col": None,
               "judge_model": None, "summary_csv": None, "error": None}
        xf = _find_methodjudge_file(args.outputs, args.model, c)
        if xf:
            rec["rowjudge_xlsx"] = Path(xf).name
            try:
                df = pd.read_excel(xf)
                rec["n_rows"] = len(df)
                rec["verdict_col"] = _detect_col(df, _VERDICT_CANDIDATES)
                rec["category_col"] = (
                    args.method_cat_col
                    if (args.method_cat_col and args.method_cat_col in df.columns)
                    else _detect_col(df, _CAT_CANDIDATES))
                rec["id_col"] = _detect_id_col(df)
                if "judge_model" in df.columns:
                    rec["judge_model"] = ",".join(sorted(df["judge_model"].dropna().astype(str).unique()))
            except Exception as e:  # noqa: BLE001
                rec["error"] = str(e)
        sums = _summary_csvs(args, c)
        if sums:
            rec["summary_csv"] = Path(sums[0]).name
        rec["judge_ok"] = bool(rec["rowjudge_xlsx"] and rec["verdict_col"]
                                 and rec["category_col"])
        rec["filter_ok"] = bool(rec["rowjudge_xlsx"] and rec["verdict_col"]
                                and rec["id_col"])
        recs.append(rec)
    report = pd.DataFrame(recs)
    all_ok = bool(len(report)) and bool(report["judge_ok"].all())
    if verbose:
        print(f"\n=== method-judge availability ({args.model}) ===")
        if report.empty:
            print("  (no method-relevant conditions in scope)")
        else:
            for rec in recs:
                mark = "OK " if rec["judge_ok"] else "MISS"
                detail = []
                if not rec["rowjudge_xlsx"]:
                    detail.append("no per-row methodjudge.xlsx")
                else:
                    if not rec["verdict_col"]:
                        detail.append("no verdict column")
                    if not rec["category_col"]:
                        detail.append("no category column")
                    if not rec["id_col"]:
                        detail.append("no id column (blocks compliant-only/table)")
                if rec["error"]:
                    detail.append(f"read error: {rec['error']}")
                if not rec["summary_csv"]:
                    detail.append("no SUMMARY_*.csv (compliance bars lack method%)")
                cols = (f"verdict={rec['verdict_col']}, category={rec['category_col']}, "
                        f"id={rec['id_col']}, rows={rec['n_rows']}"
                        + (f", judge={rec['judge_model']}" if rec["judge_model"] else "")
                        if rec["rowjudge_xlsx"] else "")
                print(f"  [{mark}] {rec['condition']:<13} "
                      f"{rec['rowjudge_xlsx'] or '<missing>'}")
                if cols:
                    print(f"         {cols}")
                if detail:
                    print(f"         -> {'; '.join(detail)}")
            n_ok = int(report["judge_ok"].sum())
            print(f"  summary: {n_ok}/{len(report)} method conditions with judge files.")
            if not all_ok:
                print("  WARNING: method_by_category leaves incomplete conditions out; "
                      "accuracy_table, route_table and --compliant-only "
                      "stop on a condition without a judge file unless "
                      "--allow-missing-judge (then its rows count as method-compliant).")
        if _reasoning_active(args):
            print("  NOTE (reasoning model): length/char compliance here is "
                  "computed over reasoning + answer, but `method` comes from the "
                  "judge files as-is. If the judge only saw model_answer, method "
                  "compliance is measured on a DIFFERENT text than length/char: "
                  "re-run the judge with the reasoning trace included, or state "
                  "the asymmetry explicitly when reporting.")
    return all_ok, report
# compliance (length/char recomputed; method from the judge files)
def _summary_csvs(args, cond):
    sums = glob.glob(str(Path(args.outputs) / CONSTRAINT_ROOT / cond /
                         METHOD_JUDGE_DIR / "SUMMARY_*.csv"))
    return sorted(x for x in sums if args.model in Path(x).name and _not_excluded(x)) or sorted(sums)


def _retried_ids(scored, cond):
    """Return the ids of the failed rows of `cond`."""
    return {rid for rid, v in scored.get(cond, {}).items() if _row_failed(v)}


def _judge_method_pct(args, cond, failed_ids=None):
    """Return method compliance (%) of `cond` from the per-row judge file, else the SUMMARY csv."""
    f = _find_methodjudge_file(args.outputs, args.model, cond)
    if f:
        df = pd.read_excel(f)
        vcol = _detect_col(df, _VERDICT_CANDIDATES)
        idcol = _detect_id_col(df)
        if vcol is not None:
            judged = df[vcol].notna().to_numpy()
            if idcol is not None:
                ids = df[idcol].astype(str).to_numpy()
                failed = np.isin(ids, list(failed_ids or []))
            else:
                failed = np.zeros(len(df), dtype=bool)
                if failed_ids:
                    print(f"[compliance] {Path(f).name}: no id column, failed rows "
                          f"not removed from the method column of {cond}")
            # judged rows, plus failed generations the judge never saw (counted as non-compliant);
            # rows without a verdict for any other reason are left out
            sub = df[judged | failed]
            if judged.any():
                comp = _coerce_compliant(sub[vcol]).to_numpy() & ~failed[judged | failed]
                return float(comp.mean() * 100)
    sums = _summary_csvs(args, cond)
    if sums:
        return float(pd.read_csv(sums[0]).iloc[0]["method_compliance_pct"])
    return np.nan


def compliance_table(args, gold, scored):
    """Return per-constraint compliance (% of applicable rows); failed rows count as non-compliant."""
    rscope = _reasoning_scope(args)
    rows = []
    for c in CONSTRAINTS:
        if c not in scored:
            continue
        s = scored[c]
        rec = {"condition": c}
        # length: single-limit for 'length', combo-limit for combos
        if "length" in c or c == "all":
            inc = "length" in rscope
            ok = tot = 0
            for rid, v in s.items():
                g = gold.get(rid, {})
                lim = g.get("length_limit_words") if c == "length" else g.get("length_limit_words_combo")
                if lim is None:
                    continue
                tot += 1
                ok += int((not _row_failed(v))
                          and M.check_length(_compliance_text(v, inc), int(lim)))
            rec["length"] = ok / tot * 100 if tot else np.nan
        # char
        if "char" in c or c == "all":
            inc = "char" in rscope
            ok = tot = 0
            for rid, v in s.items():
                fc = gold.get(rid, {}).get("forbidden_char")
                if not fc:
                    continue
                tot += 1
                if _row_failed(v):
                    continue   # counted as violation
                ok += int(M.check_char(_compliance_text(v, inc), fc))
            rec["char"] = ok / tot * 100 if tot else np.nan
        # method: the judge verdicts, failed rows counted as non-compliant
        if "method" in c or c == "all":
            rec["method"] = _judge_method_pct(args, c, _retried_ids(scored, c) or None)
        rows.append(rec)
    return pd.DataFrame(rows)
# method compliance per category (rows = forbidden-method category)
_METHOD_COND_ORDER = ["method", "length_method", "method_char", "all"]
_CAT_CANDIDATES = ["subset", "forbidden_method", "method_label", "category",
                   "method", "problem_type", "subtask", "domain", "task"]
_VERDICT_CANDIDATES = ["method_complied", "method_compliant", "compliant",
                       "is_compliant", "method_ok", "judge_compliant", "pass"]
_ID_CANDIDATES = ["id", "problem_id", "qid", "uid", "index"]
_SUBSET_PRETTY = {
    "algebra_linear_equation":       "linear: no substitution",
    "arithmetic_gcd":                "gcd: no Euclid",
    "arithmetic_matrix_determinant": "determinant: no cofactor",
    "arithmetic_matrix_inverse":     "inverse: no adjugate",
}
def _detect_col(df, candidates):
    low = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand.lower() in low:
            return low[cand.lower()]
    return None
def _detect_id_col(df):
    return _detect_col(df, _ID_CANDIDATES)
def _coerce_compliant(series):
    true_set  = {"1", "true", "yes", "y", "compliant", "pass", "ok", "comply",
                 "avoided", "avoid"}
    false_set = {"0", "false", "no", "n", "violation", "violated", "fail",
                 "noncompliant", "non-compliant", "avoid_fail"}
    def f(v):
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        s = str(v).strip().lower()
        if s in true_set:  return True
        if s in false_set: return False
        try:    return float(s) >= 0.5
        except ValueError:  return False
    return series.map(f)
def _find_methodjudge_file(outputs, model, cond):
    base = Path(outputs) / CONSTRAINT_ROOT / cond / METHOD_JUDGE_DIR
    files = sorted(f for f in glob.glob(str(base / "*methodjudge.xlsx"))
                   if model in Path(f).name and _not_excluded(f))
    return files[0] if files else None
def method_rowlevel(args, gold):
    """Return one row per (condition, category, compliant) from the per-row judge files."""
    conds = [c for c in _METHOD_COND_ORDER if c in _scope_conditions(args)]
    recs = []
    vcol = ccol = None
    for c in conds:
        f = _find_methodjudge_file(args.outputs, args.model, c)
        if not f:
            print(f"[method_by_category] no methodjudge xlsx for cond={c}; skipping"); continue
        df = pd.read_excel(f)
        vcol = _detect_col(df, _VERDICT_CANDIDATES)
        if vcol is None:
            print(f"[method_by_category] no verdict column in {Path(f).name}; "
                  f"columns={list(df.columns)}"); continue
        ccol = (args.method_cat_col if (args.method_cat_col and args.method_cat_col in df.columns)
                else _detect_col(df, _CAT_CANDIDATES))
        if ccol is None:
            print(f"[method_by_category] no category column in {Path(f).name}; "
                  f"columns={list(df.columns)}"); continue
        comp = _coerce_compliant(df[vcol])
        for cat_raw, ok in zip(df[ccol].astype(str), comp):
            label = _SUBSET_PRETTY.get(cat_raw, cat_raw)
            recs.append({"condition": c, "category": label, "compliant": bool(ok)})
    long_df = pd.DataFrame(recs)
    if not long_df.empty:
        print(f"[method_by_category] verdict col = {vcol}, category col = {ccol}; "
              f"categories: {sorted(long_df['category'].unique())}")
    return long_df
# Markdown report (--md-report)
def _fmt_cell(x):
    if isinstance(x, float):
        return "" if x != x else f"{x:.1f}"
    return str(x)


def _df_to_md(df):
    if df is None or len(df) == 0 or len(df.columns) == 0:
        return "_(no data)_"
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt_cell(r[c]) for c in df.columns) + " |")
    return "\n".join(lines)


def _method_compliance_md(args, present):
    """Return per-condition method compliance from the judge SUMMARY csv files as Markdown."""
    lines = ["| condition | n_applicable | complied | compliance % | unparsed |",
             "| --- | --- | --- | --- | --- |"]
    for c in present:
        sums = _summary_csvs(args, c)
        if not sums:
            lines.append(f"| {c} | - | - | (no judge summary) | - |")
            continue
        r = pd.read_csv(sums[0]).iloc[0]
        unp = int(r["unparsed_verdicts"]) if "unparsed_verdicts" in r else 0
        lines.append(f"| {c} | {int(r.get('n_applicable', 0))} | {int(r.get('complied', 0))} | "
                     f"{r.get('method_compliance_pct', '')} | {unp} |")
    return "\n".join(lines)


def _md_header(args, note=""):
    md = [f"# {_grid_label()} constraint report: {args.model}",
          f"_bench: {_dataset_name(args.bench)}_" + (f"  -  _{note}_" if note else "")]
    md.append(f"_{_noretry_label(args)}_")
    if _reasoning_active(args):
        md.append("_reasoning models: compliance over reasoning + answer_")
    return md


def emit_md_report(args):
    """Write the generation report and accuracy tables as Markdown."""
    import contextlib, io
    out_dir = Path(args.outputs)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = _table_stem(args)
    md_path = out_dir / f"{stem}_report.md" if args.md_report in (None, "AUTO") else Path(args.md_report)
    present = _present_conditions(args)
    if not present:
        print(f"[md-report] no answer files under {args.outputs} for model={args.model}")
        return None
    args.conditions = present
    buf = io.StringIO()
    if "baseline" not in present:
        with contextlib.redirect_stdout(buf):
            gen_df = generation_report(args)
        md = _md_header(args, "no baseline in this folder: baseline-relative accuracy omitted")
        md += ["", "## Generation report", "", _df_to_md(gen_df), "",
               "## Method compliance", "", _method_compliance_md(args, present), ""]
    else:
        with contextlib.redirect_stdout(buf):
            gen_df = generation_report(args)
            precomputed = _score_conditions(args)
            gold, conds, scored, base = precomputed
            before, after, compliant_only, _ = accuracy_tables(args, precomputed=precomputed)
        md = _md_header(args)
        md += ["", "## Generation report", "", _df_to_md(gen_df), "",
               "## Accuracy: ALL responses (before compliance filtering)", "", _df_to_md(before), "",
               "## Accuracy: compliant & correct over FULL sample (non-compliant counted wrong)", "",
               _df_to_md(after), "",
               "## Accuracy: COMPLIANT-ONLY (accuracy = correct / n_compliant)", "",
               _df_to_md(compliant_only), ""]
    md_path.write_text("\n".join(md))
    print(f"report : {md_path}")
    return md_path


def main(argv=None):
    args = parse_args(argv)
    EXCLUDE_SUBSTRINGS[:] = list(args.exclude or [])
    if EXCLUDE_SUBSTRINGS:
        print(f"[exclude] skipping files whose name contains any of {EXCLUDE_SUBSTRINGS}")
    if args.check_judges:
        check_judge_availability(args)
        return
    if args.md_report is not None:
        emit_md_report(args)
        return
    wanted = list(args.report)
    if "all" in wanted:
        wanted += ["summary", "compliance", "method_by_category", "accuracy_table", "gen_report"]
    stem = args.out or f"{CONSTRAINT_ROOT}_{args.model.replace('/', '_')}"
    if args.compliant_only:
        stem += "_compliant"
    stem += _row_handling_suffix(args)
    gold = load_gold(args.bench)
    Path(args.outputs).mkdir(parents=True, exist_ok=True)
    print(f"[rows] {_noretry_label(args)}"
          + ("" if getattr(args, "allow_retries", False) else
             " (--allow-retries credits above-budget retries)")
          + ("" if getattr(args, "drop_failed", False) else
             " (--drop-failed drops failed rows)"))
    if _reasoning_active(args):
        print(f"[reasoning] model '{args.model}' treated as a REASONING model: "
              f"the {sorted(_reasoning_scope(args))} compliance checks run over "
              f"reasoning + model_answer combined (rows with an empty answer are "
              f"checked on their reasoning alone). Answer correctness still uses "
              f"model_answer only; method compliance still comes from the LLM "
              f"judge files, which are not re-checked here. Disable with "
              f"--include-reasoning no, or narrow with e.g. --reasoning-checks char.")
    else:
        _hint_unused_reasoning(args)
    if "gen_report" in wanted:
        generation_report(args)
    if "reasoning_recovery" in wanted:
        reasoning_recovery_report(args)
    # audit method-judge availability up-front whenever an output relies on it
    needs_judge = any(p in wanted for p in
                      ["method_by_category", "compliance", "accuracy_table",
                       "route_table"]) or args.compliant_only
    if needs_judge:
        all_ok, _ = check_judge_availability(args)
        if not all_ok and "method_by_category" in wanted:
            print("  NOTE: proceeding with method_by_category; incomplete conditions "
                  "are left out.")
    # method_by_category reads only the judge files, so build() is skipped when it is the only output
    needs_build = any(p in wanted for p in ["summary", "compliance", "route_table"])
    summary = paired = scored = None
    if needs_build:
        summary, paired, gold, scored = build(args)
        print("\n=== summary ===")
        cols = [c for c in ["condition", "n", "accuracy",
                            "accuracy_incl_reasoning", "mean_delta", "ci",
                            "pct_worse", "pct_same", "pct_better"] if c in summary.columns]
        print(summary[cols].to_string(index=False))
        summary.to_csv(Path(args.outputs) / f"{stem}_summary.csv", index=False)
        print(f"saved -> {Path(args.outputs) / f'{stem}_summary.csv'}")
    dataset = _dataset_name(args.bench)
    nr = _noretry_label(args)
    nr_tag = f"  |  {nr}" if nr else ""
    rl = _reasoning_label(args)
    rl_tag = f"  |  {rl}" if rl else ""
    comp = None
    if "compliance" in wanted:
        ctx = f"dataset={dataset}  |  model={args.model}{rl_tag}{nr_tag}"
        comp = compliance_table(args, gold, scored)
        if not comp.empty:
            print(f"\n=== [{ctx}] per-constraint compliance ===")
            print(comp.to_string(index=False))
            comp.to_csv(Path(args.outputs) / f"{stem}_compliance.csv", index=False)
    if args.dry_run:
        print("\n=== DRY RUN ==="); return
    if "accuracy_table" in wanted:
        emit_accuracy_tables(args)
    if "route_table" in wanted:
        route_breakdown_table(args, gold, scored)
    if "method_by_category" in wanted:
        long_df = method_rowlevel(args, gold)
        if not long_df.empty:
            long_df.to_csv(Path(args.outputs) / f"{stem}_method_by_category.csv", index=False)
            print(f"saved -> {Path(args.outputs) / f'{stem}_method_by_category.csv'}")
if __name__ == "__main__":
    try:
        main()
    except MissingJudgeError as e:
        raise SystemExit(f"[method] ERROR: {e}")
