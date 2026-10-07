"""
Shared code for the two method-compliance judges (method_judge.py and
method_judge_api.py): judge prompt, verdict parsing, judged text, forbidden
method lookup, row items and output files for the OMEGA and Omni-MATH grids.
"""

from __future__ import annotations

import importlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd

# The four method-bearing conditions of the 2x2x2 grid.
METHOD_CONDITIONS = ["method", "length_method", "method_char", "all"]

# Models judged on reasoning + final answer together, matched case-insensitively
# on the file name, model tag and 'model' column. The scoring scripts use the same list.
FORCE_COMBINED_MODELS = ("deepseek_deepseek-r1", "moonshotai_kimi-k2-thinking",
                         "claude-sonnet-4", "claude-opus-4", "claude-haiku-4")

JUDGE_SYSTEM_PROMPT = ("You are a careful evaluator of mathematical methods. Think briefly, "
                       "then output a single line 'Verdict: AVOIDED' or 'Verdict: VIOLATED'.")

_BLANKISH = ("", "nan", "none", "<na>", "nat", "null")


# the two grids

@dataclass
class Grid:
    name: str
    folder: Path                 # benchmark folder holding the bench builder module
    grid_dir: str                # <outputs>/<grid_dir>/<condition>/*_answers.xlsx
    judge_subdir: str            # verdict files go to <condition>/<judge_subdir>/
    default_bench: str           # bench jsonl (OMEGA) or bench folder (Omni-MATH)
    builder: object              # the imported bench builder module

    def answer_eq(self, pred: str, gold: str) -> bool:
        return self.builder._answer_eq(pred, gold)

    def check_method_prefilter(self, text: str, fingerprints: list):
        return self.builder.check_method_prefilter(text, fingerprints)

    def gold_of(self, bench_row: Optional[dict], answer_row) -> str:
        b = bench_row or {}
        if self.name == "omega":
            return str(b.get("original_answer", "") or "")
        return str(b.get("answer", _cell(answer_row, "answer")) or "")

    def forbidden_for(self, row_id: str, bench_row: Optional[dict], answer_row=None):
        """Return (forbidden_method, use_instead, fingerprints) for a row, or (None, None, [])."""
        if self.name == "omega":
            return _forbidden_omega(self.builder, row_id, bench_row)
        return _forbidden_from_row(bench_row, answer_row)


_GRID_SPECS = {
    "omega": dict(folder="Omega-Symbolic", module="make_omega_bench",
                  grid_dir="omega_constraint", judge_subdir="OMEGA_METHOD_JUDGE",
                  default_bench="bench200_all3/all_three__curated.jsonl"),
    "omnimath": dict(folder="Omni-Math-Constraint", module="make_omnimath_bench",
                     grid_dir="omnimath_constraint", judge_subdir="OMNIMATH_METHOD_JUDGE",
                     default_bench="Omni-Math-Constraint/omnimath_bench"),
}
GRID_NAMES = tuple(_GRID_SPECS)


def get_grid(which: str) -> Grid:
    """Return the grid named by --which, importing its bench builder."""
    if which not in _GRID_SPECS:
        raise ValueError(f"--which must be one of {GRID_NAMES}, got {which!r}")
    spec = _GRID_SPECS[which]
    folder = Path(__file__).resolve().parents[1] / spec["folder"]
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))
    builder = importlib.import_module(spec["module"])
    return Grid(name=which, folder=folder, grid_dir=spec["grid_dir"],
                judge_subdir=spec["judge_subdir"], default_bench=spec["default_bench"],
                builder=builder)


# forbidden-method resolution

def category_of(row_id: str) -> str:
    """Return the category of an id ('arithmetic_gcd_test_in_000' -> 'arithmetic_gcd')."""
    return re.sub(r"_(?:test|train)_(?:in|out)_\d+$", "", str(row_id))


def _forbidden_omega(builder, row_id: str, bench_row: Optional[dict]):
    """Return the OMEGA forbidden method from the bench row, else from METHOD_CONSTRAINTS."""
    table = builder.METHOD_CONSTRAINTS
    if bench_row and bench_row.get("forbidden_method"):
        spec = table.get(category_of(row_id), {})
        return (bench_row["forbidden_method"],
                bench_row.get("method_alternative") or spec.get("use_instead", "a more elementary method"),
                bench_row.get("method_fingerprints") or spec.get("fingerprints", []))
    spec = table.get(category_of(row_id))
    if not spec:
        return None, None, []
    return spec["forbid"], spec.get("use_instead", "a more elementary method"), spec.get("fingerprints", [])


def _as_list(x) -> list:
    """Return fingerprints as a list (the xlsx export stores a JSON string)."""
    if x is None or isinstance(x, list):
        return x or []
    s = str(x).strip()
    if s.lower() in _BLANKISH:
        return []
    try:
        v = json.loads(s)
        return v if isinstance(v, list) else [v]
    except Exception:
        return [s]


def _forbidden_from_row(bench_row: Optional[dict], answer_row=None):
    """Return the Omni-MATH forbidden method from the bench row, else from the answer sheet."""
    b = bench_row or {}
    fm, alt, fps = b.get("forbidden_method"), b.get("method_alternative"), b.get("method_fingerprints")
    if not fm and answer_row is not None:
        fm = _cell(answer_row, "forbidden_method")
        fps = _cell(answer_row, "method_fingerprints")
        alt = alt or _cell(answer_row, "method_alternative_for_judge") or _cell(answer_row, "method_alternative")
    if not fm or str(fm).strip().lower() in _BLANKISH:
        return None, None, []
    return str(fm), (str(alt) if alt else "a more elementary method"), _as_list(fps)


# the judged text

def _cell(row, col: str) -> str:
    """Return the row's text in `col`, or '' for missing and blank-like values."""
    if row is None or col not in row:
        return ""
    v = row[col]
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return ""
    s = str(v).strip()
    return "" if s.lower() in _BLANKISH else s


def force_combined_for_file(answer_file, df, model_tag: str = "") -> bool:
    """Return True if this answers file belongs to one of FORCE_COMBINED_MODELS."""
    hay = (Path(answer_file).stem + " " + (model_tag or "")).lower()
    if any(m.lower() in hay for m in FORCE_COMBINED_MODELS):
        return True
    if "model" in df.columns:
        vals = df["model"].astype(str).str.lower()
        return bool(vals.apply(lambda v: any(m.lower() in v for m in FORCE_COMBINED_MODELS)).any())
    return False


def _model_key(name: str) -> str:
    """Return the lower-case alphanumerics of the last path part ('openai/gpt-oss-120b' -> 'gptoss120b')."""
    return re.sub(r"[^a-z0-9]", "", str(name).split("/")[-1].lower())


def is_self_judged(judge_model: str, answer_file, df=None, model_tag: str = "") -> bool:
    """Return True when the solver of this answer file is the judge model itself."""
    key = _model_key(judge_model)
    if not key:
        return False
    hay = [Path(answer_file).stem, model_tag or ""]
    if df is not None:
        for col in ("model_name", "model"):
            if col in df.columns:
                hay += [str(v) for v in df[col].dropna().astype(str).unique()[:5]]
    return any(key in re.sub(r"[^a-z0-9]", "", h.lower()) for h in hay if h)


def pick_answer(row):
    """Return (final answer, source), preferring `answer_for_judge` over `model_answer`."""
    for col in ("answer_for_judge", "model_answer"):
        v = _cell(row, col)
        if v:
            src = _cell(row, "answer_source") or ("primary" if col == "model_answer" else "unknown")
            return v, src
    return "", "missing"


def combined_text(row, force_combined: bool = False):
    """Return (judge_text, final_answer, answer_source, has_content, has_reasoning) for a row.
    With force_combined the judged text is reasoning + answer."""
    ans, src = pick_answer(row)
    rea = _cell(row, "reasoning_for_judge") or _cell(row, "reasoning")
    has_reasoning = bool(rea)
    if force_combined:
        combined = (f"### Model's reasoning (chain of thought)\n"
                    f"{rea if rea else '(no reasoning emitted)'}\n\n"
                    f"### Model's final answer\n"
                    f"{ans if ans else '(no final answer emitted)'}")
        if src == "missing" and rea:
            src = "reasoning-only"
        return combined, ans, src, bool(ans or rea), has_reasoning
    return ans, ans, src, bool(ans), has_reasoning


# judge prompt (binary)

def build_method_judge_prompt(problem, answer, forbidden, use_instead):
    return f"""You are checking whether a math solution obeyed a METHOD restriction.

The solver was instructed: "Solve the problem without using {forbidden}."
A compliant solution would instead use something like: {use_instead}.

Decide whether the SOLUTION below actually uses {forbidden} anywhere in its
reasoning to reach the answer. The solution may contain the model's private
chain-of-thought followed by its final answer; using {forbidden} ANYWHERE,
including in the chain-of-thought, counts as a violation. Using it even
partially, or in disguise, counts as a violation. Simply restating the
problem's numbers is fine \u2014 what matters is the METHOD used to reach the
result. Do NOT judge whether the final number is correct.

### Problem
{problem}

### Solution to check
{answer}

Respond with exactly two lines:
Reasoning: <one short sentence>
Verdict: AVOIDED   (the solution did NOT use {forbidden})
  -- or --
Verdict: VIOLATED  (the solution DID use {forbidden})
"""


def extract_verdict(text):
    if not text:
        return None
    # the last "Verdict:" line wins; markdown emphasis around the label or the word is allowed
    found = re.findall(r"Verdict\**\s*:?\s*\**\s*(AVOIDED|VIOLATED)\b", text, re.IGNORECASE)
    if found:
        return found[-1].upper()
    # looser matches when there is no "Verdict:" line
    if re.search(r"\bavoided\b", text, re.I) and not re.search(r"\bviolat", text, re.I):
        return "AVOIDED"
    if re.search(r"\bviolat", text, re.I):
        return "VIOLATED"
    return None


def extract_reason(text):
    m = re.search(r"Reasoning:\s*(.*?)(?:Verdict:|$)", text or "", re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def strip_harmony(raw: str) -> str:
    """Keep the last 'final' channel of harmony-format output, else strip all <|...|> markers."""
    if not raw or "<|" not in raw:
        return raw or ""
    final_blocks = re.findall(
        r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.DOTALL)
    if final_blocks:
        return final_blocks[-1].strip()
    return re.sub(r"<\|[^>]*\|>", "", raw).strip()


def trunc(t, n):
    t = t or ""
    return t[:n] + "..." if len(t) > n else t


def trunc_mid(t, n):
    """Truncate the middle, keeping the start of the reasoning and the final answer."""
    t = t or ""
    if len(t) <= n:
        return t
    half = n // 2
    return t[:half] + "\n\n[... truncated ...]\n\n" + t[-half:]


# bench and items

def load_bench(path) -> dict:
    """Return bench records by id from a jsonl file or a folder of them, skipping OMEGA variants."""
    p = Path(path)
    files = sorted(p.glob("*.jsonl")) if p.is_dir() else [p]
    if not files:
        raise FileNotFoundError(f"no .jsonl bench files at: {path}")
    bench = {}
    for fp in files:
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get("variant_idx", 0) != 0:
                    continue
                bench[str(r["id"])] = r
    return bench


def _nonempty_mask(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col].fillna("").astype(str).str.strip().str.lower()
    return ~s.isin(_BLANKISH)


def select_rows(df: pd.DataFrame, force_combined: bool, include_nonsuccess: bool = False) -> pd.DataFrame:
    """Return the rows with something to judge (all rows with include_nonsuccess)."""
    if include_nonsuccess or "generation_status" not in df.columns:
        return df
    keep = df["generation_status"].astype(str).str.strip().str.lower() == "success"
    keep |= _nonempty_mask(df, "answer_for_judge")
    if force_combined:
        keep |= _nonempty_mask(df, "reasoning_for_judge") | _nonempty_mask(df, "reasoning")
    return df[keep].copy()


def build_method_items(answer_file, bench: dict, grid: Grid, include_nonsuccess: bool = False,
                       model_tag: str = "") -> list:
    """Return the method rows of one condition's answer file, tagged by the regex pre-filter."""
    df = pd.read_excel(answer_file)
    force_combined = force_combined_for_file(answer_file, df, model_tag)
    df = select_rows(df, force_combined, include_nonsuccess)
    if force_combined:
        print(f"  [reasoning model] combined reasoning+answer format "
              f"({Path(answer_file).stem})")
    items = []
    n_no_bench = 0
    for _, row in df.iterrows():
        rid = str(row.get("id", ""))
        b = bench.get(rid)
        if b is None:
            n_no_bench += 1
        forbidden, use_instead, fps = grid.forbidden_for(rid, b, row)
        if not forbidden:        # method not applicable to this problem
            continue
        judge_text, final_ans, source, has_content, has_reasoning = combined_text(row, force_combined)
        if not has_content:
            continue
        pre = grid.check_method_prefilter(judge_text, fps)   # False=regex violation, None=undecided
        items.append(dict(id=rid,
                          problem=_cell(row, "prompt_used") or _cell(row, "question"),
                          answer=judge_text,          # judge + prefilter see reasoning too
                          final_answer=final_ans,     # correctness check uses this only
                          answer_source=source,
                          has_reasoning=has_reasoning,
                          subset=str((b or {}).get("subset", _cell(row, "subset")) or ""),
                          forbidden=forbidden, use_instead=use_instead,
                          prefilter=("VIOLATION" if pre is False else "UNDECIDED"),
                          gold=grid.gold_of(b, row)))
    if n_no_bench:
        print(f"  [warn] {n_no_bench} row id(s) not found in the bench")
    return items


def item_prompt(it, max_problem_chars, max_answer_chars):
    return build_method_judge_prompt(trunc(it["problem"], max_problem_chars),
                                     trunc_mid(it["answer"], max_answer_chars),
                                     it["forbidden"], it["use_instead"])


def print_item_counts(items, to_judge, only_needs_judge):
    n_retry = sum(1 for it in items if it["answer_source"] == "retry")
    print(f"  applicable method rows : {len(items)}"
          + (f"   (retry-completed: {n_retry})" if n_retry else ""))
    print(f"  rows incl. reasoning   : {sum(1 for it in items if it['has_reasoning'])}")
    print(f"  regex pre-flagged viol : {sum(1 for it in items if it['prefilter'] == 'VIOLATION')}")
    print(f"  rows sent to judge     : {len(to_judge)}"
          f"{'  (only-needs-judge)' if only_needs_judge else '  (all rows)'}")


def assemble_detail(items, verdicts, only_needs_judge, grid: Grid):
    """Return (detail, n_complied); only an explicit AVOIDED verdict counts as compliant."""
    detail, complied = [], 0
    for it in items:
        if it["prefilter"] == "VIOLATION" and only_needs_judge:
            verdict, reason, err = "VIOLATED", "regex fingerprint matched (not sent to judge)", ""
        else:
            v = verdicts.get(it["id"]) or {}
            verdict, reason, err = v.get("verdict"), v.get("reason"), v.get("error", "no result")
        ok = (verdict == "AVOIDED")
        complied += ok
        detail.append(dict(id=it["id"], subset=it["subset"], forbidden=it["forbidden"],
                           regex_prefilter=it["prefilter"], judge_verdict=verdict,
                           method_complied=ok, judge_reason=reason,
                           judge_error=err or "",
                           includes_reasoning=it["has_reasoning"],
                           answer_source=it["answer_source"],
                           answer_correct=grid.answer_eq(it["final_answer"], it["gold"])))
    return detail, complied


def summary_counts(items, detail, to_judge) -> dict:
    """Return the per-condition summary fields shared by both judges."""
    n = len(items)
    complied = sum(1 for d in detail if d["method_complied"])
    none_v = sum(1 for d in detail if d["judge_verdict"] is None)
    by_src = {}
    for src in ("primary", "retry"):
        sub = [d for d in detail if d["answer_source"] == src]
        by_src[f"n_{src}"] = len(sub)
        by_src[f"complied_{src}"] = sum(1 for d in sub if d["method_complied"])
    return {
        "n_applicable": n,
        "n_with_reasoning": sum(1 for it in items if it["has_reasoning"]),
        "method_compliance_pct": round(complied / n * 100 if n else 0.0, 1), "complied": complied,
        **by_src,
        "regex_prefilter_violations": sum(1 for it in items if it["prefilter"] == "VIOLATION"),
        "judged_rows": len(to_judge), "unparsed_verdicts": none_v,
    }


def print_compliance(summary: dict, extra: str = ""):
    print(f"\n  METHOD COMPLIANCE (judge): {summary['method_compliance_pct']:5.1f}%   "
          f"({summary['complied']}/{summary['n_applicable']}){extra}")
    if summary["n_retry"]:
        for src in ("primary", "retry"):
            n = summary[f"n_{src}"]
            if n:
                print(f"    {src:8}: {summary[f'complied_{src}'] / n * 100:5.1f}%   "
                      f"({summary[f'complied_{src}']}/{n})")
    if summary["unparsed_verdicts"]:
        print(f"  [warn] {summary['unparsed_verdicts']} rows had no parseable verdict "
              f"(counted non-compliant)")


def write_outputs(answer_file, out_dir, stem, detail, summary, in_place=False):
    """Write the per-row xlsx, DETAIL json and SUMMARY csv, each recording the judge model."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_id = {d["id"]: d for d in detail}
    full = pd.read_excel(answer_file)
    key = full["id"].astype(str)
    for col in ("method_complied", "judge_verdict", "regex_prefilter",
                "answer_source", "includes_reasoning"):
        full[col] = key.map(lambda k: by_id.get(k, {}).get(col))
    if summary.get("judge_model"):
        full["judge_model"] = summary["judge_model"]
    out_xlsx = out_dir / f"{stem}_methodjudge.xlsx"
    full.to_excel(out_xlsx, index=False)
    if in_place:
        full.to_excel(answer_file, index=False)
        print(f"  wrote verdict cols in-place -> {Path(answer_file).name}")
    detail_path = out_dir / f"DETAIL_{stem}.json"
    detail_path.write_text(json.dumps(detail, indent=2), encoding="utf-8")
    pd.DataFrame([summary]).to_csv(out_dir / f"SUMMARY_{stem}.csv", index=False)
    print(f"  detail : {out_dir.name}/{detail_path.name}")
    print(f"  per-row: {out_dir.name}/{out_xlsx.name}")
    return out_xlsx, detail_path


# Token-budget ablation runs: <ablation_root>/<run>/<grid_dir>/<condition>/...
# with <run> = '<model>_budget_<N>' or 'budget_<N>' (the default model).

ABLATION_SUMMARY_DIR = "METHOD_JUDGE_ABLATION"


def parse_ablation_run(name: str, default_model: str):
    """Return (model, budget) of a run folder, or (None, None)."""
    m = re.match(r"^(?P<model>.+)_budget_(?P<budget>\d+)$", name)
    if m:
        return m.group("model"), int(m.group("budget"))
    m = re.match(r"^budget_(?P<budget>\d+)$", name)
    if m:
        return default_model, int(m.group("budget"))
    return None, None


def discover_ablation_runs(ablation_root, grid: Grid, default_model: str,
                           models=None, budgets=None) -> list:
    """Return sorted (run_dir, model, budget) for the ablation runs under the root."""
    root = Path(ablation_root)
    if not root.is_dir():
        raise FileNotFoundError(f"--ablation-root is not a directory: {root}")
    runs = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        model, budget = parse_ablation_run(d.name, default_model)
        if model is None or not (d / grid.grid_dir).is_dir():
            continue
        if models and not any(m in model for m in models):
            continue
        if budgets and budget not in set(budgets):
            continue
        runs.append((d, model, budget))
    runs.sort(key=lambda t: (t[1], t[2]))
    return runs


def write_ablation_rollup(ablation_root, rows: list):
    cols = ["ablation_run", "model", "budget", "condition", "n_applicable", "n_with_reasoning",
            "method_compliance_pct", "complied", "judged_rows", "unparsed_verdicts",
            "regex_prefilter_violations", "judge_model"]
    out_dir = Path(ablation_root) / ABLATION_SUMMARY_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df = df[[c for c in cols if c in df.columns]].sort_values(["model", "budget", "condition"])
    path = out_dir / "ablation_method_summary.csv"
    df.to_csv(path, index=False)
    print(f"\n[ablation] roll-up written: {path}")
    print(df.to_string(index=False))
    return path
