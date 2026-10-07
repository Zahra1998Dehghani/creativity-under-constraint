"""Statistics for the library experiment: accuracy (ban-pen counts a banned call
as wrong, ban-eff scores the final answer alone), step-budget use, banned calls
and imported libraries per model. Writes lib_per_problem.csv for lib_signif.py.

Usage:
  python Omni-Math-Constraint/lib_appendix_stats.py --root . --out lib_appendix
"""
import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_omnimath_bench as M  # noqa: E402

INFERENCE_DIR = HERE.parent / "inference"

# scoring, shared by every arm and by lib_signif.py


def _text(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v)


def is_success(status):
    """Return True for generation_status 'success' or a blank status."""
    return (_text(status).strip() or "success") == "success"


def has_answer(v):
    return bool(_text(v).strip())


def answer_correct(model_answer, gold, status="success"):
    """Return whether a run succeeded with a non-blank answer equal to gold."""
    return (is_success(status) and has_answer(model_answer)
            and bool(M._answer_eq(_text(model_answer), _text(gold))))


def split_forbidden(cell):
    """Split a comma- or space-separated forbidden_library cell into a list."""
    return [t for t in re.split(r"[,\s]+", _text(cell).strip())
            if t and t.lower() not in ("nan", "none")]


def violated(r, log_libs=()):
    """Return True if violated_libs is set or the tool log imports a forbidden library."""
    v = _text(r.get("violated_libs")).strip()
    if v not in ("", "nan"):
        return True
    return bool(set(log_libs) & set(split_forbidden(r.get("forbidden_library"))))


def check_unique_ids(pp, keys=("model", "run")):
    """Raise if an id occurs twice for one model and condition."""
    dup = pp[pp.duplicated(list(keys) + ["id"], keep=False)]
    if len(dup):
        lines = [f"{'/'.join(str(k) for k in key)}: {sorted(set(g['id'].astype(str)))[:10]}"
                 for key, g in dup.groupby(list(keys))]
        raise SystemExit("duplicate ids within one model and condition:\n  " + "\n  ".join(lines))


def _log_libraries_fn():
    """Return closed_source_inference._libraries_from_tool_log, or None if it cannot be imported."""
    sys.path.insert(0, str(INFERENCE_DIR))
    try:
        import closed_source_inference as CSI
    except (ImportError, SystemExit) as exc:
        print(f"[lib_appendix_stats] closed_source_inference not importable ({exc}); "
              "violations come from the violated_libs column only")
        return None
    return CSI._libraries_from_tool_log


# helpers

BAN_PAT = re.compile(r"forbidden|banned|not allowed|disallowed|blocked", re.I)


def load_log(cell):
    if pd.isna(cell) or not str(cell).strip():
        return []
    try:
        return json.loads(cell)
    except Exception:
        return []


def split_libs(cell):
    if pd.isna(cell):
        return []
    return [x.strip() for x in str(cell).split(",") if x.strip()]


def first_ban_step(log):
    """Return the step index of the first tool output that looks like a ban rejection."""
    for e in log:
        if BAN_PAT.search(str(e.get("output", ""))):
            return int(e.get("step", 0))
    return None


def n_ban_calls(log):
    return sum(1 for e in log if BAN_PAT.search(str(e.get("output", ""))))


# main


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="folder holding the outputs_omnimath* run folders")
    ap.add_argument("--outdirs", default="outputs_omnimath*",
                    help="glob (relative to root) of output folders, one per model")
    ap.add_argument("--banned", default="omnimath_lib_all", help="banned-run subfolder")
    ap.add_argument("--free", default="omnimath_lib_free", help="free-run subfolder")
    ap.add_argument("--out", default="lib_appendix")
    ap.add_argument("--skip", nargs="*", default=["_test", "_constraint"],
                    help="substrings of output folders to ignore (test runs etc.)")
    ap.add_argument("--step-budget", type=int, default=6,
                    help="agent step budget of the runs (--agentic-max-steps); max-steps "
                         "counts the problems whose n_steps reached it")
    args = ap.parse_args()
    log_libraries = _log_libraries_fn()
    root = Path(args.root)
    outdirs = sorted(d for d in root.glob(args.outdirs)
                     if d.is_dir() and not any(k in d.name for k in args.skip))
    print("output folders:", ", ".join(d.name for d in outdirs) or "(none found)")
    runs = [("banned", d / args.banned) for d in outdirs] + [("free", d / args.free) for d in outdirs]

    rows, lib_counts, ban_counts, ban_errors = [], {}, collections.Counter(), collections.Counter()
    per_problem = []
    ban_detail = collections.Counter()
    for run, base in runs:
        if not base.is_dir():
            continue
        for x in sorted(base.rglob("*_answers.xlsx")):
            cat = x.parent.name.replace("__test", "")
            df = pd.read_excel(x)
            model = str(df["model_name"].iloc[0]) if "model_name" in df else x.stem
            key = (model, run)
            lib_counts.setdefault(key, collections.Counter())
            for _, r in df.iterrows():
                log = load_log(r.get("tool_log"))
                log_libs = log_libraries(log) if log_libraries else set()
                libs = sorted(set(split_libs(r.get("libraries_used"))) | set(log_libs))
                for lib in libs:
                    lib_counts[key][lib] += 1
                good = answer_correct(r.get("model_answer"), r.get("answer", ""),
                                      r.get("generation_status"))
                v = violated(r, log_libs) if run == "banned" else False
                fb = first_ban_step(log) if run == "banned" else None
                nb = n_ban_calls(log) if run == "banned" else 0
                # written: the model's code imports the banned library (what ban-pen penalises);
                # raised_direct / raised_indirect: rejection raised by its own code / by another module
                written = v
                raised_direct = raised_indirect = 0
                via_mods = []
                if run == "banned":
                    ban_counts[(cat, str(r.get("forbidden_library")), model)] += 1
                    for e in log:
                        out = str(e.get("output", ""))
                        if not BAN_PAT.search(out):
                            continue
                        lines = [l for l in out.strip().splitlines() if l.strip()]
                        last = next((l for l in reversed(lines) if BAN_PAT.search(l)), lines[-1] if lines else "")
                        ban_errors[last.strip()[:200]] += 1
                        via = []
                        for fpath in re.findall(r'File "([^"]+\.py)"', out):
                            if "site-packages" in fpath:
                                via.append(fpath.split("site-packages/")[-1].split("/")[0])
                            else:
                                parts = fpath.split("/python3.")[-1].split("/")[1:]
                                via.append(parts[0].replace(".py", "") if parts else Path(fpath).stem)
                        if via:
                            raised_indirect += 1
                            via_mods.append(via[0])
                            ban_detail[(str(r.get("forbidden_library")), "indirect via " + via[0])] += 1
                        else:
                            raised_direct += 1
                            ban_detail[(str(r.get("forbidden_library")), "direct")] += 1
                n_steps = pd.to_numeric(r.get("n_steps"), errors="coerce")
                hit_flag = pd.to_numeric(r.get("hit_max_steps", 0), errors="coerce")
                per_problem.append({
                    "model": model, "run": run, "category": cat, "id": r.get("id"),
                    "correct_eff": bool(good), "correct_pen": bool(good and not v),
                    "written": bool(written),
                    "raised_direct": raised_direct, "raised_indirect": raised_indirect,
                    "raised_any": (raised_direct + raised_indirect) > 0,
                    "caught_only": bool(written) and (raised_direct == 0),
                    "via": ", ".join(sorted(set(via_mods))),
                    "violated": bool(v), "n_ban_calls": nb, "first_ban_step": fb,
                    "n_steps": n_steps, "n_tool_calls": r.get("n_tool_calls"),
                    "no_tool": int(r.get("n_tool_calls", 0) or 0) == 0,
                    "max_steps": bool(n_steps >= args.step_budget),
                    "hit_max_steps": bool(hit_flag == 1),
                    "empty": not (is_success(r.get("generation_status"))
                                  and has_answer(r.get("model_answer"))),
                    "forbidden_library": r.get("forbidden_library") if run == "banned" else None,
                    "libraries_used": ", ".join(libs),
                })

    pp = pd.DataFrame(per_problem)
    if pp.empty:
        raise SystemExit("no *_answers.xlsx found under the open/ban run folders")
    pp["id"] = pp["id"].astype(str)
    check_unique_ids(pp)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    pp.to_csv(out / "lib_per_problem.csv", index=False)

    # table 1: budget use and outcomes per model x run
    def agg(g):
        n = len(g)
        r = g[g["raised_any"]]
        d = {
            "n": n,
            "acc_pen_%": 100 * g["correct_pen"].mean(),
            "acc_eff_%": 100 * g["correct_eff"].mean(),
            # imports of the banned library, as penalised by ban-pen
            "written_import_problems": int(g["written"].sum()),
            # of those, imports with no visible rejection (try/except or dead code)
            "written_but_caught": int(g["caught_only"].sum()),
            # rejections the model saw
            "raised_direct_calls": int(g["raised_direct"].sum()),
            "raised_indirect_calls": int(g["raised_indirect"].sum()),
            "problems_with_rejection": int(g["raised_any"].sum()),
            "first_rejection_step_mean": r["first_ban_step"].mean() if len(r) else float("nan"),
            "steps_on_rejected_problems": r["n_steps"].mean() if len(r) else float("nan"),
            "rejected_still_correct": int(r["correct_eff"].sum()),
            "steps_mean": g["n_steps"].mean(),
            "tool_calls_mean": g["n_tool_calls"].mean(),
            "no_tool_%": 100 * g["no_tool"].mean(),
            "max_steps_%": 100 * g["max_steps"].mean(),
            "hit_max_flag_%": 100 * g["hit_max_steps"].mean(),
            "empty_n": int(g["empty"].sum()),
            "empty_%": 100 * g["empty"].mean(),
        }
        return pd.Series(d)

    t1 = pp.groupby(["model", "run"]).apply(agg).reset_index()
    t1.to_csv(out / "lib_budget_table.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print("\n=== step budget and outcomes (per model x run) ===")
    print(t1.round(1).to_string(index=False))

    # table 2: which library was banned, per category
    t2 = (pd.Series(ban_counts).rename("n").reset_index()
          .rename(columns={"level_0": "category", "level_1": "forbidden_library", "level_2": "model"}))
    # The ban depends only on the problem, so one model's rows are enough
    sizes = pp[pp.run == "banned"].groupby("model").size()
    full = sizes[sizes == sizes.max()].index[0]
    t2 = (t2[t2.model == full].drop(columns="model")
          .sort_values(["category", "n"], ascending=[True, False]))
    print(f"(banned library per category taken from the {full} run)")
    t2.to_csv(out / "lib_banned_by_category.csv", index=False)
    print("\n=== banned library per category (problems) ===")
    print(t2.to_string(index=False))

    # table 3: libraries imported, free vs banned, per model
    recs = []
    for (model, run), c in lib_counts.items():
        for lib, n in c.most_common():
            recs.append({"model": model, "run": run, "library": lib, "problems": n})
    t3 = pd.DataFrame(recs)
    t3.to_csv(out / "lib_imports.csv", index=False)
    print("\n=== libraries imported (problems with >=1 import), top 8 per model x run ===")
    for (model, run), g in t3.groupby(["model", "run"]):
        top = ", ".join(f"{r.library} {r.problems}" for r in g.head(8).itertuples())
        print(f"{model:32s} {run:7s} {top}")

    print("\n=== distinct ban-rejection outputs returned to the model ===")
    if not ban_errors:
        print("(none found: either no banned call in these runs, or the message does not "
              "contain 'forbidden'/'banned'; adjust BAN_PAT)")
    for msg, n in ban_errors.most_common(10):
        print(f"{n:4d} | {msg}")
    if ban_detail:
        print("\n=== banned calls: direct import of the banned library vs indirect (through a std-lib module) ===")
        bd = (pd.Series(ban_detail).rename("calls").reset_index()
              .rename(columns={"level_0": "banned_library", "level_1": "how"}))
        print(bd.sort_values(["banned_library", "calls"], ascending=[True, False]).to_string(index=False))
        bd.to_csv(out / "lib_ban_calls_detail.csv", index=False)

    # what a rejection costs
    b = pp[(pp.run == "banned") & pp.raised_any]
    if len(b):
        print("\n=== problems with a visible rejection: steps used vs first rejection step ===")
        print(b.groupby("model")[["n_steps", "first_ban_step", "n_ban_calls"]].mean().round(2).to_string())
        print("share of these problems still answered correctly:",
              round(100 * b["correct_eff"].mean(), 1), "%")
    # banned imports with no visible rejection
    c = pp[(pp.run == "banned") & pp.caught_only]
    if len(c):
        print(f"\n=== written import of the banned library with NO visible rejection: {len(c)} problems ===")
        print(c.groupby("model").size().rename("problems").to_string())
        print("correct anyway:", int(c["correct_eff"].sum()))


if __name__ == "__main__":
    main()