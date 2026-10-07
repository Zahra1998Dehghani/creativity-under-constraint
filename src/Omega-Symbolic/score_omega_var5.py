#!/usr/bin/env python3
"""Accuracy and variance metrics of one OMEGA run: original accuracy, variant mean, drop, sigma_w and Worst@k.

The last \\boxed{} answer is compared with the gold as a number at the gold's decimals;
gold cells may be stored as float (975.0) or text ('975').

    python score_omega_var5.py --dir ../outputs_omega_matched_s1
    python score_omega_var5.py --dir ../outputs_omega_matched_s1 --audit --per-problem per_problem.csv
"""
from __future__ import annotations
import argparse, ast, glob, json, os, re, statistics as st
from collections import Counter
from fractions import Fraction
from pathlib import Path
import pandas as pd

_BOXED = r"\boxed"
_LAST_NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# a leading assignment of a variable: 'x = ', 'x_1 = ', '\lambda = ', 'p=' (a single '=')
_ASSIGN = re.compile(r"^\s*(?:[A-Za-z]|\\[A-Za-z]+)(?:_\{?[A-Za-z0-9]+\}?)?\s*=(?!=)\s*")

def extract_boxed(text, allow_unboxed=False):
    """Return the last \\boxed{} content of the response, or None; with allow_unboxed, the last number of the last line."""
    s = "" if text is None else str(text)
    start = s.rfind(_BOXED)
    if start != -1:
        i = s.find("{", start)
        if i != -1:
            depth, out = 0, []
            for ch in s[i:]:
                if ch == "{":
                    depth += 1
                    if depth == 1:
                        continue
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        return "".join(out).strip()
                out.append(ch)
            return "".join(out).strip()
    if allow_unboxed:
        for line in reversed([l for l in s.splitlines() if l.strip()]):
            m = _LAST_NUMBER.findall(line)
            if m:
                return m[-1]
    return None

def has_boxed(text):
    return _BOXED in ("" if text is None else str(text))

def strip_assignment(pred):
    """Strip a leading assignment: 'x = 3' -> '3'."""
    return None if pred is None else _ASSIGN.sub("", str(pred), count=1)

_CLEAN = [
    (r"\\left|\\right|\\!|\\,|\\;|\\ ", ""),
    (r"\\text\s*\{([^}]*)\}", r"\1"),
    (r"\\mathrm\s*\{([^}]*)\}", r"\1"),
    (r"\\d?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"(\1)/(\2)"),
    (r"\\times\s*10\^\{?(-?\d+)\}?", r"e\1"),
    (r"\\cdot", "*"),
    (r"(?<=[\d)])\s*(?:\\pi\b|\u03c0)", "*(3.141592653589793)"),
    (r"\\pi\b|\u03c0", "(3.141592653589793)"),
    (r"\^\{(-?\d+)\}", r"**\1"),
    (r"\^", "**"),
    (r"[\$%°]|\\%", ""),
    (r"\\begin\{[a-z]*matrix\}|\\end\{[a-z]*matrix\}", ""),
]

def clean(s):
    # the number 0 is falsy, so a gold of 0 must not be turned into ""
    out = ("" if s is None else str(s)).strip()
    for pat, rep in _CLEAN:
        out = re.sub(pat, rep, out)
    out = out.replace("\\\\", ";").replace("&", ",")
    out = re.sub(r"(?<=\d),(?=\d{3}\b)", "", out)
    return out.strip().strip(".").strip()

def _safe_eval(expr):
    """Evaluate an arithmetic expression (+ - * / ** on numbers) in float
    arithmetic; any other syntax or an overflow raises. Powers are computed on
    floats, so an oversized exponent overflows and the expression is rejected."""
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Pow):
                return a ** b
        raise ValueError("unsupported expression")

    return float(ev(tree))


def parse_scalar(s):
    t = str(s).strip()
    if t in ("", "nan", "None", "-"):
        return None
    try:
        return float(t)
    except ValueError:
        pass
    try:
        return float(Fraction(t))
    except (ValueError, ZeroDivisionError):
        pass
    if re.fullmatch(r"[-+0-9eE.\s*/()]+", t) and len(t) <= 200:
        try:
            return _safe_eval(t)
        except Exception:
            pass
    tj = re.sub(r"(?<![a-zA-Z])i(?![a-zA-Z])", "j", t)
    try:
        c = complex(tj.replace(" ", ""))
        return float(c.real) if abs(c.imag) < 1e-12 else None
    except ValueError:
        return None

_SPLIT = re.compile(r"[,\;]")

def parse_any(s):
    c = clean(s)
    if c.lower() in ("", "nan", "none", "<na>"):
        return ("raw", "")
    v = parse_scalar(c)
    if v is not None:
        return ("scalar", v)
    stripped = c.strip("[](){} ")
    if _SPLIT.search(stripped) or stripped != c:
        parts = [p for p in (x.strip("[](){} ") for x in _SPLIT.split(stripped)) if p != ""]
        vals = [parse_scalar(p) for p in parts]
        if parts and all(x is not None for x in vals):
            return ("seq", tuple(vals))
    return ("raw", c.lower())

_DECIMALS = re.compile(r"\d+\.(\d+)")

def decimals_of(gold_raw):
    """Return the number of decimals the gold is compared at, e.g. 975.0 -> 0, '47.1' -> 1."""
    return max((len(m.group(1)) for m in _DECIMALS.finditer(str(gold_raw))
                if m.group(1).strip("0")), default=0)

def scalar_eq(p, g, d):
    """Return whether pred equals gold at d decimals and carries no further non-zero decimals.
    A gold that shows no decimals but is not an integer (a multiple of pi, a fraction) has
    no decimal count to compare at; the pred must then agree with it to two decimals."""
    if d == 0 and abs(g - round(g)) > 1e-9:
        return abs(p - g) <= 0.005
    if abs(p - round(p, d)) > 1e-6:
        return False
    return abs(round(p, d) - round(g, d)) < 1e-9

def is_correct(pred_raw, gold_raw, unordered):
    gk, gv = parse_any(gold_raw)
    if gk == "raw" and gv == "":
        return None
    if pred_raw is None:
        return False
    pk, pv = parse_any(strip_assignment(pred_raw))
    d = decimals_of(gold_raw)
    if gk == "scalar":
        return pk == "scalar" and scalar_eq(pv, gv, d)
    if gk == "seq":
        if pk != "seq" or len(pv) != len(gv):
            return False
        a, b = (sorted(pv), sorted(gv)) if unordered else (pv, gv)
        return all(scalar_eq(x, y, d) for x, y in zip(a, b))
    if pk == "raw":
        return pv == gv
    return False

UNORDERED_HINTS = ("eigenvalue", "prime_factor", "roots")

def unordered_for(subset):
    s = str(subset).lower()
    return any(h in s for h in UNORDERED_HINTS)

def score_sheet(df, audit, tag, allow_unboxed=False):
    """Return the sheet with `pred`, `boxed` and `correct` columns; unboxed and unparseable rows go to `audit`."""
    preds, oks, boxed = [], [], []
    for _, r in df.iterrows():
        status = str(r.get("generation_status", "")).strip()
        ans = r.get("model_answer", "")
        pred = extract_boxed(ans, allow_unboxed) if str(ans).strip() else None
        gold = r.get("answer", "")
        ok = is_correct(pred, gold, unordered_for(r.get("subset", "")))
        if ok is None:
            audit.append((tag, "UNPARSEABLE GOLD", str(r.get("id")), repr(gold)))
            ok = False
        if not has_boxed(ans) and status == "success":
            audit.append((tag, "NO \\boxed IN ANSWER", str(r.get("id")),
                          str(ans)[:120].replace("\n", " ")))
        preds.append(pred)
        oks.append(bool(ok))
        boxed.append(has_boxed(ans))
    out = df.copy()
    out["pred"] = preds
    out["boxed"] = boxed
    out["correct"] = oks
    return out

def summarise(orig, sym, model, keep_noop):
    """Return the run's metrics; baseline_acc is over the originals of problems with kept variants."""
    res = {"model": model}
    res["baseline_n_all"] = len(orig)
    res["baseline_acc_all"] = float(orig["correct"].mean()) if len(orig) else float("nan")
    res["unboxed_original"] = int((~orig["boxed"]).sum()) if "boxed" in orig else 0
    res["unboxed_symbolic"] = int((~sym["boxed"]).sum()) if "boxed" in sym else 0
    if "symbolic_applied" in sym.columns and not keep_noop:
        mask = sym["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])
        res["noop_rows_dropped"] = int((~mask).sum())
        sym = sym[mask]
    else:
        res["noop_rows_dropped"] = 0
    sym = sym.copy()
    sym["_base"] = sym["id"].astype(str).map(lambda x: x.split("_variant_")[0])
    paired = orig[orig["id"].astype(str).isin(set(sym["_base"]))]
    res["baseline_n"] = len(paired)
    res["baseline_acc"] = float(paired["correct"].mean()) if len(paired) else float("nan")
    res["variant_rows"] = len(sym)
    res["variant_mean_micro"] = float(sym["correct"].mean()) if len(sym) else float("nan")
    means, sds, mins, ks, ns, per_problem = [], [], [], [], [], []
    for b, g in sym.groupby("_base"):
        v = g["correct"].astype(int).tolist()
        n, k = len(v), sum(v)
        sd = st.stdev(v) if n > 1 else 0.0
        means.append(k / n); sds.append(sd); mins.append(min(v)); ks.append(k); ns.append(n)
        per_problem.append({"id": b, "subset": g["subset"].iloc[0] if "subset" in g else "",
                            "n_variants": n, "k_correct": k, "mean": k / n,
                            "sd": sd, "min": min(v)})
    res["problems"] = len(means)
    res["variant_mean_macro"] = float(st.mean(means)) if means else float("nan")
    res["sigma_w"] = float(st.mean(sds)) if sds else float("nan")
    res["worst"] = float(st.mean(mins)) if mins else float("nan")
    res["k_hist"] = dict(sorted(Counter(ks).items()))
    res["n_hist"] = dict(sorted(Counter(ns).items()))
    res["drop"] = res["baseline_acc"] - res["variant_mean_macro"]
    res["drop_all_originals"] = res["baseline_acc_all"] - res["variant_mean_macro"]
    return res, pd.DataFrame(per_problem)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True, help="answer folder holding omega/original and omega/symbolic")
    ap.add_argument("--keep-noop", action="store_true")
    ap.add_argument("--audit", action="store_true")
    ap.add_argument("--per-problem", type=Path, default=None)
    ap.add_argument("--allow-unboxed", action="store_true",
                    help="score a response without \\boxed{} by the last number of its last line")
    args = ap.parse_args()

    o_files = sorted(glob.glob(str(args.dir / "omega" / "original" / "*_answers.xlsx")))
    if not o_files:
        print(f"no answer sheets under {args.dir}/omega/original/")
        return 1

    audit, rows, per_prob_all = [], [], []
    for of in o_files:
        stem = os.path.basename(of).replace("omega_original_", "").replace("_answers.xlsx", "")
        sf = args.dir / "omega" / "symbolic" / f"omega_symbolic_{stem}_answers.xlsx"
        if not sf.exists():
            print(f"[skip] {stem}: no symbolic sheet at {sf}")
            continue
        orig = score_sheet(pd.read_excel(of), audit, f"{stem}/original", args.allow_unboxed)
        sym = score_sheet(pd.read_excel(sf), audit, f"{stem}/symbolic", args.allow_unboxed)
        for label, d in (("original", orig), ("symbolic", sym)):
            stt = (d.get("generation_status", pd.Series([""] * len(d)))
                     .fillna("").astype(str).str.strip().replace("nan", ""))
            ne, nr = int((stt == "empty").sum()), int((stt == "error").sum())
            nb = int((stt == "").sum())
            if ne or nr or nb:
                print(f"[note] {stem}/{label}: {ne} empty, {nr} error, {nb} unrun "
                      f"row(s): counted as incorrect")
            if nb:
                print(f"[WARNING] {stem}/{label} is INCOMPLETE ({nb} rows never "
                      f"generated); its numbers are not valid until the run finishes.")
        res, pp = summarise(orig, sym, stem, args.keep_noop)
        pp.insert(0, "model", stem)
        per_prob_all.append(pp)
        rows.append(res)

    print("\n" + "=" * 96)
    print(f"{'model':<34} {'base':>7} {'var':>7} {'drop':>7} {'sigma_w':>8} {'Worst@k':>8} {'probs':>6}")
    print("-" * 96)
    for r in rows:
        print(f"{r['model']:<34} {r['baseline_acc']:>7.3f} {r['variant_mean_macro']:>7.3f} "
              f"{r['drop']:>7.3f} {r['sigma_w']:>8.3f} {r['worst']:>8.3f} {r['problems']:>6}")
    print("=" * 96)

    for r in rows:
        print(f"\n{r['model']}")
        print(f"  baseline           {r['baseline_acc']:.4f}  (n={r['baseline_n']} originals of the problems with variants)")
        if r['baseline_n'] != r['baseline_n_all']:
            print(f"  baseline, all      {r['baseline_acc_all']:.4f}  (n={r['baseline_n_all']}; drop from it "
                  f"{r['drop_all_originals']:.4f})")
        print(f"  variant mean micro {r['variant_mean_micro']:.4f}  (n={r['variant_rows']} rows)")
        print(f"  variant mean macro {r['variant_mean_macro']:.4f}  (n={r['problems']} problems)")
        print(f"  sigma_w            {r['sigma_w']:.4f}")
        print(f"  Worst@k            {r['worst']:.4f}   == fraction solved on ALL variants")
        print(f"  no-op rows dropped {r['noop_rows_dropped']}")
        print(f"  unboxed responses  {r['unboxed_original']} original, {r['unboxed_symbolic']} symbolic "
              f"({'scored by their last number' if args.allow_unboxed else 'counted as incorrect'})")
        print(f"  variants/problem   {r['n_hist']}")
        print(f"  k-histogram        {r['k_hist']}")

    if per_prob_all and args.per_problem:
        pd.concat(per_prob_all, ignore_index=True).to_csv(args.per_problem, index=False)
        print(f"\nper-problem table -> {args.per_problem}")

    if audit:
        print(f"\nAUDIT: {dict(Counter(a[1] for a in audit))}")
        if args.audit:
            for tag, kind, rid, detail in audit:
                print(f"  [{kind}] {tag} {rid}: {detail}")
        else:
            print("  re-run with --audit to see them.")
    else:
        print("\nAUDIT: clean, every gold parsed and every answer yielded a value.")

    out = args.dir / "variance_summary.json"
    out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"summary -> {out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
