#!/usr/bin/env python3
"""Arithmetic profile of the OMEGA variants against their originals.

The profile covers the value slots the generator may replace, not instruction constants.
Reports per category the structural identity share and the carry and magnitude differences,
each with a paired sign-flip test.

    python variant_profile.py --dir variants5p_matched --out variant_profile.csv
    python variant_profile.py --orig v200/omega_original.xlsx --sym v200/omega_symbolic.xlsx
"""
from __future__ import annotations

import argparse
import math
import random
import re
from pathlib import Path

import pandas as pd

import make_omega_bench as M

SIGNED_NUM = re.compile(r"-?\d+(?:\.\d+)?")
JOINT_SUBSETS = {"arithmetic_gcd"}    # slots that the generator replaces jointly
ROUND_BASE = 10                       # a value is round when it is a multiple of this
NPERM = 10000
SEED = 42
TAIL = "\n\nPresent"


# carries

def add_carries(a, b):
    """Return the number of carries when adding the digit strings of a and b."""
    a, b, c, n = str(a)[::-1], str(b)[::-1], 0, 0
    for i in range(max(len(a), len(b))):
        d = int(a[i]) if i < len(a) else 0
        e = int(b[i]) if i < len(b) else 0
        c = 1 if d + e + c >= 10 else 0
        n += c
    return n


def mul_carries(a, b):
    """Return the number of digit products of a and b that produce a carry."""
    return sum(1 for x in str(a) for y in str(b) if int(x) * int(y) >= 10)


# value slots

def _expr_slots(q, expr, start):
    """Return the spans of the unprotected integer runs of `expr`, which begins at `start` in q."""
    return [(start + m.start(), start + m.end()) for m in M._RC.finditer(expr)
            if not M._protected(expr, m)]


def slot_spans(subset, q):
    """Return (start, end) of every value slot of q in text order, or None when the category has no solver or q is not parsed."""
    q = str(q)
    if subset in M._FUNC_SUBSETS:
        task = M._func_task(subset, q.split(TAIL)[0])
        if task is None:
            return None
        f_start = q.find(task["f"])
        if f_start < 0:
            return None
        spans = _expr_slots(q, task["f"], f_start)
        g = task.get("g")
        if g:
            g_start = q.find(g, f_start + len(task["f"]))
            if g_start < 0:
                g_start = q.find(g)
            if g_start < 0:
                return None
            spans += _expr_slots(q, g, g_start)
        return spans
    if subset == "arithmetic_gcd":
        m = M._GCD_RE.search(q)
        return [(m.start(1), m.end(1)), (m.start(2), m.end(2))] if m else None
    if subset == "arithmetic_list_prime_factors":
        m = M._PF_N_RE.search(q)
        return [(m.start(1), m.end(1))] if m else None
    if subset == "algebra_linear_equation":
        parsed = M._parse_linear_system(q)
        if parsed is None:
            return None
        m = parsed[3]
        return (_expr_slots(q, m.group(1), m.start(1)) + _expr_slots(q, m.group(2), m.start(2)))
    if subset == "algebra_polynomial_roots":
        parsed = M._poly_parse(q)
        if parsed is None:
            return None
        return [(parsed["start"] + s, parsed["start"] + e) for s, e in M._poly_slot_spans(parsed["expr"])]
    if subset == "geometry_circle":
        parsed = M._circle_parse(q)
        return None if parsed is None else [parsed["match"].span(2)]
    if subset == "geometry_triangle":
        parsed = M._triangle_parse(q)
        return None if parsed is None else sorted([parsed["base"], parsed["height"]])
    if subset.startswith("arithmetic_matrix_"):
        spans = []
        for ms in M._all_mat_spans(q):
            spans += [(ms.start() + m.start(), ms.start() + m.end())
                      for m in SIGNED_NUM.finditer(ms.group(0))]
        return spans or None
    return None


def slot_texts(subset, q):
    """Return the slot values of q as written in the question, or None."""
    spans = slot_spans(subset, q)
    return None if spans is None else [str(q)[s:e] for s, e in spans]


def digits_of(text):
    """Return the absolute integer of a slot value's digit string, decimal point dropped."""
    return int(str(text).lstrip("-+").replace(".", "") or "0")


def slot_ints(texts):
    return [digits_of(t) for t in texts]


# profile of a list of values

def pair_carries(vals, touching=None):
    """Return (mean addition carries, mean multiplication carries, number of pairs) over pairs of non-zero values.

    With `touching`, only pairs with an index in that set count."""
    idx = [i for i, v in enumerate(vals) if v != 0]
    pairs = [(vals[i], vals[j]) for a, i in enumerate(idx) for j in idx[a + 1:]
             if touching is None or i in touching or j in touching]
    if not pairs:
        return 0.0, 0.0, 0
    return (sum(add_carries(a, b) for a, b in pairs) / len(pairs),
            sum(mul_carries(a, b) for a, b in pairs) / len(pairs), len(pairs))


def digit_variety(vals):
    """Return the number of distinct digits over the non-zero values."""
    return len(set("".join(str(v) for v in vals if v != 0)))


def profile(vals):
    """Return the arithmetic-profile measures of a list of absolute slot values."""
    nz = [v for v in vals if v != 0]
    add, mul, n_pairs = pair_carries(vals)
    nan = float("nan")
    return {"n_values": len(vals), "n_nonzero": len(nz), "n_pairs": n_pairs,
            "add_carries": add if n_pairs else nan,
            "mul_carries": mul if n_pairs else nan,
            "carries": add + mul if n_pairs else nan,
            "digit_variety": digit_variety(vals),
            "digit_count": sum(len(str(v)) for v in nz),
            "zeros": len(vals) - len(nz),
            "max_abs": max(nz) if nz else 0,
            "mean_abs": sum(nz) / len(nz) if nz else 0.0,
            "nonround_share": (sum(1 for v in nz if v % ROUND_BASE) / len(nz)) if nz else nan}


def question_profile(subset, q):
    """Return profile() of the slot values of q, with the slot texts, or None."""
    texts = slot_texts(subset, q)
    if texts is None:
        return None
    p = profile(slot_ints(texts))
    p["texts"] = texts
    return p


def structure(texts):
    """Return (zero flags, digit counts, signs) of slot texts, which variants keep from the original."""
    ints = slot_ints(texts)
    return ([v == 0 for v in ints], [len(str(v)) for v in ints],
            [str(t).startswith("-") for t in texts])


# paired sign-flip permutation test

def sign_flip_p(diffs, nperm=NPERM, seed=SEED):
    """Return the two-sided sign-flip permutation p-value of the mean of `diffs` against zero (NaN when empty)."""
    d = [x for x in diffs if x == x]
    if not d:
        return float("nan")
    rng = random.Random(seed)
    m = abs(sum(d) / len(d))
    ge = sum(1 for _ in range(nperm)
             if abs(sum(x if rng.random() < 0.5 else -x for x in d) / len(d)) >= m - 1e-12)
    return (ge + 1) / (nperm + 1)


# the table

MEASURES = ["add_carries", "mul_carries", "carries", "max_abs", "mean_abs", "nonround_share"]


def pair_rows(orig, sym):
    """Return one row per applied variant with its profile differences to the original."""
    o = {str(r.id): (str(r.subset), str(r.question)) for r in orig.itertuples()}
    rows, skipped = [], 0
    for r in sym.itertuples():
        if str(getattr(r, "symbolic_applied", True)).lower() not in ("true", "1"):
            continue
        base = str(r.id).rsplit("_variant_", 1)[0]
        if base not in o:
            skipped += 1
            continue
        sub, q0 = o[base]
        p0, p1 = question_profile(sub, q0), question_profile(sub, r.question)
        if p0 is None or p1 is None:
            skipped += 1
            continue
        row = {"id": str(r.id), "base": base, "subset": sub,
               "identical": structure(p0["texts"]) == structure(p1["texts"]),
               "n_values": p0["n_values"], "n_values_variant": p1["n_values"]}
        for k in MEASURES:
            row[f"d_{k}"] = p1[k] - p0[k]
        rows.append(row)
    return pd.DataFrame(rows), skipped


def summarise(pairs, nperm=NPERM, seed=SEED):
    """Summarise per category and overall: n, identity share, and mean absolute and signed differences with p-values."""
    out = []
    groups = [(sub, g) for sub, g in pairs.groupby("subset", sort=True)] + [("all", pairs)]
    for name, g in groups:
        row = {"subset": name, "n_problems": g["base"].nunique(), "n_variants": len(g),
               "identical_share": float(g["identical"].mean())}
        per_problem = g.groupby("base")[[f"d_{k}" for k in MEASURES]].mean()
        for k in MEASURES:
            d = g[f"d_{k}"].dropna()
            row[f"{k}_abs_diff"] = float(d.abs().mean()) if len(d) else float("nan")
            row[f"{k}_diff"] = float(d.mean()) if len(d) else float("nan")
            row[f"{k}_p"] = sign_flip_p(per_problem[f"d_{k}"].dropna().tolist(), nperm, seed)
        out.append(row)
    return pd.DataFrame(out)


def run(orig_path, sym_path, nperm=NPERM, seed=SEED, out=None):
    orig, sym = pd.read_excel(orig_path), pd.read_excel(sym_path)
    pairs, skipped = pair_rows(orig, sym)
    if pairs.empty:
        print("no applied variant with a profiled original")
        return pairs, None
    table = summarise(pairs, nperm, seed)
    print(f"variants profiled: {len(pairs)} ({pairs['base'].nunique()} problems); "
          f"rows without a profile (no solver, unparsed or no original): {skipped}; "
          f"sign-flip test: {nperm} assignments, seed {seed}")
    print(format_table(table))
    if out is not None:
        table.to_csv(out, index=False)
        print(f"table -> {out}")
    return pairs, table


def format_table(table):
    cols = [("subset", 36, "s"), ("n_problems", 5, "d"), ("n_variants", 5, "d"), ("identical_share", 6, ".3f"),
            ("add_carries_abs_diff", 7, ".3f"), ("add_carries_diff", 7, "+.3f"), ("add_carries_p", 5, ".3f"),
            ("mul_carries_abs_diff", 7, ".3f"), ("mul_carries_diff", 7, "+.3f"), ("mul_carries_p", 5, ".3f"),
            ("carries_abs_diff", 7, ".3f"), ("carries_diff", 7, "+.3f"), ("carries_p", 5, ".3f"),
            ("max_abs_diff", 8, "+.2f"), ("max_abs_p", 5, ".3f"),
            ("mean_abs_diff", 8, "+.2f"), ("mean_abs_p", 5, ".3f"),
            ("nonround_share_diff", 7, "+.3f"), ("nonround_share_p", 5, ".3f")]
    head = {"subset": "category", "n_problems": "probs", "n_variants": "vars", "identical_share": "ident",
            "add_carries_abs_diff": "|d add|", "add_carries_diff": "d add", "add_carries_p": "p",
            "mul_carries_abs_diff": "|d mul|", "mul_carries_diff": "d mul", "mul_carries_p": "p",
            "carries_abs_diff": "|d sum|", "carries_diff": "d sum", "carries_p": "p",
            "max_abs_diff": "d max|v|", "max_abs_p": "p", "mean_abs_diff": "d mean|v|", "mean_abs_p": "p",
            "nonround_share_diff": "d nonrd", "nonround_share_p": "p"}
    lines = [" ".join(f"{head[c]:>{w}}" if c != "subset" else f"{head[c]:<{w}}" for c, w, _ in cols)]
    for r in table.itertuples():
        cells = []
        for c, w, f in cols:
            v = getattr(r, c)
            if c == "subset":
                cells.append(f"{str(v)[:w]:<{w}}")
            elif isinstance(v, float) and math.isnan(v):
                cells.append(f"{'nan':>{w}}")
            else:
                cells.append(format(v, f"{f[0] if f[0] == '+' else ''}{w}{f.lstrip('+')}"))
        lines.append(" ".join(cells))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=None, help="folder with omega_original.xlsx and omega_symbolic.xlsx")
    ap.add_argument("--orig", type=Path, default=None)
    ap.add_argument("--sym", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="CSV of the table")
    ap.add_argument("--nperm", type=int, default=NPERM, help="sign assignments of the permutation test")
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args()
    orig = a.orig or (a.dir / "omega_original.xlsx" if a.dir else None)
    sym = a.sym or (a.dir / "omega_symbolic.xlsx" if a.dir else None)
    if orig is None or sym is None:
        ap.error("give --dir or both --orig and --sym")
    run(orig, sym, a.nperm, a.seed, a.out)


if __name__ == "__main__":
    main()
