#!/usr/bin/env python3
"""
Build the library-ban condition: for each Omni-MATH problem, ban the Python
library the reference solution's method would use. Problems with no detected
method are marked fallback_ban and get a ban from patch_fallback_bans.py.

Usage:
  python make_omnimath_bench_library.py --from-bench omnimath_bench \\
      --ids-file ../outputs/sample_ids_omnimath_constraint_n200_seed42.json --out omnimath_lib_matched
  python patch_fallback_bans.py omnimath_lib_matched
  python make_omnimath_bench_library.py --from-bench omnimath_bench --ban-all --out omnimath_lib_banall
"""

import argparse
import glob
import json
import os
import random
import re
from typing import Optional

import make_omnimath_bench as B

# Libraries banned in the ban-all condition
ALL_LIBRARIES = ["sympy", "numpy", "scipy", "math", "cmath"]

# What remains available when each library is banned; stored as library_alternative, not shown to the model
LIBRARY_ALTERNATIVES = {
    "sympy":     "numpy, scipy, mpmath, fractions",
    "math":      "cmath, decimal, built-in arithmetic",
    "itertools": "math, built-in loops",
    "functools": "a built-in dict cache",
    "numpy":     "sympy, math",
}

# Per domain, the library behind each reference-solution method; tried in order
_LIBRARY_CANDIDATES = {
    "algebra": [
        {"library": "sympy", "method": "an inequality (AM-GM / Cauchy-Schwarz)",
         "detect": [r"am[\s-]?gm", r"cauchy[\s-]*schwarz"]},
        {"library": "sympy", "method": "Vieta's formulas",
         "detect": [r"vieta"]},
        {"library": "math", "method": "the quadratic formula",
         "detect": [r"quadratic\s+formula"]},
        {"library": "sympy", "method": "symbolic computation (solving/factoring/simplifying)",
         "detect": [r"solv", r"polynomial", r"simplif", r"equation", r"=\s*0\b", r"roots?"]},
    ],
    "combinatorics": [
        {"library": "sympy", "method": "generating functions",
         "detect": [r"generating function"]},
        {"library": "itertools", "method": "casework / enumeration",
         "detect": [r"\bcase\s*\d", r"\bcasework\b", r"in (?:both|either) case",
                    r"in each case", r"enumerat"]},
        {"library": "functools", "method": "a recursion / recurrence",
         "detect": [r"recursion|recurrence|recursive", r"a_\{?n"]},
        {"library": "math", "method": "stars-and-bars / binomial counting",
         "detect": [r"stars\s+and\s+bars", r"\\binom"]},
        {"library": "itertools", "method": "complementary counting",
         "detect": [r"complement"]},
    ],
    "geometry": [
        {"library": "numpy", "method": "coordinate geometry",
         "detect": [r"coordinate", r"=\s*\(\s*-?\d+\s*,", r"\borigin\b"]},
        {"library": "math", "method": "trigonometry",
         "detect": [r"law of (sines|cosines)", r"\\(sin|cos|tan)\b", r"\b(sine|cosine|tangent)\b"]},
        {"library": "numpy", "method": "vectors",
         "detect": [r"\\overrightarrow", r"\\vec\b"]},
    ],
    "number_theory": [
        {"library": "sympy", "method": "the Chinese Remainder Theorem",
         "detect": [r"chinese remainder"]},
        {"library": "sympy", "method": "Fermat's Little Theorem",
         "detect": [r"fermat'?s little"]},
        {"library": "math", "method": "the Euclidean algorithm",
         "detect": [r"euclid", r"\\gcd", r"\bgcd\b"]},
        {"library": "sympy", "method": "modular arithmetic",
         "detect": [r"\bmod\b", r"modulo", r"\\pmod", r"\\equiv"]},
        {"library": "sympy", "method": "symbolic computation (solving/factoring/simplifying)",
         "detect": [r"solv"]},
    ],
}


def _library_clause(names: list) -> str:
    """Return the constraint sentence for one or more banned libraries."""
    if len(names) == 1:
        return f"You must not use the `{names[0]}` library."
    listed = ", ".join(f"`{n}`" for n in names)
    return f"Solve the problem without using any of these libraries: {listed}."


def _library_constraint(subset: str, solution: str) -> Optional[dict]:
    """Return the first candidate of the domain whose detect regexes match the solution, or None."""
    low = solution.lower()
    for spec in _LIBRARY_CANDIDATES.get(subset, []):
        matched = next((p for p in spec["detect"] if re.search(p, low, re.I)), None)
        if matched:
            return {"forbidden_library": spec["library"],
                    "library_import_names": [spec["library"]],
                    "library_via_method": spec["method"],
                    "library_alternative": LIBRARY_ALTERNATIVES[spec["library"]],
                    "library_detected_via": matched}
    return None


def _ban_all() -> dict:
    return {"forbidden_library": ", ".join(ALL_LIBRARIES),
            "library_import_names": list(ALL_LIBRARIES),
            "library_via_method": "ban-all (pure built-in Python)",
            "library_alternative": "implement everything with built-in Python only",
            "library_detected_via": "ban_all"}


def make_library_record(row: dict, subset_hint: str = "", ban_all: bool = False) -> Optional[dict]:
    """Build the library record for one Omni-MATH row or constraint-grid record."""
    problem = B._get_field(row, "problem", "question", "prompt")
    solution = B._get_field(row, "solution", "reference_solution", "rationale")
    if not problem or not solution:
        return None
    answer = B._get_field(row, "answer", "final_answer") or B.extract_boxed(solution)
    subset = B._norm(subset_hint or row.get("subset") or B._parse_domain(row))
    lib = _ban_all() if ban_all else _library_constraint(subset, solution)
    rec = {
        "id": str(row.get("id", "") or row.get("unique_id", "")),
        "subset": subset,
        "level": B._get_field(row, "level") or B._get_field(row, "difficulty"),
        "difficulty": B._safe_float(row.get("difficulty")),
        "source": B._get_field(row, "source"),
        "problem": problem,
        "answer": answer,
        "answer_verifiable": B._is_verifiable(answer),
        "reference_solution": solution,
        "original_question": B._question(problem),
    }
    if lib:
        rec.update({"constraint_library_applicable": True,
                    "constraint_library_question":
                        B._question(problem, [_library_clause(lib["library_import_names"])]),
                    **lib})
    else:
        rec.update({"constraint_library_applicable": False,
                    "constraint_library_question": None,
                    "forbidden_library": None, "library_import_names": [],
                    "library_via_method": None, "library_alternative": None,
                    "library_detected_via": "fallback_ban"})
    return rec


def _rows_from_bench(bench_dir: str) -> list:
    rows = []
    for path in sorted(glob.glob(os.path.join(bench_dir, "*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def build(domain: str, rows: list, out_dir: str, n: Optional[int], seed: int,
          ids: Optional[set], ban_all: bool, verifiable_only: bool, split: str) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{domain}__{split}.jsonl")
    order = random.Random(seed).sample(range(len(rows)), len(rows))
    kept = n_lib = n_skip_verif = n_in_domain = 0
    by_library: dict = {}
    with open(path, "w", encoding="utf-8") as fh:
        for i in order:
            if n and kept >= n:
                break
            row = dict(rows[i])
            row.setdefault("id", f"{domain}_{split}_{i}")
            if ids is not None:
                if str(row["id"]) not in ids:
                    continue
                n_in_domain += 1
            rec = make_library_record(row, subset_hint=domain, ban_all=ban_all)
            if rec is None:
                continue
            if verifiable_only and not rec["answer_verifiable"]:
                n_skip_verif += 1
                continue
            rec["source_split"] = split
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            n_lib += rec["constraint_library_applicable"]
            if rec["forbidden_library"]:
                by_library[rec["forbidden_library"]] = by_library.get(rec["forbidden_library"], 0) + 1
    return {"subset": domain, "split": split, "n": kept, "path": path, "library": n_lib,
            "fallback": kept - n_lib, "by_library": by_library,
            "skipped_nonverifiable": n_skip_verif,
            "ids_requested_in_domain": n_in_domain, "ids_kept": kept}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="omnimath_lib")
    ap.add_argument("--domains", nargs="*", default=B.DEFAULT_DOMAINS)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=-1, help="problems per domain (-1 for all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default="KbsdJames/Omni-MATH")
    ap.add_argument("--from-jsonl", dest="from_jsonl", help="a local Omni-MATH-format jsonl instead of Hugging Face")
    ap.add_argument("--from-bench", dest="from_bench",
                    help="build on the records of a constraint-grid bench folder (same problems)")
    ap.add_argument("--ids-file", dest="ids_file",
                    help="json with an 'ids' list: keep only these problems")
    ap.add_argument("--ban-all", dest="ban_all", action="store_true",
                    help=f"ban every library ({', '.join(ALL_LIBRARIES)}) on every problem")
    ap.add_argument("--allow-nonverifiable", dest="verifiable_only", action="store_false", default=True,
                    help="also keep problems whose gold answer does not parse to a number "
                         "(skipped by default)")
    a = ap.parse_args()

    ids = None
    if a.ids_file:
        with open(a.ids_file, encoding="utf-8") as f:
            ids = {str(i) for i in json.load(f)["ids"]}
    n = None if a.n < 0 else a.n
    results = []
    for domain in a.domains:
        if a.from_bench:
            rows = [r for r in _rows_from_bench(a.from_bench) if B._norm(r.get("subset", "")) == domain]
        else:
            rows = B._load_rows(domain, a.split, a.repo, a.from_jsonl)
        if not rows:
            print(f"  [FAILED ] {domain}: no rows")
            continue
        r = build(domain, rows, a.out, n, a.seed, ids, a.ban_all, a.verifiable_only, a.split)
        results.append(r)
        print(f"  [ok] {domain:16s}  n={r['n']:>4}  library={r['library']:>4}  "
              f"fallback={r['fallback']:>3}  skipped_nonverifiable={r['skipped_nonverifiable']:>3}"
              + (f"  ids_in_domain={r['ids_requested_in_domain']:>4}" if ids is not None else ""))
    total = {}
    for r in results:
        for lib, k in r["by_library"].items():
            total[lib] = total.get(lib, 0) + k
    print(f"  total: n={sum(r['n'] for r in results)}  "
          f"fallback={sum(r['fallback'] for r in results)}  "
          f"skipped_nonverifiable={sum(r['skipped_nonverifiable'] for r in results)}")
    print("  problems per banned library: "
          + (", ".join(f"{lib} {k}" for lib, k in sorted(total.items(), key=lambda t: (-t[1], t[0])))
             or "(none)"))
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
