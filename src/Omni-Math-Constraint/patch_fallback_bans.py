#!/usr/bin/env python3
"""
Apply the hand-assigned library bans in fallback_bans.json to the problems
whose reference solution matched no detected library (fallback_ban).

Usage:
    python patch_fallback_bans.py omnimath_lib_matched
    python patch_fallback_bans.py omnimath_lib_matched --dry-run
"""
import argparse, glob, json, os
from collections import Counter

import make_omnimath_bench as B
import make_omnimath_bench_library as L

FALLBACK_BANS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fallback_bans.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_dir", help="the built benchmark dir, e.g. omnimath_lib_matched")
    ap.add_argument("--dry-run", action="store_true", help="report changes, write nothing")
    ap.add_argument("--assignments", default=FALLBACK_BANS,
                    help="json list of {id, library, method} (default: fallback_bans.json)")
    a = ap.parse_args()
    with open(a.assignments, encoding="utf-8") as fh:
        assign = {e["id"]: (e["library"], e["method"]) for e in json.load(fh)}

    files = sorted(glob.glob(os.path.join(a.bench_dir, "*__test.jsonl")))
    if not files:
        print(f"No *__test.jsonl in {a.bench_dir}/"); return

    seen, changed = set(), 0
    by_library, unassigned = Counter(), 0
    for path in files:
        rows = [json.loads(l) for l in open(path, encoding="utf-8")]
        dirty = False
        for r in rows:
            rid = str(r.get("id"))
            if rid in assign:
                seen.add(rid)
                lib, method = assign[rid]
                names = [lib]
                r["forbidden_library"]             = lib
                r["library_import_names"]          = names
                r["library_via_method"]            = method
                r["library_alternative"]           = L.LIBRARY_ALTERNATIVES.get(lib)
                r["library_detected_via"]          = "manual_assignment"
                r["constraint_library_applicable"] = True
                r["constraint_library_question"]   = B._question(r["problem"],
                                                                 [L._library_clause(names)])
                dirty = True; changed += 1
                print(f"  {rid:22s} -> ban `{lib}`   ({method})")
            if r.get("forbidden_library"):
                by_library[r["forbidden_library"]] += 1
            else:
                unassigned += 1
        if dirty and not a.dry_run:
            with open(path, "w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    missing = set(assign) - seen
    print(f"\n{'[DRY-RUN] would change' if a.dry_run else 'changed'} {changed} row(s) "
          f"of {len(assign)} listed.")
    if missing:
        print(f"  WARNING: these ids were not found in {a.bench_dir}/: {sorted(missing)}")
    else:
        print(f"  all {len(assign)} listed problems were found and reassigned.")
    print(f"  problems per banned library{' (after the patch)' if a.dry_run else ''}: "
          + (", ".join(f"{lib} {k}" for lib, k in by_library.most_common()) or "(none)"))
    print(f"  problems without a ban: {unassigned}")


if __name__ == "__main__":
    main()
