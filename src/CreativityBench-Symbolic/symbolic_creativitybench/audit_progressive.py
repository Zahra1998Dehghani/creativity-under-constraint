#!/usr/bin/env python3
"""
Check the progressive variants in <dir>/changes_*.jsonl against the `changed`
map in progressive_metadata.json and print a SHIP / REGENERATE verdict.

Usage:
  python audit_progressive.py [--dir generated/progressive] [--source home-office] [--show 8]
"""
import re
import sys
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import make_symbolic_variants as V

normalize_name = V.normalize_name
strip_role_tag = V.strip_role_tag
to_text        = V.to_text
_present       = V._present              # word-bounded, case-insensitive
HEAD_STOPLIST  = V._HEAD_STOPLIST

PROG = V.DEFAULT_OUT_DIR / "progressive"   # overridden by --dir
DETERMINERS = r"(the|a|an|this|that|its|each|one|your|my|another)"
PREPS = {"near", "of", "with", "in", "on", "at", "by", "from", "under", "over",
         "behind", "beside", "against", "around", "beneath", "atop", "inside",
         "between", "alongside", "off"}
TOKEN_STOP = {"a", "an", "the", "of", "and", "with", "for", "to", "in", "on", "near"}


# Loading

def load_metadata():
    fp = PROG / "progressive_metadata.json"
    if not fp.exists():
        sys.exit(f"Missing {fp} - run make_progressive_variants.py first.")
    metas = json.load(open(fp, encoding="utf-8"))
    by_id, by_src = {}, defaultdict(list)
    for m in metas:
        by_id[m["symbolic_task_id"]] = m
        by_src[m["source_task_id"]].append(m)
    return by_id, by_src


def load_records():
    recs = {}
    files = sorted(PROG.glob("changes_k*.jsonl")) + [PROG / "changes_all.jsonl"]
    for fp in files:
        if not fp.exists():
            continue
        with open(fp, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    recs[r["task_id"]] = r
    if not recs:
        sys.exit(f"No changes_k*.jsonl found in {PROG}.")
    return recs


# Text helpers

def record_text(rec, fields=("task", "environment", "problem", "solution")):
    return "\n".join(to_text(rec.get(f)) for f in fields if rec.get(f))


def item_names_blob(problem):
    """Return only the item names from a problem string."""
    if not isinstance(problem, str):
        return ""
    body = problem.split("AVAILABLE ITEMS:", 1)[1] if "AVAILABLE ITEMS:" in problem else problem
    names = []
    for line in body.splitlines():
        line = line.strip()
        if line.startswith("- "):
            names.append(line[2:].split(":", 1)[0])
    return " | ".join(names)


def significant_tokens(name):
    return [t for t in re.findall(r"[a-z0-9]+", name.lower())
            if t not in TOKEN_STOP and len(t) > 2]


def tokens_present(new_name, blob):
    """Return True if every content token of new_name appears in blob (singular or plural)."""
    toks = significant_tokens(new_name)
    if not toks:
        return _present(blob, new_name)
    bl = blob.lower()
    return all(re.search(r"\b" + re.escape(t) + r"s?\b", bl) for t in toks)


def mask_phrases(text, phrases):
    """Blank out every new name so an old name inside a new one is not counted as surviving."""
    for p in sorted({p for p in phrases if p}, key=len, reverse=True):
        text = re.sub(r"(?<![\w])" + re.escape(p) + r"(?:es|s)?(?![\w])", " \u2588 ",
                      text, flags=re.IGNORECASE)
    return text


def present_incl_plural(text, phrase):
    if _present(text, phrase):
        return True
    words = phrase.split()
    if not words:
        return False
    head = words[-1]
    if _present(text, " ".join(words[:-1] + [head + "s"])):
        return True
    if head.endswith(("s", "x", "z", "ch", "sh")) and \
       _present(text, " ".join(words[:-1] + [head + "es"])):
        return True
    return False


def check_variant(rec, meta):
    issues = []
    changed = meta.get("changed", {})
    full_text = record_text(rec)
    names_blob = item_names_blob(rec.get("problem", ""))

    if meta.get("n_changes") != len(changed):
        issues.append(("COUNT_MISMATCH",
                       f"n_changes={meta.get('n_changes')} vs len(changed)={len(changed)}"))

    # STALE_OLD: mask new names, then look for any old name (plural-aware).
    masked = mask_phrases(full_text, list(changed.values()))
    for old, new in changed.items():
        if present_incl_plural(masked, old):
            issues.append(("STALE_OLD", f"{old!r} still present (should be {new!r})"))

    # MISSING_NEW: triage by whether the rename landed in the items list.
    for old, new in changed.items():
        if _present(full_text, new):
            continue
        if tokens_present(new, names_blob):
            issues.append(("MISSING_NEW_REWORDED",
                           f"{new!r} reworded in items list (was {old!r})"))
        else:
            issues.append(("MISSING_NEW_BROKEN",
                           f"{new!r} ABSENT from items list - rename did not fire (was {old!r})"))

    return issues


# Main

def main():
    global PROG
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=PROG,
                    help="progressive output directory (changes_k*.jsonl + progressive_metadata.json)")
    ap.add_argument("--source", help="only sources whose id contains this substring")
    ap.add_argument("--show", type=int, default=5, help="examples to print per issue type")
    args = ap.parse_args()
    PROG = args.dir

    by_id, by_src = load_metadata()
    recs = load_records()

    sources = sorted(by_src)
    if args.source:
        sources = [s for s in sources if args.source in s]
        if not sources:
            sys.exit(f"No source matches: {args.source}")

    counts = Counter()
    examples = defaultdict(list)
    report = []
    broken_records = []
    checked = 0

    for src in sources:
        for meta in by_src[src]:
            sid = meta["symbolic_task_id"]
            rec = recs.get(sid)
            if rec is None:
                counts["ORPHAN_META"] += 1
                examples["ORPHAN_META"].append(sid)
                continue
            checked += 1
            for kind, detail in check_variant(rec, meta):
                counts[kind] += 1
                if len(examples[kind]) < args.show:
                    examples[kind].append(f"[{sid}] {detail}")
                report.append({"symbolic_task_id": sid, "source_task_id": src,
                               "issue": kind, "detail": detail})
                if kind == "MISSING_NEW_BROKEN":
                    broken_records.append({"symbolic_task_id": sid, "detail": detail})

    meta_ids = set(by_id)
    for tid in recs:
        if tid not in meta_ids:
            counts["ORPHAN_RECORD"] += 1
            if len(examples["ORPHAN_RECORD"]) < args.show:
                examples["ORPHAN_RECORD"].append(tid)

    # report files
    PROG.mkdir(parents=True, exist_ok=True)
    with open(PROG / "audit_report.jsonl", "w", encoding="utf-8") as f:
        for r in report:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(PROG / "audit_missing_new_broken.jsonl", "w", encoding="utf-8") as f:
        for r in broken_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # print
    order = ["MISSING_NEW_BROKEN", "STALE_OLD", "COUNT_MISMATCH",
             "MISSING_NEW_REWORDED", "ORPHAN_RECORD", "ORPHAN_META"]
    print("=" * 74)
    print(f"sources checked     : {len(sources)}")
    print(f"variants checked    : {checked}")
    print("=" * 74)
    for kind in order:
        if counts.get(kind):
            print(f"\n{kind}: {counts[kind]}")
            for ex in examples[kind]:
                print("   ", ex)

    broken = counts.get("MISSING_NEW_BROKEN", 0)
    stale  = counts.get("STALE_OLD", 0)
    cmm    = counts.get("COUNT_MISMATCH", 0)

    print("\n" + "=" * 74)
    print("VERDICT")
    print("=" * 74)
    if broken:
        print(f"  REGENERATE: {broken} variant(s) have an object that never rendered.")
        print("  -> see audit_missing_new_broken.jsonl and regenerate.")
    else:
        print("  SHIP: no broken renders. Substitutions are faithfully applied.")
    if cmm:
        print(f"\n  COUNT MISMATCH: {cmm} variant(s) have n_changes != len(changed).")
    if stale:
        print(f"\n  STALE: {stale} variant(s) still mention a renamed object by its old name.")

    print(f"\nFull report -> {PROG/'audit_report.jsonl'} ({len(report)} rows)")


if __name__ == "__main__":
    main()