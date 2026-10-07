#!/usr/bin/env python3
"""
Check symbolic-variant CreativityBench records for swap defects (doubled words,
dangling aliases, broken phrases, surviving old names) and split them into
clean.jsonl and quarantine.jsonl with a report.

Usage:
    python3 audit_symbolic.py COMPARISON.jsonl [--out OUTDIR]
"""
import json, re, os, argparse
from collections import Counter

# Word lists
MATERIAL_QUALITY = {
    "wooden","plastic","metal","metallic","steel","stainless","glass","ceramic",
    "rubber","leather","paper","cardboard","fabric","cloth","cotton","silicone",
    "smooth","rough","hot","cold","warm","cool","clean","dirty","empty","full",
    "heavy","light","thin","thick","small","large","little","big","short","long",
    "wide","narrow","soft","hard","flat","round","square","new","old","damp","dry",
}
STOP = {"a","an","the","of","in","on","at","to","and","or","with","for","its",
        "my","your","this","that","some","one","two","set","unit","piece","kit"} | MATERIAL_QUALITY

DET = r"(?:the|my|your|this|that|a|an|its|one)"
BOUNDARY = (r"(?:is|was|are|were|on|in|at|to|for|before|after|so|then|while|and|"
            r"or|but|which|near|by|with|now|screen|off|down|up|,|\.|;|\?|!|$)")

def toks(s):
    return [t for t in re.findall(r"[a-z0-9]+", (s or "").lower())
            if t not in STOP and len(t) > 3]

def has_word(txt, w):
    return re.search(rf"\b{re.escape(w)}\b", (txt or "").lower()) is not None

def alias_used(prose, t):
    return re.search(rf"\b{DET}\s+{re.escape(t)}\s+{BOUNDARY}", (prose or "").lower()) is not None

def item_names(items_field):
    try:
        items = json.loads(items_field) if isinstance(items_field, str) else (items_field or [])
    except Exception:
        return ""
    return " ".join((it.get("name","") if isinstance(it, dict) else str(it)) for it in items)

def doublings(before, after):
    def dd(txt):
        w = re.findall(r"[A-Za-z]+", (txt or "").lower())
        return {w[i] for i in range(len(w)-1) if w[i] == w[i+1]}
    return sorted(dd(after) - dd(before))

# A new head noun right after one of these words means the swap landed inside a
# phrase ("sewn-in <X>", "label <X>")
MIDPHRASE_CUES = {"sewn-in","sewn","built-in","clip-on","screw-on","snap-on",
                  "roll-of","strip-of","piece-of","corner","edge","rim","tip",
                  "handle","lid","cap","loop","strap","hook"}

def midphrase_defect(new_recipient, after_prose):
    """Return True if the new recipient head noun follows a descriptor cue."""
    head = None
    nt = toks(new_recipient)
    if nt: head = nt[-1]
    if not head: return None
    m = re.search(rf"([a-z\-]+)\s+{re.escape(head)}\b", (after_prose or "").lower())
    if m and m.group(1) in MIDPHRASE_CUES:
        return f"{m.group(1)} {head}"
    return None

def audit_record(d):
    old = d.get("old_recipient","") or ""
    new = d.get("new_recipient","") or ""
    if not old:
        return []  # not a recipient-swap record (e.g. multislot), so skip alias/exact tests
    prose_b = (d.get("task_before","") or "") + " " + (d.get("environment_before","") or "")
    prose_a = (d.get("task_after","")  or "") + " " + (d.get("environment_after","")  or "")
    items_a = item_names(d.get("items_after","[]")).lower()
    defects = []

    # E exact survive, unless the new name contains the old one
    # ("wooden dowel" -> "smooth wooden dowel")
    if old.lower() not in new.lower() and has_word(prose_a + " " + items_a, old):
        defects.append(("EXACT_SURVIVE", old))

    # A dangling alias
    old_t, new_t = set(toks(old)), set(toks(new))
    for t in old_t - new_t:
        if alias_used(prose_b, t) and alias_used(prose_a, t) and not has_word(items_a, t):
            defects.append(("DANGLING_ALIAS", t))

    # M midphrase corruption
    mp = midphrase_defect(new, prose_a)
    if mp:
        defects.append(("MIDPHRASE", mp))

    # D doubling
    dbl = doublings(prose_b + " " + item_names(d.get("items_before","[]")),
                    prose_a + " " + items_a)
    for w in dbl:
        defects.append(("DOUBLING", w))
    return defects


def _solution_text(sol):
    """Flatten a solution field (dict of subfields, or string) into one string."""
    if isinstance(sol, dict):
        return " ".join(str(v) for v in sol.values())
    return str(sol or "")

def audit_multislot(d):
    """Audit a multislot record (no items list, so DANGLING_ALIAS is skipped)."""
    slots = d.get("slots_changed", {}) or {}
    before = (d.get("task_before","") or "") + " " + _solution_text(d.get("solution_before"))
    after  = (d.get("task_after","")  or "") + " " + _solution_text(d.get("solution_after"))
    defects = []

    # D doubling from any slot swap, across task and all solution subfields
    for w in doublings(before, after):
        defects.append(("DOUBLING", w))

    # per-slot checks
    new_values = " ".join((v or "") for v in slots.values()).lower()
    for old, new in slots.items():
        old = old or ""; new = new or ""
        # M midphrase, only when the cue + head pair is not already in the source
        mp = midphrase_defect(new, after)
        if mp and not re.search(rf"\b{re.escape(mp)}\b", before.lower()):
            defects.append(("MIDPHRASE", mp))
        # E exact survive, unless the old name is part of any new name
        # ("phone" inside "phone cable")
        if old and old.lower() not in new_values and has_word(after, old):
            defects.append(("EXACT_SURVIVE", old))
    return defects


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("infile")
    ap.add_argument("--out", default="audit_out")
    ap.add_argument("--examples", type=int, default=10, help="examples kept per defect kind in the report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    counts = Counter()
    kind_counter = Counter()
    total = skipped = 0
    examples = {k: [] for k in ("EXACT_SURVIVE","DANGLING_ALIAS","MIDPHRASE","DOUBLING")}

    mode = None  # 'recipient' or 'multislot', decided from first record
    with open(args.infile) as f, \
         open(os.path.join(args.out,"clean.jsonl"),"w") as cf, \
         open(os.path.join(args.out,"quarantine.jsonl"),"w") as qf:
        for line in f:
            d = json.loads(line)
            if mode is None:
                mode = "multislot" if "slots_changed" in d and "old_recipient" not in d else "recipient"
            if mode == "multislot":
                defects = audit_multislot(d)
                ex_old = json.dumps(d.get("slots_changed",{}), ensure_ascii=False)[:60]
                ex_new = ""
            else:
                defects = audit_record(d)
                if not d.get("old_recipient"):
                    skipped += 1
                ex_old = d.get("old_recipient",""); ex_new = d.get("new_recipient","")
            total += 1
            if defects:
                kinds = sorted({k for k,_ in defects})
                for k,_ in defects: counts[k]+=1
                kind_counter["+".join(kinds)] += 1
                d["_defects"] = [{"kind":k,"detail":v} for k,v in defects]
                qf.write(json.dumps(d, ensure_ascii=False)+"\n")
                for k,v in defects:
                    if len(examples[k]) < args.examples:
                        examples[k].append((ex_old,ex_new,v))
            else:
                cf.write(json.dumps(d, ensure_ascii=False)+"\n")

    scored = total - skipped
    label = "multislot records" if mode == "multislot" else "recipient records"
    lines = []
    lines.append(f"AUDIT REPORT  ({args.infile})")
    lines.append(f"mode                   : {mode}")
    lines.append(f"total records          : {total}")
    if mode == "recipient":
        lines.append(f"non-recipient (skipped): {skipped}")
    lines.append(f"{label:22} : {scored}")
    if mode == "multislot":
        lines.append("NOTE: multislot has no items list -> DANGLING_ALIAS is not checked here.")
    lines.append("")
    lines.append("defect counts (a record may have several):")
    check_order = ("MIDPHRASE","DOUBLING","EXACT_SURVIVE") if mode=="multislot" \
                  else ("DANGLING_ALIAS","MIDPHRASE","DOUBLING","EXACT_SURVIVE")
    for k in check_order:
        c = counts[k]
        lines.append(f"  {k:16}: {c:6}  ({100*c/max(scored,1):.2f}%)")
    quarantined = sum(1 for _ in open(os.path.join(args.out,"quarantine.jsonl")))
    lines.append("")
    lines.append(f"records quarantined    : {quarantined} ({100*quarantined/max(scored,1):.2f}%)")
    lines.append(f"records clean          : {scored-quarantined}")
    lines.append("")
    lines.append("defect combinations:")
    for combo,c in kind_counter.most_common():
        lines.append(f"  {combo:32}: {c}")
    lines.append("")
    for k,exs in examples.items():
        lines.append(f"-- {k} examples --")
        for o,n,v in exs:
            lines.append(f"     {o!r:36} -> {n!r:26} :: {v}")
        lines.append("")
    report = "\n".join(lines)
    with open(os.path.join(args.out,"report.txt"),"w") as rf:
        rf.write(report)
    print(report)

if __name__ == "__main__":
    main()