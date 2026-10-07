#!/usr/bin/env python3
"""
Build multi-slot symbolic variants of CreativityBench by renaming incidental
objects within their synonym groups. Task, environment, items and gold solution
are rewritten with one map; the recipient is never renamed.

Usage:
    python make_symbolic_variants.py --out-dir generated
    python make_symbolic_variants.py --input creativitybench.jsonl --out-dir generated
"""

import argparse
import json
import random
import re
from copy import deepcopy
from pathlib import Path
from collections import Counter

from creativitybench_common import (
    normalize_name, clean_recipient_name, recipient_signature,
    post_process_example, is_coherent_substitution, build_problem,
    find_recipient_item, build_signature_pools, find_synonym_set,
    load_source_examples, SAFE_SIGNATURES, DATASET_NAME,
    GROUP_MATCH_MODES, GROUP_MATCH_DEFAULT, check_group_match, print_vocabulary_counts,
)

DEFAULT_SEED = 42
DEFAULT_OUT_DIR = Path("generated")
N_VARIANTS = 5

# How the gold solution is handled when objects are renamed.
SOLUTION_MODES = ("exclude", "rewrite")
SOLUTION_MODE_DEFAULT = "rewrite"

# Text layer: activity/motive phrase swaps, word synonyms and free-quantity
# jitter. False gives object-only variants.
ENABLE_TEXT_LAYER = False

# Also match the short prose form of an item ("patio surface" -> "patio") so
# every mention is swapped.
ENABLE_ALIAS = True

# Trailing generic head-nouns that can be dropped to form a prose alias.
GENERIC_HEADS = {
    "surface", "area", "interior", "liner", "top", "region",
    "section", "zone", "spot", "assembly", "mechanism",
}

# Extra slot categories not covered by the signature taxonomy; checked before
# the signature classifier so their narrow keywords win.
EXTRA_CATEGORY_DETECTORS = []

EXTRA_CATEGORY_POOLS = {}

# Used when an item is explicitly tagged "(noise)".
NOISE_POOL = [
    "framed photo", "potted succulent", "decorative figurine",
    "wall calendar", "small trinket", "novelty mug",
]

# Text-layer pools, matched by exact phrase or word, so only listed spans change.

# Activity phrases ("what I was doing"). Detected by case-insensitive match.
ACTIVITY_PHRASES = {
    "mowing my backyard": ["trimming the hedges", "edging the lawn",
                           "weeding the flower beds", "raking the side yard",
                           "clearing the garden border"],
}

# Motive phrases ("why I care").
MOTIVE_PHRASES = {
    "having people over later": ["expecting guests this evening",
                                 "hosting a small gathering tonight",
                                 "showing visitors around soon",
                                 "having friends drop by later",
                                 "getting ready for company"],
}

# Single-word synonyms (cosmetic). Applied with the protected-word guard.
SYNONYM_WORDS = {
    "scattered": ["strewn", "spread", "dispersed", "littered", "spread out"],
    "tidy":      ["neat", "presentable", "clean", "orderly", "spruced up"],
    "loose":     ["stray", "scattered", "unsecured", "loose"],
    "nearby":    ["close by", "within reach", "right there", "at hand", "beside me"],
}

# Free-quantity patterns (regex -> replacement options). Only quantities that do
# not affect the answer belong here; coupled dimensions like "6 mm" do not.
QUANTITY_PATTERNS = [
    (r"\(two pairs\)", ["(one pair)", "(three pairs)", "(a pair)", "(several pairs)", "(two pairs)"]),
    (r"\ba few\b",     ["a couple of", "several", "some", "a handful of", "a few"]),
]

# Words/spans the text layer must never alter (constraint cues).
TEXT_PROTECT = {
    "broken", "cracked", "no", "without", "hand", "hose", "clamps",
    "jig", "empty", "by", "blast",
}


# Slot resolution

def item_role_tag(name):
    """Return the trailing parenthetical role tag (e.g. 'recipient', 'noise') or None."""
    m = re.search(r"\(([^)]+)\)\s*$", str(name).strip())
    return m.group(1).strip().lower() if m else None


def detect_extra_category(name):
    n = normalize_name(name)
    for cat, kws in EXTRA_CATEGORY_DETECTORS:
        if any(kw in n for kw in kws):
            return cat
    return None


# Item-swap helpers shared with the combination and progressive generators.

def strip_role_tag(name):
    """Drop a trailing parenthetical role tag ('potted succulent (noise)' -> 'potted succulent')."""
    return re.sub(r"\s*\([^)]*\)\s*$", "", str(name)).strip()


def _cap(s):
    return s[:1].upper() + s[1:] if s else s


def _generic_description(display, tag, scenario):
    """Return a neutral description for a swapped distractor."""
    scen = (scenario or "scene").replace("_", " ")
    if tag == "noise":
        return f"{_cap(display)} \u2014 a typical {scen} item, unrelated to the task."
    return f"{_cap(display)} present in the {scen}."


def swap_items(items, sub_map, scenario, recipient_name=""):
    """Apply the substitution to item names and descriptions.
    A renamed non-recipient item whose description did not change gets a new generic one."""
    for it in items:
        raw_name = it.get("name", "")
        raw_desc = it.get("description", "")
        new_name = simultaneous_replace(raw_name, sub_map)
        new_desc = simultaneous_replace(raw_desc, sub_map)
        tag = item_role_tag(raw_name)
        is_recipient = (tag == "recipient") or (
            recipient_name and normalize_name(strip_role_tag(raw_name)) == normalize_name(recipient_name)
        )
        if is_recipient:
            # Keep the recipient's constraint prose but update the object noun in it.
            new_desc = _swap_self_noun(new_desc, strip_role_tag(raw_name),
                                       strip_role_tag(new_name))
        elif normalize_name(new_name) != normalize_name(raw_name):
            new_desc = _generic_description(strip_role_tag(new_name), tag, scenario)
        it["name"] = new_name
        it["description"] = new_desc
    return items


# Old head-nouns too generic to safely replace on their own.
_HEAD_STOPLIST = {
    "a", "an", "the", "it", "of", "in", "on", "at", "to", "cup", "top", "box",
    "bag", "pan", "can", "rod", "tip", "end", "bar", "bed", "bin", "cap", "pad",
    "tab", "tag", "mat", "mix", "oil", "pot", "set", "tub", "vat", "jar", "line",
    "unit", "part", "item", "tool", "wire", "cord", "pin", "leaf", "disc",
}


def _swap_self_noun(desc, old_name, new_name):
    """Replace the old recipient noun in its own description, leaving constraint prose intact."""
    if not isinstance(desc, str) or not desc:
        return desc
    ow = strip_role_tag(old_name).split()
    nw = strip_role_tag(new_name).split()
    if not ow or not nw or normalize_name(old_name) == normalize_name(new_name):
        return desc
    # Longest suffix first; skip the full name (the exact pass already handled it).
    for k in range(len(ow) - 1, 0, -1):
        if k == 1:
            head = ow[-1].lower()
            if len(head) <= 3 or head in _HEAD_STOPLIST:
                continue
        old_suffix = " ".join(ow[-k:])
        repl = " ".join(nw[-k:]) if len(nw) >= k else " ".join(nw)
        pat = re.compile(r"(?<![\w])" + re.escape(old_suffix) + r"(?![\w])", re.IGNORECASE)
        if pat.search(desc):
            return pat.sub(lambda m: repl, desc)
    return desc


def swap_recipient_headnoun(text, old_name, new_name):
    """Replace '<determiner> <old head>' with '<determiner> <new head>' for a distinctive head noun."""
    if not isinstance(text, str) or not text:
        return text
    ow = strip_role_tag(old_name).split()
    nw = strip_role_tag(new_name).split()
    if not ow or not nw:
        return text
    old_head = ow[-1].lower()
    new_head = nw[-1]
    if old_head == new_head.lower():
        return text
    if len(old_head) <= 3 or old_head in _HEAD_STOPLIST:
        return text
    pat = re.compile(
        r"\b(the|a|an|this|that|its|each|one|your|my|another)(\s+)"
        + re.escape(old_head) + r"\b",
        re.IGNORECASE,
    )
    return pat.sub(lambda m: m.group(1) + m.group(2) + new_head, text)


def _plural_of(name):
    """Return the plural of a replacement name ("USB lead" -> "USB leads")."""
    if name.endswith(("s", "x", "z", "ch", "sh")):
        return name + "es"
    if name.endswith("y") and len(name) > 1 and name[-2] not in "aeiou":
        return name[:-1] + "ies"
    return name + "s"


def _residual_regex(old, new=None):
    """Return a regex for plural and hyphen/space forms of ``old`` that the exact pass misses, or None."""
    words = [w for w in re.split(r"[-\s]+", strip_role_tag(old).strip()) if w]
    if not words:
        return None
    last = re.escape(words[-1])
    if len(words) >= 2:
        sep = r"[-\s]+"
        body = sep.join(re.escape(w) for w in words[:-1])
        return re.compile(r"(?<![\w])" + body + sep + last + r"(es|s)?(?![\w])", re.IGNORECASE)
    head = words[0].lower()
    if len(head) <= 3 or head in _HEAD_STOPLIST or (new is not None and new.lower().endswith(head)):
        return None
    return re.compile(r"(?<![\w])" + last + r"(es|s)(?![\w])", re.IGNORECASE)


def replace_residual_old(text, mapping):
    """Replace plural and hyphen/space mentions of old names left after the main pass.
    Matches inside an occurrence of the new name are skipped."""
    if not isinstance(text, str) or not text or not mapping:
        return text
    for old, new in mapping.items():
        pat = _residual_regex(old, new)
        if pat is None:
            continue
        inserted = [m.span() for m in re.finditer(
            r"(?<![\w])" + re.escape(strip_role_tag(new)) + r"(?:es|s)?(?![\w])", text, re.IGNORECASE)]

        def _sub(m, nw=new, spans=inserted):
            if any(a <= m.start() and m.end() <= b for a, b in spans):
                return m.group(0)
            return _plural_of(nw) if m.group(1) and not nw.lower().endswith("s") else nw

        text = pat.sub(_sub, text)
    return text


def name_mentioned(text, name):
    """Return True if renaming ``name`` would change ``text``."""
    if not text:
        return False
    nm = strip_role_tag(str(name))
    if not nm:
        return False
    aliases = _aliases_for(nm) if ENABLE_ALIAS else {nm}
    for al in aliases:
        if len(al) >= 3 and _present(text, al):
            return True
    pat = _residual_regex(nm)
    return bool(pat is not None and pat.search(text))


def partition_by_solution(ex, slots):
    """Split ``slots`` into those the gold solution does not name and those it names."""
    sol = to_text(ex.get("solution"))
    free, fixed = [], []
    for s in slots:
        (fixed if name_mentioned(sol, s["name"]) else free).append(s)
    return free, fixed


def check_solution_mode(solution_mode):
    if solution_mode not in SOLUTION_MODES:
        raise ValueError(f"solution_mode must be one of {SOLUTION_MODES}, got {solution_mode!r}")
    return solution_mode


def deep_apply(obj, fn):
    """Apply a str -> str function to every string in a nested structure."""
    if isinstance(obj, str):
        return fn(obj)
    if isinstance(obj, list):
        return [deep_apply(x, fn) for x in obj]
    if isinstance(obj, tuple):
        return tuple(deep_apply(x, fn) for x in obj)
    if isinstance(obj, dict):
        return {k: deep_apply(v, fn) for k, v in obj.items()}
    return obj


def resolve_slot(item, recipient_name):
    """Classify an item into (slot_kind, category, clean_name)."""
    raw = item.get("name", "")
    nm = strip_role_tag(raw)
    tag = item_role_tag(raw)

    # Recipient (tagged, or matches the detected recipient name)
    if tag == "recipient" or (recipient_name and normalize_name(nm) == normalize_name(recipient_name)):
        sig = recipient_signature(nm)
        return ("RECIPIENT", sig if sig in SAFE_SIGNATURES else None, nm)

    # Explicit noise tag
    if tag == "noise":
        return ("FROZEN", None, nm)

    # any other role tag marks an affordance-bearing part or supporting object: FROZEN
    if tag is not None:
        return ("FROZEN", None, nm)

    # sub-component of a parent object ("parent - part"): FROZEN
    if "-" in raw:
        return ("FROZEN", None, nm)

    # Narrow extra categories take priority (surfaces, decor, tools)
    cat = detect_extra_category(nm)
    if cat:
        return ("OBJECT", cat, nm)

    # Otherwise use the signature taxonomy
    sig = recipient_signature(nm)
    if sig in SAFE_SIGNATURES:
        return ("OBJECT", sig, nm)

    # unknown: FROZEN
    return ("FROZEN", None, nm)


def pool_for(category, synonym_pools, item_name="", group_match=GROUP_MATCH_DEFAULT):
    """Return the other members of item_name's synonym group (all category forms if no name)."""
    if category == "__noise__":
        return NOISE_POOL
    sets = synonym_pools.get(category, [])
    if not sets and category in EXTRA_CATEGORY_POOLS:
        # EXTRA_CATEGORY_POOLS holds flat lists; wrap each entry as its own set
        return EXTRA_CATEGORY_POOLS[category]
    if item_name:
        syn = find_synonym_set(category, item_name, synonym_pools, group_match=group_match)
        norm = normalize_name(item_name)
        return [x for x in syn if normalize_name(x) != norm]
    # flatten all sets for display
    seen, flat = set(), []
    for s in sets:
        for x in s:
            if normalize_name(x) not in seen:
                seen.add(normalize_name(x))
                flat.append(x)
    return flat


# Simultaneous multi-object replacement

def simultaneous_replace(text, mapping):
    """Replace every old name with its new one in a single longest-first, word-bounded pass."""
    if not text or not mapping:
        return text
    olds = sorted(mapping.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"(?<![\w])(" + "|".join(re.escape(o) for o in olds) + r")(?![\w])",
        re.IGNORECASE,
    )

    def repl(m):
        key = m.group(0)
        for o in olds:
            if o.lower() == key.lower():
                new = mapping[o]
                # capitalize only at a sentence start, not after a mid-sentence
                # proper noun such as "Ethernet"
                prefix = text[:m.start()].rstrip()
                at_sentence_start = (prefix == "" or prefix[-1] in ".!?:\n")
                if key[:1].isupper() and at_sentence_start:
                    new = new[:1].upper() + new[1:]
                return new
        return key

    return pattern.sub(repl, text)


def deep_replace(obj, mapping):
    """Apply simultaneous_replace to every string in a nested structure."""
    if isinstance(obj, str):
        return simultaneous_replace(obj, mapping)
    if isinstance(obj, list):
        return [deep_replace(x, mapping) for x in obj]
    if isinstance(obj, tuple):
        return tuple(deep_replace(x, mapping) for x in obj)
    if isinstance(obj, dict):
        return {k: deep_replace(v, mapping) for k, v in obj.items()}
    return obj


def to_text(obj):
    """Flatten any value to one string."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, dict):
        return " ".join(to_text(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return " ".join(to_text(v) for v in obj)
    return str(obj)


def _present(text, phrase):
    return re.search(r"(?<![\w])" + re.escape(phrase) + r"(?![\w])", text, re.IGNORECASE) is not None


def _aliases_for(name):
    """Return the full name and the name without a trailing generic head ("patio surface" -> "patio")."""
    al = {name}
    words = name.split()
    if len(words) >= 2 and words[-1].lower() in GENERIC_HEADS:
        al.add(" ".join(words[:-1]))
    return al


def build_match_mapping(item_mapping, source_text):
    """Expand {item_name: new} into {alias: new} for unambiguous aliases found in the text."""
    alias_to_new = {}
    alias_owner = {}
    for name, new in item_mapping.items():
        for al in _aliases_for(name):
            if len(al) < 3:
                continue
            if not _present(source_text, al):
                continue
            la = al.lower()
            if la in alias_owner and alias_owner[la] != name:
                alias_to_new.pop(al, None)   # ambiguous -> drop
                continue
            alias_owner[la] = name
            alias_to_new[al] = new
    # keep the full item names too, for the items list
    merged = dict(alias_to_new)
    merged.update(item_mapping)
    return merged


# Text layer (activity/motive phrases, synonyms, free quantities)

def _protected_words(mapping):
    """Return the words the text layer must not touch: constraint cues and all object-name words."""
    prot = set(w.lower() for w in TEXT_PROTECT)
    for k, v in mapping.items():
        for w in re.findall(r"[a-z]+", (k + " " + v).lower()):
            prot.add(w)
    return prot


def apply_text_layer(ex, variant_index, mapping):
    """Rewrite listed phrases, words and quantities, picking options by variant index."""
    prot = _protected_words(mapping)
    i = variant_index

    def swap_phrases(text):
        for phrase, alts in {**ACTIVITY_PHRASES, **MOTIVE_PHRASES}.items():
            pat = re.compile(re.escape(phrase), re.IGNORECASE)
            if pat.search(text):
                repl = alts[i % len(alts)]
                text = pat.sub(
                    lambda m, r=repl: (r[:1].upper() + r[1:]) if m.group(0)[:1].isupper() else r,
                    text,
                )
        return text

    def swap_synonyms(text):
        def repl(m):
            w = m.group(0)
            lw = w.lower()
            if lw in prot or lw not in SYNONYM_WORDS:
                return w
            ch = SYNONYM_WORDS[lw][i % len(SYNONYM_WORDS[lw])]
            return ch[:1].upper() + ch[1:] if w[:1].isupper() else ch
        return re.sub(r"[A-Za-z]+", repl, text)

    def swap_quantities(text):
        for pat, alts in QUANTITY_PATTERNS:
            r = alts[i % len(alts)]
            text = re.sub(pat, lambda m, rr=r: rr, text, flags=re.IGNORECASE)
        return text

    for field in ("task", "environment", "solution"):
        if isinstance(ex.get(field), str):
            t = ex[field]
            t = swap_phrases(t)
            t = swap_synonyms(t)
            t = swap_quantities(t)
            ex[field] = t
    return ex


# Variant construction

def _candidate_lists(swap_slots, synonym_pools, exclude_names=None, shuffle=True,
                     group_match=GROUP_MATCH_DEFAULT):
    """Attach replacement candidates to every slot, shuffled or in Config.json order."""
    excl = exclude_names or set()
    for s in swap_slots:
        pool = pool_for(s["category"], synonym_pools, item_name=s["name"], group_match=group_match)
        cands = [c for c in pool
                 if normalize_name(c) != normalize_name(s["name"])
                 and normalize_name(c) not in excl]
        if shuffle:
            random.shuffle(cands)
        s["cands"] = cands


KIND_ORDER = {"OBJECT": 0, "NOISE": 1}


def _doubled_words(text):
    """Return words repeated back to back within one clause ("rod rod")."""
    out = set()
    for segment in re.split(r"[.!?;:,]", (text or "").lower()):
        words = re.findall(r"[a-z]+", segment)
        out.update(words[i] for i in range(len(words) - 1) if words[i] == words[i + 1])
    return out


_MIDPHRASE_CUES = {"sewn-in", "sewn", "built-in", "clip-on", "screw-on", "snap-on",
                   "roll-of", "strip-of", "piece-of", "corner", "edge", "rim", "tip",
                   "handle", "lid", "cap", "loop", "strap", "hook"}


# A noun-phrase word, and where a phrase may end: end of text, punctuation, or a
# function word that starts the next constituent ("... or table surface to hold").
_PHRASE_WORD = r"[a-z0-9][a-z0-9'\-]*"
_PHRASE_END = (r"(?=\s*$|\s*[^\w\s'\-]|\s+(?:or|and|nor|is|are|was|were|that|which|who|"
               r"on|in|to|so|with|for|at|from|into|onto|as|by|of|but|if|while|when|"
               r"until|before|after|near|over|under|against|through|between|without|"
               r"than|then|there|here)\b)")
_REPEATED_PHRASE_PATTERNS = [
    # the same phrase on both sides of "or" / "and": "table surface or table surface"
    ("coordinated", re.compile(r"\b(" + _PHRASE_WORD + r"(?:\s+" + _PHRASE_WORD + r"){0,4})"
                               r"\s+(?:or|and|nor)\s+\1" + _PHRASE_END)),
    # the same phrase on both sides of a comma: "foam roller, foam roller"
    ("listed", re.compile(r"\b(" + _PHRASE_WORD + r"(?:\s+" + _PHRASE_WORD + r"){0,4})"
                          r",\s+\1" + _PHRASE_END)),
    # two identical consecutive multi-word phrases: "yoga mat yoga mat"
    ("consecutive", re.compile(r"\b(" + _PHRASE_WORD + r"(?:\s+" + _PHRASE_WORD + r"){1,4})"
                               r"\s+\1\b")),
]


def _repeated_phrases(text):
    """Return the set of (kind, phrase) repetitions in ``text``."""
    low = " ".join((text or "").lower().split())
    found = set()
    for kind, pat in _REPEATED_PHRASE_PATTERNS:
        for m in pat.finditer(low):
            found.add((kind, m.group(1)))
    return found


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def new_repeated_phrases(before, after):
    """Return the phrase repetitions in ``after`` that are not in ``before``."""
    before_sentences = set(_SENTENCE_SPLIT.split(before or ""))
    found = set()
    for sentence in _SENTENCE_SPLIT.split(after or ""):
        if sentence not in before_sentences:
            found |= _repeated_phrases(sentence)
    if not found:
        return found
    return found - _repeated_phrases(before)


def readability_issue(before, after, mapping):
    """Return None if the variant reads correctly, else doubled_word, severed_phrase or repeated_phrase."""
    if _doubled_words(after) - _doubled_words(before):
        return "doubled_word"
    low = (after or "").lower()
    for new in mapping.values():
        head = re.findall(r"[a-z0-9]+", new.lower())
        if not head:
            continue
        m = re.search(r"([a-z\-]+)\s+" + re.escape(head[-1]) + r"\b", low)
        if m and m.group(1) in _MIDPHRASE_CUES and not re.search(
                r"\b" + re.escape(m.group(1)) + r"\s+" + re.escape(head[-1]) + r"\b", (before or "").lower()):
            return "severed_phrase"
    if new_repeated_phrases(before, after):
        return "repeated_phrase"
    return None


def reads_correctly(before, after, mapping):
    """Return True when ``readability_issue`` finds nothing."""
    return readability_issue(before, after, mapping) is None


def variant_text(ex):
    """Join task, environment, items and solution with periods for the readability check."""
    parts = [ex.get("task", "") or "", ex.get("environment", "") or ""]
    for it in ex.get("items", []) or []:
        parts.append(f"{it.get('name', '')}: {it.get('description', '')}")
    parts.append(to_text(ex.get("solution")))
    return " . ".join(p for p in parts if p)


def swappable_slots(ex, signature_pools, ordered=False, shuffle=True,
                    group_match=GROUP_MATCH_DEFAULT):
    """Return (slots, recipient_name) for one source record; the recipient is never a slot."""
    check_group_match(group_match)
    recipient_item = find_recipient_item(ex)
    recipient_name = clean_recipient_name(recipient_item.get("name", "")) if recipient_item else ""
    slots = []
    for it in ex.get("items", []):
        kind, cat, nm = resolve_slot(it, recipient_name)
        if kind in ("OBJECT", "NOISE") and cat:
            slots.append({"name": nm, "category": cat, "kind": kind})
    _candidate_lists(slots, signature_pools,
                     exclude_names={normalize_name(strip_role_tag(it.get("name", "")))
                                    for it in ex.get("items", [])},
                     shuffle=shuffle, group_match=group_match)
    swap = [s for s in slots if s["cands"]]
    if ordered:
        swap.sort(key=lambda s: KIND_ORDER.get(s["kind"], 3))
        seen, deduped = set(), []
        for s in swap:
            key = normalize_name(s["name"])
            if key in seen:
                continue
            seen.add(key)
            deduped.append(s)
        swap = deduped
    return swap, recipient_name


def apply_mapping(ex, mapping, recipient_name="", solution_mode=SOLUTION_MODE_DEFAULT):
    """Return a copy of ``ex`` with ``mapping`` applied to its text (solution only in rewrite mode)."""
    check_solution_mode(solution_mode)
    rewrite_solution = solution_mode == "rewrite"
    if not rewrite_solution:
        named = [old for old in mapping if name_mentioned(to_text(ex.get("solution")), old)]
        if named:
            raise ValueError(f"solution_mode='exclude': the gold solution names {named}, "
                             f"which are therefore not swappable")
    nv = deepcopy(ex)
    if ENABLE_ALIAS:
        src = " ".join([ex.get("task", "") or "", ex.get("environment", "") or "",
                        to_text(ex.get("solution"))])
        sub_map = build_match_mapping(mapping, src)
    else:
        sub_map = mapping

    nv["task"]        = simultaneous_replace(nv.get("task", ""), sub_map)
    nv["environment"] = simultaneous_replace(nv.get("environment", ""), sub_map)
    if rewrite_solution:
        nv["solution"] = deep_replace(nv.get("solution"), sub_map)
    swap_items(nv.get("items", []), sub_map, nv.get("scenario"), recipient_name)

    # Propagate the recipient's bare head-noun ("the dowel" -> "the <new>").
    rec_new = mapping.get(recipient_name, "")
    if recipient_name and rec_new and normalize_name(rec_new) != normalize_name(recipient_name):
        _hn = lambda t: swap_recipient_headnoun(t, recipient_name, rec_new)
        nv["task"]        = _hn(nv.get("task", ""))
        nv["environment"] = _hn(nv.get("environment", ""))
        if rewrite_solution:
            nv["solution"] = deep_apply(nv.get("solution"), _hn)
        for it in nv.get("items", []):
            it["description"] = _hn(it.get("description", ""))

    # catch plural and hyphen/space forms of swapped names still left in the text
    _res = lambda t: replace_residual_old(t, mapping)
    nv["task"]        = _res(nv.get("task", ""))
    nv["environment"] = _res(nv.get("environment", ""))
    if rewrite_solution:
        nv["solution"] = deep_apply(nv.get("solution"), _res)
    for it in nv.get("items", []):
        it["description"] = _res(it.get("description", ""))

    nv = post_process_example(nv, reference=ex, names=list(sub_map.values()))
    nv["problem"] = build_problem(nv)
    return nv


def make_variants_for_sample(ex, signature_pools, seen_keys, n_variants=N_VARIANTS,
                             solution_mode=SOLUTION_MODE_DEFAULT,
                             group_match=GROUP_MATCH_DEFAULT):
    """Build up to ``n_variants`` variants of ``ex`` and return (rows, metas, cmps, skips)."""
    check_solution_mode(solution_mode)
    swap_slots, recipient_name = swappable_slots(ex, signature_pools, group_match=group_match)
    solution_fixed = []
    if solution_mode == "exclude":
        swap_slots, fixed = partition_by_solution(ex, swap_slots)
        solution_fixed = [s["name"] for s in fixed]
    if not swap_slots:
        return [], [], [], ["no_swappable_slot"]
    recipient_old = recipient_name or ""
    # category of the recipient item (recorded even if it has no candidates)
    recipient_category = next(
        (cat for kind, cat, _ in (resolve_slot(it, recipient_name) for it in ex.get("items", []))
         if kind == "RECIPIENT" and cat),
        None,
    )

    rows, metas, cmps, skips = [], [], [], []

    for i in range(n_variants):
        mapping = {}
        used_by_cat = {}
        for s in swap_slots:
            used = used_by_cat.setdefault(s["category"], set())
            cl = s["cands"]
            pick = None
            for j in range(len(cl)):
                cand = cl[(i + j) % len(cl)]
                if normalize_name(cand) in used:
                    continue
                pick = cand
                break
            if pick is None:
                pick = cl[i % len(cl)]
            used.add(normalize_name(pick))
            mapping[s["name"]] = pick

        # dedup the whole variant (same source + same full mapping)
        key = (ex.get("task_id"),
               tuple(sorted((k.lower(), v.lower()) for k, v in mapping.items())))
        if key in seen_keys:
            skips.append("duplicate_variant")
            continue
        seen_keys.add(key)

        nv = apply_mapping(ex, mapping, recipient_name, solution_mode=solution_mode)
        if ENABLE_TEXT_LAYER:
            nv = apply_text_layer(nv, i, mapping)
            nv = post_process_example(nv, reference=ex, names=list(mapping.values()))
            nv["problem"] = build_problem(nv)

        coherent, reason = is_coherent_substitution(
            nv["task"], " ".join(mapping.values()), ex.get("task", "")
        )
        if not coherent:
            skips.append(f"incoherent:{reason}")
            continue
        issue = readability_issue(variant_text(ex), variant_text(nv), mapping)
        if issue is not None:
            skips.append(f"unreadable:{issue}")
            continue

        sid = f"{ex.get('task_id')}_symbolic_{i}"
        nv["task_id"] = sid

        rows.append({
            "task_id":     sid,
            "scenario":    nv.get("scenario"),
            "task":        nv.get("task"),
            "environment": nv.get("environment"),
            "solution":    nv.get("solution"),
            "problem":     nv.get("problem"),
        })
        metas.append({
            "source_task_id":  ex.get("task_id"),
            "symbolic_task_id": sid,
            "variant_index":   i,
            "recipient_category": recipient_category,
            "recipient":       recipient_old,
            "slots_changed":   {old: new for old, new in mapping.items()},
            "n_slots_changed": len(mapping),
            "solution_fixed":  list(solution_fixed),
        })
        cmps.append({
            "source_task_id":  ex.get("task_id"),
            "symbolic_task_id": sid,
            "recipient":       recipient_old,
            "slots_changed":   {old: new for old, new in mapping.items()},
            "task_before":     ex.get("task"),
            "task_after":      nv.get("task"),
            "solution_before": ex.get("solution"),
            "solution_after":  nv.get("solution"),
        })

    return rows, metas, cmps, skips


def run(rows, out_dir, n_variants=N_VARIANTS, seed=DEFAULT_SEED,
        solution_mode=SOLUTION_MODE_DEFAULT, group_match=GROUP_MATCH_DEFAULT):
    """Write variants for ``rows`` to ``out_dir`` and return the summary dict."""
    import pandas as pd

    check_solution_mode(solution_mode)
    check_group_match(group_match)
    random.seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print_vocabulary_counts()
    signature_pools = build_signature_pools(rows)

    out_rows, metas, cmps = [], [], []
    skip_reasons = Counter()
    slots_changed_hist = Counter()
    variants_per_sample = []
    seen = set()

    for ex in rows:
        s_rows, s_metas, s_cmps, s_skips = make_variants_for_sample(
            ex, signature_pools, seen, n_variants=n_variants, solution_mode=solution_mode,
            group_match=group_match,
        )
        out_rows.extend(s_rows)
        metas.extend(s_metas)
        cmps.extend(s_cmps)
        variants_per_sample.append(len(s_rows))
        for m in s_metas:
            slots_changed_hist[m["n_slots_changed"]] += 1
        for r in s_skips:
            skip_reasons[r] += 1

    df = pd.DataFrame(out_rows)
    # Excel cells must be scalars; JSON-encode any structured field (e.g. solution).
    for col in df.columns:
        df[col] = df[col].map(
            lambda v: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v
        )
    df.to_excel(out_dir / "symbolic_multislot.xlsx", index=False)
    with open(out_dir / "symbolic_multislot.jsonl", "w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "symbolic_multislot_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2, ensure_ascii=False)
    with open(out_dir / "symbolic_multislot_comparison.jsonl", "w", encoding="utf-8") as f:
        for r in cmps:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    producing = sum(1 for v in variants_per_sample if v > 0)
    n_solution_changed = sum(1 for c in cmps if c["solution_after"] != c["solution_before"])
    if solution_mode == "exclude" and n_solution_changed:
        raise RuntimeError(f"solution_mode='exclude' but {n_solution_changed} variants have a "
                           f"solution that differs from the source")
    summary = {
        "solution_mode": solution_mode,
        "group_match": group_match,
        "sources": len(rows),
        "sources_with_variants": producing,
        "variants": len(out_rows),
        "variants_by_slots_changed": dict(sorted(slots_changed_hist.items())),
        "skip_reasons": dict(skip_reasons.most_common()),
        "solution_changed": n_solution_changed,
    }
    print(f"Solution mode            : {solution_mode}")
    print(f"Group match              : {group_match}")
    print(f"Source samples           : {len(rows)}")
    print(f"Samples with >=1 variant : {producing}")
    print(f"Total variants generated : {len(out_rows)}")
    print(f"Solution differs from source : {n_solution_changed}")
    if producing:
        print(f"Avg variants / producing : {len(out_rows)/producing:.2f}")
    print("\nVariants by # slots changed:")
    for n, c in sorted(slots_changed_hist.items()):
        print(f"  {n} slot(s): {c}")
    print("\nSkip reasons:")
    for r, c in skip_reasons.most_common():
        print(f"  {r}: {c}")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=None,
                   help="local .json/.jsonl export of the dataset (default: download "
                        f"{DATASET_NAME} from Hugging Face)")
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    p.add_argument("--n-variants", type=int, default=N_VARIANTS)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--solution-mode", choices=SOLUTION_MODES, default=SOLUTION_MODE_DEFAULT,
                   help="rewrite (default): every slot is swappable and the solution is "
                        "rewritten with the same map; exclude: objects named in the gold "
                        "solution are held fixed and the solution text is left unchanged")
    p.add_argument("--group-match", choices=GROUP_MATCH_MODES, default=GROUP_MATCH_DEFAULT,
                   help="head (default): an item is matched to its synonym "
                        "group by its full name, or by its head noun when the full name is not "
                        "a group member, so the head noun is preserved under the swap; full: "
                        "only an item whose full name is a group member is swappable")
    args = p.parse_args()

    rows = load_source_examples(args.input)
    run(rows, args.out_dir, n_variants=args.n_variants, seed=args.seed,
        solution_mode=args.solution_mode, group_match=args.group_match)


if __name__ == "__main__":
    main()
