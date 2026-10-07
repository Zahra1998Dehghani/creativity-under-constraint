#!/usr/bin/env python3
"""
Build MacGyver variants that rename exactly k distinct objects per problem,
with the gold solution rewritten to match. Writes one macgyver_combos_k{kk}.xlsx
per k, where k = 0 is the unchanged problem.

Usage:
    python make_macgyver_combinations.py \\
        --input-excel data/problem_solution_pair.xlsx \\
        --symbolic-rules-json symbolic_rules.json \\
        --slot-values-json slot_values.json \\
        --output-dir data/combinations_v2 \\
        --num-problems 200 --combos-per-k 10 --k-max 4 --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

from macgyver_symbolic_pipeline import (
    DEFAULT_BAD_PATTERNS,
    PROTECTED_COMPOUNDS,
    ReferentIndex,
    build_referent_index,
    family_key,
    fix_articles,
    load_dataset,
    load_json_dict,
    load_object_aliases,
    looks_bad,
    looks_bad_post_substitution,
    make_phrase_pattern,
    referent_key,
    same_referent,
    sorted_rules,
    validate_object_aliases,
)

CONTAINER_PREFIXES = (
    "bottle of ", "cup of ", "bag of ", "box of ",
    "roll of ", "pair of ", "jar of ", "can of ",
)

# Alias groups such as "car" / "vehicle", used when --object-aliases-json is not given
DEFAULT_OBJECT_ALIASES_JSON = Path(__file__).resolve().parent / "object_aliases.json"

# Attempt budget per (problem, k) is max(--max-attempts, combos_per_k * this factor)
DEFAULT_ATTEMPTS_PER_COMBO = 8

# Rejection reasons, in the order they are tested; each run reports a count per reason
REJECT_NO_FILL = "fill: no admissible value for a chosen object"
REJECT_PROBLEM_TEXT = "problem: degenerate text (looks_bad)"
REJECT_PROBLEM_PATTERN = "problem: leftover symbol / bad pattern"
REJECT_PROBLEM_UNCHANGED = "problem: identical to the original"
REJECT_PROBLEM_DUPLICATE = "problem: duplicate of an earlier variant"
REJECT_SOLUTION_TEXT = "solution: degenerate text (looks_bad)"
REJECT_SOLUTION_PATTERN = "solution: leftover symbol / bad pattern"
REJECTION_REASONS = (
    REJECT_NO_FILL,
    REJECT_PROBLEM_TEXT,
    REJECT_PROBLEM_PATTERN,
    REJECT_PROBLEM_UNCHANGED,
    REJECT_PROBLEM_DUPLICATE,
    REJECT_SOLUTION_TEXT,
    REJECT_SOLUTION_PATTERN,
)


def text_is_degenerate(text: str, bad_patterns: Iterable[str] = DEFAULT_BAD_PATTERNS) -> Optional[str]:
    """Return the degenerate-text check that text fails, or None if it passes."""
    if looks_bad(text):
        return "text"
    if looks_bad_post_substitution(text, bad_patterns):
        return "pattern"
    return None


# Site detection
def _protected_spans(text: str) -> List[Tuple[int, int]]:
    spans: List[Tuple[int, int]] = []
    for compound in PROTECTED_COMPOUNDS:
        for m in make_phrase_pattern(compound).finditer(text):
            spans.append((m.start(), m.end()))
    return spans


def _all_matches(text: str, rules: List[Tuple[str, str]]) -> List[Dict[str, Any]]:
    protected = _protected_spans(text)
    out: List[Dict[str, Any]] = []
    for original, symbolic in rules:
        for m in make_phrase_pattern(original).finditer(text):
            s, e = m.start(), m.end()
            # skip matches inside a protected compound ("pool" in "pool noodles")
            if any(not (e <= ps or s >= pe) for ps, pe in protected):
                continue
            out.append(
                {
                    "start": s,
                    "end": e,
                    "symbolic": symbolic,
                    "rule_original": original,
                    "length": e - s,
                }
            )
    return out


def _maximal_non_overlapping(matches: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    matches = sorted(matches, key=lambda x: (-x["length"], x["start"]))
    chosen: List[Dict[str, Any]] = []
    occupied: List[Tuple[int, int]] = []
    for m in matches:
        s, e = m["start"], m["end"]
        if any(not (e <= us or s >= ue) for us, ue in occupied):
            continue
        chosen.append(m)
        occupied.append((s, e))
    return chosen


# Group sites into objects
def changeable_objects(
    text: str,
    rules: List[Tuple[str, str]],
    slot_values: Dict[str, List[str]],
    referents: Optional[ReferentIndex] = None,
) -> List[Dict[str, Any]]:
    """Group the problem's replacement sites into distinct objects, one entry per object.

    Phrases that only share a symbol ("ruler" / "tape measure") stay separate objects.
    """
    sites = _maximal_non_overlapping(_all_matches(text, rules))
    sites = [s for s in sites if slot_values.get(s["symbolic"])]
    sites.sort(key=lambda s: s["start"])

    objects: List[Dict[str, Any]] = []
    for site in sites:
        sym = site["symbolic"]
        fam = family_key(sym)
        orig = site["rule_original"].lower()

        target: Optional[Dict[str, Any]] = None
        for obj in objects:
            if fam != obj["family"]:
                continue
            if fam != sym or fam != obj["symbols"][0] or len(set(obj["symbols"])) > 1:
                # Symbols of one slot family (DRINK_B, DRINK_STAIN_B, ...) name the same object
                target = obj
                break
            # Same symbol: one object only if the phrases are spelling variants,
            # aliases, or one contains the other ("wine" / "red wine")
            if any(
                same_referent(orig, o, referents) or orig in o or o in orig
                for o in obj["originals"]
            ):
                target = obj
                break

        if target is None:
            target = {
                "family": fam,
                "symbols": [],
                "originals": [],
                "sites": [],
            }
            objects.append(target)

        target["symbols"].append(sym)
        target["originals"].append(orig)
        target["sites"].append(site)

    for obj in objects:
        # Label the object by its longest phrase
        obj["label"] = max(set(obj["originals"]), key=len)
    return objects


# Object fills
def pick_object_fills(
    obj: Dict[str, Any],
    slot_values: Dict[str, List[str]],
    rng: random.Random,
    forbidden: Optional[set] = None,
    referents: Optional[ReferentIndex] = None,
) -> Optional[Dict[str, str]]:
    """Return {symbol: fill} for the object from one shared index, or None if no fill is admissible.

    A fill must differ from the object's own phrases and from every phrase in forbidden.
    """
    symbols = list(dict.fromkeys(obj["symbols"]))
    n = min(len(slot_values[s]) for s in symbols)
    if n == 0:
        return None

    indices = list(range(n))
    rng.shuffle(indices)
    blocked = {referent_key(p, referents) for p in obj["originals"]}
    blocked |= {referent_key(p, referents) for p in (forbidden or ())}

    for idx in indices:
        fills = {s: slot_values[s][idx] for s in symbols}
        if any(referent_key(f, referents) in blocked for f in fills.values()):
            continue
        return fills
    return None


def make_variant_text(
    text: str,
    chosen: List[Tuple[Dict[str, Any], Dict[str, str]]],
) -> str:
    """Replace every site of every chosen object with its symbol's fill."""
    site_fills: List[Tuple[Dict[str, Any], str]] = []
    for obj, fills in chosen:
        for site in obj["sites"]:
            site_fills.append((site, fills[site["symbolic"]]))
    site_fills.sort(key=lambda c: c[0]["start"])

    pieces: List[str] = []
    last = 0
    for site, fill in site_fills:
        pieces.append(text[last:site["start"]])
        pieces.append(fill)
        last = site["end"]
    pieces.append(text[last:])
    return fix_articles("".join(pieces)).strip()


# Solution rewriting
def rewrite_solution(
    solution: str,
    chosen: List[Tuple[Dict[str, Any], Dict[str, str]]],
    phrases_by_symbol: Dict[str, List[str]],
    all_objects: List[Dict[str, Any]],
) -> str:
    """Rewrite the gold solution with the fills of the chosen objects, leaving other objects' phrases as they are."""
    # A symbol is ambiguous if two different objects in this problem use it
    symbol_owner_count: Dict[str, int] = {}
    for obj in all_objects:
        for s in set(obj["symbols"]):
            symbol_owner_count[s] = symbol_owner_count.get(s, 0) + 1

    rewrites: List[Tuple[str, Optional[str]]] = []
    for obj, fills in chosen:
        for site in obj["sites"]:
            sym = site["symbolic"]
            fill = fills[sym]
            rewrites.append((site["rule_original"], fill))
            if symbol_owner_count.get(sym, 0) == 1:
                # Unambiguous symbol: also rewrite its other phrases ("hairdryer" / "hair dryer")
                for phrase in phrases_by_symbol.get(sym, []):
                    rewrites.append((phrase, fill))

    # "bottle of mineral water" also rewrites a bare "mineral water" when phrase and fill share the prefix
    derived: List[Tuple[str, Optional[str]]] = []
    for phrase, fill in rewrites:
        for prefix in CONTAINER_PREFIXES:
            if phrase.lower().startswith(prefix) and fill.lower().startswith(prefix):
                derived.append((phrase[len(prefix):], fill[len(prefix):]))
    rewrites.extend(derived)

    # Kept phrases get fill None so the longest match protects them: "pool" inside
    # a kept "pool noodles" is not renamed
    chosen_ids = {id(obj) for obj, _ in chosen}
    kept: List[str] = [
        site["rule_original"]
        for obj in all_objects if id(obj) not in chosen_ids
        for site in obj["sites"]
    ]
    kept.extend(PROTECTED_COMPOUNDS)
    rewrites.extend((phrase, None) for phrase in kept)

    # Dedupe, longest first; for a repeated phrase the first entry (the renaming) wins
    seen = set()
    replacement_map: Dict[str, Optional[str]] = {}
    ordered_phrases: List[str] = []
    for phrase, fill in sorted(rewrites, key=lambda kv: -len(kv[0])):
        key = phrase.lower()
        if key in seen:
            continue
        seen.add(key)
        replacement_map[key] = fill
        ordered_phrases.append(phrase)

    if not any(fill is not None for fill in replacement_map.values()):
        return solution

    # One pass, so an inserted fill is never matched again by a later phrase
    combined = re.compile(
        r"(?<![A-Za-z0-9'])(?:"
        + "|".join(re.escape(p) for p in ordered_phrases)
        + r")(?![A-Za-z0-9'])",
        re.IGNORECASE,
    )

    def _replace(m: re.Match) -> str:
        fill = replacement_map[m.group(0).lower()]
        return m.group(0) if fill is None else fill

    solution = combined.sub(_replace, solution)
    return fix_articles(solution).strip()


# Combination generation
def generate_combinations(
    problem: str,
    solution: str,
    objects: List[Dict[str, Any]],
    k: int,
    rng: random.Random,
    slot_values: Dict[str, List[str]],
    phrases_by_symbol: Dict[str, List[str]],
    n_combos: int,
    max_attempts: int,
    attempts_per_combo: int = DEFAULT_ATTEMPTS_PER_COMBO,
    counters: Optional[Counter] = None,
    referents: Optional[ReferentIndex] = None,
):
    """Draw up to n_combos new variants that each rename exactly k objects; tally rejections in counters."""
    if counters is None:
        counters = Counter()
    n = len(objects)
    seen = set()
    out = []
    attempts = 0
    cap = max(max_attempts, n_combos * attempts_per_combo)

    # Fills must not name any object already in the problem
    all_originals = {o for obj in objects for o in obj["originals"]}

    while len(out) < n_combos and attempts < cap:
        attempts += 1
        idxs = rng.sample(range(n), k)

        chosen: List[Tuple[Dict[str, Any], Dict[str, str]]] = []
        # Each changed object in a variant gets a distinct fill
        taken: set = set()
        ok = True
        for i in idxs:
            fills = pick_object_fills(
                objects[i], slot_values, rng, all_originals | taken, referents
            )
            if fills is None:
                ok = False
                break
            chosen.append((objects[i], fills))
            taken.update(fills.values())
        if not ok:
            counters[REJECT_NO_FILL] += 1
            continue

        text = make_variant_text(problem, chosen)

        failed = text_is_degenerate(text)
        if failed == "text":
            counters[REJECT_PROBLEM_TEXT] += 1
            continue
        if failed == "pattern":
            counters[REJECT_PROBLEM_PATTERN] += 1
            continue
        if text.strip() == problem.strip():
            counters[REJECT_PROBLEM_UNCHANGED] += 1
            continue
        if text in seen:
            counters[REJECT_PROBLEM_DUPLICATE] += 1
            continue

        sol_variant = rewrite_solution(solution, chosen, phrases_by_symbol, objects)

        # The rewritten solution must pass the same checks as the problem
        failed = text_is_degenerate(sol_variant)
        if failed == "text":
            counters[REJECT_SOLUTION_TEXT] += 1
            continue
        if failed == "pattern":
            counters[REJECT_SOLUTION_PATTERN] += 1
            continue

        seen.add(text)
        out.append((chosen, text, sol_variant))

    return out


def make_row(base_id, k, combo_idx, row, n_objects, variant_text, sol_variant,
             labels, tos):
    return {
        "uid": f"{base_id}-k{k:02d}-c{combo_idx:02d}",
        "base_ID": base_id,
        "k": k,
        "combo_index": combo_idx,
        "n_available_objects": n_objects,
        "Problem": str(row["Problem"]),
        "Problem_variant": variant_text,
        "Solution": row["Solution"],
        "Solution_variant": sol_variant,
        "Solvable?": row.get("Solvable?", ""),
        "Unconventional?": row.get("Unconventional?", ""),
        "changed_objects": labels,
        "changed_to": tos,
    }


# Default study design
DEFAULT_NUM_PROBLEMS = 200
DEFAULT_COMBOS_PER_K = 10
DEFAULT_K_MAX = 4
DEFAULT_SEED = 42


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--input-excel", required=True, type=Path)
    p.add_argument("--symbolic-rules-json", required=True, type=Path)
    p.add_argument("--slot-values-json", required=True, type=Path)
    p.add_argument("--object-aliases-json", type=Path, default=DEFAULT_OBJECT_ALIASES_JSON,
                   help="Same-referent alias groups (phrases that name one object "
                        "within a problem, e.g. car / vehicle); default: "
                        "object_aliases.json next to this script.")
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--num-problems", type=int, default=DEFAULT_NUM_PROBLEMS,
                   help="Problems to sample from the eligible pool (0 = all; "
                        f"default {DEFAULT_NUM_PROBLEMS}).")
    p.add_argument("--combos-per-k", type=int, default=DEFAULT_COMBOS_PER_K,
                   help=f"Variants per problem and change level k (default {DEFAULT_COMBOS_PER_K}).")
    p.add_argument("--max-attempts", type=int, default=60,
                   help="Lower bound on candidate variants tried per problem and k.")
    p.add_argument("--attempts-per-combo", type=int, default=DEFAULT_ATTEMPTS_PER_COMBO,
                   help="Candidates tried per requested variant; the budget per "
                        "problem and k is max(--max-attempts, --combos-per-k * this).")
    p.add_argument("--k-max", type=int, default=DEFAULT_K_MAX,
                   help="Highest change level k. A problem is eligible only if it "
                        "has at least this many changeable objects, so every "
                        "sampled problem has variants at every k = 1..k_max "
                        f"(0 = up to each problem's number of objects; default {DEFAULT_K_MAX}).")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--solvable-value", default="Yes")
    p.add_argument("--unconventional-value", default="unconventional")
    return p


def main() -> None:
    args = build_parser().parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    symbolic_rules = load_json_dict(args.symbolic_rules_json)
    slot_values = load_json_dict(args.slot_values_json)
    rules = sorted_rules(symbolic_rules)
    alias_groups = load_object_aliases(args.object_aliases_json)
    alias_problems = validate_object_aliases(alias_groups, symbolic_rules)
    if alias_problems:
        raise ValueError(
            f"{args.object_aliases_json}: " + "; ".join(alias_problems)
        )
    referents = build_referent_index(alias_groups)
    print(f"Rules ({args.symbolic_rules_json.name}): {len(symbolic_rules)} phrases -> "
          f"{len(set(symbolic_rules.values()))} symbols")
    print(f"Slot values ({args.slot_values_json.name}): {len(slot_values)} symbols, "
          f"{sum(len(v) for v in slot_values.values())} fills")

    phrases_by_symbol: Dict[str, List[str]] = {}
    for phrase, symbol in symbolic_rules.items():
        phrases_by_symbol.setdefault(symbol, []).append(phrase)

    df = load_dataset(args.input_excel)
    df = df[df["Solvable?"].astype(str).str.strip() == args.solvable_value]
    if "Unconventional?" in df.columns:
        df = df[
            df["Unconventional?"].astype(str).str.strip() == args.unconventional_value
        ]
    df = df.copy()

    # Eligible problems have enough objects for k_max and an original problem
    # and solution that pass the variant checks
    min_objects = max(args.k_max, 1)
    pool = []
    n_too_few_objects = 0
    n_original_fails_checks = 0
    for _, row in df.iterrows():
        problem, solution = str(row["Problem"]), str(row["Solution"])
        objects = changeable_objects(problem, rules, slot_values, referents)
        if len(objects) < min_objects:
            n_too_few_objects += 1
            continue
        if text_is_degenerate(problem) or text_is_degenerate(solution):
            n_original_fails_checks += 1
            continue
        pool.append((row, objects))

    if not pool:
        raise SystemExit("No eligible problems; lower --k-max or check the rule files.")
    rng = random.Random(args.seed)
    if args.num_problems and args.num_problems < len(pool):
        sampled = rng.sample(pool, args.num_problems)
    else:
        sampled = pool
        if args.num_problems > len(pool):
            print(f"--num-problems {args.num_problems} exceeds the eligible pool; "
                  f"all {len(pool)} eligible problems are used")

    max_objects = max(len(o) for _, o in sampled)
    k_top = min(args.k_max, max_objects) if args.k_max else max_objects
    counters: Counter = Counter()

    print(f"Same-referent alias groups ({args.object_aliases_json.name}): {len(alias_groups)}")
    print(f"Candidate problems ({args.solvable_value} / {args.unconventional_value}): {len(df)}")
    print(f"  fewer than {min_objects} swappable objects: {n_too_few_objects}")
    print(f"  original problem or solution fails the text checks: {n_original_fails_checks}")
    print(f"Eligible problems (>= {min_objects} swappable objects, clean original): {len(pool)}")
    print(f"Sampled problems: {len(sampled)}  |  max swappable objects: {max_objects}")
    print(f"{'k':>3} {'problems':>9} {'rows':>7}  file")

    for k in range(0, k_top + 1):
        rows: List[Dict[str, Any]] = []
        n_problems_at_k = 0

        for row, objects in sampled:
            base_id = str(row["ID"])
            n = len(objects)

            if k == 0:
                rows.append(
                    make_row(base_id, 0, 1, row, n, str(row["Problem"]),
                             str(row["Solution"]), "", "")
                )
                n_problems_at_k += 1
                continue

            if n < k:
                continue

            combos = generate_combinations(
                str(row["Problem"]), str(row["Solution"]), objects, k, rng,
                slot_values, phrases_by_symbol,
                args.combos_per_k, args.max_attempts,
                attempts_per_combo=args.attempts_per_combo,
                counters=counters,
                referents=referents,
            )
            if not combos:
                continue
            n_problems_at_k += 1
            for ci, (chosen, text, sol_variant) in enumerate(combos, start=1):
                labels = "; ".join(obj["label"] for obj, _ in chosen)
                tos = "; ".join(
                    " / ".join(dict.fromkeys(fills.values()))
                    for _, fills in chosen
                )
                rows.append(
                    make_row(base_id, k, ci, row, n, text, sol_variant, labels, tos)
                )

        if not rows:
            print(f"{k:>3} {0:>9} {0:>7}  (none)")
            continue

        out_path = args.output_dir / f"macgyver_combos_k{k:02d}.xlsx"
        pd.DataFrame(rows).to_excel(out_path, index=False)
        print(f"{k:>3} {n_problems_at_k:>9} {len(rows):>7}  {out_path.name}")

    print("\nCandidate variants rejected, by check:")
    for reason in REJECTION_REASONS:
        print(f"  {counters[reason]:>6}  {reason}")
    print(f"  {sum(counters[r] for r in REJECTION_REASONS):>6}  total")

    print(
        "\nDone. k counts distinct OBJECTS changed; every occurrence of a "
        "changed object is renamed consistently, and Solution_variant is the "
        "consistency-rewritten gold solution."
    )


if __name__ == "__main__":
    main()