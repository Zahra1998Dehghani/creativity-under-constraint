#!/usr/bin/env python3
"""
Turn MacGyver problems into symbolic templates (object phrases -> symbols such
as GARDEN_HOSE_A), then fill the symbols with other objects to make lexical
variants, rewriting the gold solution to match.

Usage:
    python macgyver_symbolic_pipeline.py \\
        --input-excel data/problem_solution_pair.xlsx \\
        --output-dir out_v2 \\
        --symbolic-rules-json symbolic_rules.json \\
        --slot-values-json slot_values.json \\
        --num-variants 1
"""

from __future__ import annotations

import argparse
import json
import random
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import pandas as pd

TEMP_PREFIX = "__SYMSTART__"
TEMP_SUFFIX = "__SYMEND__"

# Compounds that contain a rule phrase but must not be replaced ("pool" in "pool noodles")
PROTECTED_COMPOUNDS = [
    "pool noodles",
    "pool noodle",
    "coffee beans",
    "coffee filter",  # has its own rule; blocks the inner "coffee" and "filter" rules
    "coffee table",
    "key card holder",
]

# Slots with parallel value lists, filled with the same index within a problem so
# "spilled cherry juice" is not followed by "clean the grape juice stain"
SLOT_FAMILIES: List[List[str]] = [
    ["DRINK_B", "DRINK_STAIN_B", "SPILLED_DRINK_B", "CHILL_DRINK_B"],
]


def stable_hash(text: str) -> int:
    """Return a hash that is stable across processes, unlike the salted built-in hash()."""
    return zlib.crc32(text.encode("utf-8"))


# Leading unit words: "pair of scissors" and "scissors" are the same object
PHRASE_PREFIXES = ("pair of ", "set of ", "piece of ")

# Simple plurals: "-es" after a sibilant, else "-s"; words ending in "-ss", "-us", "-is" are singular
_PLURAL_ES = re.compile(r"(?:x|z|ch|sh)es$")
_SINGULAR_S = re.compile(r"(?:ss|us|is)$")


def normalise_phrase(phrase: str) -> str:
    """Return a comparison key that ignores case, spacing, hyphens, simple plurals and a leading unit word.

    "paper clip", "paperclip" and "paper clips" share one key.
    """
    key = phrase.strip().lower()
    for prefix in PHRASE_PREFIXES:
        if key.startswith(prefix):
            key = key[len(prefix):]
            break
    key = re.sub(r"[\s\-]+", "", key)
    if _PLURAL_ES.search(key):
        key = key[:-2]
    elif key.endswith("s") and not _SINGULAR_S.search(key):
        key = key[:-1]
    return key


def same_object_phrase(a: str, b: str) -> bool:
    """Return True if the two phrases have the same normalise_phrase key."""
    return normalise_phrase(a) == normalise_phrase(b)


# Alias groups in object_aliases.json list phrases that name one object ("car" / "vehicle").
# Membership is by whole phrase, so "car jack" is not in the "car" group.
ALIAS_GROUPS_KEY = "same_referent"
ReferentIndex = Dict[str, str]


def load_object_aliases(path: Path) -> List[List[str]]:
    """Read the alias groups (lists of phrases) stored under ALIAS_GROUPS_KEY in a JSON file."""
    data = load_json_dict(path)
    groups = data.get(ALIAS_GROUPS_KEY, [])
    if not isinstance(groups, list) or not all(
        isinstance(g, list) and all(isinstance(p, str) for p in g) for g in groups
    ):
        raise ValueError(
            f"{path}: '{ALIAS_GROUPS_KEY}' must be a list of lists of phrases"
        )
    return [list(g) for g in groups]


def build_referent_index(groups: Iterable[Iterable[str]]) -> ReferentIndex:
    """Map each alias's normalised key to the key of its group's first member."""
    index: ReferentIndex = {}
    for group in groups:
        members = [normalise_phrase(p) for p in group]
        if not members:
            continue
        head = index.get(members[0], members[0])
        for key in members:
            index.setdefault(key, head)
    return index


def referent_key(phrase: str, referents: Optional[ReferentIndex] = None) -> str:
    """Return the alias-group key of a phrase, or its normalise_phrase key if it is not an alias."""
    key = normalise_phrase(phrase)
    if referents:
        return referents.get(key, key)
    return key


def same_referent(a: str, b: str, referents: Optional[ReferentIndex] = None) -> bool:
    """Return True if the phrases are spelling variants or aliases of one object."""
    return referent_key(a, referents) == referent_key(b, referents)


def validate_object_aliases(
    groups: Iterable[Iterable[str]],
    symbolic_rules: Dict[str, str],
) -> List[str]:
    """Return one message per alias group whose rule phrases map to more than one symbol."""
    by_key: Dict[str, set] = {}
    for phrase, symbol in symbolic_rules.items():
        by_key.setdefault(normalise_phrase(phrase), set()).add(symbol)
    problems: List[str] = []
    for group in groups:
        symbols = set()
        for phrase in group:
            symbols |= by_key.get(normalise_phrase(phrase), set())
        if len(symbols) > 1:
            problems.append(
                f"alias group {list(group)} spans symbols {sorted(symbols)}"
            )
    return problems


def family_key(slot: str) -> str:
    """Return a shared key for slots in the same family, else the slot itself."""
    for family in SLOT_FAMILIES:
        if slot in family:
            return family[0]
    return slot

DEFAULT_BAD_PATTERNS = [
    "METAL_CONTAINER_C't",
    "How METAL_CONTAINER_C",
    "SURFACE_D lamp",
    "WEARABLE_OBJECT_A horn",
    "LOCATION_C service",
    "coconut LIQUID_A",
    "selfie RIGID_SUPPORT_A",
    "OPENING_GENERIC_TOOL_A_A",
    "SCRUBBING_GENERIC_TOOL_A_A",
    "HEATING_GENERIC_TOOL_A_A",
    "CONTAINER_CONTAINER_CUP_C_A",
    "CONTAINER_CONTAINER_BUCKET_C_A",
    "HOLLOW_HOLLOW_CONTAINER_A_A",
    "PLANT_A_CUTTING_A",
    TEMP_PREFIX,
    TEMP_SUFFIX,
]


@dataclass(frozen=True)
class PipelineConfig:
    input_excel: Path
    output_dir: Path
    symbolic_rules_json: Path
    slot_values_json: Path
    seed: int = 42
    num_variants: int = 5
    max_attempts: int = 5
    replacement_threshold: int = 0
    solvable_value: str = "Yes"


def load_json_dict(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing JSON config: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    df = pd.read_excel(path)
    required = {"ID", "Problem", "Solution", "Solvable?"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Input dataset is missing required columns: {sorted(missing)}")
    return df


def dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "rows": int(len(df)),
        "columns": list(df.columns),
        "missing_required": df[["ID", "Problem", "Solution", "Solvable?"]].isna().sum().to_dict(),
        "solvable_counts": df["Solvable?"].value_counts(dropna=False).to_dict(),
    }
    for optional_col in ["Unconventional?", "Label"]:
        if optional_col in df.columns:
            summary[f"{optional_col}_counts"] = df[optional_col].value_counts(dropna=False).to_dict()
    return summary


def protect_symbol(symbol: str) -> str:
    return f"{TEMP_PREFIX}{symbol}{TEMP_SUFFIX}"


def unprotect_symbols(text: str) -> str:
    return text.replace(TEMP_PREFIX, "").replace(TEMP_SUFFIX, "")


def make_phrase_pattern(phrase: str) -> re.Pattern[str]:
    return re.compile(
        r"(?<![A-Za-z0-9'])" + re.escape(phrase) + r"(?![A-Za-z0-9'])",
        re.IGNORECASE,
    )


def sorted_rules(symbolic_rules: Dict[str, str]) -> List[Tuple[str, str]]:
    return sorted(symbolic_rules.items(), key=lambda item: len(item[0]), reverse=True)


def apply_one_symbolic_replacement(
    text: str,
    rules: List[Tuple[str, str]],
    rng: random.Random,
) -> Tuple[str, Optional[str], Optional[str]]:
    matches: List[Tuple[str, str]] = []

    for original, symbolic in rules:
        if make_phrase_pattern(original).search(text):
            matches.append((original, symbolic))

    if not matches:
        return text, None, None

    # Pick at random among the matches tied for the longest phrase
    max_len = max(len(orig) for orig, _ in matches)
    longest_matches = [(orig, sym) for orig, sym in matches if len(orig) == max_len]
    original, symbolic = rng.choice(longest_matches)

    replaced = make_phrase_pattern(original).sub(
        protect_symbol(symbolic),
        text,
        count=1,
    )
    return unprotect_symbols(replaced), original, symbolic


def apply_all_symbolic_replacements(
    text: str,
    rules: List[Tuple[str, str]],
) -> Tuple[str, Optional[str], Optional[str], int]:
    """Replace rule phrases with symbols using the longest non-overlapping matches."""

    matches = []

    # Mask protected compounds so inner rule phrases cannot match.
    masked = text
    mask_map: Dict[str, str] = {}
    for i, compound in enumerate(PROTECTED_COMPOUNDS):
        token = f"\x00PROT{i}\x00"
        new_masked = make_phrase_pattern(compound).sub(token, masked)
        if new_masked != masked:
            mask_map[token] = compound
            masked = new_masked
    text = masked

    # Match on the original text only
    for original, symbolic in rules:
        pattern = make_phrase_pattern(original)

        for match in pattern.finditer(text):
            matches.append(
                {
                    "start": match.start(),
                    "end": match.end(),
                    "matched_text": match.group(0),
                    "rule_original": original,
                    "symbolic": symbolic,
                    "length": match.end() - match.start(),
                }
            )

    if not matches:
        for token, compound in mask_map.items():
            text = text.replace(token, compound)
        return text, None, None, 0

    matches.sort(
        key=lambda m: (
            -m["length"],
            m["start"],
        )
    )

    selected = []
    occupied_spans = []

    for match in matches:
        start = match["start"]
        end = match["end"]

        overlaps = any(
            not (end <= used_start or start >= used_end)
            for used_start, used_end in occupied_spans
        )

        if overlaps:
            continue

        selected.append(match)
        occupied_spans.append((start, end))

    selected.sort(key=lambda m: m["start"])

    pieces = []
    last = 0
    replaced_originals = []
    replaced_symbols = []

    # Two different phrases with one symbol ("ruler", "tape measure") get indexed
    # placeholders (MEASURING_TOOL_A__V1) so they stay separate objects
    distinct_by_symbol: Dict[str, Dict[str, int]] = {}

    for match in selected:
        start = match["start"]
        end = match["end"]

        symbol = match["symbolic"]
        original_norm = match["rule_original"].lower()
        seen = distinct_by_symbol.setdefault(symbol, {})
        if original_norm not in seen:
            # A phrase that contains the other ("wine" / "red wine") is the same object
            same_referent = next(
                (
                    idx
                    for prev, idx in seen.items()
                    if original_norm in prev or prev in original_norm
                ),
                None,
            )
            seen[original_norm] = (
                same_referent if same_referent is not None else len(set(seen.values()))
            )
        variant_index = seen[original_norm]
        placeholder = symbol if variant_index == 0 else f"{symbol}__V{variant_index}"

        pieces.append(text[last:start])
        pieces.append(protect_symbol(placeholder))
        last = end

        replaced_originals.append(match["rule_original"])
        replaced_symbols.append(placeholder)

    pieces.append(text[last:])

    new_text = unprotect_symbols("".join(pieces))
    for token, compound in mask_map.items():
        new_text = new_text.replace(token, compound)

    return (
        new_text,
        "; ".join(replaced_originals),
        "; ".join(replaced_symbols),
        len(selected),
    )


def build_symbolic_datasets(
    df: pd.DataFrame,
    symbolic_rules: Dict[str, str],
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rules = sorted_rules(symbolic_rules)
    rng = random.Random(seed)

    df_one = df.copy()
    one_results = df_one["Problem"].fillna("").astype(str).apply(
        lambda text: apply_one_symbolic_replacement(text, rules, rng)
    )

    df_one["Problem_symbolic_one"] = one_results.apply(lambda x: x[0])
    df_one["symbolic_original_one"] = one_results.apply(lambda x: x[1])
    df_one["symbolic_replacement_one"] = one_results.apply(lambda x: x[2])
    df_one["symbolic_changed_one"] = df_one["symbolic_original_one"].notna()

    df_all = df.copy()
    all_results = df_all["Problem"].fillna("").astype(str).apply(
        lambda text: apply_all_symbolic_replacements(text, rules)
    )

    df_all["Problem_symbolic_all"] = all_results.apply(lambda x: x[0])
    df_all["symbolic_original_all"] = all_results.apply(lambda x: x[1])
    df_all["symbolic_replacement_all"] = all_results.apply(lambda x: x[2])
    df_all["num_replacements_all"] = all_results.apply(lambda x: x[3])
    df_all["symbolic_changed_all"] = df_all["symbolic_original_all"].notna()

    return df_one, df_all


def build_placeholder_pattern(slot_values: Dict[str, List[str]]) -> re.Pattern[str]:
    if not slot_values:
        raise ValueError("slot_values cannot be empty")

    # Also match indexed placeholders such as SYMBOL__V1
    return re.compile(
        r"\b(?:"
        + "|".join(map(re.escape, sorted(slot_values, key=len, reverse=True)))
        + r")(?:__V\d+)?\b"
    )


def fix_articles(text: str) -> str:
    text = re.sub(r"\ba ([aeiouAEIOU])", r"an \1", text)
    text = re.sub(r"\ban ([b-df-hj-np-tv-zB-DF-HJ-NP-TV-Z])", r"a \1", text)
    return text


_MATERIAL_ANY = r"(?:metal|metallic|steel|iron|aluminum|aluminium|wooden|plastic|rubber|cardboard|ceramic|glass|paper|nylon|cotton|fabric)"
_MATERIAL_NONMETAL = r"(?:wooden|plastic|rubber|cardboard|ceramic|glass|paper|nylon|cotton|fabric)"
_SHAPE = r"(?:bar\s+|sheet\s+|panel\s+|strip\s+|rod\s+|piece\s+)?"
# Two conflicting material words in a row ("metal wooden ruler", "plastic metal hanger").
# "paper" and "fabric" are allowed second because of compounds like "metal paper clip".
MATERIAL_CONFLICT_PATTERN = (
    r"\b(" + _MATERIAL_ANY + r")\s+" + _SHAPE + r"(?!\1\b)(?:"
    + _MATERIAL_NONMETAL.replace("paper|", "").replace("|fabric", "") + r")\b"
    r"|\b" + _MATERIAL_NONMETAL + r"\s+" + _SHAPE + r"(?:metal|metallic|steel)\b"
    r"|\bmetallic\s+metal\b"
    r"|\b(?:steel|metal)\s+bar\s+paper\b"
)


def looks_bad(text: str) -> bool:
    bad_patterns = [
        r"\b(\w+)\s+\1\b",
        r"\bwith piece of\b",
        r"\ba a\b",
        r"\ban an\b",
        r"\ba an\b",
        r"\ban a\b",
        r"\bthe the\b",
        r"\bof of\b",
        r"\bin in\b",
        r"\bto to\b",

        # odd phrases left by slot filling
        r"\bglass piece\b",
        r"\bvery battery\b",
        r"\broll of sheet of paper\b",
        r"\btoy elastic band ball\b",
        r"\ba coffee beans\b",
        r"\broll of piece of paper\b",
        r"\bgarden room door\b",
        r"\broom door\b",
        r"\bvery spare battery\b",
        r"\ba socks\b",
        r"\bcardbox\b",
        r"\babsorbant\b",

        # context-mismatch patterns
        r"\bselfie\s+\w+\s+stick\b",
        r"\bcoconut\s+\w+\s+water\b",

        # contradictory materials ("metal wooden ruler")
        MATERIAL_CONFLICT_PATTERN,
    ]

    return any(
        re.search(pattern, text, re.IGNORECASE)
        for pattern in bad_patterns
    )


def looks_bad_post_substitution(text: str, bad_patterns: Iterable[str]) -> bool:
    """Return True if the filled variant text matches any bad pattern."""
    for pattern in bad_patterns:
        if re.search(re.escape(pattern), text, re.IGNORECASE):
            return True
    return False


def create_variants(
    df: pd.DataFrame,
    slot_values: Dict[str, List[str]],
    template_column: str = "Problem_symbolic_all",
    num_variants: int = 3,
    max_attempts: int = 5,
    bad_patterns: Optional[Iterable[str]] = None,
    symbolic_rules: Optional[Dict[str, str]] = None,
) -> Tuple[pd.DataFrame, int]:
    # All rule phrases per symbol, so the solution rewrite also catches spelling variants
    phrases_by_symbol: Dict[str, List[str]] = {}
    if symbolic_rules:
        for phrase, symbol in symbolic_rules.items():
            phrases_by_symbol.setdefault(symbol, []).append(phrase)
    if template_column not in df.columns:
        raise ValueError(f"Template column not found: {template_column}")

    pattern = build_placeholder_pattern(slot_values)
    variant_rows: List[Dict[str, Any]] = []
    bad_variant_count = 0

    for _, row in df.iterrows():
        template = str(row[template_column])
        original_problem = str(row["Problem"])

        slots = pattern.findall(template)

        if not slots:
            continue

        # Original phrase to placeholder map, reused to rewrite the solution
        originals_str = str(row.get("symbolic_original_all") or "")
        symbols_str = str(row.get("symbolic_replacement_all") or "")
        original_to_placeholder: Dict[str, str] = {}
        if originals_str and symbols_str:
            for orig, sym in zip(originals_str.split("; "), symbols_str.split("; ")):
                original_to_placeholder.setdefault(orig, sym)

        unique_slots = list(dict.fromkeys(slots))
        created = 0
        seen_variants = set()

        # Normalised keys of the phrases each placeholder replaced; a fill with
        # the same key would not change the object and is skipped
        originals_by_placeholder: Dict[str, set] = {}
        for orig, placeholder in original_to_placeholder.items():
            originals_by_placeholder.setdefault(placeholder, set()).add(normalise_phrase(orig))

        for attempt_id in range(max_attempts):
            if created >= num_variants:
                break

            variant_problem = template
            fill_by_placeholder: Dict[str, str] = {}

            for slot in unique_slots:
                # SYMBOL__V1 uses the values of SYMBOL shifted by 1 so two objects never merge
                base_slot, _, v_suffix = slot.partition("__V")
                collision_shift = int(v_suffix) if v_suffix else 0

                values = slot_values.get(base_slot, [])

                if not values:
                    raise ValueError(f"No lexical values available for slot: {base_slot}")

                # Offset from the family key, so parallel slots pick the same drink
                slot_offset = stable_hash(family_key(base_slot)) % len(values)
                idx = (attempt_id + slot_offset + collision_shift) % len(values)
                blocked = originals_by_placeholder.get(slot, set())
                # Skip values that name the replaced phrase in any spelling
                fill_value = next(
                    (
                        values[(idx + step) % len(values)]
                        for step in range(len(values))
                        if normalise_phrase(values[(idx + step) % len(values)]) not in blocked
                    ),
                    None,
                )
                if fill_value is None:
                    break  # every value names the original object
                fill_by_placeholder[slot] = fill_value

                variant_problem = re.sub(
                    r"\b" + re.escape(slot) + r"\b",
                    fill_value,
                    variant_problem,
                )

            if len(fill_by_placeholder) < len(unique_slots):
                # a slot could not be changed, so drop this attempt
                bad_variant_count += 1
                continue

            variant_problem = fix_articles(variant_problem).strip()

            # Rewrite the solution with the same fills as the problem
            variant_solution = str(row["Solution"])
            solution_rewrites: List[Tuple[str, str]] = []
            for orig, placeholder in original_to_placeholder.items():
                fill = fill_by_placeholder.get(placeholder)
                if fill is None:
                    continue
                if "__V" in placeholder:
                    # indexed placeholder: only the exact phrase is unambiguous
                    solution_rewrites.append((orig, fill))
                else:
                    # every spelling of this symbol ("hairdryer" / "hair dryer")
                    for phrase in phrases_by_symbol.get(placeholder, [orig]):
                        solution_rewrites.append((phrase, fill))
            # Solutions often drop the container word ("mineral water" for
            # "bottle of mineral water"), so also rewrite the stripped phrase
            container_prefixes = (
                "bottle of ", "cup of ", "bag of ", "box of ",
                "roll of ", "pair of ", "jar of ", "can of ",
            )
            derived: List[Tuple[str, str]] = []
            for phrase, fill in solution_rewrites:
                for prefix in container_prefixes:
                    if phrase.lower().startswith(prefix) and fill.lower().startswith(prefix):
                        derived.append((phrase[len(prefix):], fill[len(prefix):]))
            solution_rewrites.extend(derived)

            # One pass, so an inserted fill is never matched again by a later phrase
            replacement_map: Dict[str, str] = {}
            ordered_phrases: List[str] = []
            seen_phrases = set()
            for phrase, fill in sorted(solution_rewrites, key=lambda kv: -len(kv[0])):
                key = phrase.lower()
                if key in seen_phrases:
                    continue
                seen_phrases.add(key)
                replacement_map[key] = fill
                ordered_phrases.append(phrase)
            if ordered_phrases:
                combined = re.compile(
                    r"(?<![A-Za-z0-9'])(?:"
                    + "|".join(re.escape(p) for p in ordered_phrases)
                    + r")(?![A-Za-z0-9'])",
                    re.IGNORECASE,
                )
                variant_solution = combined.sub(
                    lambda m: replacement_map[m.group(0).lower()],
                    variant_solution,
                )
            variant_solution = fix_articles(variant_solution).strip()

            if looks_bad(variant_problem):
                bad_variant_count += 1
                continue

            if bad_patterns and looks_bad_post_substitution(variant_problem, bad_patterns):
                bad_variant_count += 1
                continue

            if variant_problem == original_problem.strip():
                continue

            if variant_problem in seen_variants:
                continue

            created += 1
            seen_variants.add(variant_problem)

            variant_rows.append(
                {
                    "ID": row["ID"],
                    "variant_id": created,
                    "Problem": original_problem,
                    "Problem_variant": variant_problem,
                    "Solution": row["Solution"],
                    "Solution_variant": variant_solution,
                    "Solvable?": row["Solvable?"],
                    "Unconventional?": row.get("Unconventional?", None),
                    "symbolic_changed_all": row.get("symbolic_changed_all", False),
                    "num_replacements_all": row.get("num_replacements_all", 0),
                }
            )

    print(f"Rejected bad variants: {bad_variant_count}")
    return pd.DataFrame(variant_rows), bad_variant_count


def validate_rules(
    symbolic_rules: Dict[str, str],
    slot_values: Dict[str, List[str]],
) -> Dict[str, Any]:
    symbols_used = set(symbolic_rules.values())
    slots_available = set(slot_values)

    missing_slot_values = sorted(symbols_used - slots_available)
    unused_slot_values = sorted(slots_available - symbols_used)
    empty_slot_values = sorted(
        slot for slot, values in slot_values.items() if not values
    )

    return {
        "num_symbolic_rules": len(symbolic_rules),
        "num_unique_symbols_used": len(symbols_used),
        "num_slot_value_entries": len(slot_values),
        "missing_slot_values": missing_slot_values,
        "unused_slot_values": unused_slot_values,
        "empty_slot_values": empty_slot_values,
    }


def bad_pattern_report(
    df: pd.DataFrame,
    column: str,
    bad_patterns: Iterable[str],
) -> pd.DataFrame:
    rows = []
    text_series = df[column].fillna("").astype(str)

    for pattern in bad_patterns:
        count = text_series.str.contains(
            re.escape(pattern),
            case=False,
            na=False,
        ).sum()

        rows.append(
            {
                "pattern": pattern,
                "count": int(count),
            }
        )

    return pd.DataFrame(rows)


def add_quality_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    q = df["Problem_variant"].fillna("").astype(str)
    s = df["Solution"].fillna("").astype(str)

    df["question_len_words"] = q.str.split().str.len()
    df["solution_len_words"] = s.str.split().str.len()

    df["has_weird_symbol_left"] = q.str.contains(
        r"__SYMSTART__|__SYMEND__|TEMP|[A-Z]+_[A-Z]+",
        regex=True,
        na=False,
    )

    df["has_bad_text"] = q.apply(looks_bad)

    df["too_short"] = df["question_len_words"] < 8
    df["solution_missing"] = s.str.strip().eq("")

    df["quality_ok"] = (
        ~df["has_weird_symbol_left"]
        & ~df["has_bad_text"]
        & ~df["too_short"]
        & ~df["solution_missing"]
    )

    return df


def filter_variants(
    variants: pd.DataFrame,
    solvable_value: str = "Yes",
    replacement_threshold: int = 0,
    unconventional_value: str = "unconventional",
) -> pd.DataFrame:
    variants = variants.copy()

    variants["num_replacements_all"] = pd.to_numeric(
        variants["num_replacements_all"],
        errors="coerce",
    ).fillna(0)

    changed_mask = variants["symbolic_changed_all"].astype(bool)

    variant_changed_mask = (
        variants["Problem"].astype(str).str.strip()
        != variants["Problem_variant"].astype(str).str.strip()
    )

    filtered = variants[
        (variants["Solvable?"].astype(str).str.strip() == solvable_value)
        & (variants["Unconventional?"].astype(str).str.strip() == unconventional_value)
        & changed_mask
        & (variants["num_replacements_all"] > replacement_threshold)
        & variant_changed_mask
    ].copy()

    filtered = add_quality_signals(filtered)
    print(variants["Unconventional?"].value_counts(dropna=False))
    filtered = filtered[filtered["quality_ok"]].copy()

    return filtered[
        [
            "ID",
            "variant_id",
            "Problem",
            "Problem_variant",
            "Solution",
            "Solution_variant",
            "Solvable?",
            "Unconventional?",
            "num_replacements_all",
            "question_len_words",
            "solution_len_words",
        ]
    ]


def save_slot_table(
    symbolic_rules: Dict[str, str],
    output_path: Path,
) -> pd.DataFrame:
    slot_table = (
        pd.DataFrame(
            [
                {
                    "slot": slot,
                    "original_phrase": original,
                }
                for original, slot in symbolic_rules.items()
            ]
        )
        .sort_values(["slot", "original_phrase"])
        .reset_index(drop=True)
    )

    slot_table.to_excel(output_path, index=False)

    return slot_table


def run_pipeline(config: PipelineConfig) -> Dict[str, Any]:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    symbolic_rules = load_json_dict(config.symbolic_rules_json)
    slot_values = load_json_dict(config.slot_values_json)

    validation = validate_rules(symbolic_rules, slot_values)
    print(f"Rules ({config.symbolic_rules_json.name}): {validation['num_symbolic_rules']} phrases -> "
          f"{validation['num_unique_symbols_used']} symbols")
    print(f"Slot values ({config.slot_values_json.name}): {validation['num_slot_value_entries']} symbols, "
          f"{sum(len(v) for v in slot_values.values())} fills")

    df = load_dataset(config.input_excel)

    df_creative = df[
        df["Solvable?"].astype(str).str.strip() == config.solvable_value
    ].copy()

    df_one, df_all = build_symbolic_datasets(
        df_creative,
        symbolic_rules,
        seed=config.seed,
    )

    variants, bad_variant_count = create_variants(
        df_all,
        slot_values=slot_values,
        num_variants=config.num_variants,
        max_attempts=config.max_attempts,
        bad_patterns=DEFAULT_BAD_PATTERNS,
        symbolic_rules=symbolic_rules,
    )

    filtered = filter_variants(
        variants,
        solvable_value=config.solvable_value,
        replacement_threshold=config.replacement_threshold,
        unconventional_value="unconventional",
    )

    paths = {
        "summary_json": config.output_dir / "dataset_summary.json",
        "validation_json": config.output_dir / "validation_report.json",
        "symbolic_one_xlsx": config.output_dir / "problem_solution_pair_symbolic_one_replacement.xlsx",
        "symbolic_all_xlsx": config.output_dir / "problem_solution_pair_symbolic_all_replacements.xlsx",
        "variants_xlsx": config.output_dir
        / f"problem_solution_pair_symbolic_all_replacements_{config.num_variants}_variant.xlsx",
        "filtered_xlsx": config.output_dir
        / f"problem_solution_pair_symbolic_all_replacements_{config.num_variants}_filtered.xlsx",
        "slot_table_xlsx": config.output_dir / "slot_to_original_phrases.xlsx",
        "bad_pattern_report_xlsx": config.output_dir / "bad_pattern_report.xlsx",
    }

    df_one.to_excel(paths["symbolic_one_xlsx"], index=False)
    df_all.to_excel(paths["symbolic_all_xlsx"], index=False)
    variants.to_excel(paths["variants_xlsx"], index=False)
    filtered.to_excel(paths["filtered_xlsx"], index=False)

    save_slot_table(symbolic_rules, paths["slot_table_xlsx"])

    bad_report = bad_pattern_report(
        df_all,
        "Problem_symbolic_all",
        DEFAULT_BAD_PATTERNS,
    )
    bad_report.to_excel(paths["bad_pattern_report_xlsx"], index=False)

    summary = dataset_summary(df)

    summary.update(
        {
            "creative_rows": int(len(df_creative)),
            "one_replacement_changed_rows": int(df_one["symbolic_changed_one"].sum()),
            "all_replacement_changed_rows": int(df_all["symbolic_changed_all"].sum()),
            "all_replacement_total_replacements": int(df_all["num_replacements_all"].sum()),
            "variant_rows": int(len(variants)),
            "filtered_rows": int(len(filtered)),
            "bad_variants_rejected": int(bad_variant_count),
        }
    )

    paths["summary_json"].write_text(
        json.dumps(summary, indent=2, default=str),
        encoding="utf-8",
    )

    paths["validation_json"].write_text(
        json.dumps(validation, indent=2, default=str),
        encoding="utf-8",
    )

    print("\n===== DATASET REPORT =====")
    print(f"Original samples: {len(df)}")

    print(
        f"Solvable samples: "
        f"{(df['Solvable?'].astype(str).str.strip() == 'Yes').sum()}"
    )

    print(
        f"Unconventional samples: "
        f"{(df['Unconventional?'].astype(str).str.strip() == 'unconventional').sum()}"
    )
    both_solvable_unconventional = (
    (df["Solvable?"].astype(str).str.strip() == "Yes")
    & (df["Unconventional?"].astype(str).str.strip() == "unconventional")
    ).sum()
    print(f"Solvable AND unconventional samples: {both_solvable_unconventional}")
    print(f"Symbolically changed samples: {df_all['symbolic_changed_all'].sum()}")
    print(f"Variants created: {len(variants)}")
    print(f"Final filtered variants: {len(filtered)}")
    print(f"Rejected bad variants: {bad_variant_count}")
    print("==========================\n")

    return {
        "summary": summary,
        "validation": validation,
        "bad_pattern_hits": int(bad_report["count"].sum()),
        "paths": {key: str(value) for key, value in paths.items()},
    }


def parse_args() -> PipelineConfig:
    parser = argparse.ArgumentParser(
        description="Create symbolic templates and lexical variants for problem-solution data."
    )

    parser.add_argument("--input-excel", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--symbolic-rules-json", required=True, type=Path)
    parser.add_argument("--slot-values-json", required=True, type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-variants", type=int, default=1)
    parser.add_argument("--max-attempts", type=int, default=5)
    parser.add_argument("--replacement-threshold", type=int, default=0)
    parser.add_argument("--solvable-value", default="Yes")

    args = parser.parse_args()

    return PipelineConfig(**vars(args))


def main() -> None:
    config = parse_args()
    report = run_pipeline(config)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()