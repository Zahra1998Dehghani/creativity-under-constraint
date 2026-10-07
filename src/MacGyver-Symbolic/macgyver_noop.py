#!/usr/bin/env python3
"""
Add one rule-based, irrelevant distractor sentence (NoOp) to each MacGyver
problem. The distractor never uses a word found only in the gold solution.

Usage:
    python macgyver_noop.py \\
        --input-excel data/problem_solution_pair.xlsx \\
        --output-excel out_v2/problem_solution_pair_NoOp_original.xlsx

    python macgyver_noop.py \\
        --input-excel out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered.xlsx \\
        --problem-column Problem_variant --solution-column Solution_variant \\
        --output-excel out_v2/problem_solution_pair_symbolic_all_replacements_1_filtered_NoOp.xlsx
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


_NOOP_TEMPLATES: Dict[str, List[str]] = {
    # Physical object / manipulation problems
    "object": [
        "The {obj} had been purchased recently and was still in good condition.",
        "Earlier that day, someone had also noticed a spare {obj2} nearby.",
        "The {obj} was originally designed for a slightly different purpose.",
        "There was another {obj2} of the same kind kept in a drawer nearby.",
        "The {obj} had a weight of roughly {num} grams when empty.",
        "A similar {obj2} had been tried before but was set aside.",
        "The surface of the {obj} was smooth and showed no signs of wear.",
        "Interestingly, the {obj2} next to it had a different colour.",
        "The {obj} had been wiped clean just an hour before.",
        "Several other {obj2}s of varying sizes were stored in the same room.",
    ],
    # Planning / step-by-step problems
    "planning": [
        "It is worth noting that the order of steps can matter in similar tasks.",
        "In a different scenario, doing this in reverse order has also been tried.",
        "The overall process typically takes about {num} minutes from start to finish.",
        "Some people prefer to prepare all materials beforehand before starting.",
        "A common variation of this task involves using a {obj2} instead.",
        "The ambient temperature in the room was comfortable and stable.",
        "Timing is sometimes considered important in tasks of this kind.",
        "On a previous occasion, a slightly different approach had been attempted.",
        "The space available was more than sufficient for the task at hand.",
        "Lighting conditions in the room were adequate throughout the process.",
    ],
    # Causal reasoning problems
    "causal": [
        "It is known that {obj2} can also produce a similar effect under different conditions.",
        "Temperature changes have been observed to affect {obj2} in unrelated contexts.",
        "In unrelated experiments, {obj2} has shown comparable behaviour.",
        "The presence of moisture in the environment can sometimes influence {obj2}.",
        "Friction between surfaces is a common factor in many unrelated physical tasks.",
        "Gravity, of course, plays a role in most physical interactions.",
        "The material composition of {obj2} is known to vary by manufacturer.",
        "External vibrations in the environment were negligible at the time.",
        "Air pressure in the room was at standard atmospheric levels.",
        "A separate study once examined the properties of {obj2} in isolation.",
    ],
    # Retrieval / lookup problems
    "retrieval": [
        "There was also a {obj2} mentioned in a separate context earlier.",
        "Another item, the {obj2}, shares some properties but is used differently.",
        "The {obj2} was catalogued under a different category in the reference list.",
        "It is easy to confuse the {obj} with a {obj2} at first glance.",
        "Both the {obj} and the {obj2} appear in the same general category.",
        "The {obj2} was documented separately and is not directly relevant here.",
        "A footnote in the original source mentioned {obj2} as an alternative.",
        "An adjacent entry in the list described a {obj2} with similar attributes.",
        "Cross-referencing revealed that {obj2} shares a name with an unrelated concept.",
        "The {obj2} had been considered at an earlier stage but was ruled out.",
    ],
    # Fallback
    "generic": [
        "It is also worth noting that a {obj2} was available but not required.",
        "The environment was otherwise unremarkable and posed no special constraints.",
        "A {obj2} had been considered earlier but was ultimately not needed.",
        "The {obj} had been used in a similar context on a previous occasion.",
        "No special preparation was needed beyond what is normally expected.",
        "Other objects in the vicinity included a {obj2} that played no role.",
        "The person involved had prior experience with tasks of a similar nature.",
        "Background noise was minimal and did not affect the situation.",
        "There was sufficient time available, so no shortcuts were necessary.",
        "A {obj2} of comparable size was also present but irrelevant to the task.",
    ],
}

_TASK_SIGNALS: List[Tuple[str, List[str]]] = [
    ("planning",  ["step", "steps", "first", "then", "next", "order", "sequence",
                   "plan", "procedure", "process", "before", "after", "finally"]),
    ("causal",    ["because", "cause", "causes", "why", "reason", "result",
                   "effect", "affect", "due to", "leads to", "since", "therefore"]),
    ("retrieval", ["which", "what is", "who is", "find", "identify", "name",
                   "list", "describe", "recall", "remember", "mention"]),
    ("object",    ["use", "take", "grab", "hold", "place", "put", "move",
                   "open", "close", "fill", "empty", "cut", "push", "pull"]),
]

_NUMBER_WORDS = [
    "two", "three", "four", "five", "six", "several", "a few",
    "about ten", "roughly five", "around three",
]

_FALLBACK_NOUNS = [
    "object", "item", "container", "tool", "surface",
    "material", "device", "component", "piece", "element",
]

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "shall", "can", "to", "of", "in", "on",
    "at", "by", "for", "with", "about", "as", "into", "through", "from",
    "up", "down", "out", "off", "over", "under", "again", "then", "once",
    "and", "but", "or", "so", "if", "not", "no", "it", "its", "this",
    "that", "these", "those", "i", "you", "he", "she", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "our", "their",
    "what", "which", "who", "when", "where", "why", "how", "all", "each",
    "any", "both", "few", "more", "most", "other", "some", "such",
    "than", "too", "very", "just", "because", "while", "also",
    # Common verbs that leak into noun slots
    "need", "use", "take", "grab", "hold", "place", "put", "move", "open",
    "close", "fill", "empty", "want", "make", "get", "go", "come", "see",
    "know", "think", "look", "find", "give", "tell", "work", "call", "try",
    "ask", "seem", "feel", "leave", "keep", "let", "begin", "show", "hear",
    "play", "run", "bring", "used", "using", "having", "push", "pull", "cut",
    # Adjectives / adverbs that leak
    "heavy", "light", "small", "large", "long", "short", "high", "low",
    "good", "bad", "new", "old", "right", "wrong", "hard", "easy", "free",
    "full", "near", "far", "stuck", "nearby", "dripping", "available",
    "required", "middle", "there", "still", "back", "well", "only", "even",
    # Abstract / non-physical nouns that must not fill an object slot
    "housekeeping", "staff", "report", "reports", "service", "services",
    "information", "question", "answer", "problem", "solution", "method",
    "process", "procedure", "result", "results", "reason", "reasons",
    "situation", "condition", "conditions", "purpose", "purposes",
    "attention", "permission", "instruction", "instructions",
    "person", "people", "someone", "anyone", "everyone", "nobody",
    "time", "times", "moment", "minute", "minutes", "hour", "hours",
    "idea", "ideas", "concept", "fact", "facts", "rule", "rules",
    "task", "tasks", "step", "steps", "plan", "plans", "goal", "goals",
    "effort", "chance", "example", "examples", "case", "cases",
    "damage", "danger", "risk", "risks", "issue", "issues",
    "amount", "number", "numbers", "quantity", "level", "levels",
    "area", "areas", "side", "sides", "part", "parts", "type", "types",
    "kind", "kinds", "form", "forms", "piece", "pieces", "items",
    "thing", "things", "stuff", "matter", "matters",
}


def _classify_task(text: str) -> str:
    lower = text.lower()
    scores: Dict[str, int] = {t: 0 for t, _ in _TASK_SIGNALS}
    for task_type, keywords in _TASK_SIGNALS:
        for kw in keywords:
            if kw in lower:
                scores[task_type] += 1
    best = max(scores, key=lambda t: scores[t])
    return best if scores[best] > 0 else "generic"


# Words that are almost always modifiers, never object-slot nouns
_ADJ_BLOCKLIST = {
    # Physical state adjectives
    "lit", "nice", "porous", "cloudy", "sunny", "rainy", "windy", "stormy",
    "dark", "bright", "warm", "cold", "cool", "quiet", "loud", "deep",
    "wide", "thick", "thin", "sharp", "soft", "rough", "smooth", "clean",
    "dirty", "loose", "tight", "solid", "hollow", "flat", "round", "square",
    "weak", "strong", "wet", "dry", "hot", "fresh", "stale", "broken",
    "stuck", "sealed", "open", "closed", "clear", "opaque", "flexible",
    "rigid", "spare", "delicate", "fragile", "blunt", "dull", "narrow",
    # Gerunds acting as modifiers
    "camping", "travel", "hiking", "fishing", "cooking", "running",
    "sleeping", "working", "playing", "climbing", "floating", "spinning",
    "folding", "rolling", "hanging", "standing", "sitting", "walking",
    # Colour words
    "white", "black", "blue", "green", "yellow", "orange", "purple",
    "brown", "grey", "gray", "silver", "golden", "colored", "coloured",
    # Material-adjectives (fine as modifiers but weak standalone nouns)
    "plastic", "metal", "wooden", "rubber", "glass", "paper", "fabric",
    "digital", "electric", "magnetic", "manual", "automatic", "metallic",
    # Abstract measure words
    "height", "width", "depth", "length", "size", "weight", "volume",
    "speed", "level", "degree",
    # Social/relational nouns that are not physical objects
    "family", "colleague", "friend", "partner", "guest", "customer",
    "student", "teacher", "member", "owner", "person", "people",
    # Descriptive adjectives that appear after determiners
    "delicious", "detailed", "beautiful", "wonderful", "terrible",
    "amazing", "perfect", "simple", "complex", "special", "similar",
    "different", "important", "necessary", "possible", "available",
    "vintage", "modern", "ancient", "classic", "basic", "advanced",
    "tiny", "giant", "massive", "miniature", "compact", "standard",
    # Time and event nouns, not portable objects
    "day", "days", "night", "nights", "morning", "evening", "dinner",
    "lunch", "breakfast", "meal", "hour", "week", "month", "year",
    "moment", "time", "times", "occasion", "event", "trip", "visit",
    # Building parts, fixtures and locations, not portable
    "roof", "wall", "walls", "floor", "ceiling", "door", "window",
    "drain", "pipe", "shelf", "shelves", "drawer", "cabinet", "counter",
    "room", "rooms", "house", "building", "street", "road", "ground",
    "corner", "edge", "surface", "space", "area", "spot",
    # Living beings and their possessive forms
    "rabbit", "animal", "animals", "bird", "birds", "fish", "cat", "cats",
    "horse", "horses", "insect", "plant", "plants", "tree", "trees",
    "dogs", "pets", "petting",
    # Verb-forms that slip past the adjective filter
    "accidentally", "managed", "caught", "realized", "noticed",
    "decided", "started", "dropped", "knocked", "picked", "placed",
    "attached", "created", "built", "designed", "purchased", "borrowed",
    # Compound-adjective heads that survive hyphen-stripping
    "sized", "colored", "shaped", "sided", "handed", "minded", "faced",
    # Activity/sport nouns that read as modifiers
    "skate", "swim", "surf", "climb", "cycle", "sprint", "vault",
    # Abstract event/process nouns
    "process", "attempt", "approach", "method", "technique", "strategy",
    "challenge", "problem", "issue", "trouble", "difficulty", "constraint",
}


def _extract_nouns(text: str) -> List[str]:
    """Return likely physical nouns: head nouns after a determiner or preposition, then other content words."""
    lower = text.lower()
    combined_block = _STOPWORDS | _ADJ_BLOCKLIST

    DETS  = {"a", "an", "the", "some", "this", "that", "your", "my",
              "one", "two", "three", "any", "each"}
    PREPS = {"of", "on", "in", "at", "from", "with", "by", "for",
              "under", "over", "inside", "around", "near", "using"}
    triggers = DETS | PREPS

    # Hyphenated tokens such as "nice-sized" are compound modifiers and are dropped
    raw_tokens = lower.split()
    tokens = []
    for t in raw_tokens:
        if "-" in t:
            tokens.append("")
        else:
            tokens.append(re.sub(r"[^a-z]", "", t))

    position_nouns: List[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok in triggers:
            # Skip modifiers to reach the head noun
            j = i + 1
            while j < len(tokens):
                candidate = tokens[j]
                if not candidate or len(candidate) < 3:
                    j += 1
                    continue
                if candidate in combined_block:
                    j += 1
                    continue
                position_nouns.append(candidate)
                break
            i = j + 1 if j > i else i + 1
        else:
            i += 1

    # Fallback: any content word not in either blocklist
    all_tokens = re.findall(r"\b([a-z]{4,})\b", lower)
    fallback = [t for t in all_tokens if t not in combined_block]

    seen: set = set()
    unique: List[str] = []
    for w in position_nouns + fallback:
        if w not in seen:
            seen.add(w)
            unique.append(w)
    return unique


def _fill_template(template: str, nouns: List[str], rng: random.Random) -> str:
    fallback = _FALLBACK_NOUNS[:]
    rng.shuffle(fallback)
    pool = nouns + fallback
    obj  = pool[0] if pool else "item"
    obj2 = next((n for n in pool[1:] if n != obj), "object")
    num  = rng.choice(_NUMBER_WORDS)
    return (
        template
        .replace("{obj}",  obj)
        .replace("{obj2}", obj2)
        .replace("{num}",  num)
    )


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _choose_insert_index(sentences: List[str], rng: random.Random) -> int:
    """Pick an insertion index (0 = prepend, n = append), favouring the end and never before a leading question."""
    n = len(sentences)
    if n == 1:
        return 1
    first_is_question = sentences[0].strip().endswith("?")
    weights = [1] * (n + 1)
    weights[-1] += 2
    if n >= 2:
        weights[-2] += 1
    if first_is_question:
        weights[0] = 0
    total = sum(weights)
    r = rng.randint(1, total)
    cumulative = 0
    for idx, w in enumerate(weights):
        cumulative += w
        if r <= cumulative:
            return idx
    return n


def generate_noop(
    problem: str,
    solution: str,
    rng: random.Random,
    max_attempts: int = 10,
) -> Optional[str]:
    """Insert one irrelevant distractor sentence into problem, or return None if no valid one is found."""
    task_type = _classify_task(problem)
    nouns = _extract_nouns(problem)
    templates = _NOOP_TEMPLATES.get(task_type, _NOOP_TEMPLATES["generic"])
    sentences = _split_sentences(problem)

    # Words found in the solution but not in the problem must not appear in the distractor
    problem_words = set(re.findall(r"\b\w+\b", problem.lower()))
    solution_words = set(re.findall(r"\b\w+\b", solution.lower()))
    solution_unique = solution_words - problem_words

    for _ in range(max_attempts):
        template = rng.choice(templates)
        distractor = _fill_template(template, nouns[:], rng)
        distractor = re.sub(r"\b([Aa]) (?=[aeiouAEIOU])", lambda m: m.group(1) + "n ", distractor)

        distractor_words = set(re.findall(r"\b\w+\b", distractor.lower()))
        if distractor_words & solution_unique:
            continue

        insert_idx = _choose_insert_index(sentences, rng)
        new_sentences = sentences[:insert_idx] + [distractor] + sentences[insert_idx:]
        result = " ".join(new_sentences)

        if re.search(r"\b(\w+)\s+\1\b", result, re.IGNORECASE):
            continue
        if result.strip() == problem.strip():
            continue

        return result

    return None


def build_noop_dataset(
    df: pd.DataFrame,
    seed: int,
    max_attempts: int = 10,
    problem_column: str = "Problem",
    solution_column: str = "Solution",
) -> pd.DataFrame:
    """Return a copy of df with Problem_NoOp, noop_task_type and noop_generated columns added."""
    for col in (problem_column, solution_column):
        if col not in df.columns:
            raise ValueError(f"Column not found in input: {col!r}")
    rng = random.Random(seed)
    noop_problems: List[Optional[str]] = []
    task_types: List[str] = []
    generated_flags: List[bool] = []

    total = len(df)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        problem  = str(row[problem_column]).strip()
        solution = str(row[solution_column]).strip()
        task_type = _classify_task(problem)

        noop = generate_noop(problem, solution, rng, max_attempts=max_attempts)
        noop_problems.append(noop)
        task_types.append(task_type)
        generated_flags.append(noop is not None)

        if i % 50 == 0 or i == total:
            ok   = sum(generated_flags)
            fail = len(generated_flags) - ok
            print(f"  NoOp progress: {i}/{total}  (ok={ok}, failed={fail})")

    df_noop = df.copy()
    df_noop["Problem_NoOp"]   = noop_problems
    df_noop["noop_task_type"] = task_types
    df_noop["noop_generated"] = generated_flags
    return df_noop


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Add a rule-based NoOp distractor sentence to each problem."
    )
    parser.add_argument("--input-excel", required=True, type=Path)
    parser.add_argument("--output-excel", required=True, type=Path)
    parser.add_argument("--problem-column", default="Problem")
    parser.add_argument("--solution-column", default="Solution")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-attempts", type=int, default=10)
    args = parser.parse_args()

    df = pd.read_excel(args.input_excel)
    df_noop = build_noop_dataset(
        df,
        seed=args.seed,
        max_attempts=args.max_attempts,
        problem_column=args.problem_column,
        solution_column=args.solution_column,
    )
    args.output_excel.parent.mkdir(parents=True, exist_ok=True)
    df_noop.to_excel(args.output_excel, index=False)
    n_ok = int(df_noop["noop_generated"].sum())
    print(f"NoOp generated for {n_ok}/{len(df_noop)} rows -> {args.output_excel}")


if __name__ == "__main__":
    main()
