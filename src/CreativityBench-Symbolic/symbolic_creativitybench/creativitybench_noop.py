#!/usr/bin/env python3
"""
Add one rule-based, irrelevant distractor sentence to the task of each original
and symbolic CreativityBench problem and write the two NoOp xlsx files.

Usage (from the CreativityBench-Symbolic directory):
    python symbolic_creativitybench/creativitybench_noop.py
    python symbolic_creativitybench/creativitybench_noop.py \\
        --original-xlsx  creativitybench/CreativityBench.xlsx \\
        --symbolic-xlsx  symbolic_creativitybench/generated/symbolic_multislot.xlsx \\
        --output-dir     symbolic_creativitybench/creativitybench_noop/generated \\
        --seed 42
"""

from __future__ import annotations

import argparse
import random
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd


# NoOp distractor templates, adapted from the MacGyver pipeline

_NOOP_TEMPLATES: Dict[str, List[str]] = {
    # Tasks involving manipulating physical objects
    "object": [
        "The {obj} had been examined earlier and was confirmed to be undamaged.",
        "A spare {obj2} of the same type was also present but was not needed.",
        "The {obj} had originally been intended for a slightly different purpose.",
        "Earlier, someone had set aside a {obj2} nearby but it was not relevant.",
        "The {obj} had a standard weight and showed no signs of unusual wear.",
        "Interestingly, a second {obj2} of similar dimensions was also available.",
        "The {obj} had been cleaned and returned to its original position beforehand.",
        "A {obj2} of comparable size was stored nearby but played no role here.",
        "The {obj} had been in use for some time and was functioning normally.",
    ],
    # Tasks involving planning or sequences of steps
    "planning": [
        "It is worth noting that the order of steps can matter in similar tasks.",
        "In a different scenario, performing the steps in reverse has also been tried.",
        "The process typically takes about {num} minutes when carried out carefully.",
        "Some practitioners prefer to prepare all materials in advance before starting.",
        "A common variation involves using a {obj2} at an intermediate stage.",
        "The ambient conditions in the environment were stable throughout.",
        "Timing is sometimes a relevant factor in tasks that involve similar actions.",
        "On a previous occasion, a slightly different sequence had been attempted.",
        "The available workspace was more than sufficient for the task.",
        "Lighting and temperature in the environment were within normal ranges.",
    ],
    # Tasks involving causal or physical reasoning
    "causal": [
        "It is known that {obj2} can produce a similar effect under different conditions.",
        "Environmental temperature has been observed to affect {obj2} in unrelated settings.",
        "In separate experiments, {obj2} has exhibited comparable behaviour.",
        "The presence of moisture can sometimes influence {obj2} in unrelated contexts.",
        "Friction between surfaces is a contributing factor in many similar scenarios.",
        "Gravity, naturally, acts on all physical objects in the environment.",
        "The material composition of {obj2} can vary depending on the manufacturer.",
        "Vibration levels in the surrounding environment were negligible.",
        "Atmospheric pressure in the workspace was at standard levels.",
        "A prior investigation once examined {obj2} independently of this task.",
    ],
    # Tasks involving retrieval or identification
    "retrieval": [
        "There was also a {obj2} nearby that shares some properties but is distinct.",
        "Another item, the {obj2}, falls into a related category but serves a different role.",
        "The {obj2} was catalogued separately and is not part of this scenario.",
        "It is easy to confuse the {obj} with a {obj2} upon first inspection.",
        "Both the {obj} and the {obj2} appear in the same general inventory.",
        "The {obj2} was documented in a separate record and is not directly relevant.",
        "A footnote in the reference material mentioned {obj2} as an alternative.",
        "An adjacent entry in the catalogue described a {obj2} with similar attributes.",
        "Cross-referencing indicated that {obj2} shares a name with an unrelated concept.",
        "The {obj2} had been considered at an earlier stage but was subsequently excluded.",
    ],
    # Fallback
    "generic": [
        "It is also worth noting that a {obj2} was present but was not required.",
        "The environment was otherwise unremarkable and imposed no additional constraints.",
        "A {obj2} had been considered at an earlier stage but was ultimately unnecessary.",
        "The {obj} had previously been used in a similar context without issue.",
        "No special preparation was required beyond what is normally expected.",
        "Other objects in the vicinity, including a {obj2}, played no role in the task.",
        "The individual involved had relevant prior experience with similar tasks.",
        "Background noise in the environment was minimal and did not affect the task.",
        "There was ample time available, so no shortcuts were necessary.",
        "A {obj2} of comparable dimensions was also present but was irrelevant.",
    ],
}

_TASK_SIGNALS: List[Tuple[str, List[str]]] = [
    ("planning",  ["step", "steps", "first", "then", "next", "order", "sequence",
                   "plan", "procedure", "process", "before", "after", "finally",
                   "arrange", "organise", "organize", "prepare"]),
    ("causal",    ["because", "cause", "causes", "why", "reason", "result",
                   "effect", "affect", "due to", "leads to", "since", "therefore",
                   "explain", "determine", "diagnose"]),
    ("retrieval", ["which", "what is", "who is", "find", "identify", "name",
                   "list", "describe", "recall", "remember", "mention",
                   "locate", "select", "choose"]),
    ("object",    ["use", "take", "grab", "hold", "place", "put", "move",
                   "open", "close", "fill", "empty", "cut", "push", "pull",
                   "attach", "connect", "insert", "remove", "fix", "repair"]),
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
    "a","an","the","is","are","was","were","be","been","being","have","has",
    "had","do","does","did","will","would","could","should","may","might",
    "shall","can","to","of","in","on","at","by","for","with","about","as",
    "into","through","from","up","down","out","off","over","under","again",
    "then","once","and","but","or","so","if","not","no","it","its","this",
    "that","these","those","i","you","he","she","it","we","they","me","him",
    "her","us","them","my","your","his","our","their","what","which","who",
    "when","where","why","how","all","each","any","both","few","more","most",
    "other","some","such","than","too","very","just","because","while","also",
    # Common verbs
    "need","use","take","grab","hold","place","put","move","open","close",
    "fill","empty","want","make","get","go","come","see","know","think",
    "look","find","give","tell","work","call","try","ask","seem","feel",
    "leave","keep","let","begin","show","hear","play","run","bring","used",
    "using","having","push","pull","cut","attach","connect","insert","remove",
    # Adjectives/adverbs
    "heavy","light","small","large","long","short","high","low","good","bad",
    "new","old","right","wrong","hard","easy","free","full","near","far",
    "stuck","nearby","dripping","available","required","middle","there",
    "still","back","well","only","even",
    # Abstract nouns
    "task","tasks","step","steps","plan","plans","goal","goals","method",
    "process","procedure","result","results","reason","reasons","situation",
    "condition","conditions","purpose","purposes","attention","permission",
    "instruction","instructions","person","people","someone","anyone",
    "everyone","nobody","time","times","moment","minute","minutes","hour",
    "hours","idea","ideas","concept","fact","facts","rule","rules","effort",
    "chance","example","examples","case","cases","damage","danger","risk",
    "risks","issue","issues","amount","number","numbers","quantity","level",
    "levels","area","areas","side","sides","part","parts","type","types",
    "kind","kinds","form","forms","piece","pieces","items","thing","things",
    "stuff","matter","matters",
    # Social nouns
    "family","colleague","friend","partner","guest","customer","student",
    "teacher","member","owner",
    # Time/event nouns
    "day","days","night","nights","morning","evening","dinner","lunch",
    "breakfast","meal","hour","week","month","year","moment","occasion",
    "event","trip","visit",
    # Building parts / locations
    "roof","wall","walls","floor","ceiling","door","window","drain","pipe",
    "shelf","shelves","drawer","cabinet","counter","room","rooms","house",
    "building","street","road","ground","corner","edge","surface","space",
    "area","spot",
    # Living beings
    "animal","animals","bird","birds","fish","cat","cats","horse","horses",
    "insect","plant","plants","tree","trees","dogs","pets",
}

_ADJ_BLOCKLIST = {
    "lit","nice","porous","cloudy","sunny","rainy","windy","stormy","dark",
    "bright","warm","cold","cool","quiet","loud","deep","wide","thick","thin",
    "sharp","soft","rough","smooth","clean","dirty","loose","tight","solid",
    "hollow","flat","round","square","weak","strong","wet","dry","hot",
    "fresh","stale","broken","stuck","sealed","open","closed","clear",
    "opaque","flexible","rigid","spare","delicate","fragile","blunt","dull",
    "narrow","camping","travel","hiking","fishing","cooking","running",
    "sleeping","working","playing","climbing","floating","spinning","folding",
    "rolling","hanging","standing","sitting","walking","white","black","blue",
    "green","yellow","orange","purple","brown","grey","gray","silver","golden",
    "colored","coloured","plastic","metal","wooden","rubber","glass","paper",
    "fabric","digital","electric","magnetic","manual","automatic","metallic",
    "height","width","depth","length","size","weight","volume","speed","level",
    "degree","delicious","detailed","beautiful","wonderful","terrible",
    "amazing","perfect","simple","complex","special","similar","different",
    "important","necessary","possible","vintage","modern","ancient","classic",
    "basic","advanced","tiny","giant","massive","miniature","compact",
    "standard","accidentally","managed","caught","realized","noticed",
    "decided","started","dropped","knocked","picked","placed","attached",
    "created","built","designed","purchased","borrowed","sized","colored",
    "shaped","sided","handed","minded","faced","skate","swim","surf","climb",
    "cycle","sprint","vault","process","attempt","approach","technique",
    "strategy","challenge","difficulty","constraint",
    # Verb infinitives that appear after "to" and get extracted as nouns
    "carry","trying","slipping","dragging","flapping","flatten","gather",
    "thread","reach","mark","keep","move","hold","slide","find","open",
    "finish","finishs","dont","wont","cant","isnt","arent","wasnt",
    "bought","little","littles","during","packing","packings","sorting",
    "closing","after","before","while","since","until","unless","though",
    "clips","papers","cards","forms","handouts","scraps","clumps","beads",
    # Uncountable/mass nouns that cannot be "a second X of similar dimensions"
    "equipment","furniture","luggage","clothing","jewelry","machinery",
    "hardware","software","information","research","evidence","advice",
    "knowledge","progress","traffic","weather","music","homework","work",
    # Body parts that aren't portable objects
    "wrist","wrists","elbow","elbows","finger","fingers","thumb","thumbs",
    "ankle","knees","shoulder","shoulders","forehead","knuckle","knuckles",
    # Adjectives used attributively that survive the blocklist
    "varnished","laminated","weighted","tightened","loosened","dampened",
    "heated","cooled","sealed","mounted","attached","embedded","textured",
    "coated","treated","finished","polished","scratched","stained",
    # CreativityBench-specific: scenario/environment words
    "recipient","interactable","scenario","environment","affordance",
    "laboratory","workshop","kitchen","office","classroom","outdoor",
    "indoor","workspace","setting",
    # Room/location nouns that leak from sentence openings such as "in a X"
    "chemistry","biology","physics","executive","library","grocery",
    "computer","gymnasium","locker","backyard","vegetable","storage",
    "dining","hallway","bedroom","bathroom","garden","hospital","clinic",
    "studio","garage","laundry","pantry","cellar","attic","lobby","dorm",
    "cafeteria","auditorium","gymnasium","reception","corridor","stairwell",
    # Gerunds that appear after determiners and look like nouns
    "rolled","folded","charged","charging","slipping","dragging","flapping",
    "sorting","setting","moving","keeping","holding","sliding","trying",
    "carrying","pinning","threading","marking","flattening","gathering",
    # Short words that are almost never standalone portable objects
    "after","while","class","bench","bench","floor","table","bench",
    # Furniture / fixtures that aren't portable tools
    "table","bench","desk","chair","shelf","rack","stand","mount",
    "panel","board","frame","screen","ledge","railing","banister",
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


def _extract_nouns(text: str) -> List[str]:
    """Extract concrete head nouns from text with positional heuristics."""
    lower = text.lower()
    # Remove contractions so "don't" -> "dont" doesn't get extracted
    lower = re.sub(r"\b(don|won|can|isn|aren|wasn|weren|hasn|haven|hadn|doesn|didn)'?t\b", "", lower)
    lower = re.sub(r"\b(i'm|i've|i'll|i'd|you're|it's|that's|there's)\b", "", lower)
    combined = _STOPWORDS | _ADJ_BLOCKLIST

    DETS  = {"a","an","the","some","this","that","your","my","one","two","three","any","each"}
    PREPS = {"of","on","in","at","from","with","by","for","under","over","inside","around","near","using"}
    triggers = DETS | PREPS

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
            j = i + 1
            while j < len(tokens):
                candidate = tokens[j]
                if not candidate or len(candidate) < 4:
                    j += 1
                    continue
                if candidate in combined:
                    j += 1
                    continue
                position_nouns.append(candidate)
                break
            i = j + 1 if j > i else i + 1
        else:
            i += 1

    all_tokens = re.findall(r"\b([a-z]{4,})\b", lower)
    fallback = [t for t in all_tokens if t not in combined]

    # Words seen 2+ times are likely the main object of the task, so they go
    # last to keep the distractor from repeating it.
    all_lower_tokens = re.findall(r"\b([a-z]{4,})\b", lower)
    freq = {}
    for t in all_lower_tokens:
        freq[t] = freq.get(t, 0) + 1

    seen: set = set()
    unique: List[str] = []
    # words that appear exactly once come first
    for w in position_nouns + fallback:
        if w not in seen and freq.get(w, 0) == 1:
            seen.add(w)
            unique.append(w)
    # then the rest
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
    return template.replace("{obj}", obj).replace("{obj2}", obj2).replace("{num}", num)


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p.strip()]


def _choose_insert_index(sentences: List[str], rng: random.Random) -> int:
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


def generate_noop_for_task(
    task: str,
    solution: str,
    rng: random.Random,
    max_attempts: int = 10,
    check_solution_leakage: bool = True,
) -> Optional[str]:
    """Insert one irrelevant distractor sentence into *task*, or return None if none fits."""
    task_type = _classify_task(task)
    nouns     = _extract_nouns(task)
    templates = _NOOP_TEMPLATES.get(task_type, _NOOP_TEMPLATES["generic"])
    sentences = _split_sentences(task)

    # Words found only in the solution must not appear in the distractor.
    solution_unique: set = set()
    if check_solution_leakage and solution:
        task_words     = set(re.findall(r"\b\w+\b", task.lower()))
        solution_words = set(re.findall(r"\b\w+\b", solution.lower()))
        solution_unique = solution_words - task_words

    for _ in range(max_attempts):
        template   = rng.choice(templates)
        distractor = _fill_template(template, nouns[:], rng)

        # reject if the distractor contains a solution-only word
        distractor_words = set(re.findall(r"\b\w+\b", distractor.lower()))
        if solution_unique and distractor_words & solution_unique:
            continue

        insert_idx    = _choose_insert_index(sentences, rng)
        new_sentences = sentences[:insert_idx] + [distractor] + sentences[insert_idx:]
        result        = " ".join(new_sentences)

        if re.search(r"\b(\w+)\s+\1\b", result, re.IGNORECASE):
            continue
        if result.strip() == task.strip():
            continue

        return result

    return None


# Problem-field rebuilder

def rebuild_problem(task_noop: str, row: pd.Series) -> str:
    """Rebuild the `problem` field (TASK, ENVIRONMENT, AVAILABLE ITEMS) with the NoOp task text."""
    original_problem = str(row.get("problem", "") or "")

    # replace only the TASK section when its header is found
    task_header_pattern = re.compile(
        r"(TASK:\s*\n)(.*?)(\n\nENVIRONMENT:)", re.DOTALL
    )
    match = task_header_pattern.search(original_problem)
    if match:
        return (
            original_problem[:match.start(2)]
            + task_noop
            + original_problem[match.end(2):]
        )

    # otherwise the problem field is just the task
    return task_noop


# Main processing

def build_noop_dataframe(
    df: pd.DataFrame,
    solution_col: str,
    seed: int,
    max_attempts: int = 10,
    label: str = "",
    check_solution_leakage: bool = True,
) -> pd.DataFrame:
    """Return a copy of *df* with task_NoOp, problem_NoOp, noop_task_type and noop_generated columns."""
    rng = random.Random(seed)

    task_noop_list:   List[Optional[str]] = []
    problem_noop_list: List[Optional[str]] = []
    task_types:       List[str]            = []
    generated_flags:  List[bool]           = []

    total = len(df)
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        task     = str(row.get("task", "") or "").strip()
        solution = str(row.get(solution_col, "") or "").strip()

        task_type = _classify_task(task)
        noop_task = generate_noop_for_task(
            task, solution, rng, max_attempts,
            check_solution_leakage=check_solution_leakage,
        )

        if noop_task is not None:
            noop_problem = rebuild_problem(noop_task, row)
            task_noop_list.append(noop_task)
            problem_noop_list.append(noop_problem)
            generated_flags.append(True)
        else:
            task_noop_list.append(None)
            problem_noop_list.append(None)
            generated_flags.append(False)

        task_types.append(task_type)

        if i % 100 == 0 or i == total:
            ok   = sum(generated_flags)
            fail = len(generated_flags) - ok
            print(f"  {label} progress: {i}/{total}  (ok={ok}, failed={fail})")

    df_out = df.copy()
    df_out["task_NoOp"]      = task_noop_list
    df_out["problem_NoOp"]   = problem_noop_list
    df_out["noop_task_type"] = task_types
    df_out["noop_generated"] = generated_flags
    return df_out


# CLI

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate NoOp distractor versions of CreativityBench (original + symbolic)."
    )
    p.add_argument(
        "--original-xlsx",
        type=Path,
        default=Path("creativitybench/CreativityBench.xlsx"),
        help="Path to the original CreativityBench xlsx.",
    )
    p.add_argument(
        "--symbolic-xlsx",
        type=Path,
        default=Path("symbolic_creativitybench/generated/symbolic_multislot.xlsx"),
        help="Path to the symbolic (multi-slot) CreativityBench xlsx.",
    )
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("symbolic_creativitybench/creativitybench_noop/generated"),
        help="Directory where NoOp output files will be saved.",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-attempts", type=int, default=10)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Detect the solution column name (varies across dataset versions)
    def _find_solution_col(df: pd.DataFrame) -> str:
        for candidate in ("solution", "Solution", "gold_solution", "answer"):
            if candidate in df.columns:
                return candidate
        # otherwise read it from the nested JSON golds column
        return "solution"

    # Original
    print(f"\nLoading original: {args.original_xlsx}")
    if not args.original_xlsx.exists():
        raise FileNotFoundError(f"Original file not found: {args.original_xlsx}")
    df_orig = pd.read_excel(args.original_xlsx)
    sol_col_orig = _find_solution_col(df_orig)
    print(f"  {len(df_orig)} rows  |  solution column: '{sol_col_orig}'")
    print(f"  Columns: {df_orig.columns.tolist()}")

    print("\n===== BUILDING NoOp - ORIGINAL =====")
    df_noop_orig = build_noop_dataframe(
        df_orig,
        solution_col=sol_col_orig,
        seed=args.seed,
        max_attempts=args.max_attempts,
        label="original",
        check_solution_leakage=False,  # task+solution share vocabulary in CreativityBench
    )

    out_orig = args.output_dir / "CreativityBench_NoOp_original.xlsx"
    df_noop_orig.to_excel(out_orig, index=False)
    n_ok_orig   = int(df_noop_orig["noop_generated"].sum())
    n_fail_orig = int((~df_noop_orig["noop_generated"]).sum())
    print(f"  Saved: {out_orig}  ({n_ok_orig} ok, {n_fail_orig} failed)")

    # Symbolic
    print(f"\nLoading symbolic: {args.symbolic_xlsx}")
    if not args.symbolic_xlsx.exists():
        raise FileNotFoundError(f"Symbolic file not found: {args.symbolic_xlsx}")
    df_sym = pd.read_excel(args.symbolic_xlsx)
    sol_col_sym = _find_solution_col(df_sym)
    print(f"  {len(df_sym)} rows  |  solution column: '{sol_col_sym}'")
    print(f"  Columns: {df_sym.columns.tolist()}")

    print("\n===== BUILDING NoOp - SYMBOLIC =====")
    df_noop_sym = build_noop_dataframe(
        df_sym,
        solution_col=sol_col_sym,
        seed=args.seed,
        max_attempts=args.max_attempts,
        label="symbolic",
        check_solution_leakage=False,  # task+solution share vocabulary in CreativityBench
    )

    out_sym = args.output_dir / "CreativityBench_NoOp_symbolic.xlsx"
    df_noop_sym.to_excel(out_sym, index=False)
    n_ok_sym   = int(df_noop_sym["noop_generated"].sum())
    n_fail_sym = int((~df_noop_sym["noop_generated"]).sum())
    print(f"  Saved: {out_sym}  ({n_ok_sym} ok, {n_fail_sym} failed)")

    # Summary
    print(f"\n{'='*55}")
    print("CREATIVITYBENCH NoOp SUMMARY")
    print(f"{'='*55}")
    print(f"  Original : {n_ok_orig:4d} generated  |  {n_fail_orig:3d} failed  "
          f"({n_ok_orig/(n_ok_orig+n_fail_orig)*100:.1f}%)")
    print(f"  Symbolic : {n_ok_sym:4d} generated  |  {n_fail_sym:3d} failed  "
          f"({n_ok_sym/(n_ok_sym+n_fail_sym)*100:.1f}%)")
    print("\nOutput files:")
    print(f"  {out_orig}")
    print(f"  {out_sym}")
    print("\nNew columns added to each file:")
    print("  task_NoOp      - task field with 1 distractor sentence inserted")
    print("  problem_NoOp   - full problem field rebuilt with task_NoOp")
    print("  noop_task_type - template pool used (object/planning/causal/retrieval/generic)")
    print("  noop_generated - True if injection succeeded")
    print("\nUse `problem_NoOp` as the input column for inference.")
    print("Filter `noop_generated == True` before running inference.")


if __name__ == "__main__":
    main()