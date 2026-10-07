#!/usr/bin/env python3
"""Report where the MacGyver symbolic pipeline loses problems and why."""

from __future__ import annotations

import argparse

import re
from pathlib import Path

import pandas as pd

from macgyver_symbolic_pipeline import (
    apply_all_symbolic_replacements,
    build_placeholder_pattern,
    family_key,
    fix_articles,
    load_dataset,
    load_json_dict,
    sorted_rules,
    stable_hash,
)


def which_bad_pattern(text):
    bad_patterns = {
        "duplicate_word": r"\b(\w+)\s+\1\b",
        "with_piece_of": r"\bwith piece of\b",
        "article_aa": r"\ba a\b",
        "article_anan": r"\ban an\b",
        "article_aan": r"\ba an\b",
        "article_ana": r"\ban a\b",
        "the_the": r"\bthe the\b",
        "of_of": r"\bof of\b",
        "in_in": r"\bin in\b",
        "to_to": r"\bto to\b",
        "plastic_material": r"\bplastic material\b",
        "rubber_material": r"\brubber material\b",
        "glass_piece": r"\bglass piece\b",
        "very_battery": r"\bvery battery\b",
        "roll_sheet_paper": r"\broll of sheet of paper\b",
        "toy_elastic_ball": r"\btoy elastic band ball\b",
        "a_coffee_beans": r"\ba coffee beans\b",
        "roll_piece_paper": r"\broll of piece of paper\b",
        "garden_room_door": r"\bgarden room door\b",
        "room_door": r"\broom door\b",
        "very_spare_battery": r"\bvery spare battery\b",
        "a_socks": r"\ba socks\b",
        "cardbox": r"\bcardbox\b",
        "absorbant": r"\babsorbant\b",
    }
    triggered = [name for name, pat in bad_patterns.items()
                 if re.search(pat, text, re.IGNORECASE)]
    return triggered if triggered else []


def diagnose(args):
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    symbolic_rules = load_json_dict(args.symbolic_rules_json)
    slot_values = load_json_dict(args.slot_values_json)
    df = load_dataset(args.input_excel)

    rules = sorted_rules(symbolic_rules)
    print(f"Rules: {len(symbolic_rules)} phrases -> {len(set(symbolic_rules.values()))} symbols; "
          f"slot values: {len(slot_values)} symbols")

    solvable = df[df["Solvable?"].astype(str).str.strip() == "Yes"].copy()
    print(f"Solvable rows: {len(solvable)}")

    # A: zero-coverage problems (no rule matched)
    results = solvable["Problem"].fillna("").astype(str).apply(
        lambda t: apply_all_symbolic_replacements(t, rules)
    )
    solvable = solvable.copy()
    solvable["Problem_symbolic"] = results.apply(lambda x: x[0])
    solvable["num_replacements"] = results.apply(lambda x: x[3])
    solvable["symbolic_changed"] = solvable["num_replacements"] > 0

    zero_coverage = solvable[~solvable["symbolic_changed"]].copy()
    print(f"\n[A] Zero-coverage problems (no rule matched): {len(zero_coverage)}")

    # Frequent unmatched words and n-grams are candidates for new rules
    word_freq: dict = {}
    for text in zero_coverage["Problem"].fillna("").astype(str):
        words = re.findall(r"\b[a-z]{3,}\b", text.lower())
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words) - 1)]
        trigrams = [f"{words[i]} {words[i+1]} {words[i+2]}" for i in range(len(words) - 2)]
        for w in words + bigrams + trigrams:
            word_freq[w] = word_freq.get(w, 0) + 1

    stopwords = {"the", "and", "for", "with", "that", "this", "you", "use",
                 "can", "are", "have", "has", "from", "they", "will", "not",
                 "but", "your", "there", "what", "how", "all", "one", "into",
                 "out", "its", "also", "then", "than", "any", "she", "his",
                 "her", "him", "make", "using", "need", "want"}
    rule_phrases = set(k.lower() for k in symbolic_rules)

    candidates = {
        w: c for w, c in word_freq.items()
        if c >= args.min_candidate_frequency
        and w not in stopwords
        and w not in rule_phrases
        and not any(w in rp for rp in rule_phrases)
    }
    top_candidates = sorted(candidates.items(), key=lambda x: -x[1])[:args.top_candidates]

    zero_df = zero_coverage[["ID", "Problem", "Unconventional?"]].copy()
    zero_df.to_excel(output_dir / "A_zero_coverage_problems.xlsx", index=False)

    cand_df = pd.DataFrame(top_candidates, columns=["phrase", "frequency"])
    cand_df.to_excel(output_dir / "A_zero_coverage_candidate_phrases.xlsx", index=False)

    print("  -> Saved to A_zero_coverage_problems.xlsx")
    print("  -> Top unmatched phrases (candidate new rules):")
    for phrase, freq in top_candidates[:args.print_candidates]:
        print(f"      '{phrase}' appears {freq}x")

    # B: quality_ok failures, checked on the first variant create_variants would build
    placeholder_pat = build_placeholder_pattern(slot_values)

    quality_fail_rows = []
    for _, row in solvable[solvable["symbolic_changed"]].iterrows():
        template = row["Problem_symbolic"]
        slots = placeholder_pat.findall(template)
        if not slots:
            continue
        unique_slots = list(dict.fromkeys(slots))

        variant = template
        for slot in unique_slots:
            base_slot = slot.partition("__V")[0]
            vals = slot_values.get(base_slot, [])
            if not vals:
                continue
            slot_offset = stable_hash(family_key(base_slot)) % len(vals)
            fill = vals[slot_offset]
            variant = re.sub(r"\b" + re.escape(slot) + r"\b", fill, variant)
        variant = fix_articles(variant).strip()

        bad_patterns_hit = which_bad_pattern(variant)
        has_symbol_left = bool(re.search(r"[A-Z]{2,}_[A-Z]", variant))
        word_count = len(variant.split())
        solution_missing = not str(row.get("Solution", "")).strip()

        if bad_patterns_hit or has_symbol_left or word_count < 8 or solution_missing:
            quality_fail_rows.append({
                "ID": row["ID"],
                "Problem": row["Problem"],
                "Template": template,
                "Variant": variant,
                "Unconventional?": row.get("Unconventional?"),
                "fail_bad_pattern": str(bad_patterns_hit) if bad_patterns_hit else "",
                "fail_symbol_left": has_symbol_left,
                "fail_too_short": word_count < 8,
                "fail_solution_missing": solution_missing,
                "word_count": word_count,
            })

    quality_df = pd.DataFrame(quality_fail_rows)
    if not quality_df.empty:
        quality_df.to_excel(output_dir / "B_quality_failures.xlsx", index=False)
        print(f"\n[B] Quality failures (variant fails quality_ok): {len(quality_df)}")
        print("  -> Saved to B_quality_failures.xlsx")
        if "fail_bad_pattern" in quality_df.columns:
            # Count by pattern type
            all_patterns = []
            for v in quality_df["fail_bad_pattern"]:
                if v:
                    all_patterns.extend(v.strip("[]'").replace("'", "").split(", "))
            from collections import Counter
            pat_counts = Counter(all_patterns)
            print("  -> Bad pattern breakdown:")
            for pat, cnt in pat_counts.most_common():
                print(f"      {pat}: {cnt}")
        print(f"  -> too_short failures: {quality_df['fail_too_short'].sum()}")
        print(f"  -> symbol_left failures: {quality_df['fail_symbol_left'].sum()}")
    else:
        print("\n[B] Quality failures: 0")

    # C: slots that produce no variant (symbol in template but no slot_values entry)
    missing_slots = set()
    for _, row in solvable[solvable["symbolic_changed"]].iterrows():
        template = row["Problem_symbolic"]
        symbols_in_template = re.findall(r"\b([A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+)\b", template)
        for sym in symbols_in_template:
            if sym not in slot_values:
                missing_slots.add(sym)

    if missing_slots:
        print(f"\n[C] Symbols in templates with NO slot_values entry: {sorted(missing_slots)}")
    else:
        print("\n[C] All symbols in templates have slot_values entries OK")

    # D: coverage per Unconventional? category
    print("\n[D] Coverage by Unconventional? category:")
    for cat, group in solvable.groupby("Unconventional?", dropna=False):
        changed = group["symbolic_changed"].sum()
        total = len(group)
        print(f"  {str(cat):20s}: {changed}/{total} have replacements ({100*changed/total:.0f}%)")

    # E: replacement count distribution
    print("\n[E] Replacement count distribution (unconventional + changed only):")
    unc_changed = solvable[
        solvable["symbolic_changed"] &
        (solvable["Unconventional?"].astype(str).str.strip() == "unconventional")
    ]
    dist = unc_changed["num_replacements"].value_counts().sort_index()
    for n, count in dist.items():
        bar = "█" * min(int(count / 5), 40)
        print(f"  {int(n):2d} replacements: {count:4d} problems  {bar}")

    print("\n=== SUMMARY ===")
    print(f"  Zero-coverage problems:           {len(zero_coverage)}")
    print(f"  Quality failures:                 {len(quality_fail_rows)}")
    print(f"  Potential additional variants:    ~{len(zero_coverage) + len(quality_fail_rows)}")
    print(f"\nFiles written to: {output_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Diagnose pipeline quality losses.")
    parser.add_argument("--input-excel", required=True, type=Path)
    parser.add_argument("--symbolic-rules-json", required=True, type=Path)
    parser.add_argument("--slot-values-json", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--top-candidates", type=int, default=40,
                        help="candidate phrases written to A_zero_coverage_candidate_phrases.xlsx")
    parser.add_argument("--print-candidates", type=int, default=20,
                        help="candidate phrases printed")
    parser.add_argument("--min-candidate-frequency", type=int, default=2,
                        help="occurrences in zero-coverage problems for a phrase to be a candidate")
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()