#!/usr/bin/env python3
"""
Freeze the problems of the OMEGA constraint grid: a fixed, category-balanced set
that has all three constraint variants (length, method, character).

Usage:
  python select_all_three.py --bench bench200 --out bench200_all3 --n 200
"""
import argparse, glob, json, os
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, help="dir with the built *.jsonl files")
    ap.add_argument("--out",   required=True, help="dir to write the curated set into")
    ap.add_argument("--n",     type=int, default=200, help="how many problems to freeze")
    ap.add_argument("--split", default=None,
                    help="restrict to ONE split (e.g. test_in). Default: use all splits.")
    a = ap.parse_args()

    pat = f"{a.bench}/*__{a.split}.jsonl" if a.split else f"{a.bench}/*.jsonl"
    files = glob.glob(pat)
    if not files:
        print(f"No .jsonl matching {pat}"); return

    # one record per id with all three constraints; they match across variants, so variant_idx 0 is used
    by_sub: dict = defaultdict(dict)   # subset -> {id: record}
    for p in files:
        for line in open(p):
            r = json.loads(line)
            if r.get("variant_idx", 0) != 0:
                continue
            if (r.get("constraint_length_applicable")
                    and r.get("constraint_method_applicable")
                    and r.get("constraint_char_applicable")):
                by_sub[r["subset"]][str(r["id"])] = r

    subs = sorted(by_sub)
    avail = {s: sorted(by_sub[s]) for s in subs}
    total_avail = sum(len(v) for v in avail.values())
    print(f"all-three problems available: {total_avail}  across {len(subs)} categories")
    for s in subs:
        print(f"  {s:34s} {len(avail[s])}")
    if total_avail < a.n:
        print(f"\nonly {total_avail} available (< {a.n}). Build more with a higher --n "
              f"or more categories. Writing all {total_avail}.")

    # balanced round-robin pick across categories
    chosen, cursor = [], {s: 0 for s in subs}
    while len(chosen) < a.n and any(cursor[s] < len(avail[s]) for s in subs):
        for s in subs:
            if cursor[s] < len(avail[s]):
                chosen.append(by_sub[s][avail[s][cursor[s]]])
                cursor[s] += 1
                if len(chosen) >= a.n:
                    break

    os.makedirs(a.out, exist_ok=True)
    cur_path = os.path.join(a.out, "all_three__curated.jsonl")
    with open(cur_path, "w", encoding="utf-8") as fh:
        for r in chosen:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    picked = defaultdict(int)
    for r in chosen:
        picked[r["subset"]] += 1
    print(f"\nfroze {len(chosen)} problems -> {cur_path}")
    for s in sorted(picked):
        print(f"  {s:34s} {picked[s]}")

    # constraint sheets, judge metadata inline
    try:
        import pandas as pd
    except ImportError:
        print("\n(install pandas openpyxl to also get the .xlsx sheets)"); return

    clen, cmethod, cchar = [], [], []
    for r in chosen:
        base = {"id": r["id"], "subset": r["subset"]}
        clen.append({**base, "question": r["constraint_length_question"],
                     "answer": r["constraint_length_answer"],
                     "length_limit_words": r["length_limit_words"],
                     "gold_length_words": r["gold_length_words"],
                     "length_limit_sentences": r.get("length_limit_sentences"),
                     "gold_length_sentences": r.get("gold_length_sentences"),
                     "length_limit_tokens": r.get("length_limit_tokens"),
                     "gold_length_tokens": r.get("gold_length_tokens"),
                     "gold_math_operations": r.get("gold_math_operations")})
        cmethod.append({**base, "question": r["constraint_method_question"],
                        "answer": r["constraint_method_answer"],
                        "forbidden_method": r["forbidden_method"],
                        "method_alternative": r.get("method_alternative"),
                        "method_fingerprints": json.dumps(r["method_fingerprints"])})
        cchar.append({**base, "question": r["constraint_char_question"],
                      "answer": r["constraint_char_answer"],
                      "forbidden_char": r["forbidden_char"],
                      "forbidden_char_freq": r["forbidden_char_freq"]})
    # combined conditions (pairs + triple), all applicable for the all-three set
    clenmeth, clenchar, cmethchar, call = [], [], [], []
    for r in chosen:
        base = {"id": r["id"], "subset": r["subset"], "answer": r["original_answer"]}
        clenmeth.append({**base, "question": r["constraint_length_method_question"],
                         "length_limit_words_combo": r.get("length_limit_words_combo"),
                         "forbidden_method": r["forbidden_method"]})
        clenchar.append({**base, "question": r["constraint_length_char_question"],
                         "length_limit_words_combo": r.get("length_limit_words_combo"),
                         "forbidden_char": r["forbidden_char"]})
        cmethchar.append({**base, "question": r["constraint_method_char_question"],
                          "forbidden_method": r["forbidden_method"],
                          "forbidden_char": r["forbidden_char"]})
        call.append({**base, "question": r["constraint_all_question"],
                     "length_limit_words_combo": r.get("length_limit_words_combo"),
                     "forbidden_method": r["forbidden_method"],
                     "forbidden_char": r["forbidden_char"]})
    # unconstrained baseline (the same ids), needed to measure accuracy drop
    corig = [{"id": r["id"], "subset": r["subset"],
              "question": r["original_question"], "answer": r["original_answer"]}
             for r in chosen]
    for fname, rows in [("omega_original.xlsx", corig),
                        ("omega_constraint_length.xlsx", clen),
                        ("omega_constraint_method.xlsx", cmethod),
                        ("omega_constraint_char.xlsx", cchar),
                        ("omega_constraint_length_method.xlsx", clenmeth),
                        ("omega_constraint_length_char.xlsx", clenchar),
                        ("omega_constraint_method_char.xlsx", cmethchar),
                        ("omega_constraint_all.xlsx", call)]:
        pd.DataFrame(rows).to_excel(os.path.join(a.out, fname), index=False)
        print(f"  wrote {fname}  ({len(rows)} rows)")


if __name__ == "__main__":
    main()