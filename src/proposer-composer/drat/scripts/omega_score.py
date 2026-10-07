#!/usr/bin/env python3
"""Deterministic scoring for omega and omnimath (CPU only, no LLM judge).

Writes per_rep and per_item sheets. The main metric is strict_success: a
correct answer with every constraint met.

Usage:
    python drat/scripts/omega_score.py \\
        --responses drat/outputs/omega/syn/char__qwen32__q17_plain.xlsx \\
        --out drat/outputs/omega/final/char__qwen32__q17_plain.xlsx
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

COMPONENTS = ["correct", "correct_loose", "has_boxed",
              "ok_length", "ok_char", "ok_char_literal", "ok_method",
              "ok_constraints", "strict_success", "strict_success_literal"]


def score_file(responses_path, omega_dir=oc.OMEGA_DIR,
               case_sensitive_char=False, expect_items=None, expect_reps=None,
               allow_partial=False):
    resp = pd.read_excel(responses_path)
    for c in ("id", "variant", "rep", "response"):
        if c not in resp.columns:
            raise KeyError(f"{responses_path}: missing column {c!r}")
    resp["id"] = resp["id"].astype(str)
    resp["response"] = resp["response"].fillna("")

    tags = set(resp["variant"].astype(str))
    if len(tags) != 1:
        raise ValueError(f"{responses_path}: mixed variants {tags}")
    tag = tags.pop()

    items = oc.load_variant(tag, omega_dir).set_index("id")
    missing = set(resp["id"]) - set(items.index)
    if missing:
        raise ValueError(f"{responses_path}: {len(missing)} response ids are "
                         f"not in {oc.FILES[tag]}, e.g. {sorted(missing)[:3]}")
    covered = set(resp["id"])
    if allow_partial:
        # smoke tests only; the launchers never pass it
        print(f"[score] !! --allow-partial: scoring {len(covered)}/{len(items)} "
              f"items. This output is NOT a valid condition.")
        expect_items = expect_reps = None
    elif len(covered) != len(items):
        raise ValueError(f"{responses_path}: covers {len(covered)} items but "
                         f"{oc.FILES[tag]} has {len(items)} -- incomplete run")
    if expect_items and len(covered) != expect_items:
        raise ValueError(f"expected {expect_items} items, got {len(covered)}")

    per_rep = []
    for r in resp.itertuples():
        row = items.loc[r.id]
        rec = oc.score_response(
            {"id": r.id, "subset": row["subset"], "variant": tag,
             "answer": row["answer"], "limit_words": row["limit_words"],
             "forbidden_char": row["forbidden_char"],
             "char_clash": row["char_clash"],
             "fingerprints": row["fingerprints"]},
            r.response, case_sensitive_char=case_sensitive_char)
        rec["rep"] = r.rep
        # keep gen_tokens and hit_cap so a response cut off at the token cap
        # can be told apart from a wrong answer
        gt = getattr(r, "gen_tokens", None)
        rec["gen_tokens"] = -1 if gt is None or pd.isna(gt) else int(gt)
        hc = getattr(r, "hit_cap", None)
        rec["hit_cap"] = False if hc is None or pd.isna(hc) else bool(hc)
        per_rep.append(rec)
    prdf = pd.DataFrame(per_rep)

    counts = prdf.groupby("id")["rep"].count()
    if expect_reps and not (counts == expect_reps).all():
        raise ValueError(f"{responses_path}: rep counts vary "
                         f"({counts.min()}-{counts.max()}), expected {expect_reps}")

    pi = (prdf.groupby(["id", "subset", "variant", "char_clash"])[COMPONENTS]
          .mean().reset_index())
    pi["n_reps"] = prdf.groupby("id")["rep"].count().reindex(pi["id"]).values
    pi["mean_words"] = (prdf.groupby("id")["n_words"].mean()
                        .reindex(pi["id"]).values)
    pi["hit_cap"] = (prdf.groupby("id")["hit_cap"].mean()
                     .reindex(pi["id"]).values)
    return prdf, pi, tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--char-case-sensitive", action="store_true")
    ap.add_argument("--expect-items", type=int, default=oc.N_ITEMS_EXPECTED)
    ap.add_argument("--expect-reps", type=int, default=0)
    ap.add_argument("--allow-partial", action="store_true",
                    help="smoke tests only: score fewer items than the condition sheet")
    args = ap.parse_args()

    prdf, pi, tag = score_file(
        args.responses, args.omega_dir, args.char_case_sensitive,
        expect_items=args.expect_items or None,
        expect_reps=args.expect_reps or None,
        allow_partial=args.allow_partial)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        prdf.drop(columns=["response"]).to_excel(
            xw, sheet_name="per_rep", index=False)
        pi.to_excel(xw, sheet_name="per_item", index=False)

    n = len(pi)
    print(f"[score] {Path(args.responses).name}  variant={tag}  items={n}  "
          f"reps={int(pi['n_reps'].iloc[0])}")
    for c in COMPONENTS:
        print(f"   {c:16s} {pi[c].mean():.4f}")
    print(f"   {'mean_words':16s} {pi['mean_words'].mean():.1f}")
    cap = float(pi["hit_cap"].mean())
    print(f"   {'hit_cap':16s} {cap:.4f}")
    if cap > 0.10:
        print(f"[score] !! {cap:.1%} of responses were cut off at the token "
              f"cap. On this variant `correct` and `has_boxed` are biased low; "
              f"raise --max-new-tokens before quoting them.")
    print(f"[score] wrote {args.out}")


if __name__ == "__main__":
    main()
