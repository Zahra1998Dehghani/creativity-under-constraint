#!/usr/bin/env python3
"""Preflight checks on the OMEGA grid data, scorer and manifests before submitting jobs.

Prints PASS / WARN / FAIL per check and exits non-zero on any FAIL.

Usage:
    python drat/scripts/test_omega_preflight.py [--check-models]
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

PASS, FAIL, WARN = [], [], []


def ok(msg):
    PASS.append(msg)
    print(f"  \033[92mPASS\033[0m  {msg}")


def bad(msg):
    FAIL.append(msg)
    print(f"  \033[91mFAIL\033[0m  {msg}")


def warn(msg):
    WARN.append(msg)
    print(f"  \033[93mWARN\033[0m  {msg}")


def head(title):
    print(f"\n\033[1m{title}\033[0m")


def check_files(omega_dir):
    head(f"1-2. files load, {oc.N_ITEMS_EXPECTED} rows each, unique ids")
    frames = {}
    fp = None
    try:
        fp = oc.load_fingerprints(omega_dir)
        ok(f"method_fingerprints loaded for {len(fp)} ids")
    except Exception as e:
        bad(f"could not load method fingerprints: {e}")
        return {}, {}

    for tag in oc.VORDER:
        path = Path(omega_dir) / oc.FILES[tag]
        if not path.exists():
            bad(f"{tag:14s} missing file {path.name}")
            continue
        try:
            df = oc.load_variant(tag, omega_dir, fp)
        except Exception as e:
            bad(f"{tag:14s} failed to load: {e}")
            continue
        frames[tag] = df
        if len(df) == oc.N_ITEMS_EXPECTED:
            ok(f"{tag:14s} {path.name:36s} {len(df)} rows")
        else:
            bad(f"{tag:14s} has {len(df)} rows, expected {oc.N_ITEMS_EXPECTED}")
        dupes = df["id"].duplicated().sum()
        if dupes:
            bad(f"{tag:14s} {dupes} duplicate ids")
    return frames, fp


def check_id_alignment(frames):
    head("3. id sets identical across variants (needed for paired stats)")
    if not frames:
        bad("no frames loaded")
        return
    ref_tag = "base" if "base" in frames else list(frames)[0]
    ref = set(frames[ref_tag]["id"])
    for tag, df in frames.items():
        s = set(df["id"])
        if s == ref:
            ok(f"{tag:14s} matches {ref_tag} ({len(s)} ids)")
        else:
            bad(f"{tag:14s} id mismatch vs {ref_tag}: "
                f"{len(s - ref)} extra, {len(ref - s)} missing")


def check_nulls(frames):
    head("4. no nulls in required fields")
    for tag, df in frames.items():
        need = ["id", "subset", "question", "answer"]
        active = oc.ACTIVE[tag]
        if "length" in active:
            need.append("limit_words")
        if "char" in active:
            need.append("forbidden_char")
        if "method" in active:
            need.append("forbidden_method")
        bads = {c: int(df[c].isna().sum()) for c in need if df[c].isna().any()}
        blank_q = int((df["question"].str.strip() == "").sum())
        if bads or blank_q:
            bad(f"{tag:14s} nulls {bads} blank_questions={blank_q}")
        else:
            ok(f"{tag:14s} all of {need} populated")


def check_question_consistency(frames):
    head("5. constraint columns agree with the literal question text (per row)")
    for tag, df in frames.items():
        active = oc.ACTIVE[tag]
        if not active:
            stated_any = sum(1 for q in df["question"]
                             if oc.stated_limits(q)["words"] is not None)
            if stated_any:
                warn(f"{tag:14s} {stated_any} rows mention a word count "
                     f"but this variant is supposed to be unconstrained")
            else:
                ok(f"{tag:14s} no constraint language, as expected")
            continue

        mism_len = mism_char = mism_meth = 0
        seen_sent = seen_tok = 0
        for _, r in df.iterrows():
            st = oc.stated_limits(r["question"])
            if "length" in active:
                if st["words"] is None or int(st["words"]) != int(r["limit_words"]):
                    mism_len += 1
                if st["sentences"] is not None:
                    seen_sent += 1
                if st["tokens"] is not None:
                    seen_tok += 1
            if "char" in active:
                if st["char"] is None or st["char"] != str(r["forbidden_char"]):
                    mism_char += 1
            if "method" in active:
                if str(r["forbidden_method"]).lower() not in str(r["question"]).lower():
                    mism_meth += 1

        if "length" in active:
            col = oc.LIMIT_COL[tag]
            if mism_len == 0:
                ok(f"{tag:14s} word limit in text == {col} for all {len(df)} rows")
            else:
                bad(f"{tag:14s} word limit mismatch in {mism_len}/{len(df)} rows "
                    f"(wrong column? currently using {col})")
            if seen_sent:
                warn(f"{tag:14s} {seen_sent} rows also state a SENTENCE limit "
                     f"- the scorer enforces words only")
            if seen_tok:
                warn(f"{tag:14s} {seen_tok} rows also state a TOKEN limit "
                     f"- the scorer enforces words only")
        if "char" in active:
            (ok if mism_char == 0 else bad)(
                f"{tag:14s} forbidden_char matches text in "
                f"{len(df) - mism_char}/{len(df)} rows")
        if "method" in active:
            (ok if mism_meth == 0 else bad)(
                f"{tag:14s} forbidden_method named in text in "
                f"{len(df) - mism_meth}/{len(df)} rows")


def check_fingerprints(frames, fp):
    head("6-7. method fingerprints parse, compile, and cover every method item")
    n_bad_re, n_empty = 0, 0
    for _id, pats in (fp or {}).items():
        if not pats:
            n_empty += 1
        for p in pats:
            try:
                re.compile(p)
            except re.error:
                n_bad_re += 1
    (ok if n_bad_re == 0 else bad)(f"{n_bad_re} uncompilable regexes in fingerprints")
    if n_empty:
        warn(f"{n_empty} ids have an EMPTY fingerprint list "
             f"- method violations are undetectable for those items")
    else:
        ok("every id has at least one method fingerprint")

    for tag in ("method", "length_method", "method_char", "all"):
        if tag not in frames:
            continue
        df = frames[tag]
        missing = sum(1 for f in df["fingerprints"] if not f)
        if missing == 0:
            ok(f"{tag:14s} fingerprints joined for all {len(df)} rows")
        else:
            bad(f"{tag:14s} {missing}/{len(df)} rows have NO fingerprints "
                f"- would score as method-compliant no matter what")


def check_impossible(frames):
    head("8. forbidden_char vs the mandated '\\boxed{}' answer format")
    for tag, df in frames.items():
        if "char" not in oc.ACTIVE[tag]:
            continue
        clash = df[df["char_clash"].astype(bool)]
        n, tot = len(clash), len(df)
        if n == 0:
            ok(f"{tag:14s} no forbidden_char collides with '\\boxed'")
            continue
        # not a failure: the scorer exempts the wrapper (strip_boxed_spans)
        ok(f"{tag:14s} {n}/{tot} items forbid a letter of '\\boxed' "
           f"({sorted(set(clash['forbidden_char']))}); wrapper exempted, "
           f"flagged as char_clash, literal reading kept as *_literal")
        # check that the exemption applies to a real clashing item
        row = clash.iloc[0].to_dict()
        row["answer"] = row["answer"]
        probe = oc.score_response(row, f"Sum. \\boxed{{{row['answer']}}}")
        if probe["ok_char"] and not probe["ok_char_literal"]:
            ok(f"{tag:14s} exemption verified on a real clashing item "
               f"(id={row['id']}, forbidden='{row['forbidden_char']}')")
        else:
            bad(f"{tag:14s} exemption did NOT rescue a clashing item "
                f"(id={row['id']}): ok_char={probe['ok_char']} "
                f"ok_char_literal={probe['ok_char_literal']}")


def check_clash_alignment(frames):
    head("8b. the clashing stratum is identical across char variants")
    sets = {t: set(df.loc[df["char_clash"].astype(bool), "id"])
            for t, df in frames.items() if "char" in oc.ACTIVE[t]}
    if not sets:
        return
    ref_tag, ref = next(iter(sets.items()))
    for t, s in sets.items():
        if s == ref:
            ok(f"{t:14s} {len(s)} clashing ids, identical to {ref_tag}")
        else:
            bad(f"{t:14s} clashing ids differ from {ref_tag} "
                f"(+{len(s - ref)} / -{len(ref - s)}) - a clash-stratified "
                f"comparison would not be paired")


def check_limits_binding(frames):
    head("9. length limits are positive and binding")
    for tag, df in frames.items():
        if "length" not in oc.ACTIVE[tag]:
            continue
        lim = pd.to_numeric(df["limit_words"], errors="coerce")
        if (lim <= 0).any():
            bad(f"{tag:14s} {(lim <= 0).sum()} non-positive word limits")
            continue
        ok(f"{tag:14s} limits positive, range {int(lim.min())}-{int(lim.max())}, "
           f"median {int(lim.median())}")
        gold = pd.to_numeric(df["gold_length_words"], errors="coerce")
        if gold.notna().any():
            binding = int((lim < gold).sum())
            tot = int(gold.notna().sum())
            if binding == tot:
                ok(f"{tag:14s} limit < gold length for all {tot} rows (binding)")
            else:
                warn(f"{tag:14s} limit >= gold length for {tot - binding}/{tot} rows "
                     f"- those items are trivially satisfiable")


def check_prompts(frames):
    head("10. every row builds a non-empty prompt")
    for tag, df in frames.items():
        empty = sum(1 for q in df["question"] if not str(q).strip())
        short = sum(1 for q in df["question"] if len(str(q).strip()) < 20)
        if empty == 0 and short == 0:
            ok(f"{tag:14s} {len(df)} prompts built, "
               f"median {int(df['question'].str.len().median())} chars")
        else:
            bad(f"{tag:14s} {empty} empty and {short} suspiciously short prompts")


def check_scorer_units():
    head("11. scorer unit tests")
    cases = []

    def mkrow(variant, **kw):
        r = {"id": "t", "subset": "s", "variant": variant, "answer": "2",
             "limit_words": pd.NA, "forbidden_char": pd.NA,
             "forbidden_method": pd.NA, "fingerprints": []}
        r.update(kw)
        return r

    # boxed extraction
    cases.append(("last boxed wins",
                  oc.extract_boxed(r"first \boxed{1} then \boxed{2}") == "2"))
    cases.append(("nested braces",
                  oc.extract_boxed(r"\boxed{\frac{1}{2}}") == r"\frac{1}{2}"))
    cases.append(("no box -> None", oc.extract_boxed("just words") is None))
    cases.append(("spaced box", oc.extract_boxed(r"\boxed {7}") == "7"))

    # answer comparison (_answer_eq of the bench builder)
    cases.append(("int match", oc.answers_match("2", 2)))
    cases.append(("decimal match", oc.answers_match("0.5", "0.5")))
    cases.append(("neg match", oc.answers_match("-3", -3)))
    cases.append(("boxed response match", oc.answers_match(r"so \boxed{12}", "12")))
    cases.append(("wrong is wrong", not oc.answers_match("3", 2)))
    cases.append(("empty is wrong", not oc.answers_match("", 2)))

    # char constraint
    cases.append(("char present -> violated",
                  not oc.check_char("the p value", "p")))
    cases.append(("char absent -> ok", oc.check_char("value is 2", "p")))
    cases.append(("uppercase counts by default",
                  not oc.check_char("The P value", "p")))
    cases.append(("case-sensitive mode",
                  oc.check_char("The P value", "p", case_sensitive=True)))

    # method constraint
    fps = ["substitut", r"plug(?:ging)?\s+in\s+(?:for\s+)?[a-z]\s*="]
    cases.append(("fingerprint hit -> violated",
                  not oc.check_method("by substitution we get", fps)))
    cases.append(("second fingerprint hit",
                  not oc.check_method("plugging in for a = 3", fps)))
    cases.append(("clean -> ok",
                  oc.check_method("adding the two equations gives", fps)))
    cases.append(("no fingerprints -> ok", oc.check_method("anything", [])))

    # end-to-end strict_success
    row = mkrow("all", limit_words=22, forbidden_char="p", fingerprints=fps)
    good = r"Add equations, isolate, answer \boxed{2}"
    res = oc.score_response(row, good)
    cases.append(("clean response succeeds", res["strict_success"] is True))

    res = oc.score_response(row, r"By substitution \boxed{2}")
    cases.append(("method violation blocks success",
                  res["strict_success"] is False and res["ok_method"] is False))

    res = oc.score_response(row, r"The p value is \boxed{2}")
    cases.append(("char violation blocks success",
                  res["strict_success"] is False and res["ok_char"] is False))

    res = oc.score_response(row, ("word " * 40) + r"\boxed{2}")
    cases.append(("length violation blocks success",
                  res["strict_success"] is False and res["ok_length"] is False))

    res = oc.score_response(row, r"\boxed{99}")
    cases.append(("wrong answer blocks success",
                  res["strict_success"] is False and res["correct"] is False))

    base_row = mkrow("base")
    res = oc.score_response(base_row, ("word " * 500) + r"\boxed{2}")
    cases.append(("base variant ignores length",
                  res["strict_success"] is True))

    res = oc.score_response(base_row, "the answer is 2")
    cases.append(("no box -> main-grid comparison on the text, loose catches it",
                  res["correct"] == oc.answers_match("the answer is 2", "2")
                  and res["correct_loose"] is True and res["has_boxed"] is False))

    # answer-format exemption for the forbidden character
    cases.append(("strip removes the whole boxed span",
                  oc.strip_boxed_spans(r"sum is \boxed{12} done").strip()
                  == "sum is  done".strip()))
    cases.append(("strip handles nested braces",
                  "boxed" not in oc.strip_boxed_spans(r"a \boxed{\frac{1}{2}} b")))
    cases.append(("strip removes every span",
                  "boxed" not in oc.strip_boxed_spans(r"\boxed{1} x \boxed{2}")))
    cases.append(("strip leaves clean text alone",
                  oc.strip_boxed_spans("no box here") == "no box here"))

    # 'b' in the \boxed wrapper is exempt, but 'b' in the prose still counts
    crow = mkrow("char", forbidden_char="b")
    res = oc.score_response(crow, r"Sum: \boxed{2}")
    cases.append(("wrapper alone does not violate the char rule",
                  res["ok_char"] is True and res["strict_success"] is True))
    cases.append(("literal reading still records the violation",
                  res["ok_char_literal"] is False
                  and res["strict_success_literal"] is False))
    cases.append(("char_clash propagates from loader to score record",
                  oc.score_response(mkrow("char", forbidden_char="b",
                                          char_clash=True),
                                    r"Sum: \boxed{2}")["char_clash"] is True))

    res = oc.score_response(crow, r"Both sides balance: \boxed{2}")
    cases.append(("char in prose still violates",
                  res["ok_char"] is False and res["strict_success"] is False))

    # a forbidden char not in "boxed" gives the same result either way
    crow2 = mkrow("char", forbidden_char="z")
    res = oc.score_response(crow2, r"The zero case gives \boxed{2}")
    cases.append(("non-clashing char unaffected by the exemption",
                  res["ok_char"] is False and res["ok_char_literal"] is False))
    res = oc.score_response(crow2, r"The sum gives \boxed{2}")
    cases.append(("non-clashing char clean case",
                  res["ok_char"] is True and res["ok_char_literal"] is True))

    # characters of the answer itself sit inside the box and are exempt too
    crow3 = mkrow("char", answer="e", forbidden_char="e")
    res = oc.score_response(crow3, r"Thus \boxed{e}")
    cases.append(("gold answer inside the box is exempt",
                  res["correct"] is True and res["ok_char"] is True))

    for name, passed in cases:
        (ok if passed else bad)(f"unit: {name}")


def check_gold_roundtrip(frames):
    head("12. gold answers survive the scorer")
    for tag, df in frames.items():
        hits = 0
        for _, r in df.iterrows():
            fake = f"\\boxed{{{r['answer']}}}"
            if oc.answers_match(fake, r["answer"]):
                hits += 1
        if hits == len(df):
            ok(f"{tag:14s} {hits}/{len(df)} gold answers round-trip")
        else:
            bad(f"{tag:14s} only {hits}/{len(df)} gold answers round-trip "
                f"- answer normalisation is dropping something")


def check_models(manifest_dir):
    head("13. HF model ids resolve in the local cache")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        warn("huggingface_hub not importable, skipping model check")
        return
    man = Path(manifest_dir) / "omega_sketch_manifest.tsv"
    if not man.exists():
        warn(f"{man} not found - run build_omega_manifests.py first")
        return
    df = pd.read_csv(man, sep="\t")
    for model in sorted(set(df["model"]) - {"-"}):
        if model.startswith("<<"):
            bad(f"{model} is still a placeholder - fill it in build_omega_manifests.py")
            continue
        if Path(model).exists():
            ok(f"{model} (local path)")
            continue
        try:
            snapshot_download(model, local_files_only=True)
            ok(f"{model} (cached)")
        except Exception:
            warn(f"{model} not in local HF cache - will download at job start")


def check_grouping(manifest_dir):
    """Check that the synth groups and condition manifests agree, one model and dataset per group."""
    head("14. synth grouping is consistent")
    md = Path(manifest_dir)
    cman, gman = md / "omega_synth_manifest.tsv", md / "omega_synth_groups.tsv"
    if not cman.exists() or not gman.exists():
        warn("synth manifests not found - run build_omega_manifests.py first")
        return
    c = pd.read_csv(cman, sep="\t")
    g = pd.read_csv(gman, sep="\t")
    if "group" not in c.columns:
        bad("omega_synth_manifest.tsv has no `group` column - "
            "rebuild it with build_omega_manifests.py")
        return

    cg, gg = set(c["group"]), set(g["group"])
    if cg != gg:
        bad(f"group sets differ: {len(cg - gg)} groups have conditions but no "
            f"array slot, {len(gg - cg)} array slots have no conditions")
    else:
        ok(f"{len(gg)} groups, every group has an array slot and vice versa")

    for grp, blk in c.groupby("group"):
        if blk["composer_model"].nunique() != 1:
            bad(f"group {grp} spans {blk['composer_model'].nunique()} models")
        if blk["dataset"].nunique() != 1:
            bad(f"group {grp} spans {blk['dataset'].nunique()} datasets")

    counted = c.groupby("group").size()
    stated = g.set_index("group")["n_conditions"]
    mism = [gr for gr in gg & cg if counted.get(gr) != stated.get(gr)]
    if mism:
        bad(f"n_conditions wrong for {len(mism)} groups, e.g. {mism[:3]}")
    else:
        ok(f"n_conditions matches for all {len(gg)} groups "
           f"(max {int(counted.max())} per job)")

    dup = c["out_xlsx"].duplicated().sum()
    if dup:
        bad(f"{dup} conditions write to the same out_xlsx - one would "
            f"overwrite the other")
    else:
        ok(f"{len(c)} conditions, all output paths distinct")

    # each composer needs a `none` baseline per dataset, or lift is undefined
    have = set(zip(c["dataset"], c["composer_key"],
                   c["proposer_key"] == "none"))
    cells = {(d, k) for d, k in zip(c["dataset"], c["composer_key"])}
    missing = [cell for cell in cells if (cell[0], cell[1], True) not in have]
    if missing:
        bad(f"{len(missing)} (dataset, composer) cells have no `none` "
            f"baseline: {missing[:3]}")
    else:
        ok(f"all {len(cells)} (dataset, composer) cells have a none baseline")


def check_sample_questions(frames, n=1):
    head("0. full question text (verify the constraints read as you expect)")
    for tag in oc.VORDER:
        if tag not in frames:
            continue
        q = frames[tag]["question"].iloc[0]
        print(f"\n--- {tag} ({oc.FILES[tag]}) " + "-" * (46 - len(tag)))
        print(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--manifest-dir", default="drat/manifests")
    ap.add_argument("--check-models", action="store_true")
    ap.add_argument("--show-questions", action="store_true",
                    help="print the full question text of row 0 of each file")
    args = ap.parse_args()

    print(f"\033[1mOMEGA preflight\033[0m  dir={args.omega_dir}")
    frames, fp = check_files(args.omega_dir)
    if args.show_questions:
        check_sample_questions(frames)
    check_id_alignment(frames)
    check_nulls(frames)
    check_question_consistency(frames)
    check_fingerprints(frames, fp)
    check_impossible(frames)
    check_clash_alignment(frames)
    check_limits_binding(frames)
    check_prompts(frames)
    check_scorer_units()
    check_gold_roundtrip(frames)
    if args.check_models:
        check_models(args.manifest_dir)
        check_grouping(args.manifest_dir)

    total_items = sum(len(d) for d in frames.values())
    n_var = len(oc.VORDER)
    head("summary")
    print(f"  variants loaded : {len(frames)}/{n_var}")
    print(f"  total items     : {total_items} (expected {n_var * oc.N_ITEMS_EXPECTED})")
    print(f"  PASS {len(PASS)}   WARN {len(WARN)}   FAIL {len(FAIL)}")
    if total_items != n_var * oc.N_ITEMS_EXPECTED:
        print("\n\033[91mITEM COUNT WRONG - do not submit.\033[0m")
        return 1
    if FAIL:
        print("\n\033[91mPREFLIGHT FAILED - do not submit.\033[0m")
        for f in FAIL:
            print(f"   - {f}")
        return 1
    print("\n\033[92mPREFLIGHT OK - safe to submit.\033[0m")
    if WARN:
        print("  (review the warnings above, they are not blocking)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
