#!/usr/bin/env python3
"""Audit a DRAT training-puzzle file against the test items.

Prints PASS or FAIL per check (format, duplicates, overlap with test anchors,
vocabulary, embedding distances) and exits with status 1 on any failure.

Usage (from the proposer-composer folder):
  python drat/scripts/check_drat_train.py
  python drat/scripts/check_drat_train.py --train drat/data/drat_train.csv --skip-embed
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

from anchor_forms import AnchorMatcher, wordnet_lemmatizer

COLS = ("a1", "a2", "a3", "a4")


def anchors_of(df):
    return [[str(getattr(r, c)).strip() for c in COLS] for r in df.itertuples(index=False)]


def run_checks(train, test, vocab=None, expect_n=None, lemmatize=None, distance=None,
               lo=0.45, hi=0.95):
    """Map each check name to its offending (id, detail) pairs, or None if skipped."""
    ids = list(train["id"])
    puzzles = anchors_of(train)
    test_puzzles = [[a.lower() for a in p] for p in anchors_of(test)]
    test_words = {a for p in test_puzzles for a in p}
    test_sets = {frozenset(p) for p in test_puzzles}
    matcher = AnchorMatcher(test_words, lemmatize=lemmatize)

    res = {name: [] for name in ("count", "anchors", "duplicates", "test sets", "exact", "forms")}
    if expect_n is not None and (len(puzzles) != expect_n or ids != list(range(len(puzzles)))):
        res["count"].append(("-", f"{len(puzzles)} puzzles, expected {expect_n} with ids 0..{expect_n - 1}"))
    seen = {}
    for pid, p in zip(ids, puzzles):
        low = [a.lower() for a in p]
        if len(set(low)) != 4 or any(not a or a != a.lower() or not a.isalpha() for a in p):
            res["anchors"].append((pid, ", ".join(p)))
        key = frozenset(low)
        if key in seen:
            res["duplicates"].append((pid, f"same set as puzzle {seen[key]}"))
        seen.setdefault(key, pid)
        if key in test_sets:
            res["test sets"].append((pid, ", ".join(p)))
        for a in low:
            if a in test_words:
                res["exact"].append((pid, a))
            else:
                m = matcher.match(a)
                if m is not None:
                    res["forms"].append((pid, f"{a} (test anchor word: {m})"))
    if vocab is None:
        res["vocabulary"] = None
    else:
        res["vocabulary"] = [(pid, a) for pid, p in zip(ids, puzzles) for a in p if a.lower() not in vocab]
    if distance is None:
        res["distances"] = None
    else:
        bad = []
        for pid, p in zip(ids, puzzles):
            for i in range(4):
                for j in range(i + 1, 4):
                    d = distance(p[i].lower(), p[j].lower())
                    if d < lo or d > hi:
                        bad.append((pid, f"{p[i]}-{p[j]} {d:.3f}"))
        res["distances"] = bad
    return res


def embedding_distance(model_name, words):
    """Return 1 - cosine similarity of the sentence embeddings of a and b."""
    from sentence_transformers import SentenceTransformer
    words = sorted(set(words))
    emb = SentenceTransformer(model_name).encode(words, normalize_embeddings=True,
                                                 show_progress_bar=False, batch_size=256)
    index = {w: i for i, w in enumerate(words)}
    return lambda a, b: 1.0 - float(emb[index[a]] @ emb[index[b]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train", type=Path, default=Path("drat/data/drat_train.csv"))
    ap.add_argument("--eval-file", type=Path, default=Path("drat/data/drat_eval_paper.csv"))
    ap.add_argument("--vocab", type=Path, default=Path("drat/data/drat_vocab.txt"))
    ap.add_argument("--expect-n", type=int, default=1000, help="expected number of puzzles")
    ap.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    ap.add_argument("--lo", type=float, default=0.45)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--skip-embed", action="store_true", help="do not check the distance band")
    ap.add_argument("--no-wordnet", action="store_true", help="match forms without WordNet lemmas")
    ap.add_argument("--show", type=int, default=10, help="offending puzzles listed per failed check")
    args = ap.parse_args(argv)

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.eval_file)
    vocab = set(args.vocab.read_text().split()) if args.vocab.exists() else None
    lemmatize = None if args.no_wordnet else wordnet_lemmatizer()
    if lemmatize is None and not args.no_wordnet:
        sys.exit("WordNet is not available; install the nltk wordnet data or pass --no-wordnet")
    distance = None
    if not args.skip_embed:
        words = {a.lower() for p in anchors_of(train) for a in p}
        distance = embedding_distance(args.embed_model, words)

    print(f"training puzzles: {len(train)} ({args.train})")
    print(f"test items: {len(test)} ({args.eval_file})")
    print(f"WordNet lemmas: {'yes' if lemmatize else 'no'}")
    res = run_checks(train, test, vocab=vocab, expect_n=args.expect_n, lemmatize=lemmatize,
                     distance=distance, lo=args.lo, hi=args.hi)
    failed = False
    for name, bad in res.items():
        if bad is None:
            print(f"  {name:11s} SKIPPED")
            continue
        status = "PASS" if not bad else "FAIL"
        failed |= bool(bad)
        n_puzzles = len({pid for pid, _ in bad})
        print(f"  {name:11s} {status}" + (f" ({len(bad)} cases in {n_puzzles} puzzles)" if bad else ""))
        for pid, detail in bad[:args.show]:
            print(f"      puzzle {pid}: {detail}")

    use = Counter(a.lower() for p in anchors_of(train) for a in p)
    print(f"distinct anchors: {len(use)}; most reused: "
          + ", ".join(f"{w} ({n})" for w, n in use.most_common(5)))
    print("RESULT:", "FAIL" if failed else "PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
