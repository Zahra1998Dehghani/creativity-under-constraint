#!/usr/bin/env python3
"""Generate DRAT training puzzles: 4-anchor sets of common nouns like the test items.

Vocabulary words pass frequency, noun and named-entity filters, with test anchors
and their forms removed; a draw is kept when all pairwise embedding distances
lie in [--lo, --hi].

Usage:
    python drat/scripts/generate_drat_train.py
"""
from __future__ import annotations
import argparse, csv, random
from pathlib import Path

import numpy as np
from wordfreq import top_n_list, zipf_frequency
from sentence_transformers import SentenceTransformer

import nltk
try:
    from nltk.corpus import wordnet as wn
    wn.synsets("test")
except Exception:
    nltk.download("wordnet", quiet=True)
    from nltk.corpus import wordnet as wn

from anchor_forms import AnchorMatcher

STOP = set("""the of to and a in is it you that he was for on are with as i his they be at one have this from
or had by word but what some we can out other were all there when up use how said an each she which do their
time if will way about many then them would like so these her long make thing see him two has look more day
could go come did number no most people my over know than first who may down side been now find any new work
part take get place made live where after back little only round man year came show every good me give our
under name very through just form great think say help low line turn cause much mean before move right boy old
too same tell does set three want air well also play small end put home read hand large add even land here must
big high such follow act why ask men change went light kind off need house try us again point world near build
self father mother""".split())

EXTRA_PROPER = set("york london paris america china india europe asia africa texas california".split())

PROFANITY = set("""fuck shit damn hell ass crap bitch dick cock cunt piss bastard slut whore fag nigger
sex porn nude naked""".split())


def good_noun(w: str, min_noun_frac: float = 0.34) -> bool:
    """Return True if noun synsets make up at least min_noun_frac of the word's synsets."""
    syns = wn.synsets(w, pos=wn.NOUN)
    if not syns:
        return False
    all_syns = wn.synsets(w)
    noun_frac = len(syns) / max(len(all_syns), 1)
    return noun_frac >= min_noun_frac


PROPER_LEXNAMES = {"noun.person", "noun.location", "noun.group"}


def is_named_entity(w: str, frac: float = 0.5) -> bool:
    """Return True if at least frac of the noun lemmas are capitalised or of the
    noun synsets are persons, locations or groups."""
    syns = wn.synsets(w, pos=wn.NOUN)
    if not syns:
        return False
    cap = total = 0
    for s in syns:
        for l in s.lemmas():
            total += 1
            if l.name()[0].isupper():
                cap += 1
    cap_frac = cap / max(total, 1)
    pe = sum(1 for s in syns if s.lexname() in PROPER_LEXNAMES) / len(syns)
    return cap_frac >= frac or pe >= frac


def load_eval_sets(path: Path):
    if not path or not path.exists():
        return set(), set()
    import pandas as pd
    df = pd.read_csv(path); sets, words = set(), set()
    for r in df.itertuples(index=False):
        a = [str(getattr(r, c)).lower() for c in ("a1", "a2", "a3", "a4")]
        sets.add(frozenset(a)); words.update(a)
    return sets, words


def anchor_filter(eval_words, mode):
    """Return a test for a test anchor ('exact') or an anchor or one of its forms ('forms')."""
    if mode == "exact":
        return lambda w: w in eval_words
    morphy = getattr(wn, "morphy", None)
    lemmatize = (lambda w: morphy(w, wn.NOUN)) if morphy is not None else None
    matcher = AnchorMatcher(eval_words, lemmatize=lemmatize)
    return lambda w: w in eval_words or matcher.match(w) is not None


def filter_vocab(raw, eval_words, args):
    """Return the words passing every filter and how many each filter removed (first failure only)."""
    is_anchor = anchor_filter(eval_words, getattr(args, "anchor_match", "forms"))
    filters = [
        ("not alphabetic or shorter than --min-len", lambda w: not w.isalpha() or len(w) < args.min_len),
        ("stopword or profanity", lambda w: w in STOP or w in PROFANITY),
        ("zipf outside [--zipf-lo, --zipf-hi]",
         lambda w: not (args.zipf_lo <= zipf_frequency(w, "en") <= args.zipf_hi)),
        ("test anchor or a form of one", is_anchor),
        ("place name", lambda w: w in EXTRA_PROPER),
        ("not a dominant WordNet noun", lambda w: not good_noun(w, args.min_noun_frac)),
        ("WordNet named entity", lambda w: is_named_entity(w, args.ne_frac)),
    ]
    removed = {name: 0 for name, _ in filters}
    vocab = []
    for w in raw:
        for name, drop in filters:
            if drop(w):
                removed[name] += 1
                break
        else:
            vocab.append(w)
    return vocab, removed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("drat/data/drat_train.csv"))
    ap.add_argument("--eval-file", type=Path, default=Path("drat/data/drat_eval_paper.csv"))
    ap.add_argument("--vocab-out", type=Path, default=Path("drat/data/drat_vocab.txt"))
    ap.add_argument("--n-items", type=int, default=1000)
    ap.add_argument("--vocab-n", type=int, default=12000)
    ap.add_argument("--zipf-lo", type=float, default=4.0)
    ap.add_argument("--zipf-hi", type=float, default=6.7)
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--lo", type=float, default=0.45)
    ap.add_argument("--hi", type=float, default=0.95)
    ap.add_argument("--model", default="all-MiniLM-L6-v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tries-per-item", type=int, default=600)
    ap.add_argument("--min-noun-frac", type=float, default=0.34,
                    help="minimum share of noun synsets among a word's WordNet synsets")
    ap.add_argument("--anchor-match", choices=["forms", "exact"], default="forms",
                    help="remove the test anchors and their word parts, singulars and plurals "
                         "(forms) or the test anchors only (exact)")
    ap.add_argument("--ne-frac", type=float, default=0.5,
                    help="named-entity cut: share of capitalised lemmas or proper-noun synsets")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_sets, eval_words = load_eval_sets(args.eval_file)
    print(f"eval sets: {len(eval_sets)} | eval words: {len(eval_words)}", flush=True)

    raw = top_n_list("en", args.vocab_n)
    vocab, removed = filter_vocab(raw, eval_words, args)
    print(f"candidate words: {len(raw)}", flush=True)
    for name, n in removed.items():
        print(f"  removed, {name}: {n}", flush=True)
    args.vocab_out.parent.mkdir(parents=True, exist_ok=True)
    args.vocab_out.write_text("\n".join(vocab))
    print(f"vocabulary: {len(vocab)} words -> {args.vocab_out}", flush=True)

    print(f"loading embedder: {args.model}", flush=True)
    emb = SentenceTransformer(args.model).encode(
        vocab, normalize_embeddings=True, show_progress_bar=False, batch_size=256)
    emb = np.asarray(emb, dtype=np.float32)

    def dist(i, j): return 1.0 - float(emb[i] @ emb[j])

    N = len(vocab)
    items, seen, attempts = [], set(), 0
    while len(items) < args.n_items and attempts < args.n_items * args.tries_per_item:
        attempts += 1
        idx = rng.sample(range(N), 4)
        ok = True
        for a in range(4):
            for b in range(a + 1, 4):
                d = dist(idx[a], idx[b])
                if d < args.lo or d > args.hi: ok = False; break
            if not ok: break
        if not ok: continue
        words = tuple(sorted(vocab[i] for i in idx)); key = frozenset(words)
        if key in seen or key in eval_sets: continue
        seen.add(key); items.append(words)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n"); w.writerow(["id", "a1", "a2", "a3", "a4"])
        for i, words in enumerate(items): w.writerow([i, *words])
    print(f"puzzles: {len(items)} (draws: {attempts}) -> {args.out}")
    if len(items) < args.n_items:
        print(f"[warn] {len(items)} of {args.n_items} puzzles after the maximum number of draws", flush=True)
    for words in items[:10]: print("  ", ", ".join(words))


if __name__ == "__main__":
    main()