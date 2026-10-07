#!/usr/bin/env python3
"""Random proposer for the mlm_random control: random dictionary words per DRAT item.

Each sketch is a comma-separated list of --nouns-per-sketch words, ignoring the
anchors; output has the same schema as drat_slm20.py.

Usage:  python drat/scripts/make_random_sketches.py --seed 42
"""
import argparse, json, random
from pathlib import Path
import pandas as pd


def load_wordnet_nouns():
    """Return all single-word WordNet noun lemmas."""
    import nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
        from nltk.corpus import wordnet as wn
    # isalpha drops underscored multi-word lemmas
    return sorted({l.name().lower() for s in wn.all_synsets("n")
                   for l in s.lemmas() if l.name().isalpha() and len(l.name()) > 2})


def load_wordlist(path: Path):
    """Read a one-word-per-line dictionary file such as /usr/share/dict/words."""
    words = {w.strip().lower() for w in path.read_text().splitlines() if w.strip()}
    # alphabetic tokens of length > 2 only (drops possessives and initials)
    return sorted({w for w in words if w.isalpha() and len(w) > 2})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("drat/data/drat_eval_paper.csv"))
    ap.add_argument("--source", choices=["wordnet", "wordlist", "file"], default="wordnet",
                    help="dictionary source (default: WordNet noun lemmas); "
                         "a general dictionary, not the curated puzzle pool drat_vocab.txt")
    ap.add_argument("--vocab", type=Path, default=Path("/usr/share/dict/words"),
                    help="path used when --source is 'wordlist' or 'file'")
    ap.add_argument("--out", type=Path, default=Path("drat/outputs/pipe_sk_random.xlsx"))
    ap.add_argument("--n-sketches", type=int, default=20,
                    help="candidates per item (matches drat_slm20 / gpt2_sketch20)")
    ap.add_argument("--nouns-per-sketch", type=int, default=10,
                    help="nouns per candidate line (matches n-targets)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if args.source == "wordnet":
        vocab = load_wordnet_nouns()
    else:  # wordlist and file both read args.vocab
        if not args.vocab.exists():
            raise FileNotFoundError(f"{args.vocab} not found; pick --source wordnet "
                                    f"or point --vocab at a dictionary file")
        vocab = load_wordlist(args.vocab)

    rng = random.Random(args.seed)
    print(f"dictionary source: {args.source} | vocab size: {len(vocab)} | seed: {args.seed}",
          flush=True)
    if len(vocab) < args.nouns_per_sketch:
        raise ValueError("dictionary smaller than nouns-per-sketch")

    df = pd.read_csv(args.input)
    rows = []
    for r in df.itertuples():
        sketches = []
        for _ in range(args.n_sketches):
            nouns = rng.sample(vocab, args.nouns_per_sketch)  # no repeats within a line
            sketches.append(", ".join(nouns))                 # same form as SLM output
        rows.append({"id": r.id, "a1": r.a1, "a2": r.a2, "a3": r.a3, "a4": r.a4,
                     "sketches": json.dumps(sketches)})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_excel(args.out, index=False)
    print(f"saved -> {args.out}  ({len(rows)} items x {args.n_sketches} random sketches)")
    print("next: drat_mlm_synth.py --sketches", args.out)


if __name__ == "__main__":
    main()