#!/usr/bin/env python3
"""Word forms of the DRAT test anchors that training puzzles must not use.

A word matches if it is a word of a test anchor or a regular singular/plural
of one, or (with a lemmatizer) has one as its noun lemma.
"""
from __future__ import annotations

import re

_SPLIT = re.compile(r"[\s\-]+")


def anchor_words(anchors):
    """Return the lowercase words of the anchors, splitting multi-word anchors."""
    words = set()
    for a in anchors:
        for t in _SPLIT.split(str(a).strip().lower()):
            if t:
                words.add(t)
    return words


def plural_forms(w):
    """Return the regular English plurals of w."""
    out = set()
    if w.endswith(("s", "x", "z", "ch", "sh")):
        out.add(w + "es")
    else:
        out.add(w + "s")
    if len(w) > 1 and w.endswith("y") and w[-2] not in "aeiou":
        out.add(w[:-1] + "ies")
    if w.endswith("fe"):
        out.add(w[:-2] + "ves")
    elif w.endswith("f"):
        out.add(w[:-1] + "ves")
    return out


def singular_forms(w):
    """Return candidate singulars of w if it is a regular English plural."""
    out = set()
    if w.endswith("ies") and len(w) > 3:
        out.add(w[:-3] + "y")
    if w.endswith("ves") and len(w) > 3:
        out.update({w[:-3] + "f", w[:-3] + "fe"})
    if w.endswith("es") and len(w) > 2:
        out.add(w[:-2])
    if w.endswith("s") and not w.endswith("ss") and len(w) > 1:
        out.add(w[:-1])
    return out


class AnchorMatcher:
    """Map a word to the test-anchor word it is a form of, or None."""

    def __init__(self, anchors, lemmatize=None):
        self.words = anchor_words(anchors)
        self.forms = {}
        for t in sorted(self.words):
            for f in {t} | plural_forms(t) | singular_forms(t):
                self.forms.setdefault(f, t)
        self.lemmatize = lemmatize

    def match(self, word):
        w = str(word).strip().lower()
        if w in self.forms:
            return self.forms[w]
        for s in singular_forms(w):
            if s in self.words:
                return s
        if self.lemmatize is not None:
            lemma = self.lemmatize(w)
            if lemma and lemma.lower() in self.words:
                return lemma.lower()
        return None


def wordnet_lemmatizer():
    """Return WordNet's noun morphy as a lemmatizer, or None if WordNet cannot be loaded."""
    try:
        from nltk.corpus import wordnet as wn
        wn.synsets("test")
    except Exception:
        try:
            import nltk
            nltk.download("wordnet", quiet=True)
            from nltk.corpus import wordnet as wn
            wn.synsets("test")
        except Exception:
            return None
    morphy = getattr(wn, "morphy", None)
    if morphy is None:
        return None
    return lambda w: morphy(w, wn.NOUN)
