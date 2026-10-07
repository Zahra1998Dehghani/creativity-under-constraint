#!/usr/bin/env python3
"""Shared loader and deterministic scorer for the transfer benchmarks.

BENCH selects the benchmark (omega, omnimath, macgyver, creativitybench). On the
constraint grids, correctness, length, character and method are checked here.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import sys
from pathlib import Path

import pandas as pd

BENCH = os.environ.get("BENCH", "omega").strip().lower()
_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[3]))

# condition sheets of a constraint grid, ordered easy to hard
FILES = {
    "base":          "omega_original.xlsx",
    "length":        "omega_constraint_length.xlsx",
    "char":          "omega_constraint_char.xlsx",
    "method":        "omega_constraint_method.xlsx",
    "length_char":   "omega_constraint_length_char.xlsx",
    "length_method": "omega_constraint_length_method.xlsx",
    "method_char":   "omega_constraint_method_char.xlsx",
    "all":           "omega_constraint_all.xlsx",
}
VORDER = ["base", "length", "char", "method",
          "length_char", "length_method", "method_char", "all"]

# constraints active in each condition
ACTIVE = {
    "base":          frozenset(),
    "length":        frozenset({"length"}),
    "char":          frozenset({"char"}),
    "method":        frozenset({"method"}),
    "length_char":   frozenset({"length", "char"}),
    "length_method": frozenset({"length", "method"}),
    "method_char":   frozenset({"method", "char"}),
    "all":           frozenset({"length", "method", "char"}),
}

N_ITEMS_EXPECTED = 200

# the length-only condition has a tighter word budget than the combinations
LIMIT_COL = {
    "length":        "length_limit_words",
    "length_char":   "length_limit_words_combo",
    "length_method": "length_limit_words_combo",
    "all":           "length_limit_words_combo",
}

# a banned letter of "boxed" would make the required \boxed{} wrapper a violation
BOXED_CHARS = set("boxed")

_KTAGS = ["k01", "k02", "k03", "k04"]
_NOCON = {t: frozenset() for t in ["base"] + _KTAGS}

BENCHES = {
    "omega": dict(
        dir=_ROOT / "bench200_all3", files=dict(FILES), vorder=list(VORDER),
        active=dict(ACTIVE), limit_col=dict(LIMIT_COL), scorer="deterministic"),
    "omnimath": dict(
        dir=_ROOT / "bench200_omnimath",
        files={k: v.replace("omega_", "omnimath_") for k, v in FILES.items()},
        vorder=list(VORDER), active=dict(ACTIVE), limit_col=dict(LIMIT_COL),
        scorer="deterministic"),
    "creativitybench": dict(
        dir=_ROOT / "bench200_creativitybench",
        files={"base": "cb_original.xlsx", **{t: f"cb_{t}.xlsx" for t in _KTAGS}},
        vorder=["base"] + _KTAGS, active=dict(_NOCON), limit_col={},
        scorer="judge"),
    "macgyver": dict(
        dir=_ROOT / "bench200_macgyver",
        files={"base": "mg_original.xlsx", **{t: f"mg_{t}.xlsx" for t in _KTAGS}},
        vorder=["base"] + _KTAGS, active=dict(_NOCON), limit_col={},
        scorer="judge"),
}
if BENCH not in BENCHES:
    raise SystemExit(f"unknown BENCH={BENCH!r}; expected one of {list(BENCHES)}")
_B = BENCHES[BENCH]
OMEGA_DIR = _B["dir"]
FILES     = _B["files"]
VORDER    = _B["vorder"]
ACTIVE    = _B["active"]
LIMIT_COL = _B["limit_col"]
SCORER    = _B["scorer"]   # "deterministic" (omega/omnimath) | "judge" (cb/mg)


def load_fingerprints(omega_dir: Path = OMEGA_DIR) -> dict:
    """Return the banned-method regex fingerprints from the method sheet, keyed by id."""
    if "method" not in FILES:
        return {}
    df = pd.read_excel(Path(omega_dir) / FILES["method"])
    out = {}
    for _id, raw in zip(df["id"], df["method_fingerprints"]):
        if isinstance(raw, str) and raw.strip():
            try:
                pats = json.loads(raw)
            except json.JSONDecodeError:
                pats = [raw]
        elif isinstance(raw, (list, tuple)):
            pats = list(raw)
        else:
            pats = []
        out[_id] = [str(p) for p in pats]
    return out


def load_variant(tag: str, omega_dir: Path = OMEGA_DIR,
                 fingerprints: dict | None = None) -> pd.DataFrame:
    """Load one variant file and normalise it to a common column set."""
    if tag not in FILES:
        raise KeyError(f"unknown variant tag {tag!r}; expected one of {list(FILES)}")
    path = Path(omega_dir) / FILES[tag]
    df = pd.read_excel(path)

    active = ACTIVE[tag]
    out = pd.DataFrame({
        "id":       df["id"].astype(str),
        "subset":   df["subset"].astype(str),
        "question": df["question"].astype(str),
        "answer":   df["answer"],
    })
    out["variant"] = tag

    if "length" in active:
        col = LIMIT_COL[tag]
        if col not in df.columns:
            raise KeyError(f"{path.name}: expected length column {col!r}")
        out["limit_words"] = pd.to_numeric(df[col], errors="coerce")
    else:
        out["limit_words"] = pd.NA

    # secondary length columns exist only in the single-constraint length file
    for extra in ("length_limit_sentences", "length_limit_tokens",
                  "gold_length_words", "gold_length_sentences",
                  "gold_length_tokens"):
        out[extra] = df[extra] if extra in df.columns else pd.NA

    out["forbidden_char"] = (df["forbidden_char"].astype(str)
                             if "char" in active else pd.NA)
    # the banned character is a letter of "\boxed"
    out["char_clash"] = (out["forbidden_char"].astype(str).str.lower().isin(BOXED_CHARS)
                         if "char" in active else False)

    # fingerprint regexes come from the method file
    if "method" in active:
        out["forbidden_method"] = df["forbidden_method"].astype(str)
        fp = fingerprints if fingerprints is not None else load_fingerprints(omega_dir)
        out["fingerprints"] = [fp.get(i, []) for i in out["id"]]
    else:
        out["forbidden_method"] = pd.NA
        out["fingerprints"] = [[] for _ in range(len(out))]

    return out


def load_all(omega_dir: Path = OMEGA_DIR) -> dict:
    fp = load_fingerprints(omega_dir)
    return {t: load_variant(t, omega_dir, fp) for t in VORDER}


# method conditions whose compliance comes from the method judge on these benchmarks
METHOD_TAGS = frozenset({"method", "length_method", "method_char", "all"})
METHOD_JUDGED = ("omega", "omnimath")


def needs_method_judge(bench: str, stem: str) -> bool:
    """Return True if the scored file <stem>.xlsx takes method compliance from the judge."""
    return bench in METHOD_JUDGED and stem.split("__", 1)[0] in METHOD_TAGS


def scored_files(root, bench: str, allow_regex_method: bool = False,
                 sub: str = "final", sub_mj: str = "final_mj") -> dict:
    """Return {file name: path} of the scored files of a benchmark, preferring <sub_mj>/.

    Exits if a method condition lacks its judged file, unless allow_regex_method is set."""
    import glob as _glob
    names = {}
    for f in sorted(_glob.glob(f"{root}/{bench}/{sub}/*.xlsx")):
        names[os.path.basename(f)] = f
    judged = {os.path.basename(f): f
              for f in sorted(_glob.glob(f"{root}/{bench}/{sub_mj}/*.xlsx"))}
    names.update(judged)
    missing = sorted(n for n in names
                     if n not in judged and needs_method_judge(bench, n[:-5]))
    if missing:
        msg = (f"{bench}: {len(missing)} method-constrained file(s) under {sub}/ "
               f"have no {sub_mj}/ counterpart (method judge not applied): "
               f"{', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}")
        if not allow_regex_method:
            raise SystemExit(msg + "\nRun the method judge and apply_method_judge.py, "
                             "or pass --allow-regex-method to use the regex prefilter.")
        print(f"[warn] {msg}; using the regex prefilter for them")
    return names


def extract_boxed(text: str):
    """Return the content of the LAST \\boxed{...}, brace-balanced, else None."""
    if not isinstance(text, str):
        return None
    key = r"\boxed"
    start = text.rfind(key)
    if start < 0:
        return None
    i = start + len(key)
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    depth, j = 0, i
    while j < len(text):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
        j += 1
    return text[i + 1:]  # unterminated box: take the tail


# Answer comparison is imported from each bench builder so scoring matches the main grid.
_REPO = Path(__file__).resolve().parents[3]
_BUILDERS = {
    "omega": ("Omega-Symbolic", "make_omega_bench"),
    "omnimath": ("Omni-Math-Constraint", "make_omnimath_bench"),
}
_builder_mod = None


def builder():
    """Return the bench builder module of BENCH, importing it on first use."""
    global _builder_mod
    if _builder_mod is None:
        if BENCH not in _BUILDERS:
            raise RuntimeError(f"BENCH={BENCH} is judge-scored; it has no answer comparison")
        folder, module = _BUILDERS[BENCH]
        path = str(_REPO / folder)
        if path not in sys.path:
            sys.path.insert(0, path)
        _builder_mod = importlib.import_module(module)
    return _builder_mod


def answers_match(pred, gold) -> bool:
    """The main grid's correctness test of BENCH: the builder's _answer_eq.

    pred may be a whole response or the content of its box. _answer_eq takes
    the content of the last \\boxed{...} (the stripped text when there is
    none), parses it and the gold answer with the builder's _to_number and
    compares the two numbers within the builder's tolerance; when either side
    does not parse it compares the stripped strings. None and an empty or
    blank pred never match."""
    if pred is None or not str(pred).strip():
        return False
    return bool(builder()._answer_eq(str(pred), str(gold)))


def answer_key(pred):
    """Return ("num", value) or ("str", text) for grouping equal answers, or None if blank."""
    if pred is None or (isinstance(pred, float) and pd.isna(pred)):
        return None
    B = builder()
    extract = getattr(B, "_extract_boxed", None) or B.extract_boxed
    p = extract(str(pred))
    if not p.strip():
        return None
    v = B._to_number(p)
    return ("num", float(v)) if v is not None else ("str", p.strip())


def answer_key_str(pred):
    """Return answer_key as a string for a spreadsheet cell ("" for no answer)."""
    k = answer_key(pred)
    if k is None:
        return ""
    return f"num:{k[1]!r}" if k[0] == "num" else f"str:{k[1]}"


def strip_boxed_spans(text: str) -> str:
    """Remove every \\boxed{...} span, delimiter and content, from the text.

    The character check runs on the result, since banned letters often occur in "boxed".
    """
    if not isinstance(text, str) or "\\boxed" not in text:
        return text if isinstance(text, str) else ""
    key = r"\boxed"
    out, i = [], 0
    while True:
        s = text.find(key, i)
        if s < 0:
            out.append(text[i:])
            break
        out.append(text[i:s])
        j = s + len(key)
        while j < len(text) and text[j].isspace():
            j += 1
        if j < len(text) and text[j] == "{":
            depth = 0
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        j += 1
                        break
                j += 1
        i = j                      # a bare "\boxed" with no brace is dropped
    return "".join(out)


_LAST_NUM = re.compile(r"-?\d+(?:\.\d+)?(?:/\d+)?")


def loose_answer(text: str):
    """Return the last number in the text, used when there is no \\boxed{}."""
    if not isinstance(text, str):
        return None
    hits = _LAST_NUM.findall(text)
    return hits[-1] if hits else None


def count_words(text: str) -> int:
    return len(str(text).split())


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"[.!?\n]+", str(text)) if s.strip()])


def check_char(text: str, ch, case_sensitive: bool = False) -> bool:
    """Return True if the constraint is met (character absent)."""
    if ch is None or (isinstance(ch, float) and pd.isna(ch)):
        return True
    ch = str(ch)
    if not ch:
        return True
    text = str(text).replace("\\boxed", "")
    if case_sensitive:
        return ch not in text
    return ch.lower() not in text.lower()


_NEG_CUE = re.compile(
    r"(?:\b(?:not|non|without|avoid|avoiding|avoids|instead\s+of|rather\s+than|"
    r"no|never|don'?t|do\s+not|cannot|can'?t|isn'?t|aren'?t|won'?t|shouldn'?t|"
    r"forbidden|prohibited|disallowed|banned|barred|refrain\s+from|free\s+of|"
    r"excluding|except|skip|skipping|omit|omitting)\b)"
    r"(?:\W+\w+){0,4}\W*$",
    re.IGNORECASE,
)

_NEG_WINDOW = 64


def _negated(t: str, start: int) -> bool:
    """Return True if the match at `start` follows a negation in the same sentence."""
    w = t[max(0, start - _NEG_WINDOW):start]
    cut = max(w.rfind(c) for c in ".!?;\n")
    if cut >= 0:
        w = w[cut + 1:]
    return bool(_NEG_CUE.search(w))


def check_method(text: str, patterns, negation_aware: bool | None = None) -> bool:
    """Return True if no forbidden-method fingerprint matches.

    Negated matches ("without substitution") are ignored unless OMEGA_METHOD_NEGATION=0.
    """
    if not patterns:
        return True
    if negation_aware is None:
        negation_aware = os.environ.get("OMEGA_METHOD_NEGATION", "1") != "0"
    t = str(text)
    for p in patterns:
        try:
            spans = [m.start() for m in re.finditer(p, t, flags=re.IGNORECASE)]
        except re.error:
            lo = t.lower()
            spans, i = [], lo.find(p.lower())
            while i >= 0:
                spans.append(i)
                i = lo.find(p.lower(), i + 1)
        for s in spans:
            if negation_aware and _negated(t, s):
                continue
            return False
    return True


def score_response(row, response: str, case_sensitive_char: bool = False) -> dict:
    """Score one response; strict_success means a correct answer and all constraints met."""
    resp = "" if response is None else str(response)
    active = ACTIVE[row["variant"]]

    boxed = extract_boxed(resp)
    has_boxed = boxed is not None
    correct = answers_match(resp, row["answer"])
    correct_loose = correct or answers_match(loose_answer(resp), row["answer"])

    n_words = count_words(resp)
    n_sent = count_sentences(resp)

    limit = row.get("limit_words")
    if "length" in active and pd.notna(limit):
        ok_length = n_words <= int(limit)
    else:
        ok_length = True

    # boxed spans are exempt from the character check; the literal reading is kept too
    if "char" in active:
        ok_char = check_char(strip_boxed_spans(resp), row.get("forbidden_char"),
                             case_sensitive_char)
        ok_char_literal = check_char(resp, row.get("forbidden_char"),
                                     case_sensitive_char)
    else:
        ok_char = ok_char_literal = True
    ok_method = (check_method(resp, row.get("fingerprints") or [])
                 if "method" in active else True)

    ok_all = ok_length and ok_char and ok_method
    ok_all_lit = ok_length and ok_char_literal and ok_method
    return {
        "id": row["id"],
        "subset": row["subset"],
        "variant": row["variant"],
        "char_clash": bool(row.get("char_clash") or False),
        "response": resp,
        "n_words": n_words,
        "n_sentences": n_sent,
        "limit_words": (int(limit) if pd.notna(limit) else None),
        "has_boxed": has_boxed,
        "pred": boxed,
        "answer_key": answer_key_str(resp),
        "gold": row["answer"],
        "correct": bool(correct),
        "correct_loose": bool(correct_loose),
        "ok_length": bool(ok_length),
        "ok_char": bool(ok_char),
        "ok_char_literal": bool(ok_char_literal),
        "ok_method": bool(ok_method),
        "ok_constraints": bool(ok_all),
        "strict_success": bool(correct and ok_all),
        "strict_success_literal": bool(correct and ok_all_lit),
    }


# limits stated in the question text, cross-checked by the preflight test
RE_WORDS = re.compile(r"(?:at most|no more than|within|under|fewer than|maximum of)\s+(\d+)\s+words", re.I)
RE_SENTS = re.compile(r"(?:at most|no more than|within|under|fewer than|maximum of)\s+(\d+)\s+sentence", re.I)
RE_TOKENS = re.compile(r"(?:at most|no more than|within|under|fewer than|maximum of)\s+(\d+)\s+token", re.I)
RE_CHAR = re.compile(r"character\s+'(.)'", re.I)
RE_ANYNUM_WORDS = re.compile(r"(\d+)\s+words", re.I)


def stated_limits(question: str) -> dict:
    """Return the word, sentence, token and character limits stated in the question text."""
    q = str(question)
    w = RE_WORDS.search(q) or RE_ANYNUM_WORDS.search(q)
    s = RE_SENTS.search(q)
    t = RE_TOKENS.search(q)
    c = RE_CHAR.search(q)
    return {
        "words": int(w.group(1)) if w else None,
        "sentences": int(s.group(1)) if s else None,
        "tokens": int(t.group(1)) if t else None,
        "char": c.group(1) if c else None,
    }
