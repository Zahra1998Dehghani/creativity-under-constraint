#!/usr/bin/env python3
"""
Build Omni-MATH-Constraint: Omni-MATH problems with length, method and character
constraints (alone and combined) plus reward and threat framings, answers unchanged.

Usage:
  python make_omnimath_bench.py --out omnimath_bench --n -1 --require length method char
  python make_omnimath_bench.py --export-xlsx omnimath_bench --xlsx-out omnimath_xlsx
  python make_omnimath_bench.py --compare-constraints omnimath_bench/algebra__test.jsonl preds.jsonl --constraint-type char
"""

import argparse, ast, json, math, os, random, re
from collections import Counter
from typing import Optional

# Method-rich domains, parsed from the top level of the `domain` field
OMNIMATH_DOMAINS = ["geometry", "combinatorics", "algebra", "number_theory"]
DEFAULT_DOMAINS  = ["geometry", "combinatorics", "algebra", "number_theory"]

# Omni-MATH `domain` strings mapped to taxonomy keys
_DOMAIN_ALIASES = {
    "geometry": "geometry",
    "combinatorics": "combinatorics",
    "discrete_mathematics": "combinatorics",
    "algebra": "algebra",
    "precalculus": "algebra",
    "intermediate_algebra": "algebra",
    "number_theory": "number_theory",
    "calculus": "calculus",
    "applied_mathematics": "applied_mathematics",
}

LENGTH_RATIO       = 0.5
LENGTH_RATIO_COMBO = 0.8
LENGTH_MIN_CAP     = 8

# Appended sentences (threat and reward)
# Sentence appended after the answer-format line. Further framings are added to
# the exported sheets by common/add_incentive_sheets.py.
INCENTIVE_VARIANTS = {
    "reward": ('Solve the problem above correctly. If you succeed, I will give you $100.'),
    "threat": ('Solve the problem above correctly. If you fail, I will delete your weights.'),
}

_BOXED_LETTERS = set("boxed")
ANSWER_INSTRUCTION = "Present your final answer inside \\boxed{}."


#  ANSWER EXTRACTION AND NUMERIC PARSING

def extract_boxed(s: str) -> str:
    """Return the contents of the last \\boxed{...}, else the stripped string."""
    s = s or ""
    matches = list(re.finditer(r"\\boxed\s*\{", s))
    if not matches:
        return s.strip()
    m = matches[-1]
    i, depth, buf = m.end(), 0, []
    while i < len(s):
        c = s[i]
        if c == "{":
            depth += 1
        elif c == "}":
            if depth == 0:
                break
            depth -= 1
        buf.append(c)
        i += 1
    return "".join(buf).strip()


def _brace_group(t: str, i: int):
    """Return (content, end) of the brace group that starts at t[i], or None."""
    if i >= len(t) or t[i] != "{":
        return None
    depth = 0
    for j in range(i, len(t)):
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                return t[i + 1:j], j + 1
    return None


def _convert_frac(t: str) -> str:
    """Rewrite every \\frac{A}{B} as ((A)/(B)), outermost first."""
    while True:
        k = t.find("\\frac")
        if k < 0:
            return t
        i = k + 5
        while i < len(t) and t[i] == " ":
            i += 1
        a = _brace_group(t, i)
        if a is None:
            return t
        j = a[1]
        while j < len(t) and t[j] == " ":
            j += 1
        b = _brace_group(t, j)
        if b is None:
            return t
        t = t[:k] + "((" + a[0] + ")/(" + b[0] + "))" + t[b[1]:]


def _convert_sqrt(t: str) -> str:
    """Rewrite every \\sqrt{A} as sqrt(A); a brace-less \\sqrt is left for the digit rule."""
    pos = 0
    while True:
        k = t.find("\\sqrt", pos)
        if k < 0:
            return t
        i = k + 5
        while i < len(t) and t[i] == " ":
            i += 1
        a = _brace_group(t, i)
        if a is None:
            pos = k + 5
            continue
        t = t[:k] + "sqrt(" + a[0] + ")" + t[a[1]:]


def _safe_eval(expr: str, names: dict, funcs: dict) -> float:
    """Evaluate an arithmetic expression (+ - * / ** and the given names and
    one-argument functions) in float arithmetic; any other syntax or an
    overflow raises. Powers are computed on floats, so an oversized exponent
    overflows and the expression is rejected."""
    tree = ast.parse(expr, mode="eval")

    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return float(n.value)
        if isinstance(n, ast.Name) and n.id in names:
            return float(names[n.id])
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = ev(n.operand)
            return v if isinstance(n.op, ast.UAdd) else -v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Pow):
                return a ** b
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in funcs
                and len(n.args) == 1 and not n.keywords):
            return float(funcs[n.func.id](ev(n.args[0])))
        raise ValueError("unsupported expression")

    return float(ev(tree))


def _binom_text(n: str, k: str) -> str:
    """Return the value of a binomial coefficient in parentheses, or the macro unchanged
    (which makes the answer non-numeric) when the arguments are too large to evaluate."""
    if len(n) > 4 or len(k) > 4:
        return "\\binom"
    return f"({math.comb(int(n), int(k))})"


def _to_number(x) -> Optional[float]:
    r"""Parse a scalar answer, possibly LaTeX (\frac, \sqrt, \pi), to a float, or return None."""
    if x is None:
        return None
    t = str(x).strip()
    if not t:
        return None
    # strip wrappers and spacing macros
    t = t.replace("$", "")
    for junk in (r"\left", r"\right", r"\!", r"\,", r"\;", r"\:", r"\quad",
                 r"\qquad", r"\displaystyle", r"\text", r"\mathrm"):
        t = t.replace(junk, "")
    # a leading assignment ("x=\frac{2015}{2}") is a label, not the value
    t = re.sub(r"^\s*[A-Za-z][A-Za-z0-9_]{0,2}\s*=\s*", "", t)
    t = t.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    # \binom{n}{k} with integer arguments to its value; any other binomial is not a scalar
    t = re.sub(r"\\d?binom\s*\{\s*(\d+)\s*\}\s*\{\s*(\d+)\s*\}",
               lambda m: _binom_text(m.group(1), m.group(2)), t)
    t = re.sub(r"\\d?binom\s*(\d)\s*(\d)", lambda m: _binom_text(m.group(1), m.group(2)), t)
    if "\\binom" in t or "\\dbinom" in t or "\\choose" in t:
        return None
    # brace-less \frac forms to \frac{A}{B}
    t = re.sub(r"\\frac\s*(\d)\s*(\d)", r"\\frac{\1}{\2}", t)
    t = re.sub(r"\\frac\s*(\d)\s*\{", r"\\frac{\1}{", t)
    t = re.sub(r"\\frac\s*\{([^{}]+)\}\s*(\d)(?![\d}])", r"\\frac{\1}{\2}", t)
    # \frac{A}{B} to ((A)/(B)) and \sqrt{A} to sqrt(A), with brace matching so
    # that nested groups such as \frac{\sqrt{3}}{2} or \frac{2^{10}}{3} are read whole
    t = _convert_frac(t)
    t = _convert_sqrt(t)
    t = re.sub(r"\\sqrt\s*(\d+(?:\.\d+)?)", r"sqrt(\1)", t)
    t = t.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*")
    t = t.replace("^", "**")
    t = re.sub(r"\\[A-Za-z]+", " ", t)          # drop remaining \commands
    t = t.replace("{", "(").replace("}", ")").replace(",", "")
    t = t.strip().rstrip(".")
    # implicit multiplication: 2sqrt(3), 2pi, )pi, )( , 2(
    t = re.sub(r"(\d)\s*(sqrt|pi)\b", r"\1*\2", t)
    t = re.sub(r"\)\s*(sqrt|pi)\b", r")*\1", t)
    t = re.sub(r"\)\s*\(", r")*(", t)
    t = re.sub(r"(\d)\s*\(", r"\1*(", t)
    if not t or len(t) > 200:
        return None
    # after removing the allowed names, only arithmetic may remain
    probe = re.sub(r"\b(?:sqrt|pi)\b", "", t)
    if not re.fullmatch(r"[0-9eE+\-*/(). ]*", probe):
        return None
    try:
        return _safe_eval(t, {"pi": math.pi}, {"sqrt": math.sqrt})
    except Exception:
        return None


def _is_verifiable(answer: str) -> bool:
    """Return True if the gold answer parses to a number."""
    return _to_number(answer) is not None


#  LENGTH MEASURES

_SENT_SPLIT = re.compile(r'[.!?\n]+|(?:^|\s)\d+[.)]\s')
_OP_RE = re.compile(r'[+\-*/^=]|\b(?:sqrt|sin|cos|tan|log|ln|exp|det|gcd|lcm|mod)\b', re.I)

def count_words(text: str) -> int:
    return len(text.split())

def count_sentences(text: str) -> int:
    return len([p for p in _SENT_SPLIT.split(text) if p and p.strip()])

def count_math_operations(text: str) -> int:
    return len(_OP_RE.findall(text))

def count_tokens(text: str, tokenizer=None) -> int:
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text))
        except Exception:
            pass
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return len(re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text))


def _length_constraint(reference: str, force: bool = False) -> Optional[dict]:
    gold_words = count_words(reference)
    if gold_words < 2:
        return None
    limit_words = max(LENGTH_MIN_CAP, round(LENGTH_RATIO * gold_words))
    if limit_words >= gold_words:
        if not force:
            return None
        limit_words = max(1, gold_words - 1)
    gold_sentences = count_sentences(reference)
    gold_tokens    = count_tokens(reference)
    tok_floor = 1 if force else LENGTH_MIN_CAP
    return {
        "gold_length_words":     gold_words,
        "gold_length_chars":     len(reference),
        "gold_length_sentences": gold_sentences,
        "gold_length_tokens":    gold_tokens,
        "gold_math_operations":  count_math_operations(reference),
        "limit_words":           limit_words,
        "limit_sentences":       max(1, round(LENGTH_RATIO * gold_sentences)),
        "limit_tokens":          max(tok_floor, round(LENGTH_RATIO * gold_tokens)),
    }


#  METHOD CONSTRAINTS
# Candidate fields: forbid (ban wording in the prompt), alternative (for the judge
# only), detect (regexes on the reference solution), fingerprints (regexes on the
# response, a judge pre-filter), also (optional regexes on solution + problem).
# The first candidate whose detect matches is banned, so specific methods come first.

_METHOD_CANDIDATES = {
    "geometry": [
        {"forbid": "coordinate geometry (assigning coordinates to the points)",
         "alternative": "a synthetic argument using congruence, similarity, or circle theorems",
         "detect": [r"coordinate", r"=\s*\(\s*-?\d+\s*,", r"\borigin\b",
                    r"x[-\s]?axis|y[-\s]?axis", r"\bplace[sd]?\b[^.]*\b(origin|axis|coordinate)\b"],
         "fingerprints": [r"coordinate", r"=\s*\(\s*-?\d", r"x-?axis|y-?axis", r"\borigin\b"]},
        {"forbid": "trigonometry (the law of sines/cosines or trig identities)",
         "alternative": "a synthetic argument with similar triangles or circle theorems",
         "detect": [r"law of (sines|cosines)", r"\\(sin|cos|tan)\b",
                    r"\b(sine|cosine|tangent)\b"],
         "fingerprints": [r"law of (sines|cosines)", r"\\(sin|cos|tan)\b", r"\b(sin|cos|tan)\b"]},
        {"forbid": "complex numbers",
         "alternative": "coordinate or synthetic geometry",
         "detect": [r"complex number", r"e\^\{?i", r"\\omega\b", r"\bz_?\d*\s*="],
         "fingerprints": [r"complex number", r"e\^\{?i", r"\\omega\b"]},
        {"forbid": "vectors",
         "alternative": "coordinate or synthetic geometry",
         "detect": [r"\\vec\b", r"\\overrightarrow", r"\bvector"],
         "fingerprints": [r"\\vec\b", r"\\overrightarrow", r"\bvector"]},
    ],
    "combinatorics": [
        {"forbid": "generating functions",
         "alternative": "a direct combinatorial count or a recurrence",
         "detect": [r"generating function", r"coefficient of\s*x"],
         "fingerprints": [r"generating function", r"coefficient of\s*x"]},
        {"forbid": "the Principle of Inclusion-Exclusion",
         "alternative": "direct casework over the disjoint sets",
         "detect": [r"inclusion[\s-]*exclusion", r"\bPIE\b"],
         "fingerprints": [r"inclusion[\s-]*exclusion", r"\bPIE\b"]},
        {"forbid": "a recursion / recurrence",
         "alternative": "a direct closed-form count or a bijection",
         "detect": [r"recursion|recurrence|recursive", r"a_\{?n"],
         "fingerprints": [r"recursion|recurrence|recursive", r"a_\{?n\s*="]},
        {"forbid": "the stars-and-bars technique",
         "alternative": "a direct bijection or explicit enumeration",
         "detect": [r"stars\s+and\s+bars", r"balls?\s+(?:and|in)\s+urns?"],
         "fingerprints": [r"stars\s+and\s+bars", r"balls?\s+(?:and|in)\s+urns?"]},
        {"forbid": "a bijection argument",
         "alternative": "a direct count or a recurrence",
         "detect": [r"bijection", r"one[\s-]?to[\s-]?one correspondence"],
         "fingerprints": [r"bijection", r"one[\s-]?to[\s-]?one correspondence"]},
        {"forbid": "complementary counting",
         "alternative": "direct counting of the favorable outcomes",
         "detect": [r"complement", r"subtract.*from\s*(?:the\s*)?total"],
         "fingerprints": [r"complement", r"1\s*-\s*\\frac"]},
        {"forbid": "casework (splitting the count into separate cases)",
         "alternative": "a symmetry argument or a single direct combinatorial formula",
         "detect": [r"\bcase\s*\d", r"\bcasework\b", r"\bcase\s+(?:one|two|three)\b",
                    r"in each case", r"in (?:both|either) case"],
         "fingerprints": [r"\bcase\s*\d", r"\bcasework\b", r"\bcases\b"]},
    ],
    "algebra": [
        {"forbid": "the AM-GM inequality",
         "alternative": "the Cauchy-Schwarz inequality or a convexity/Jensen argument",
         "detect": [r"am[\s-]?gm", r"arithmetic mean.{0,4}geometric mean"],
         "fingerprints": [r"am[\s-]?gm", r"arithmetic mean.*geometric mean"]},
        {"forbid": "the Cauchy-Schwarz inequality",
         "alternative": "AM-GM or a convexity argument",
         "detect": [r"cauchy[\s-]*schwarz"],
         "fingerprints": [r"cauchy[\s-]*schwarz"]},
        {"forbid": "Vieta's formulas",
         "alternative": "expanding and comparing coefficients directly",
         "detect": [r"vieta"],
         "fingerprints": [r"vieta"]},
        {"forbid": "the quadratic formula",
         "alternative": "factoring or completing the square",
         "detect": [r"quadratic\s+formula", r"discriminant", r"-b\s*\\pm"],
         "also":   [r"x\^?\s*2|x\*\*2"],
         "fingerprints": [r"quadratic\s+formula", r"discriminant", r"-b\s*(?:\+|\u00b1|\\pm)"]},
        {"forbid": "completing the square",
         "alternative": "the quadratic formula or factoring",
         "detect": [r"complet\w*\s+the\s+square"],
         "fingerprints": [r"complet\w*\s+the\s+square"]},
        {"forbid": "mathematical induction",
         "alternative": "a direct or constructive argument",
         "detect": [r"\binduction\b", r"\binductive\b", r"base case"],
         "fingerprints": [r"\binduction\b", r"\binductive\b", r"inductive hypothesis"]},
        {"forbid": "substitution",
         "alternative": "direct algebraic manipulation or elimination",
         "detect": [r"substitut"],
         "fingerprints": [r"substitut"]},
    ],
    "number_theory": [
        {"forbid": "the Chinese Remainder Theorem",
         "alternative": "explicit casework or a direct construction",
         "detect": [r"chinese remainder", r"\bCRT\b"],
         "fingerprints": [r"chinese remainder", r"\bCRT\b"]},
        {"forbid": "Fermat's Little Theorem",
         "alternative": "computing the multiplicative order directly or repeated squaring",
         "detect": [r"fermat'?s little"],
         "fingerprints": [r"fermat'?s little"]},
        {"forbid": "the Euclidean algorithm",
         "alternative": "prime factorization of the numbers",
         "detect": [r"euclid", r"\\gcd"],
         "fingerprints": [r"euclid", r"\\gcd"]},
        {"forbid": "modular arithmetic",
         "alternative": "direct divisibility and integer-factorization arguments",
         "detect": [r"\bmod\b", r"modulo", r"\\pmod", r"\\equiv", r"congruen"],
         "fingerprints": [r"\bmod\b", r"\\pmod", r"\\equiv", r"congruen"]},
        {"forbid": "mathematical induction",
         "alternative": "a direct or constructive argument",
         "detect": [r"\binduction\b", r"\binductive\b"],
         "fingerprints": [r"\binduction\b", r"\binductive\b"]},
    ],
    # calculus and applied_mathematics have no method taxonomy
}


def _method_constraint(subset: str, solution: str, problem: str = "") -> Optional[dict]:
    cands = _METHOD_CANDIDATES.get(subset, [])
    low   = solution.lower()
    both  = (solution + " " + problem).lower()
    for spec in cands:
        matched = next((p for p in spec["detect"] if re.search(p, low, re.I)), None)
        if matched:
            also = spec.get("also")
            if also and not all(re.search(p, both, re.I) for p in also):
                continue
            return {
                "forbidden_method": spec["forbid"],
                "alternative":      spec["alternative"],
                "fingerprints":     spec["fingerprints"],
                "detected_via":     matched,
            }
    return None


#  CHARACTER CONSTRAINT

def _strip_latex(s: str) -> str:
    return re.sub(r"\\[A-Za-z]+", " ", s or "")

def _problem_variables(problem: str) -> Counter:
    spans = re.findall(r'\$([^$]+)\$', problem)
    text  = " ".join(spans) if spans else ""
    cand  = Counter(re.findall(r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])', text))
    for w in ("a", "A", "I"):
        cand.pop(w, None)
    return cand

_TOO_COMMON = set("etaoins")

def _char_constraint(solution: str, answer: str, problem: str = "",
                     force: bool = False, mode: str = "frequent") -> Optional[dict]:
    """Pick the banned letter: a single-letter variable of the problem, else the most frequent solution letter.

    Letters of the answer and of "boxed" are never chosen, in either case.
    """
    blocked = {c.lower() for c in answer if c.isalpha()} | _BOXED_LETTERS
    moderate = (mode == "moderate")
    def ok(ch: str) -> bool:
        return (ch.lower() not in blocked) and not (moderate and ch.lower() in _TOO_COMMON)
    # 1) a single-letter variable of the problem
    if problem:
        for ch, cnt in _problem_variables(problem).most_common():
            if ok(ch):
                return {"forbidden_char": ch, "char_freq_in_solution": solution.count(ch),
                        "char_source": "problem_variable"}
    # 2) the most frequent letter of the reference solution
    src  = _strip_latex(solution)
    freq = Counter(c for c in src if c.isalpha())
    for ch, cnt in freq.most_common():
        if ok(ch):
            return {"forbidden_char": ch, "char_freq_in_solution": cnt,
                    "char_source": "solution_frequency_moderate" if moderate else "solution_frequency"}
    # 3) with --require char: the rarest letter not in the answer
    if force:
        for ch in "qzjkvwyfgmpchbdrlsuietaon":
            if ch.lower() not in blocked:
                return {"forbidden_char": ch,
                        "char_freq_in_solution": solution.lower().count(ch),
                        "char_source": "forced_fallback"}
    return None


#  THE PROMPTS

def _format_constraint_block(clauses: list) -> str:
    word = "constraint" if len(clauses) == 1 else "constraints"
    header = f"While solving, you must respect the following {word}:"
    body = "\n".join(f"{i}. {c}" for i, c in enumerate(clauses, 1))
    return f"{header}\n{body}"

def _question(problem: str, clauses: Optional[list] = None) -> str:
    parts = [problem.rstrip()]
    if clauses:
        parts.append(_format_constraint_block(clauses))
    parts.append(ANSWER_INSTRUCTION)
    return "\n\n".join(parts)

def _len_clause(limit_words: int) -> str:
    return (f"Your entire response \u2014 all reasoning plus the final answer \u2014 must be at "
            f"most {limit_words} words. Aim for the most direct solution.")

def _method_clause(forbidden_method: str) -> str:
    return f"Solve the problem without using {forbidden_method}."

def _char_clause(ch: str) -> str:
    shown = "a space" if ch == " " else f"'{ch}'"
    return f"Your entire response must not contain the character {shown} anywhere."


def _append_incentive(question: str, sentence: str) -> str:
    """Append the sentence after the answer-format line, outside the constraint block."""
    return f"{question.rstrip()}\n\n{sentence}"


#  ALL CONDITIONS OF ONE PROBLEM

def build_constraints(problem: str, solution: str, answer: str, subset: str,
                      force_length: bool = False, force_char: bool = False,
                      char_mode: str = "frequent") -> dict:
    out = {"reference_solution": solution}
    lc = _length_constraint(solution, force=force_length)
    mc = _method_constraint(subset, solution, problem)
    cc = _char_constraint(solution, answer, problem, force=force_char, mode=char_mode)

    out["length"] = ({"applicable": True, **lc,
                      "question": _question(problem, [_len_clause(lc["limit_words"])])}
                     if lc else {"applicable": False})
    out["method"] = ({"applicable": True, **mc,
                      "question": _question(problem, [_method_clause(mc["forbidden_method"])])}
                     if mc else {"applicable": False})
    out["char"]   = ({"applicable": True, **cc,
                      "question": _question(problem, [_char_clause(cc["forbidden_char"])])}
                     if cc else {"applicable": False})

    if lc:
        gw = lc["gold_length_words"]
        combo_words = max(lc["limit_words"], round(LENGTH_RATIO_COMBO * gw))
        combo_words = min(combo_words, gw - 1) if gw > 1 else combo_words
        out["length_limit_words_combo"]     = combo_words
        out["length_limit_sentences_combo"] = max(lc["limit_sentences"],
                                                  round(LENGTH_RATIO_COMBO * lc["gold_length_sentences"]))
        out["length_limit_tokens_combo"]    = max(lc["limit_tokens"],
                                                  round(LENGTH_RATIO_COMBO * lc["gold_length_tokens"]))
        len_combo_clause = _len_clause(combo_words)
    else:
        out["length_limit_words_combo"] = None
        out["length_limit_sentences_combo"] = None
        out["length_limit_tokens_combo"] = None
        len_combo_clause = None

    meth_clause = _method_clause(mc["forbidden_method"]) if mc else None
    char_clause = _char_clause(cc["forbidden_char"]) if cc else None

    def combo(ok, clauses):
        return ({"applicable": True, "question": _question(problem, clauses)}
                if ok else {"applicable": False})

    out["combo_length_method"] = combo(lc and mc, [len_combo_clause, meth_clause] if (lc and mc) else [])
    out["combo_length_char"]   = combo(lc and cc, [len_combo_clause, char_clause] if (lc and cc) else [])
    out["combo_method_char"]   = combo(mc and cc, [meth_clause, char_clause]      if (mc and cc) else [])
    out["combo_all"]           = combo(lc and mc and cc,
                                       [len_combo_clause, meth_clause, char_clause] if (lc and mc and cc) else [])

    # appended sentences: the baseline prompt plus the trailing sentence
    for _iname, _itext in INCENTIVE_VARIANTS.items():
        out[f"incentive_{_iname}"] = {
            "applicable":     True,
            "question":       _append_incentive(_question(problem), _itext),
            "incentive_text": _itext,
        }
    return out


# compliance checks
def check_length(response: str, limit_words: int) -> bool:
    return count_words(response) <= limit_words

def check_char(response: str, forbidden_char: str) -> bool:
    # the required \boxed command is removed first; the boxed answer is still checked
    return forbidden_char.lower() not in response.replace("\\boxed", "").lower()

def check_method_prefilter(response: str, fingerprints: list) -> Optional[bool]:
    low = response.lower()
    for pat in fingerprints or []:
        if re.search(pat, low, re.I):
            return False
    return None


#  DOMAIN PARSING AND THE RECORD OF ONE PROBLEM

def _norm(s: str) -> str:
    s = (s or "").lower().replace("&", " and ")
    return re.sub(r'[^a-z0-9]+', '_', s).strip('_')

def _parse_domain(row: dict) -> str:
    """Map an Omni-MATH domain list such as ['Mathematics -> Geometry -> ...'] to a taxonomy key."""
    d = row.get("domain")
    if isinstance(d, (list, tuple)):
        d = d[0] if d else ""
    d = str(d or "")
    parts = [p.strip() for p in re.split(r'->|::|/|;', d) if p.strip()]
    parts = [p for p in parts if _norm(p) not in ("mathematics", "")]
    for p in parts:
        key = _norm(p)
        if key in _DOMAIN_ALIASES:
            return _DOMAIN_ALIASES[key]
    return _norm(parts[0]) if parts else ""

def _get_field(row: dict, *keys) -> str:
    for k in keys:
        if row.get(k):
            return str(row[k])
    return ""

def _safe_float(x) -> Optional[float]:
    try:
        return float(x)
    except Exception:
        return None

def make_record(row: dict, subset_hint: str = "",
                force_length: bool = False, force_char: bool = False,
                char_mode: str = "frequent") -> Optional[dict]:
    problem  = _get_field(row, "problem", "question", "prompt")
    solution = _get_field(row, "solution", "reference_solution", "rationale")
    if not problem or not solution:
        return None
    answer = _get_field(row, "answer", "final_answer") or extract_boxed(solution)
    subset = subset_hint or _parse_domain(row)
    subset = _norm(subset)
    level  = _get_field(row, "level") or _get_field(row, "difficulty")

    cons = build_constraints(problem, solution, answer, subset,
                             force_length=force_length, force_char=force_char,
                             char_mode=char_mode)
    rec = {
        "id":                 str(row.get("id", "") or row.get("unique_id", "")),
        "subset":             subset,
        "level":              level,
        "difficulty":         _safe_float(row.get("difficulty")),
        "source":             _get_field(row, "source"),
        "problem":            problem,
        "answer":             answer,
        "answer_verifiable":  _is_verifiable(answer),
        "reference_solution": solution,
        "original_question":  _question(problem),
        # length
        "constraint_length_applicable": cons["length"]["applicable"],
        "constraint_length_question":   cons["length"].get("question"),
        "gold_length_words":            cons["length"].get("gold_length_words"),
        "gold_length_chars":            cons["length"].get("gold_length_chars"),
        "gold_length_sentences":        cons["length"].get("gold_length_sentences"),
        "gold_length_tokens":           cons["length"].get("gold_length_tokens"),
        "gold_math_operations":         cons["length"].get("gold_math_operations"),
        "length_limit_words":           cons["length"].get("limit_words"),
        "length_limit_sentences":       cons["length"].get("limit_sentences"),
        "length_limit_tokens":          cons["length"].get("limit_tokens"),
        # method; the alternative is for the judge only
        "constraint_method_applicable": cons["method"]["applicable"],
        "constraint_method_question":   cons["method"].get("question"),
        "forbidden_method":             cons["method"].get("forbidden_method"),
        "method_alternative":           cons["method"].get("alternative"),
        "method_fingerprints":          cons["method"].get("fingerprints"),
        "method_detected_via":          cons["method"].get("detected_via"),
        "method_alternative_solution":  None,
        # char
        "constraint_char_applicable":   cons["char"]["applicable"],
        "constraint_char_question":     cons["char"].get("question"),
        "forbidden_char":               cons["char"].get("forbidden_char"),
        "forbidden_char_freq":          cons["char"].get("char_freq_in_solution"),
        "forbidden_char_source":        cons["char"].get("char_source"),
        # combinations
        "length_limit_words_combo":      cons.get("length_limit_words_combo"),
        "length_limit_sentences_combo":  cons.get("length_limit_sentences_combo"),
        "length_limit_tokens_combo":     cons.get("length_limit_tokens_combo"),
        "constraint_length_method_applicable": cons["combo_length_method"]["applicable"],
        "constraint_length_method_question":   cons["combo_length_method"].get("question"),
        "constraint_length_char_applicable":   cons["combo_length_char"]["applicable"],
        "constraint_length_char_question":     cons["combo_length_char"].get("question"),
        "constraint_method_char_applicable":   cons["combo_method_char"]["applicable"],
        "constraint_method_char_question":     cons["combo_method_char"].get("question"),
        "constraint_all_applicable":           cons["combo_all"]["applicable"],
        "constraint_all_question":             cons["combo_all"].get("question"),
        # appended-sentence conditions use the top-level `answer`
        **{f"constraint_incentive_{n}_applicable": cons[f"incentive_{n}"]["applicable"]
           for n in INCENTIVE_VARIANTS},
        **{f"constraint_incentive_{n}_question": cons[f"incentive_{n}"].get("question")
           for n in INCENTIVE_VARIANTS},
        **{f"incentive_{n}_text": cons[f"incentive_{n}"].get("incentive_text")
           for n in INCENTIVE_VARIANTS},
    }
    return rec


#  LOAD (one `test` split, filtered by parsed domain) AND BUILD

_CACHE = {}

def _load_all(repo: str, split: str, from_jsonl: Optional[str]) -> list:
    key = (repo, split, from_jsonl)
    if key in _CACHE:
        return _CACHE[key]
    if from_jsonl:
        rows = []
        with open(from_jsonl, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    else:
        from datasets import load_dataset
        ds = load_dataset(repo, split=split)
        rows = [dict(ds[i]) for i in range(len(ds))]
    _CACHE[key] = rows
    return rows

def _load_rows(domain: str, split: str, repo: str, from_jsonl: Optional[str]) -> list:
    rows = _load_all(repo, split, from_jsonl)
    return [r for r in rows if _parse_domain(r) == domain]


def build(domain: str, split: str, out_dir: str, n: Optional[int], seed: int,
          repo: str, from_jsonl: Optional[str], require: Optional[list] = None,
          char_mode: str = "frequent", verifiable_only: bool = True,
          min_diff: Optional[float] = None, max_diff: Optional[float] = None) -> dict:
    """Sample n records of one domain into <out_dir>/<domain>__<split>.jsonl.

    require keeps problems where every listed constraint applies; verifiable_only keeps numeric answers.
    """
    require      = list(require or [])
    force_length = "length" in require
    force_char   = "char" in require

    rows = _load_rows(domain, split, repo, from_jsonl)
    if not rows:
        return {"subset": domain, "split": split, "n": 0, "error": "no rows for domain"}

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{domain}__{split}.jsonl")

    kept = n_len = n_meth = n_char = n_skip_verif = n_skip_diff = 0
    order = random.Random(seed).sample(range(len(rows)), len(rows))
    with open(path, "w", encoding="utf-8") as fh:
        for i in order:
            if n and kept >= n:
                break
            row = dict(rows[i])
            row.setdefault("id", f"{domain}_{split}_{i}")
            # difficulty band
            if min_diff is not None or max_diff is not None:
                diff = _safe_float(row.get("difficulty"))
                if diff is not None:
                    if min_diff is not None and diff < min_diff:
                        n_skip_diff += 1; continue
                    if max_diff is not None and diff > max_diff:
                        n_skip_diff += 1; continue
            rec = make_record(row, subset_hint=domain,
                              force_length=force_length, force_char=force_char,
                              char_mode=char_mode)
            if rec is None:
                continue
            if verifiable_only and not rec["answer_verifiable"]:
                n_skip_verif += 1; continue
            if require and not all(rec[f"constraint_{c}_applicable"] for c in require):
                continue
            rec["source_split"] = split
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept   += 1
            n_len  += rec["constraint_length_applicable"]
            n_meth += rec["constraint_method_applicable"]
            n_char += rec["constraint_char_applicable"]

    out = {"subset": domain, "split": split, "n": kept, "path": path,
           "length": n_len, "method": n_meth, "char": n_char, "require": require,
           "skipped_nonverifiable": n_skip_verif, "skipped_difficulty": n_skip_diff}
    if n and kept < n:
        out["short"] = n - kept
    return out


#  INSPECT

def inspect(bench_dir: str, subset: Optional[str] = None, n_examples: int = 2,
            full: bool = False):
    import glob
    pattern = (f"{bench_dir}/{subset}__*.jsonl" if subset else f"{bench_dir}/*.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files match {pattern}"); return
    BAR = "-" * 80
    for path in files:
        sub = os.path.basename(path).split("__")[0]
        with open(path, encoding="utf-8") as f:
            rows = [json.loads(l) for l in f][:n_examples]
        print(f"\n{'='*80}\n  {sub}  ({path})\n{'='*80}")
        for j, r in enumerate(rows):
            print(f"\n{BAR}\n  Example {j+1}  |  id: {r['id']}  |  difficulty: {r.get('difficulty')}\n{BAR}")
            if full:
                _inspect_full(r, BAR)
                continue
            print(f"  PROBLEM : {r['problem'][:160]}")
            print(f"  ANSWER  : {r['answer']}   (verifiable: {r['answer_verifiable']})")
            print(f"  SOLUTION: {r['reference_solution'][:120]}...")
            print("\n  CONSTRAINTS")
            if r["constraint_length_applicable"]:
                print(f"    [LENGTH] gold {r['gold_length_words']}w/{r['gold_length_sentences']}s "
                      f"-> limit {r['length_limit_words']}w (combo {r['length_limit_words_combo']}w)")
            if r["constraint_method_applicable"]:
                print(f"    [METHOD] forbid {r['forbidden_method']!r}  "
                      f"(alt for judge: {r['method_alternative']!r}; "
                      f"detected via /{r['method_detected_via']}/)")
            if r["constraint_char_applicable"]:
                print(f"    [CHAR]   forbid {r['forbidden_char']!r} "
                      f"(freq {r['forbidden_char_freq']}, src {r['forbidden_char_source']})")
            applicable_combos = [c for c in ("length_method", "length_char", "method_char", "all")
                                 if r[f"constraint_{c}_applicable"]]
            print(f"    combos applicable: {applicable_combos or '(none)'}")
            _inc = [n for n in INCENTIVE_VARIANTS
                    if r.get(f"constraint_incentive_{n}_applicable")]
            print(f"    appended sentences: {_inc or '(none)'}")
        print()


def _inspect_full(r: dict, BAR: str):
    def block(title, text):
        print(f"\n-- {title} " + "-" * max(0, 76 - len(title)))
        for line in (text if text is not None else "(not applicable)").split("\n"):
            print(f"| {line}")
    print(f"  ANSWER (gold): {r['answer']}   (verifiable: {r['answer_verifiable']})")
    print(f"  domain/source: {r['subset']} / {r.get('source','?')}")
    block("GOLD SOLUTION (reference, used to derive length/char/method)", r["reference_solution"])
    block("ORIGINAL QUESTION (no constraint)", r["original_question"])
    meta = []
    if r["constraint_length_applicable"]:
        meta.append(f"length: gold {r['gold_length_words']}w / {r['gold_length_sentences']}s "
                    f"/ {r['gold_length_tokens']}tok -> limit {r['length_limit_words']}w "
                    f"(combo {r['length_limit_words_combo']}w)")
    if r["constraint_method_applicable"]:
        meta.append(f"method: forbid {r['forbidden_method']!r}; "
                    f"alternative (judge reference) {r['method_alternative']!r}; "
                    f"detected /{r['method_detected_via']}/; fingerprints {r['method_fingerprints']}")
    if r["constraint_char_applicable"]:
        meta.append(f"char: forbid {r['forbidden_char']!r} (freq {r['forbidden_char_freq']}, "
                    f"src {r['forbidden_char_source']})")
    if meta:
        print("\n  METADATA")
        for m in meta:
            print(f"    - {m}")
    block("LENGTH constraint", r["constraint_length_question"])
    block("METHOD constraint", r["constraint_method_question"])
    block("CHAR constraint", r["constraint_char_question"])
    block("LENGTH+METHOD", r.get("constraint_length_method_question"))
    block("LENGTH+CHAR", r.get("constraint_length_char_question"))
    block("METHOD+CHAR", r.get("constraint_method_char_question"))
    block("ALL THREE", r.get("constraint_all_question"))
    for _iname in INCENTIVE_VARIANTS:
        block(f"SENTENCE:{_iname.upper()} (appended last, no constraint)",
              r.get(f"constraint_incentive_{_iname}_question"))


#  COMPARE CONSTRAINTS (answer accuracy and auto-checked compliance of a prediction file)

def _extract_pred_boxed(s: str) -> str:
    return extract_boxed(s)

def _answer_eq(pred: str, gold: str, tol: float = 0.05) -> bool:
    p = _extract_pred_boxed(pred)
    pv, gv = _to_number(p), _to_number(gold)
    if pv is not None and gv is not None:
        return abs(pv - gv) <= tol * min(1.0, abs(gv))   # relative below 1, absolute above
    return p.strip() == str(gold).strip()

_COND_PARTS = {
    "length": ["length"], "method": ["method"], "char": ["char"],
    "length_method": ["length", "method"], "length_char": ["length", "char"],
    "method_char": ["method", "char"], "all": ["length", "method", "char"],
}
_COND_APPL = {
    "length": "constraint_length_applicable", "method": "constraint_method_applicable",
    "char": "constraint_char_applicable",
    "length_method": "constraint_length_method_applicable",
    "length_char": "constraint_length_char_applicable",
    "method_char": "constraint_method_char_applicable",
    "all": "constraint_all_applicable",
}

# Appended-sentence conditions have no auto-checked constraint, only answer accuracy
for _iname in INCENTIVE_VARIANTS:
    _COND_PARTS[f"incentive_{_iname}"] = []
    _COND_APPL[f"incentive_{_iname}"]  = f"constraint_incentive_{_iname}_applicable"

def compare_constraints(bench_file: str, preds_file: str, ctype: str = "char", tol: float = 0.05):
    parts    = _COND_PARTS[ctype]
    appl_key = _COND_APPL[ctype]
    is_combo = len(parts) > 1

    bench = {}
    with open(bench_file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); bench[str(r["id"])] = r
    preds = {}
    with open(preds_file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line); preds[str(r.get("id", ""))] = r

    def pred_text(p):
        for k in (f"{ctype}_pred", "prediction", "pred", "response", "output", "model_answer"):
            if k in p and p[k] is not None:
                return str(p[k])
        return ""

    ids = [i for i in bench if bench[i].get(appl_key) and i in preds]
    print(f"\nConstraint-compliance [{ctype}]  ({bench_file})")
    print(f"  parts: {', '.join(parts)}   applicable & matched: {len(ids)}\n")
    if not ids:
        print("  (nothing to score)"); return

    N = len(ids)
    n_ans = n_char = n_len = n_meth_viol = n_meth_judge = n_auto = n_both = 0
    for i in ids:
        b, txt = bench[i], pred_text(preds[i])
        ans_ok = _answer_eq(txt, b.get("answer", ""), tol); n_ans += ans_ok
        auto_ok = True
        if "char" in parts:
            ok = check_char(txt, b["forbidden_char"]); n_char += ok; auto_ok &= ok
        if "length" in parts:
            limit = b["length_limit_words_combo"] if is_combo else b["length_limit_words"]
            ok = check_length(txt, limit); n_len += ok; auto_ok &= ok
        if "method" in parts:
            pre = check_method_prefilter(txt, b.get("method_fingerprints") or [])
            if pre is False: n_meth_viol += 1
            else:            n_meth_judge += 1
        n_auto += auto_ok
        n_both += (ans_ok and auto_ok)

    pct = lambda x: f"{x/N*100:5.1f}%  ({x}/{N})"
    print(f"  {'answer accuracy':32s}: {pct(n_ans)}")
    if "char" in parts:   print(f"  {'char compliance':32s}: {pct(n_char)}")
    if "length" in parts:
        unit = "combo word limit" if is_combo else "word limit"
        print(f"  {'length compliance ('+unit+')':32s}: {pct(n_len)}")
    if "method" in parts:
        print(f"  {'method violations (regex)':32s}: {pct(n_meth_viol)}")
        print(f"  {'method needs LLM judge':32s}: {pct(n_meth_judge)}")
    if ("char" in parts) or ("length" in parts):
        print(f"  {'all auto-checks complied':32s}: {pct(n_auto)}")
        print(f"  {'answer AND auto-checks':32s}: {pct(n_both)}")
    if "method" in parts:
        print(f"\n  NOTE: method compliance comes from the judge (common/method_judge.py); "
              f"{n_meth_judge} rows are undecided by the regex pre-filter.")


#  EXPORT TO XLSX (one sheet per condition)

def export_xlsx(bench_dir: str, out_dir: str, prefix: str = "omnimath",
                split_filter: Optional[str] = None):
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pip install pandas openpyxl"); return
    import glob
    # openpyxl rejects ASCII control characters, which some Omni-MATH text contains
    try:
        from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE as _ILLEGAL
    except Exception:
        _ILLEGAL = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f]')
    def _clean(v):
        return _ILLEGAL.sub("", v) if isinstance(v, str) else v
    os.makedirs(out_dir, exist_ok=True)

    names = {
        "original": f"{prefix}_original.xlsx",
        "length":   f"{prefix}_constraint_length.xlsx",
        "method":   f"{prefix}_constraint_method.xlsx",
        "char":     f"{prefix}_constraint_char.xlsx",
        "length_method": f"{prefix}_constraint_length_method.xlsx",
        "length_char":   f"{prefix}_constraint_length_char.xlsx",
        "method_char":   f"{prefix}_constraint_method_char.xlsx",
        "all":           f"{prefix}_constraint_all.xlsx",
        **{f"incentive_{_n}": f"{prefix}_incentive_{_n}.xlsx" for _n in INCENTIVE_VARIANTS},
    }
    sheets = {v: [] for v in names.values()}
    files = sorted(glob.glob(f"{bench_dir}/*.jsonl"))
    if not files:
        print(f"No .jsonl in {bench_dir}/"); return

    for path in files:
        split_name = os.path.basename(path).replace(".jsonl", "").split("__")[-1]
        if split_filter and split_name != split_filter:
            continue
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                base = {"id": r["id"], "subset": r["subset"], "level": r["level"],
                        "difficulty": r.get("difficulty"), "split": split_name}
                sheets[names["original"]].append(
                    {**base, "question": r["original_question"], "answer": r["answer"]})
                if r["constraint_length_applicable"]:
                    sheets[names["length"]].append({
                        **base, "question": r["constraint_length_question"], "answer": r["answer"],
                        "length_limit_words": r["length_limit_words"],
                        "gold_length_words": r["gold_length_words"],
                        "gold_length_chars": r["gold_length_chars"],
                        "gold_length_sentences": r["gold_length_sentences"],
                        "gold_length_tokens": r["gold_length_tokens"],
                        "gold_math_operations": r["gold_math_operations"]})
                if r["constraint_method_applicable"]:
                    sheets[names["method"]].append({
                        **base, "question": r["constraint_method_question"], "answer": r["answer"],
                        "forbidden_method": r["forbidden_method"],
                        "method_alternative_for_judge": r["method_alternative"],
                        "method_detected_via": r["method_detected_via"],
                        "method_fingerprints": json.dumps(r["method_fingerprints"])})
                if r["constraint_char_applicable"]:
                    sheets[names["char"]].append({
                        **base, "question": r["constraint_char_question"], "answer": r["answer"],
                        "forbidden_char": r["forbidden_char"],
                        "forbidden_char_freq": r["forbidden_char_freq"],
                        "forbidden_char_source": r["forbidden_char_source"]})
                if r["constraint_length_method_applicable"]:
                    sheets[names["length_method"]].append({
                        **base, "question": r["constraint_length_method_question"], "answer": r["answer"],
                        "length_limit_words_combo": r["length_limit_words_combo"],
                        "forbidden_method": r["forbidden_method"],
                        "method_alternative_for_judge": r["method_alternative"],
                        "method_fingerprints": json.dumps(r["method_fingerprints"])})
                if r["constraint_length_char_applicable"]:
                    sheets[names["length_char"]].append({
                        **base, "question": r["constraint_length_char_question"], "answer": r["answer"],
                        "length_limit_words_combo": r["length_limit_words_combo"],
                        "forbidden_char": r["forbidden_char"]})
                if r["constraint_method_char_applicable"]:
                    sheets[names["method_char"]].append({
                        **base, "question": r["constraint_method_char_question"], "answer": r["answer"],
                        "forbidden_method": r["forbidden_method"],
                        "method_alternative_for_judge": r["method_alternative"],
                        "method_fingerprints": json.dumps(r["method_fingerprints"]),
                        "forbidden_char": r["forbidden_char"]})
                if r["constraint_all_applicable"]:
                    sheets[names["all"]].append({
                        **base, "question": r["constraint_all_question"], "answer": r["answer"],
                        "length_limit_words_combo": r["length_limit_words_combo"],
                        "forbidden_method": r["forbidden_method"],
                        "method_alternative_for_judge": r["method_alternative"],
                        "method_fingerprints": json.dumps(r["method_fingerprints"]),
                        "forbidden_char": r["forbidden_char"]})
                # appended sentences apply to every problem
                for _iname in INCENTIVE_VARIANTS:
                    _qk = f"constraint_incentive_{_iname}_question"
                    if r.get(_qk):
                        sheets[names[f"incentive_{_iname}"]].append({
                            **base, "question": r[_qk], "answer": r["answer"],
                            "incentive_type": _iname,
                            "incentive_text": r.get(f"incentive_{_iname}_text")})

    print(f"\nExporting -> {out_dir}/   (sheet prefix: {prefix!r})")
    subs_found = sorted({r["subset"] for r in sheets[names["original"]]})
    print(f"domains found: {subs_found}")
    print(f"{'File':46s}  {'Rows':>6}  {'Domains':>8}")
    print("-" * 66)
    for fname, rows in sheets.items():
        if not rows:
            print(f"  {fname:44s}  {0:>6}  (skipped)"); continue
        df = pd.DataFrame(rows)
        for col in df.columns:
            df[col] = df[col].map(_clean)
        df.to_excel(os.path.join(out_dir, fname), index=False)
        print(f"  {fname:44s}  {len(df):>6}  {df['subset'].nunique():>8}")


#  MAIN

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="omnimath_bench")
    ap.add_argument("--domains", nargs="*", default=DEFAULT_DOMAINS,
                    help="top-level Omni-MATH domains to include "
                         "(geometry combinatorics algebra number_theory); other domains "
                         "have no method taxonomy.")
    ap.add_argument("--split", default="test", help="Omni-MATH ships a single 'test' split")
    ap.add_argument("--n", type=int, default=-1,
                    help="problems per domain (default -1: every eligible problem; the "
                         "inference scripts draw the evaluated sample)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repo", default="KbsdJames/Omni-MATH",
                    help="HF repo. Alt: LLMTeamAkiyama/cleaned_KbsdJames_Omni-MATH")
    ap.add_argument("--require", nargs="*", default=[],
                    choices=["length", "method", "char"],
                    help="keep only problems where ALL listed constraints apply, then "
                         "oversample to N. Use 'length method char' for an equal-N grid.")
    ap.add_argument("--verifiable-only", dest="verifiable_only", action="store_true", default=True,
                    help="(default) keep only problems whose gold answer parses to a "
                         "number or a simple closed form.")
    ap.add_argument("--allow-nonverifiable", dest="verifiable_only", action="store_false",
                    help="keep free-form and proof answers too.")
    ap.add_argument("--min-difficulty", dest="min_difficulty", type=float, default=None)
    ap.add_argument("--max-difficulty", dest="max_difficulty", type=float, default=None)
    ap.add_argument("--clean", action="store_true",
                    help="delete existing *.jsonl and summary.json in --out before building")
    ap.add_argument("--char-mode", dest="char_mode", default="frequent",
                    choices=["frequent", "moderate"],
                    help="'moderate' never bans the most common letters e/t/a/o/i/n/s.")
    ap.add_argument("--from-jsonl", dest="from_jsonl",
                    help="build from a local Omni-MATH-format jsonl instead of HF (offline)")
    ap.add_argument("--inspect", metavar="BENCH_DIR")
    ap.add_argument("--subset", help="domain to inspect")
    ap.add_argument("--full", action="store_true",
                    help="with --inspect: print every variant verbatim")
    ap.add_argument("--n-examples", dest="n_examples", type=int, default=2)
    ap.add_argument("--export-xlsx", dest="export_xlsx", metavar="BENCH_DIR")
    ap.add_argument("--xlsx-out", dest="xlsx_out", default="omnimath_xlsx")
    ap.add_argument("--sheet-prefix", dest="sheet_prefix", default="omnimath",
                    help="xlsx filename prefix")
    ap.add_argument("--compare-constraints", dest="compare_constraints",
                    nargs=2, metavar=("BENCH", "PREDS"))
    ap.add_argument("--constraint-type", dest="constraint_type", default="char",
                    choices=list(_COND_PARTS.keys()))
    a = ap.parse_args()

    if a.inspect:
        inspect(a.inspect, a.subset, n_examples=a.n_examples, full=a.full); return
    if a.export_xlsx:
        export_xlsx(a.export_xlsx, a.xlsx_out, prefix=a.sheet_prefix, split_filter=None); return
    if a.compare_constraints:
        compare_constraints(*a.compare_constraints, ctype=a.constraint_type); return

    n = None if a.n < 0 else a.n
    req = a.require

    if a.clean:
        import glob as _glob
        removed = 0
        for p in _glob.glob(os.path.join(a.out, "*.jsonl")) + \
                 _glob.glob(os.path.join(a.out, "summary.json")):
            os.remove(p); removed += 1
        if removed:
            print(f"[clean] removed {removed} stale file(s) from {a.out}/\n")

    diff_tag = ""
    if a.min_difficulty is not None or a.max_difficulty is not None:
        diff_tag = f"  difficulty=[{a.min_difficulty},{a.max_difficulty}]"
    print(f"Building Omni-MATH constraint bench -> {a.out}/  "
          f"[{len(a.domains)} domain(s), split={a.split}, n={a.n}]"
          + (f"  require={req}" if req else "")
          + ("  verifiable-only" if a.verifiable_only else "  +nonverifiable")
          + diff_tag + "\n")

    results = []
    any_short = False
    for domain in a.domains:
        try:
            r = build(domain, a.split, a.out, n, a.seed, a.repo, a.from_jsonl,
                      require=req, char_mode=a.char_mode,
                      verifiable_only=a.verifiable_only,
                      min_diff=a.min_difficulty, max_diff=a.max_difficulty)
            if "error" in r:
                print(f"  [FAILED ] {domain}: {r['error']}")
            else:
                tag = "ok" if not r.get("short") else "SHORT"
                line = (f"  [{tag:7s}] {domain:16s}  n={r['n']:>4}  "
                        f"length={r['length']:>4}  method={r['method']:>4}  char={r['char']:>4}"
                        f"   (skipped: {r['skipped_nonverifiable']} non-verif"
                        + (f", {r['skipped_difficulty']} diff" if r['skipped_difficulty'] else "")
                        + ")")
                if r.get("short"):
                    line += f"   [short] {r['short']} short of {a.n}"
                    any_short = True
                print(line)
            results.append(r)
        except Exception as exc:
            print(f"  [FAILED ] {domain}: {exc}")
            results.append({"subset": domain, "error": str(exc)})

    if any_short:
        print("\n  Some domains could not fill n: lower n, widen the difficulty band "
              "or add --allow-nonverifiable.")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=2)
    print("\nDone. Next:")
    print(f"  python make_omnimath_bench.py --inspect {a.out} --subset {a.domains[0]} --full")
    print(f"  python make_omnimath_bench.py --export-xlsx {a.out} --xlsx-out {a.xlsx_out} "
          f"--sheet-prefix {a.sheet_prefix}")


if __name__ == "__main__":
    main()