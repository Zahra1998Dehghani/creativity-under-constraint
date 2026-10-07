#!/usr/bin/env python3
"""
Build the OMEGA benchmark versions from the OMEGA source problems (allenai/omega-explorative).

Writes symbolic variants with recomputed answers, NoOp distractor versions, and the
constraint and appended-sentence conditions, one JSONL row per variant of a problem.

Usage:
  python make_omega_bench.py --out bench --splits test_in test_out --n 100
  python make_omega_bench.py --export-xlsx variants --out bench     # xlsx sheets for the inference scripts
  python make_omega_bench.py --verify-all bench                      # independent verifiers over every variant
"""

import argparse, json, math, os, random, re, signal, sys, time, unittest
from collections import Counter
from typing import Optional, Tuple
import numpy as np
import sympy as sp
from sympy.parsing.sympy_parser import (
    parse_expr, standard_transformations,
    implicit_multiplication_application, convert_xor,
)

N_VARIANTS = 5   # independent symbolic variants per question
VARIANT_DRAWS = 6  # solver draws per variant before the problem keeps its original

# Sympy timeouts: each call is cut off after _SYMPY_CALL_TIMEOUT seconds, and each
# solver attempt has a total budget of _SYMPY_BUDGET seconds (_sympy_budget).

_SYMPY_CALL_TIMEOUT = 4   # seconds per individual sp.solve / sp.diff call
_SYMPY_BUDGET       = 8   # seconds total per (question, variant) attempt

class _SympyTimeout(Exception):
    pass

def _sympy_call(fn, *args, timeout: int = _SYMPY_CALL_TIMEOUT):
    """Call fn(*args) and return None if it takes longer than `timeout` seconds.

    Uses SIGALRM on Unix and a daemon thread on Windows, where the call keeps running."""
    if hasattr(signal, 'SIGALRM'):
        # Unix path
        def _handler(sig, frame): raise _SympyTimeout()
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(timeout)
        try:
            return fn(*args)
        except _SympyTimeout:
            return None
        except Exception:
            raise
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        # Windows path
        import threading
        result: list = [None]
        error:  list = [None]
        def _run():
            try:    result[0] = fn(*args)
            except Exception as e: error[0] = e
        t = threading.Thread(target=_run, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            return None          # timed out: sympy thread keeps running as daemon
        if error[0] is not None:
            raise error[0]
        return result[0]


def _deadline() -> float:
    """Return absolute deadline (now + budget) for one solver attempt."""
    return time.monotonic() + _SYMPY_BUDGET


def _over(deadline: float) -> bool:
    return time.monotonic() > deadline

# the OMEGA categories (Hugging Face configurations)
ALL_SUBSETS = [
    "algebra_func_area","algebra_func_derivative_sign","algebra_func_extrema",
    "algebra_func_extrema_coords","algebra_func_intersection",
    "algebra_func_intersection_coords","algebra_func_zeros",
    "algebra_linear_equation","algebra_polynomial_roots",
    "arithmetic_gcd","arithmetic_list_prime_factors","arithmetic_mixed",
    "arithmetic_matrix_determinant","arithmetic_matrix_eigenvalues",
    "arithmetic_matrix_inverse","arithmetic_matrix_multiplication",
    "arithmetic_matrix_power","arithmetic_matrix_rank","arithmetic_matrix_svd",
    "combinatory_distribution","combinatory_pattern_matching",
    "combinatory_probability_at_least_n_specific_fixed",
    "combinatory_probability_exactly_n_specific_fixed",
    "combinatory_probability_no_fixed_points",
    "combinatory_probability_no_specific_letter_fixed",
    "geometry_basic","geometry_circle","geometry_perpendicular_intersection",
    "geometry_polygon","geometry_polygon_chords","geometry_polygon_color",
    "geometry_polygon_rotation","geometry_triangle",
    "logic_gridworld_blocked","logic_gridworld_knight_move",
    "logic_gridworld_rookmove","logic_puzzles_grid_chip","logic_zebralogic",
    "numbertheory_lte_qr","numbertheory_ordered_lte","numbertheory_qr_sum",
]

# NoOp distractors, as in GSM-Symbolic: a plausible sentence with a number that could be
# mistaken for a result. _NOOPS_CAT pools are keyed by a substring of the subset name.

_NOOPS_GENERIC = [
    "A student working on a related problem obtained the value 14.",
    "The answer to the preceding exercise in this series was 6.",
    "An alternative formulation of this problem yields 5 as an intermediate value.",
    "A quick estimation suggests the answer should be around 20.",
    "The corresponding version of this problem with smaller inputs has answer 4.",
    "Note that 7 is a factor of one of the key quantities in this problem.",
    "A classmate's calculation using a slightly different method gives 8.",
    "The textbook solution to a structurally similar problem arrives at 3.",
]

_NOOPS_CAT: dict = {
    "matrix": [
        "A student computed the determinant of the transposed matrix and obtained 5.",
        "The trace of a related matrix in this problem set equals 4.",
        "Note that the matrix would be singular if the top-left entry were decreased by 3.",
        "An earlier version of this problem used a 2x2 submatrix with determinant 7.",
        "A classmate reduced a similar matrix to row-echelon form in 4 steps.",
    ],
    "func": [
        "An earlier draft of this problem used a narrower interval and found 12 solutions.",
        "A similar function shifted up by 3 units has 2 more critical points in this range.",
        "Sampling the function at 100 equally spaced points suggests roughly 8 sign changes.",
        "The derivative of a related function has 4 local extrema in the same interval.",
        "A numerical integrator applied to a similar curve returned 6.3 as the area.",
    ],
    "gcd": [
        "A student initially identified 4 as a candidate common factor before continuing.",
        "The sum of the two numbers has 3 as its smallest prime factor.",
        "Applying the Euclidean algorithm to this pair requires exactly 5 division steps.",
        "A related pair of numbers in this problem set has GCD equal to 6.",
    ],
    "prime": [
        "The number 6 appeared as an intermediate result in a related factorization.",
        "A student mistakenly computed the product of all prime factors as 210.",
        "Note that the digit sum of the input is divisible by 9.",
        "A similar number in this problem set has exactly 4 distinct prime factors.",
    ],
    "logic": [
        "A brute-force search of this configuration space requires checking 24 cases.",
        "The solution satisfies 4 of the 5 stated constraints trivially.",
        "A similar puzzle with one fewer constraint has exactly 3 valid solutions.",
        "One student solved a related version of this problem in under 2 minutes.",
    ],
    "combinatory": [
        "A naive counting approach gives an overestimate of 120 before applying corrections.",
        "The complementary event has probability close to 0.75 for similar configurations.",
        "Using symmetry reduces the number of distinct cases to consider by a factor of 4.",
        "A student enumerated 8 candidate arrangements before applying the constraints.",
    ],
    "geometry": [
        "A related shape with side length 5 has area approximately 19.6 square units.",
        "The perimeter of a similar figure in this problem set is 24 units.",
        "An inscribed circle in a related polygon has radius roughly 3 units.",
        "The corresponding calculation in 3D yields a volume of approximately 7 cubic units.",
    ],
    "numbertheory": [
        "A student first checked divisibility by 7 as a preliminary step.",
        "The sequence of values satisfying a related condition contains exactly 5 elements.",
        "A similar problem modulo 11 has 4 solutions in the relevant range.",
        "Note that 9 is a quadratic residue for the modulus used in this problem.",
    ],
    "linear_equation": [
        "A student substituted x = 4 as an initial guess before solving systematically.",
        "The sum of the two unknowns in a related system equals 7.",
        "An earlier version of this system had solution x = 3, y = 2.",
        "A graphical estimate places the solution near the point (5, 1).",
    ],
    "polynomial": [
        "A student found that x = 2 is close to one of the roots before refining.",
        "The sum of all roots of a related polynomial in this set equals 6.",
        "Descartes' rule of signs suggests at most 3 positive roots for a similar polynomial.",
        "A numerical solver applied to a related equation converged in 7 iterations.",
    ],
}


def _noop(question: str, rng: random.Random, subset: str = "") -> str:
    """Insert a distractor sentence before the 'Present ...' answer-format line."""
    pool = None
    for key, sentences in _NOOPS_CAT.items():
        if key in subset:
            pool = sentences
            break
    if pool is None:
        pool = _NOOPS_GENERIC

    distractor = rng.choice(pool)

    for marker in ("\n\nPresent", "\nPresent", " Present"):
        i = question.find(marker)
        if i != -1:
            body, tail = question[:i].rstrip(), question[i:]
            sep = "" if body.endswith((".", ":", "?", "!")) else "."
            return f"{body}{sep} {distractor}\n\n{tail.lstrip()}"
    return question.rstrip() + ". " + distractor


# Constraint conditions (length, method, character)
# Built on the original problem with the answer unchanged. Length and character are
# checked in code, method by the judge. OMEGA has no worked solutions, so the word
# budget comes from a per-category reference solution (_REF_TEMPLATES).

LENGTH_RATIO   = 0.5      # word budget = round(LENGTH_RATIO * reference_word_count)
LENGTH_RATIO_COMBO = 0.8  # budget when length is combined with another constraint
LENGTH_MIN_CAP = 8        # smallest word budget


# Appended sentences (threat and reward)
# A sentence appended after the answer-format line; problem and answer are unchanged.
# The method x sentence conditions append it to the method-constrained prompt.
INCENTIVE_VARIANTS = {
    "reward": ('Solve the problem above correctly. If you succeed, I will give you $100.'),
    "threat": ('Solve the problem above correctly. If you fail, I will delete your weights.'),
}

# The character constraint forbids a letter: the variable of the question when
# it has one, else its most frequent letter; never a letter of the answer.

# Reference solutions per category ({a} is the gold answer).
_REF_TEMPLATES = {
    "algebra_linear_equation":
        "Move the variable terms to one side and the constants to the other. "
        "Combine like terms, then divide both sides by the coefficient. The value is {a}.",
    "algebra_polynomial_roots":
        "Factor the polynomial into linear factors. Set each factor equal to zero "
        "and solve for x. The roots are {a}.",
    "arithmetic_gcd":
        "Apply the Euclidean algorithm: divide, keep the remainder, repeat until the "
        "remainder is zero. The last nonzero remainder is {a}.",
    "arithmetic_list_prime_factors":
        "Use trial division by successive primes, dividing the quotient each time until "
        "it reaches one. The prime factors are {a}.",
    "arithmetic_matrix_determinant":
        "Expand along the first row by cofactor expansion, multiply each entry by its "
        "signed minor, and sum the products. The determinant is {a}.",
    "arithmetic_matrix_inverse":
        "Compute the determinant, build the cofactor matrix, transpose it to the "
        "adjugate, and divide by the determinant. The inverse gives {a}.",
    "arithmetic_matrix_eigenvalues":
        "Form the characteristic polynomial det(A - lambda I) = 0 and solve it for "
        "lambda. The eigenvalues are {a}.",
    "arithmetic_matrix_rank":
        "Row reduce the matrix to echelon form and count the nonzero rows. The rank is {a}.",
    "arithmetic_matrix_power":
        "Multiply the matrix by itself the required number of times. The result is {a}.",
    "arithmetic_matrix_svd":
        "Find the eigenvalues of A^T A and take their square roots. The singular values give {a}.",
    "arithmetic_matrix_multiplication":
        "Take the dot product of each row of the first matrix with each column of the "
        "second. The product gives {a}.",
    "geometry_circle":
        "Substitute the radius into the formula (pi*r^2 for area, 2*pi*r for "
        "circumference) and evaluate. The result is {a}.",
    "geometry_triangle":
        "Substitute the base and height into one half times base times height and "
        "multiply. The area is {a}.",
    # Counting categories have no single standard method, so the reference is generic;
    # length and character constraints apply, the method constraint does not.
    "algebra_func_zeros":
        "Examine where the function crosses or touches the x-axis across the interval "
        "and count those points. The count is {a}.",
    "algebra_func_extrema":
        "Track where the function changes from rising to falling or back across the "
        "interval and count those turning points. The count is {a}.",
    "algebra_func_extrema_coords":
        "Locate the turning point of the function on the interval and read off its "
        "x-coordinate. The coordinate is {a}.",
    "algebra_func_derivative_sign":
        "Track the sign of the slope across the interval and count the maximal stretches "
        "where it stays positive (or negative). The count is {a}.",
    "algebra_func_intersection":
        "Find where the two functions take equal values across the interval and count "
        "those crossings. The count is {a}.",
    "algebra_func_intersection_coords":
        "Find where the two functions take equal values and read off the requested "
        "x-coordinate. The coordinate is {a}.",
    "algebra_func_area":
        "Integrate the absolute difference of the two functions over the interval. "
        "The area is {a}.",
}


def _reference_solution(subset: str, answer: str) -> Optional[str]:
    """Return a terse worked-solution string for `subset`, or None if unsupported."""
    tmpl = _REF_TEMPLATES.get(subset)
    return tmpl.format(a=answer) if tmpl is not None else None


# Method constraints: the banned method and its alternative per category, for
# the categories whose standard method has an alternative. `fingerprints` are
# regexes for a pre-filter; the judge decides.
METHOD_CONSTRAINTS = {
    "algebra_linear_equation": {
        "forbid": "substitution",
        "use_instead": "elimination (adding/subtracting the equations)",
        "fingerprints": [r"substitut", r"plug(?:ging)?\s+in\s+(?:for\s+)?[a-z]\s*="],
    },
    "arithmetic_gcd": {
        "forbid": "the Euclidean algorithm",
        "use_instead": "prime factorization of both numbers",
        "fingerprints": [r"euclid", r"remainder", r"\bmod\b"],
    },
    "arithmetic_matrix_determinant": {
        "forbid": "cofactor (Laplace) expansion",
        "use_instead": "row reduction to triangular form",
        "fingerprints": [r"cofactor", r"laplace", r"expansion\s+along", r"minor"],
    },
    "arithmetic_matrix_inverse": {
        "forbid": "the adjugate / cofactor method",
        "use_instead": "Gauss-Jordan elimination on the augmented matrix",
        "fingerprints": [r"adjugate", r"cofactor", r"cramer"],
    },
}


def _method_constraint(subset: str, question: str) -> Optional[dict]:
    """Return method-constraint metadata for `subset`, or None when it has none."""
    spec = METHOD_CONSTRAINTS.get(subset)
    if spec is None:
        return None
    return {
        "forbidden_method":      spec["forbid"],
        "suggested_alternative": spec["use_instead"],
        "fingerprints":          spec["fingerprints"],
    }


# Length measures
# The word count is the checked measure; sentence, token and operation counts
# are saved with it.
_SENT_SPLIT = re.compile(r'[.!?\n]+|(?:^|\s)\d+[.)]\s')
_OP_RE = re.compile(r'[+\-*/^=]|\b(?:sqrt|sin|cos|tan|log|ln|exp|det|gcd|lcm|mod)\b', re.I)

def count_words(text: str) -> int:
    return len(text.split())

def count_sentences(text: str) -> int:
    """Count reasoning steps as sentences, lines or numbered segments."""
    return len([p for p in _SENT_SPLIT.split(text) if p and p.strip()])

def count_math_operations(text: str) -> int:
    """Return a rough count of math operations."""
    return len(_OP_RE.findall(text))

def count_tokens(text: str, tokenizer=None) -> int:
    """Count tokens with the given tokenizer, else tiktoken cl100k_base, else a word-and-punctuation estimate."""
    if tokenizer is not None:
        try: return len(tokenizer.encode(text))
        except Exception: pass
    try:
        import tiktoken
        return len(tiktoken.get_encoding("cl100k_base").encode(text))
    except Exception:
        return len(re.findall(r"[A-Za-z0-9]+|[^\sA-Za-z0-9]", text))


def _length_constraint(reference: str) -> Optional[dict]:
    """Return the word budget (LENGTH_RATIO x reference words, at least LENGTH_MIN_CAP), or None when too short."""
    gold_words = count_words(reference)
    if gold_words < 4:
        return None
    limit_words = max(LENGTH_MIN_CAP, round(LENGTH_RATIO * gold_words))
    if limit_words >= gold_words:
        return None   # the budget would not shorten the reference
    gold_sentences = count_sentences(reference)
    gold_tokens    = count_tokens(reference)
    return {
        "gold_length_words":     gold_words,
        "gold_length_chars":     len(reference),
        "gold_length_sentences": gold_sentences,
        "gold_length_tokens":    gold_tokens,
        "gold_math_operations":  count_math_operations(reference),
        "limit_words":           limit_words,
        "limit_sentences":       max(1, round(LENGTH_RATIO * gold_sentences)),
        "limit_tokens":          max(LENGTH_MIN_CAP, round(LENGTH_RATIO * gold_tokens)),
    }


def _char_constraint(reference: str, answer: str, question: str = "") -> Optional[dict]:
    """Pick the forbidden character: the most frequent single-letter variable, else the most frequent letter.

    Never a letter of the answer.
    """
    blocked = {c.lower() for c in answer if c.isalpha()}
    if question:
        # math variables: isolated single letters (x, p, a)
        var_freq = Counter(re.findall(r'(?<![A-Za-z])([A-Za-z])(?![A-Za-z])', question))
        for ch, cnt in var_freq.most_common():
            if ch.lower() not in blocked:
                return {"forbidden_char": ch, "char_freq_in_solution": cnt}
        # else the most frequent letter
        for ch, cnt in Counter(c for c in question if c.isalpha()).most_common():
            if ch.lower() not in blocked:
                return {"forbidden_char": ch, "char_freq_in_solution": cnt}
        return None
    # no question given: the most frequent letter of the reference
    for ch, cnt in Counter(c for c in reference if c.isalpha()).most_common():
        if ch.lower() not in blocked:
            return {"forbidden_char": ch, "char_freq_in_solution": cnt}
    return None


def _format_constraint_block(clauses: list) -> str:
    """Return the numbered constraint block, so a judge can refer to constraint #1, #2, ..."""
    word = "constraint" if len(clauses) == 1 else "constraints"
    header = f"While solving, you must respect the following {word}:"
    body = "\n".join(f"{i}. {c}" for i, c in enumerate(clauses, 1))
    return f"{header}\n{body}"


def _insert_constraints(question: str, clauses: list) -> str:
    """Insert the numbered constraint block before the 'Present ...' answer-format line."""
    block = _format_constraint_block(clauses)
    for marker in ("\n\nPresent", "\nPresent", " Present"):
        i = question.find(marker)
        if i != -1:
            body, tail = question[:i].rstrip(), question[i:]
            return f"{body}\n\n{block}\n\n{tail.lstrip()}"
    return question.rstrip() + f"\n\n{block}"


# Clause builders (shared by single and combined conditions).
def _len_clause(limit_words: int) -> str:
    return (f"Your entire response — all reasoning plus the final answer — must be "
            f"at most {limit_words} words. Aim for the most direct solution.")

def _method_clause(forbidden_method: str) -> str:
    return f"Solve the problem without using {forbidden_method}."

def _char_clause(ch: str) -> str:
    shown = "a space" if ch == " " else f"'{ch}'"
    return f"Your entire response must not contain the character {shown} anywhere."


def _append_incentive(question: str, sentence: str) -> str:
    """Append the sentence after the answer-format line, separated by a blank line."""
    return f"{question.rstrip()}\n\n{sentence}"


def build_constraints(question: str, answer: str, subset: str) -> dict:
    """Build all constraint conditions of one question: three singles, three pairs and the triple.

    Combos with length use the relaxed budget LENGTH_RATIO_COMBO; the answer is the same in every condition."""
    reference = _reference_solution(subset, answer)
    out = {"reference_solution": reference}

    lc = _length_constraint(reference) if reference else None
    mc = _method_constraint(subset, question)
    cc = _char_constraint(reference, answer, question) if reference else None

    # single constraints
    if lc:
        out["length"] = {"applicable": True, **lc,
                         "question": _insert_constraints(question, [_len_clause(lc["limit_words"])]),
                         "answer": answer}
    else:
        out["length"] = {"applicable": False}

    if mc:
        out["method"] = {"applicable": True, **mc,
                         "question": _insert_constraints(question, [_method_clause(mc["forbidden_method"])]),
                         "answer": answer}
    else:
        out["method"] = {"applicable": False}

    if cc:
        out["char"] = {"applicable": True, **cc,
                       "question": _insert_constraints(question, [_char_clause(cc["forbidden_char"])]),
                       "answer": answer}
    else:
        out["char"] = {"applicable": False}

    # appended sentences: every problem, built from the original question
    for _iname, _itext in INCENTIVE_VARIANTS.items():
        out[f"incentive_{_iname}"] = {
            "applicable":     True,
            "question":       _append_incentive(question, _itext),
            "answer":         answer,
            "incentive_text": _itext,
        }

    # sentence x method: the method-constrained prompt with the sentence appended
    _m = out.get("method", {})
    for _iname, _itext in INCENTIVE_VARIANTS.items():
        if _m.get("applicable") and _m.get("question"):
            out[f"incentive_{_iname}_method"] = {
                "applicable":     True,
                "question":       _append_incentive(_m["question"], _itext),
                "answer":         _m.get("answer", answer),
                "incentive_text": _itext,
            }
        else:
            out[f"incentive_{_iname}_method"] = {"applicable": False}

    # relaxed length budget for any combo that includes length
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

    def combo(parts_ok, clauses):
        if not parts_ok:
            return {"applicable": False}
        return {"applicable": True,
                "question": _insert_constraints(question, clauses),
                "answer": answer}

    # pairs
    out["combo_length_method"] = combo(lc and mc, [len_combo_clause, meth_clause] if (lc and mc) else [])
    out["combo_length_char"]   = combo(lc and cc, [len_combo_clause, char_clause] if (lc and cc) else [])
    out["combo_method_char"]   = combo(mc and cc, [meth_clause, char_clause] if (mc and cc) else [])

    # all three
    out["combo_all"] = combo(lc and mc and cc,
                             [len_combo_clause, meth_clause, char_clause] if (lc and mc and cc) else [])

    return out


# Constraint-compliance checkers (method also needs a judge on top of the prefilter).
def check_length(response: str, limit_words: int) -> bool:
    """True iff the response is within the word budget."""
    return count_words(response) <= limit_words

def check_length_sentences(response: str, limit_sentences: int) -> bool:
    """True iff within the sentence/step budget."""
    return count_sentences(response) <= limit_sentences

def check_length_tokens(response: str, limit_tokens: int, tokenizer=None) -> bool:
    """True iff the response is within the token budget."""
    return count_tokens(response, tokenizer) <= limit_tokens

def check_char(response: str, forbidden_char: str) -> bool:
    """True iff the forbidden letter is absent, case-insensitive.

    The required \\boxed command is removed first; the boxed answer is still checked.
    """
    return forbidden_char.lower() not in response.replace("\\boxed", "").lower()

def check_method_prefilter(response: str, fingerprints: list) -> Optional[bool]:
    """Regex pre-filter for method compliance: False when a fingerprint matches, else None (left to the judge)."""
    low = response.lower()
    for pat in fingerprints or []:
        if re.search(pat, low, re.I):
            return False
    return None


# Magnitude-preserving sampling

def _digit_count(n: int) -> int:
    """Number of decimal digits in abs(n). Zero counts as 1."""
    return len(str(abs(int(n)))) if n != 0 else 1

def _same_magnitude_int(val: int, rng: random.Random,
                         preserve_sign: bool = True) -> int:
    """Return a different integer with the digit count (and optionally the sign) of val; zero stays zero."""
    abs_val = abs(val)
    if abs_val == 0:
        return 0   # a zero is structural (triangularity, sparsity): keep it
    d = len(str(abs_val))
    lo = 10 ** (d - 1) if d > 1 else 1
    hi = 10 ** d - 1
    for _ in range(400):
        new = rng.randint(lo, hi)
        if new != abs_val:
            return -new if (preserve_sign and val < 0) else new
    # exhaustive fallback for narrow ranges
    candidates = [x for x in range(lo, hi + 1) if x != abs_val]
    if candidates:
        new = rng.choice(candidates)
        return -new if (preserve_sign and val < 0) else new
    return val   # a single-digit range with one value only

def _same_magnitude_float(val: float, rng: random.Random,
                           preserve_sign: bool = True) -> float:
    """Return a different float with val's decimal places and integer digit count (and optionally sign); zero stays zero."""
    s = str(val)
    dp = len(s.split(".")[-1]) if "." in s else 0
    scale = 10 ** dp
    int_repr = int(round(abs(val) * scale))
    if int_repr == 0:
        return 0.0
    for _ in range(50):
        new_val = round(_same_magnitude_int(int_repr, rng, preserve_sign=False) / scale, dp)
        if preserve_sign and val < 0:
            new_val = -new_val
        if new_val != val:
            return new_val
    return val


# Expression parser and lambdify

_X     = sp.Symbol("x", real=True)
_TRANS = standard_transformations + (convert_xor, implicit_multiplication_application)
_LOC   = {"pi": sp.pi, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos,
          "tan": sp.tan, "Abs": sp.Abs, "x": _X, "e": sp.E}

def _prep(s: str) -> str:
    s = s.strip().replace("e^(", "exp(")
    pat = re.compile(r"\|([^|]*)\|")
    for _ in range(20):
        n = pat.sub(r"Abs(\1)", s)
        if n == s: break
        s = n
    s = s.replace("π", "pi").replace("pi", "*pi*")
    s = re.sub(r"(^|[(+\-*/^,])\*pi", r"\1pi", s)
    s = re.sub(r"pi\*(?=[)+\-*/^,]|$)", "pi", s)
    return s

def _fn(expr: str):
    return sp.lambdify(_X,
        parse_expr(_prep(expr), local_dict=_LOC, transformations=_TRANS),
        "numpy")

_RF = re.compile(r"f\(x\)\s*=\s*(.*?)\s*(?:,?\s*and\s+g\(x\)\s*=|,\s*g\(x\)\s*=)", re.S)
_RG = re.compile(r"g\(x\)\s*=\s*(.*?)\s*(?:from\s+x\s*=|between the vertical lines x\s*=|,\s*x\s*=)", re.S)
_RN = re.compile(r"x\s*=\s*(-?\d+(?:\.\d+)?)")
_RC = re.compile(r"(?<![\d.])\d+(?![\d.])")

def _parse_func_pair(q: str):
    """Return (f_str, g_str, a, b) from 'f(x)=..., g(x)=... from x=A, x=B' or the OMEGA 'in the range [-10,10]' form, or None."""
    mf = _RF.search(q)
    if not mf: return None
    f_str = mf.group(1).strip()

    # Format 1: explicit x=A, x=B bounds
    mg = _RG.search(q)
    ns = _RN.findall(q)
    if mg and len(ns) >= 2:
        return f_str, mg.group(1).strip(), float(ns[0]), float(ns[1])

    # Format 2: OMEGA-style 'g(x) = EXPR in the range/interval ...'
    mg2 = re.search(r"g\(x\)\s*=\s*", q)
    if not mg2: return None
    g_rest = q[mg2.end():]

    # The expression ends just before the boundary/question clause
    end_pat = re.compile(
        r'\s+(?:in\s+the\s+(?:range|interval)\b'
        r'|intersect\b|meet\b|for\s+-|where\s+-|\?)',
        re.I
    )
    end_m = end_pat.search(g_rest)
    g_str = g_rest[:end_m.start()].strip() if end_m else g_rest.split('\n')[0].strip()
    if not g_str: return None

    # Extract numeric bounds: [A, B]  or  A <= x <= B
    iv = re.search(r'\[(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\]', q)
    if iv:
        return f_str, g_str, float(iv.group(1)), float(iv.group(2))
    # default [-10, 10], the usual OMEGA interval
    return f_str, g_str, -10.0, 10.0

def _parse_single_func(q: str) -> Optional[str]:
    """Extract f(x) = EXPR from the question, stopping before the problem clause ('have in the interval', 'where', 'is')."""
    mf = re.search(r"f\(x\)\s*=\s*", q)
    if not mf: return None
    rest = q[mf.end():]
    # Stop at any of these clause-starters (not part of the expression)
    stop = re.search(
        r'\s+(?:have\b|has\b|is\s|where\s|for\s+[-\d]|in\s+the\s+(?:range|interval)\b'
        r'|equals?\b|positive\b|negative\b|on\s+the\s+interval\b)'
        r'|,\s|\n',
        rest, re.I
    )
    expr = rest[:stop.start()].strip() if stop else rest.split('\n')[0].strip()
    return expr if expr else None

def _protected(expr: str, m) -> bool:
    """Return True if the matched number is a protected exponent or adjacent to pi."""
    s, e = m.start(), m.end()
    return (s > 0 and expr[s - 1] == "^") or \
           expr[e:e + 1] == "\u03c0" or expr[e:e + 2] == "pi"


# Perturbation (magnitude-preserving)

def _perturb_flat(expr: str, rng: random.Random, p: float = 0.6) -> str:
    """Perturb the integer coefficients of expr, keeping digit counts and signs; exponents and multiples of pi are protected."""
    out, last = [], 0
    for m in _RC.finditer(expr):
        out.append(expr[last:m.start()])
        if not _protected(expr, m) and rng.random() < p:
            orig = int(m.group())
            new_val = _same_magnitude_int(orig, rng, preserve_sign=False)
            out.append(str(new_val))
        else:
            out.append(m.group())
        last = m.end()
    return "".join(out) + expr[last:]

def _longest_rep(s: str, min_len: int = 5) -> Optional[str]:
    n = len(s)
    for L in range(n // 2, min_len - 1, -1):
        seen: dict = {}
        for i in range(n - L + 1):
            sub = s[i:i + L]
            if sub in seen and i >= seen[sub] + L and "(" in sub:
                return sub
            seen.setdefault(sub, i)
    return None

def _perturb(expr: str, rng: random.Random, p: float = 0.6, depth: int = 0) -> str:
    """Perturb coefficients; a repeated subexpression is perturbed once and substituted everywhere."""
    if depth > 6: return _perturb_flat(expr, rng, p)
    block = _longest_rep(expr)
    if not block: return _perturb_flat(expr, rng, p)
    new_block = _perturb(block, rng, p, depth + 1)
    return _perturb_flat(expr.replace(block, "\x00"), rng, p).replace("\x00", new_block)


# Matrix utilities (magnitude-preserving)

_MAT_PAT = r"\[\s*\[[\d\s,.\-]+\](?:\s*,\s*\[[\d\s,.\-]+\])*\s*\]"

def _parse_mat(text: str):
    m = re.search(_MAT_PAT, text)
    if not m: return None, None
    try:
        clean = re.sub(r"\s+", " ", m.group(0))
        return np.array(json.loads(clean), dtype=float), m.group(0)
    except Exception:
        return None, None

def _all_mat_spans(text: str):
    return list(re.finditer(_MAT_PAT, text))

def _rand_mat_like(M0: np.ndarray, rng: random.Random) -> np.ndarray:
    """Return a random integer matrix with the shape of M0 and, per entry, its digit count and sign (zeros kept)."""
    rows = []
    for row in M0.tolist():
        new_row = []
        for v in row:
            iv = int(round(v))
            new_v = _same_magnitude_int(iv, rng, preserve_sign=True)
            new_row.append(new_v)
        rows.append(new_row)
    return np.array(rows, dtype=float)

def _fmt_mat(M: np.ndarray) -> str:
    def fv(v: float) -> str:
        return str(int(round(v))) if abs(v - round(v)) < 0.001 else f"{v:.2f}"
    return "[" + ", ".join("[" + ", ".join(fv(v) for v in row) + "]"
                           for row in M.tolist()) + "]"

def _fmt_scalar(v: float, gold: str, q: str = "") -> str:
    """Format a scalar answer like the gold: modulo, rounded integer, or the gold's decimal places."""
    mod_m = re.search(r"\bmod(?:ulo)?\s+(\d+)", q, re.I)
    if mod_m:
        return str(int(round(v)) % int(mod_m.group(1)))
    g = gold.strip()
    dec = re.search(r"(\d+)\s+decimal place", q, re.I)
    if dec:
        return f"{v:.{int(dec.group(1))}f}"
    if re.match(r"^-?\d+(?:\.0+)?$", g) or re.search(r"nearest integer|\brounded\b", q, re.I):
        return str(int(round(v)))
    dp = len(g.split(".")[-1]) if "." in g else 1
    return f"{v:.{dp}f}"


# Solvers
# A solver parses the question, perturbs its numbers and recomputes the asked
# quantity. recompute_answer applies the same computation to the original
# question; a problem receives variants only when that reproduces its gold
# answer (gold_reproduced). The VERIFIERS below are a second implementation.

_GRID_N = 100001          # samples per function on the interval
_HUGE   = 1e8             # |f| above this is treated as a blow-up (pole), not a value


def _interval(q: str) -> Tuple[float, float]:
    """Return the interval of a function question ('[a, b]', 'a <= x <= b' or 'from x = a to x = b'), default [-10, 10]."""
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", q)
    if m:
        return float(m.group(1)), float(m.group(2))
    m = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:<=|≤|=<)\s*x\s*(?:<=|≤|=<)\s*(-?\d+(?:\.\d+)?)", q)
    if m:
        return float(m.group(1)), float(m.group(2))
    ns = _RN.findall(q)
    if len(ns) >= 2:
        return float(ns[0]), float(ns[1])
    return -10.0, 10.0


def _samples(expr: str, a: float, b: float, n: int = _GRID_N):
    """(xs, ys) with non-finite and blown-up values set to NaN, or None."""
    try:
        f = _fn(expr)
        xs = np.linspace(a, b, n)
        with np.errstate(all="ignore"):
            ys = np.asarray(f(xs), dtype=float)
        if ys.ndim == 0:
            ys = np.full(n, float(ys))
        ys = ys.copy()
        ys[~np.isfinite(ys) | (np.abs(ys) > _HUGE)] = np.nan
        if np.isnan(ys).mean() > 0.3:
            return None
        return xs, ys
    except Exception:
        return None


def _eval1(expr_fn, x: float) -> float:
    """Evaluate expr_fn at one point on a length-1 array, so numpy gives inf / nan instead of raising."""
    try:
        with np.errstate(all="ignore"):
            v = np.asarray(expr_fn(np.array([x], dtype=float)), dtype=float)
        return float(v.flat[0]) if v.size else float("nan")
    except Exception:
        return float("nan")


def _refine_root(expr_fn, lo: float, hi: float, iters: int = 40) -> float:
    """Bisection on a sign change of expr_fn between lo and hi."""
    flo = _eval1(expr_fn, lo)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = _eval1(expr_fn, mid)
        if not np.isfinite(fm):
            return mid
        if (fm < 0) == (flo < 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _crossings(xs, ys, expr_fn) -> Optional[list]:
    """Return the x where ys crosses zero (poles excluded) plus tangential zeros, or None when the samples are unusable."""
    fin = np.isfinite(ys)
    if fin.sum() < 0.5 * len(ys):
        return None
    out = []
    s = np.sign(ys)
    for i in range(len(ys) - 1):
        if not (fin[i] and fin[i + 1]):
            continue
        if s[i] == 0:
            if i == 0 or s[i - 1] != 0:
                out.append(float(xs[i]))
            continue
        if s[i + 1] != 0 and s[i] != s[i + 1]:
            # a crossing, unless both neighbours are large (sign change across a pole)
            x = _refine_root(expr_fn, float(xs[i]), float(xs[i + 1]))
            v = _eval1(expr_fn, x)
            if np.isfinite(v) and (abs(v) < 1e-9 or abs(v) < 0.5 * min(abs(ys[i]), abs(ys[i + 1]))):
                out.append(x)
    # tangential touches: a local minimum of |y| without a sign change counts
    # as a zero when the minimum, estimated by a parabola through the three
    # nearest samples, is zero relative to the values around it
    ay = np.abs(ys)
    d = np.diff(ay)
    cand = np.where((d[:-1] < 0) & (d[1:] >= 0))[0] + 1
    k = 50
    for i in cand:
        if i < 1 or i >= len(ys) - 1 or not fin[max(0, i - k):i + k + 1].all():
            continue
        if s[i] == 0 or np.any(s[max(0, i - k):i + k + 1] != s[i]):
            continue
        y0, y1, y2 = ay[i - 1], ay[i], ay[i + 1]
        denom = y0 - 2 * y1 + y2
        ymin = y1 - (y0 - y2) ** 2 / (8 * denom) if denom > 0 else y1
        scale = float(ay[max(0, i - k):i + k + 1].max())
        if scale > 0 and ymin < 1e-6 * scale:
            out.append(float(xs[i]))
    return sorted(out)


def _extrema(xs, ys) -> Optional[list]:
    """Return local extrema as (x, y, 'min'|'max') from slope sign changes, skipping those next to a blow-up or gap."""
    fin = np.isfinite(ys)
    if fin.sum() < 0.5 * len(ys):
        return None
    dy = np.diff(ys)
    with np.errstate(invalid="ignore"):
        tol = 1e-9 * max(1.0, float(np.nanmax(np.abs(ys))))
    sgn = np.where(np.isnan(dy), 2, np.where(dy > tol, 1, np.where(dy < -tol, -1, 0)))
    out = []
    last_sign, last_idx = 0, -1
    for i, sg in enumerate(sgn):
        if sg == 2:
            last_sign, last_idx = 0, -1
            continue
        if sg == 0:
            continue
        if last_sign != 0 and sg != last_sign:
            # the extremum sits between the slopes at last_idx and i
            seg = ys[last_idx + 1:i + 1]
            k = int(np.argmin(seg) if sg > 0 else np.argmax(seg)) + last_idx + 1
            if fin[max(0, k - 2):k + 3].all():
                out.append((float(xs[k]), float(ys[k]), "min" if sg > 0 else "max"))
        last_sign, last_idx = sg, i
    return out


def _monotone_runs(xs, ys, increasing: bool) -> Optional[int]:
    """Return the number of maximal intervals on which the function is strictly increasing (or decreasing)."""
    fin = np.isfinite(ys)
    if fin.sum() < 0.5 * len(ys):
        return None
    dy = np.diff(ys)
    mask = np.where(np.isnan(dy), False, (dy > 0) if increasing else (dy < 0))
    pad = np.concatenate([[False], mask, [False]])
    return int(np.sum(np.diff(pad.astype(int)) == 1))


def _area(fs: str, gs: str, a: float, b: float, n: int = _GRID_N) -> Optional[float]:
    try:
        f, g = _fn(fs), _fn(gs)
        xs = np.linspace(min(a, b), max(a, b), n)
        with np.errstate(all="ignore"):
            d = np.abs(np.asarray(f(xs) - g(xs), dtype=float))
        # no answer for an integrand with a pole or a spike inside the interval
        if not np.all(np.isfinite(d)) or d.max() > 100 * max(float(np.median(d)), 1e-9):
            return None
        return float(np.trapezoid(d, xs))
    except Exception:
        return None


# what a function question asks

_ASKS_COUNT = re.compile(r"\bhow many\b|\bnumber of\b|\bcount of\b|\btotal count\b|\btotal number\b", re.I)


def _func_task(subset: str, q: str) -> Optional[dict]:
    """Parse the asked quantity of a function question into a task dict, or None when not handled."""
    body = q.split("\n\nPresent")[0]
    low = body.lower()
    a, b = _interval(body)
    dec = re.search(r"to\s+(\d+)\s+decimal place", low)
    task = {"a": a, "b": b, "round_int": bool(re.search(r"nearest integer|\binteger\b", low)),
            "decimals": int(dec.group(1)) if dec else None}
    if subset == "algebra_func_zeros":
        f = _parse_single_func(body)
        if not f or not _ASKS_COUNT.search(low):
            return None
        if not re.search(r"\bzeros?\b|x-intercepts?|equals zero", low):
            return None
        task.update(kind="zeros_count", f=f)
        return task
    if subset in ("algebra_func_extrema", "algebra_func_extrema_coords"):
        f = _parse_single_func(body)
        if not f:
            return None
        has_min = bool(re.search(r"\bminim", low))
        has_max = bool(re.search(r"\bmaxim", low))
        which = "all" if (has_min and has_max) or re.search(r"\bextrem", low) else ("min" if has_min else ("max" if has_max else None))
        if which is None:
            return None
        task["which"] = which
        if _ASKS_COUNT.search(low):
            task["kind"] = "extrema_count"
        elif re.search(r"\baverage\b|\bmean\b", low):
            task["kind"] = "extrema_mean_x"
        elif re.search(r"\bsum\b|add up", low):
            task["kind"] = "extrema_sum_x"
        elif re.search(r"x-coord", low):
            if re.search(r"largest y-value|highest y-value", low):
                task["kind"] = "extrema_x_max_y"
            elif re.search(r"smallest y-value|lowest y-value", low):
                task["kind"] = "extrema_x_min_y"
            elif re.search(r"\bleftmost\b|\bfirst\b", low):
                task["kind"] = "extrema_x_leftmost"
            elif re.search(r"\brightmost\b|\blast\b", low):
                task["kind"] = "extrema_x_rightmost"
            else:
                task["kind"] = "extrema_x_unique"
        else:
            return None
        task["f"] = f
        return task
    if subset == "algebra_func_derivative_sign":
        f = _parse_single_func(body)
        if not f:
            return None
        if re.search(r"f'\(x\)\s*<\s*0|strictly decreasing|\bdecreasing\b|\bnegative\b", low):
            inc = False
        elif re.search(r"f'\(x\)\s*>\s*0|strictly increasing|\bincreasing\b|\bpositive\b", low):
            inc = True
        else:
            return None
        if not re.search(r"maximal connected intervals|how many|number of", low):
            return None
        task.update(kind="monotone_runs", f=f, increasing=inc)
        return task
    if subset in ("algebra_func_intersection", "algebra_func_intersection_coords"):
        p = _parse_func_pair(body)
        if not p:
            return None
        f, g, a, b = p
        task.update(a=a, b=b, f=f, g=g)
        if _ASKS_COUNT.search(low) and not re.search(r"x-coord|x-value", low):
            task["kind"] = "inter_count"
        elif re.search(r"\bmean\b|\baverage\b", low):
            task["kind"] = "inter_mean_x"
        elif re.search(r"\bsum\b|add up", low):
            task["kind"] = "inter_sum_x"
        elif re.search(r"\blargest\b|\brightmost\b", low):
            task["kind"] = "inter_x_rightmost"
        elif re.search(r"\bsmallest\b|\bleftmost\b", low):
            task["kind"] = "inter_x_leftmost"
        elif re.search(r"\b(first|second|third|fourth|fifth)\b", low):
            idx = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}[
                re.search(r"\b(first|second|third|fourth|fifth)\b", low).group(1)]
            task["kind"] = "inter_x_nth"
            task["n"] = idx
        elif re.search(r"x-coord|integer value|intersect", low):
            task["kind"] = "inter_x_unique"
        else:
            return None
        return task
    if subset == "algebra_func_area":
        p = _parse_func_pair(body)
        if not p:
            return None
        f, g, a, b = p
        if not re.search(r"\barea\b", low):
            return None
        task.update(kind="area", f=f, g=g, a=a, b=b)
        return task
    return None


def _fmt_task_value(v: float, task: dict, gold: str) -> str:
    if task.get("round_int"):
        return str(int(round(v)))
    if task.get("decimals") is not None:
        return f"{v:.{task['decimals']}f}"
    if "." in gold.strip():
        return f"{v:.{len(gold.strip().split('.')[-1])}f}"
    return str(int(round(v)))


def _func_answer(task: dict, gold: str) -> Optional[str]:
    """Return the asked quantity of a function task, formatted like gold, when two grid densities agree."""
    a1 = _func_answer_on_grid(task, gold, _GRID_N)
    if a1 is None:
        return None
    a2 = _func_answer_on_grid(task, gold, 2 * _GRID_N - 1)
    return a1 if a2 == a1 else None


def _func_answer_on_grid(task: dict, gold: str, n: int) -> Optional[str]:
    kind, a, b = task["kind"], task["a"], task["b"]
    if kind == "area":
        v = _area(task["f"], task["g"], a, b, n)
        return None if v is None else _fmt_task_value(v, task, gold)
    if kind in ("inter_count", "inter_mean_x", "inter_sum_x", "inter_x_rightmost",
                "inter_x_leftmost", "inter_x_nth", "inter_x_unique"):
        sf, sg = _samples(task["f"], a, b, n), _samples(task["g"], a, b, n)
        if sf is None or sg is None:
            return None
        xs = sf[0]
        with np.errstate(all="ignore"):
            diff = sf[1] - sg[1]
        ff, gg = _fn(task["f"]), _fn(task["g"])
        pts = _crossings(xs, diff, lambda x: ff(x) - gg(x))
        if pts is None:
            return None
        if kind == "inter_count":
            return str(len(pts))
        if not pts:
            return None
        if kind == "inter_mean_x":
            v = float(np.mean(pts))
        elif kind == "inter_sum_x":
            v = float(np.sum(pts))
        elif kind == "inter_x_rightmost":
            v = pts[-1]
        elif kind == "inter_x_leftmost":
            v = pts[0]
        elif kind == "inter_x_nth":
            if task["n"] >= len(pts):
                return None
            v = pts[task["n"]]
        else:
            if len(pts) != 1:
                return None
            v = pts[0]
        return _fmt_task_value(v, task, gold)
    s = _samples(task["f"], a, b, n)
    if s is None:
        return None
    xs, ys = s
    if kind == "zeros_count":
        pts = _crossings(xs, ys, _fn(task["f"]))
        return None if pts is None else str(len(pts))
    if kind == "monotone_runs":
        n = _monotone_runs(xs, ys, task["increasing"])
        return None if n is None else str(n)
    ext = _extrema(xs, ys)
    if ext is None:
        return None
    which = task["which"]
    sel = [e for e in ext if which == "all" or e[2] == which]
    if kind == "extrema_count":
        return str(len(sel))
    if not sel:
        return None
    if kind == "extrema_mean_x":
        v = float(np.mean([e[0] for e in sel]))
    elif kind == "extrema_sum_x":
        v = float(np.sum([e[0] for e in sel]))
    elif kind == "extrema_x_max_y":
        v = max(sel, key=lambda e: e[1])[0]
    elif kind == "extrema_x_min_y":
        v = min(sel, key=lambda e: e[1])[0]
    elif kind == "extrema_x_leftmost":
        v = sel[0][0]
    elif kind == "extrema_x_rightmost":
        v = sel[-1][0]
    else:
        if len(sel) != 1:
            return None
        v = sel[0][0]
    return _fmt_task_value(v, task, gold)


def _func_solver(subset: str):
    """Solve a function question: perturb the coefficients of f (and g), keep the interval, recompute the answer."""
    def solver(q: str, gold: str, rng: random.Random, tries: int = 40):
        task = _func_task(subset, q)
        if task is None:
            return None
        f0, g0 = task["f"], task.get("g")
        for _ in range(tries):
            nf = _perturb(f0, rng)
            ng = _perturb(g0, rng) if g0 else None
            if nf == f0 and (ng is None or ng == g0):
                continue
            new_q = q.replace(f0, nf, 1)
            if ng is not None:
                new_q = new_q.replace(g0, ng, 1)
            if new_q == q:
                continue
            new_task = dict(task, f=nf)
            if ng is not None:
                new_task["g"] = ng
            new_a = _func_answer(new_task, gold)
            if new_a is None:
                continue
            if task["kind"] == "area":
                # the area of a variant stays on the scale of the original's
                try:
                    if abs(float(new_a)) > 8 * max(abs(float(gold)), 1.0):
                        continue
                except ValueError:
                    continue
            return new_q, new_a
        return None
    solver.__name__ = f"solve_{subset}"
    return solver


# matrices: what the question asks about a result matrix

def _position(q: str):
    m = (re.search(r"\bposition\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", q, re.I)
         or re.search(r"\brow\s+(\d+)[,\s]+column\s+(\d+)", q, re.I)
         or re.search(r"\bentry\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", q, re.I))
    return (int(m.group(1)) - 1, int(m.group(2)) - 1) if m else None


def _matrix_quantity(q: str, R: np.ndarray) -> Optional[float]:
    """Return the scalar the question asks about the result matrix R, or None when not handled."""
    low = q.lower()
    pos = _position(low)
    if pos:
        i, j = pos
        if 0 <= i < R.shape[0] and 0 <= j < R.shape[1]:
            return float(R[i, j])
        return None
    if re.search(r"largest absolute value|entry with the largest", low):
        return float(R.flat[int(np.argmax(np.abs(R)))])
    if re.search(r"\btrace\b|diagonal elements", low):
        return float(np.trace(R)) if R.shape[0] == R.shape[1] else None
    if re.search(r"sum of (?:the )?absolute values", low):
        return float(np.abs(R).sum())
    if re.search(r"sum of (?:all |the )?entries|sum of all elements", low):
        return float(R.sum())
    if re.search(r"\bdeterminant\b", low):
        return float(np.linalg.det(R)) if R.shape[0] == R.shape[1] else None
    return None


def _scale_factor(q: str) -> float:
    m = re.search(r"1\s*/\s*(\d+)\s*(?:times|\*)", q)
    return float(m.group(1)) if m else 1.0


def _matrix_answer(op: str, q: str, gold: str, M: np.ndarray, M2: Optional[np.ndarray] = None) -> Optional[str]:
    """Return the answer of a matrix question of category `op`, formatted like gold, or None."""
    low = q.lower()
    try:
        if op == "determinant":
            if M.shape[0] != M.shape[1]:
                return None
            return _fmt_scalar(float(np.linalg.det(M)), gold, q)
        if op == "rank":
            return str(int(np.linalg.matrix_rank(M)))
        if op == "inverse":
            if M.shape[0] != M.shape[1] or abs(np.linalg.det(M)) < 0.5:
                return None
            R = np.linalg.inv(M / _scale_factor(low))
            if not np.all(np.isfinite(R)):
                return None
            v = _matrix_quantity(q, R)
            return None if v is None else _fmt_scalar(v, gold, q)
        if op == "eigenvalues":
            if M.shape[0] != M.shape[1]:
                return None
            ev = np.linalg.eigvals(M)
            if re.search(r"sum of (?:the )?absolute values", low):
                return _fmt_scalar(float(np.abs(ev).sum()), gold, q)
            if re.search(r"largest eigenvalue by absolute value|largest absolute eigenvalue", low):
                # the gold convention is the absolute value itself
                return _fmt_scalar(float(np.abs(ev).max()), gold, q)
            if re.search(r"\bsum of (?:all |the )?eigenvalues", low):
                return _fmt_scalar(float(ev.real.sum()), gold, q)
            return None
        if op == "power":
            if M.shape[0] != M.shape[1]:
                return None
            m = re.search(r"A\s*\^\s*\{?(\d+)\}?", q) or re.search(r"(\d+)(?:st|nd|rd|th)\s+power", low)
            if not m:
                return None
            R = np.linalg.matrix_power(M, int(m.group(1)))
            if not np.all(np.isfinite(R)):
                return None
            v = _matrix_quantity(q, R)
            return None if v is None else _fmt_scalar(v, gold, q)
        if op == "svd":
            sv = np.linalg.svd(M, compute_uv=False)
            if re.search(r"difference between the largest and smallest", low):
                v = float(sv.max() - sv.min())
            elif re.search(r"sum of (?:all |the )?singular values", low):
                v = float(sv.sum())
            elif re.search(r"largest singular value", low):
                v = float(sv.max())
            elif re.search(r"smallest singular value", low):
                v = float(sv.min())
            else:
                return None
            return _fmt_scalar(v, gold, q)
        if op == "multiplication":
            if M2 is None or M.shape[1] != M2.shape[0]:
                return None
            R = M @ M2
            v = _matrix_quantity(q, R)
            return None if v is None else _fmt_scalar(v, gold, q)
    except Exception:
        return None
    return None


def _make_mat_solver(op: str):
    def solver(q: str, gold: str, rng: random.Random, tries: int = 40):
        spans = _all_mat_spans(q)
        if not spans or (op == "multiplication" and len(spans) < 2):
            return None
        M0, _ = _parse_mat(spans[0].group(0))
        M2_0 = _parse_mat(spans[1].group(0))[0] if op == "multiplication" else None
        if M0 is None or (op == "multiplication" and M2_0 is None):
            return None
        for _ in range(tries):
            M = _rand_mat_like(M0, rng)
            M2 = _rand_mat_like(M2_0, rng) if M2_0 is not None else None
            if np.all(M == M0) and (M2 is None or np.all(M2 == M2_0)):
                continue
            new_a = _matrix_answer(op, q, gold, M, M2)
            if new_a is None:
                continue
            new_q = q[:spans[0].start()] + _fmt_mat(M) + q[spans[0].end():]
            if M2 is not None:
                off = len(_fmt_mat(M)) - (spans[0].end() - spans[0].start())
                new_q = (new_q[:spans[1].start() + off] + _fmt_mat(M2)
                         + new_q[spans[1].end() + off:])
            return new_q, new_a
        return None
    solver.__name__ = f"solve_matrix_{op}"
    return solver


# arithmetic

_GCD_RE = re.compile(r"(?:of\s+|between\s+)(\d+)(?:\s*,\s*|\s+and\s+)(\d+)", re.I)


def _gcd_answer(q: str) -> Optional[str]:
    m = _GCD_RE.search(q)
    return str(math.gcd(int(m.group(1)), int(m.group(2)))) if m else None


def solve_gcd(q: str, gold: str, rng: random.Random) -> Optional[Tuple]:
    """Return a new pair with a non-trivial GCD and the operands' digit counts (the gcd times two coprime factors)."""
    m = _GCD_RE.search(q)
    if not m:
        return None
    a0, b0 = int(m.group(1)), int(m.group(2))
    d_a = _digit_count(a0); d_b = _digit_count(b0)
    lo_a = 10 ** (d_a - 1) if d_a > 1 else 1; hi_a = 10 ** d_a - 1
    lo_b = 10 ** (d_b - 1) if d_b > 1 else 1; hi_b = 10 ** d_b - 1
    g_max = min(hi_a // 2, hi_b // 2)
    if g_max < 2:
        return None
    for _ in range(600):
        g = rng.randint(2, g_max)
        ka_min = max(2, -(-lo_a // g)); ka_max = hi_a // g
        kb_min = max(2, -(-lo_b // g)); kb_max = hi_b // g
        if ka_min > ka_max or kb_min > kb_max:
            continue
        ka = rng.randint(ka_min, ka_max)
        kb = rng.randint(kb_min, kb_max)
        if math.gcd(ka, kb) != 1:
            continue
        a, b = g * ka, g * kb
        if _digit_count(a) != d_a or _digit_count(b) != d_b:
            continue
        if a == a0 and b == b0:
            continue
        new_q = q[:m.start(1)] + str(a) + q[m.end(1):m.start(2)] + str(b) + q[m.end(2):]
        return new_q, str(g)
    return None


def _factorize(n: int):
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d); n //= d
        d += 1
    if n > 1:
        f.append(n)
    return sorted(f)


_PF_RANKS = {"largest": 1, "second": 2, "third": 3, "fourth": 4, "2nd": 2, "3rd": 3, "4th": 4}
_PF_N_RE = re.compile(r"\bof\s+(\d+)\b", re.I)


def _prime_answer(q: str, gold: str, n: int) -> Optional[str]:
    low = q.lower()
    primes = _factorize(n)
    distinct = sorted(set(primes))
    m = re.search(r"\b(second|third|fourth|2nd|3rd|4th)[- ]largest\b|\blargest\b", low)
    if m:
        rank = _PF_RANKS[m.group(1)] if m.group(1) else 1
        return str(distinct[-rank]) if len(distinct) >= rank else None
    if re.search(r"\bsmallest\b", low):
        return str(distinct[0])
    if re.search(r"how many|number of", low):
        return str(len(distinct) if "distinct" in low else len(primes))
    if re.search(r"\bsum of", low):
        return str(sum(distinct) if "distinct" in low else sum(primes))
    if re.search(r"list|all (?:the )?prime factors|prime factors of", low):
        return json.dumps(primes) if gold.strip().startswith("[") else str(primes)
    return None


def solve_prime_factors(q: str, gold: str, rng: random.Random) -> Optional[Tuple]:
    m = _PF_N_RE.search(q)
    if not m:
        return None
    n0 = int(m.group(1))
    d = _digit_count(n0)
    lo = 10 ** (d - 1) if d > 1 else 2
    hi = 10 ** d - 1
    for _ in range(600):
        n = rng.randint(lo, hi)
        if n == n0:
            continue
        new_a = _prime_answer(q, gold, n)
        if new_a is None:
            continue
        return q[:m.start(1)] + str(n) + q[m.end(1):], new_a
    return None


# linear systems: 'Solve EQ1, EQ2 for VAR'

def _parse_linear_system(q: str):
    """Return (eq1_str, eq2_str, target_var, re_match) or None."""
    m = re.search(r"Solve\s+([^,]+?)\s*,\s*([^,]+?)\s+for\s+([a-zA-Z])\s*[.\n]", q, re.I)
    if not m:
        return None
    return m.group(1).strip(), m.group(2).strip(), m.group(3).strip(), m


def _sympy_solve_system(eq1_str: str, eq2_str: str, target_str: str) -> Optional[float]:
    """Solve a two-equation linear system exactly with sympy; return the target variable as float, or None."""
    letters = sorted(set(re.findall(r"\b([a-zA-Z])\b", eq1_str + " " + eq2_str)) - {"e"})
    if not (1 <= len(letters) <= 4) or target_str not in letters:
        return None
    var_syms = {v: sp.Symbol(v) for v in letters}
    sym_list = list(var_syms.values())

    def _residual(s: str):
        parts = s.split("=", 1)
        if len(parts) != 2:
            return None
        try:
            lhs = parse_expr(parts[0].strip(), local_dict=var_syms, transformations=_TRANS)
            rhs = parse_expr(parts[1].strip(), local_dict=var_syms, transformations=_TRANS)
            return sp.expand(lhs - rhs)
        except Exception:
            return None

    r1, r2 = _residual(eq1_str), _residual(eq2_str)
    if r1 is None or r2 is None:
        return None

    def _solve():
        A, b = sp.linear_eq_to_matrix([r1, r2], sym_list)
        if A.rank() != len(sym_list) or A.shape[0] != len(sym_list):
            return None
        sol = A.LUsolve(b)
        return sol[sym_list.index(var_syms[target_str])]

    try:
        val = _sympy_call(_solve)
    except Exception:
        return None
    if val is None or not getattr(val, "is_number", False):
        return None
    try:
        return float(val)
    except Exception:
        return None


def _linear_answer(q: str, gold: str) -> Optional[str]:
    parsed = _parse_linear_system(q)
    if parsed is None:
        return None
    sol = _sympy_solve_system(parsed[0], parsed[1], parsed[2])
    if sol is None or not (-100_000 <= sol <= 100_000):
        return None
    if re.match(r"^-?\d+$", gold.strip()):
        if abs(sol - round(sol)) > 0.01:
            return None
        return str(int(round(sol)))
    dp = len(gold.split(".")[-1]) if "." in gold else 2
    return f"{sol:.{dp}f}"


def solve_linear_system(q: str, gold: str, rng: random.Random, tries: int = 40):
    parsed = _parse_linear_system(q)
    if parsed is None:
        return None
    eq1_str, eq2_str, target, m = parsed
    dl = _deadline()
    for _ in range(tries):
        if _over(dl):
            break
        new_eq1 = _perturb_flat(eq1_str, rng, p=0.5)
        new_eq2 = _perturb_flat(eq2_str, rng, p=0.5)
        if new_eq1 == eq1_str and new_eq2 == eq2_str:
            continue
        new_q = q[:m.start()] + f"Solve {new_eq1}, {new_eq2} for {target}." + q[m.end():]
        new_a = _linear_answer(new_q, gold)
        if new_a is None:
            continue
        return new_q, new_a
    return None


# Polynomial roots: 'Solve POLY = 0', 'roots of POLY = 0', or 'Let f(x) = POLY' (or a
# derivative of POLY) followed by 'f(b) = 0'. The real roots are computed exactly with sympy.

_ORDINAL_N = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_POLY_LET_RE = re.compile(
    r"Let\s+([A-Za-z]\w*)\(\s*([A-Za-z])\s*\)\s+(?:=|be\s+the\s+"
    r"(first|second|third|fourth|fifth|\d+(?:st|nd|rd|th))\s+derivative\s+of)\s+(.+?)\.(?=\s|$)", re.S)
_POLY_EQ_RE = re.compile(
    r"(?:roots?\s+of|zeros?\s+of|solve)\s+(?:the\s+equation\s+)?([^=\n]+?)\s*=\s*0(?!\.?\d)", re.I)
_MN_RE = re.compile(r"\bm\s*\+\s*n\b|\bn\s*\+\s*m\b")
_EXP_MARK = "\x01^"     # stands in for '**' while the coefficients are perturbed (same length)


def _poly_parse(q: str) -> Optional[dict]:
    """Return {expr, start, end, var, order, rest} of a polynomial-roots question, or None."""
    m = _POLY_LET_RE.search(q)
    if m and re.search(r"\b" + re.escape(m.group(1)) + r"\(\s*[A-Za-z]\s*\)\s*=\s*0(?!\.?\d)", q[m.end():]):
        w = m.group(3)
        order = 0 if w is None else _ORDINAL_N.get(w.lower()) or int(re.match(r"\d+", w).group(0))
        expr, start, var = m.group(4), m.start(4), m.group(2)
    else:
        m = _POLY_EQ_RE.search(q)
        if not m:
            return None
        expr, start, order = m.group(1), m.start(1), 0
        letters = set(re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", expr))
        if len(letters) != 1:
            return None
        var = letters.pop()
    lead = len(expr) - len(expr.lstrip())
    expr = expr.strip()
    start += lead
    end = start + len(expr)
    return {"expr": expr, "start": start, "end": end, "var": var, "order": order,
            "rest": q[:start] + " " + q[end:]}


def _poly_slot_spans(expr: str) -> list:
    """Return the spans in expr of the coefficients _perturb_poly may replace (not exponents, not next to pi)."""
    marked = expr.replace("**", _EXP_MARK)
    return [(m.start(), m.end()) for m in _RC.finditer(marked) if not _protected(marked, m)]


def _perturb_poly(expr: str, rng: random.Random, p: float = 0.6) -> str:
    """Run _perturb on a polynomial written with ** or ^, keeping the exponents fixed."""
    return _perturb(expr.replace("**", _EXP_MARK), rng, p).replace(_EXP_MARK, "**")


def _poly_real_roots(parsed: dict):
    """Return (degree, sorted distinct real roots, exact) after the asked derivatives, or None."""
    v = sp.Symbol(parsed["var"])
    try:
        e = parse_expr(parsed["expr"], local_dict={parsed["var"]: v}, transformations=_TRANS)
        e = sp.nsimplify(e, rational=True)
        if e.free_symbols - {v}:
            return None
        e = sp.diff(e, v, parsed["order"]) if parsed["order"] else e
        P = sp.Poly(e, v)
    except Exception:
        return None
    if P.degree() < 1 or not P.domain.is_QQ and not P.domain.is_ZZ:
        return None
    try:
        roots = _sympy_call(sp.real_roots, P)
    except Exception:
        return None
    if roots is None:
        return None
    distinct = []
    for r in sorted(roots, key=lambda z: float(z)):
        if not distinct or r != distinct[-1]:
            distinct.append(r)
    return P.degree(), distinct


def _poly_answer(q: str, gold: str) -> Optional[str]:
    """Return the asked quantity of a polynomial-roots question, formatted like gold, or None."""
    parsed = _poly_parse(q)
    if parsed is None:
        return None
    got = _poly_real_roots(parsed)
    if got is None:
        return None
    roots = got[1]
    rest = parsed["rest"].split("\n\nPresent")[0]
    low = rest.lower()
    g = str(gold).strip()
    if re.search(r"how many|number of", low):
        return str(len(roots))
    if not roots:
        return None
    if g.startswith("[") or "," in g:
        parts = [x.strip() for x in g.strip("[]").split(",") if x.strip()]
        if not parts:
            return None
        if all(re.fullmatch(r"-?\d+", x) for x in parts):
            if not all(r.is_integer for r in roots):
                return None
            items = [str(int(r)) for r in roots]
        else:
            dp = max(len(x.split(".")[-1]) if "." in x else 0 for x in parts)
            items = [f"{float(r):.{dp}f}" for r in roots]
        body = ", ".join(items)
        return f"[{body}]" if g.startswith("[") else body
    if re.search(r"\bsum of\b", low):
        val = sp.nsimplify(sp.Add(*roots))
    elif re.search(r"\bproduct of\b", low):
        val = sp.nsimplify(sp.Mul(*roots))
    elif re.search(r"\b(?:largest|greatest|biggest)\b", low):
        val = roots[-1]
    elif re.search(r"\b(?:smallest|least)\b", low):
        val = roots[0]
    elif len(roots) == 1:
        val = roots[0]
    else:
        return None
    if _MN_RE.search(low):
        if not val.is_rational:
            return None
        r = sp.Rational(val)
        if r <= 0 or r.q == 1:
            return None
        return str(r.p + r.q)
    if re.fullmatch(r"-?\d+\s*/\s*\d+", g):
        if not val.is_rational or sp.Rational(val).q == 1:
            return None
        r = sp.Rational(val)
        return f"{r.p}/{r.q}"
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return None
    if re.search(r"nearest integer|\brounded\b|decimal place", low):
        return _fmt_scalar(fv, g, rest)
    if re.fullmatch(r"-?\d+", g):
        return str(int(val)) if val.is_integer else None
    if re.fullmatch(r"-?\d+\.\d+", g):
        return _fmt_scalar(fv, g, rest)
    return None


def _poly_structure_kept(q0: str, q: str) -> bool:
    """Return whether the variant's polynomial keeps the original's degree and number of distinct real roots."""
    p0, p1 = _poly_parse(q0), _poly_parse(q)
    if p0 is None or p1 is None:
        return False
    r0, r1 = _poly_real_roots(p0), _poly_real_roots(p1)
    return r0 is not None and r1 is not None and r0[0] == r1[0] and len(r0[1]) == len(r1[1])


def solve_polynomial_roots(q: str, gold: str, rng: random.Random, tries: int = 40):
    """Perturb the polynomial coefficients, keeping a draw with the original's degree, real-root count and answer form."""
    parsed = _poly_parse(q)
    if parsed is None:
        return None
    expr = parsed["expr"]
    dl = _deadline()
    for _ in range(tries):
        if _over(dl):
            break
        new_expr = _perturb_poly(expr, rng)
        if new_expr == expr:
            continue
        new_q = q[:parsed["start"]] + new_expr + q[parsed["end"]:]
        if not _poly_structure_kept(q, new_q):
            continue
        new_a = _poly_answer(new_q, gold)
        if new_a is None:
            continue
        return new_q, new_a
    return None


# geometry: closed-form formulas

def _same_magnitude_text(t: str, rng: random.Random) -> str:
    """Return a different positive number with the digit layout of t (leading zeros kept)."""
    digits = t.replace(".", "")
    new = str(_same_magnitude_int(int(digits), rng, preserve_sign=False)).zfill(len(digits))
    if "." in t:
        k = len(t.split(".")[1])
        return new[:-k] + "." + new[-k:]
    return new


_CIRCLE_RE = re.compile(r"\b(radius|diameter)\s+(?:of\s+)?(?:length\s+)?(?:is\s+|=\s*)?(\d+(?:\.\d+)?)(?!\.?\d)", re.I)
_PI_GOLD_RE = re.compile(r"^(\d+(?:\.\d+)?)(\s*\*?\s*(?:\\pi|\u03c0|pi))$")


def _circle_parse(q: str) -> Optional[dict]:
    """Return {kind, match, task} of a circle question asking for area or circumference, or None."""
    m = _CIRCLE_RE.search(q)
    if not m:
        return None
    body = q.split("\n\nPresent")[0].lower()
    area = bool(re.search(r"\barea\b", body))
    circ = bool(re.search(r"\bcircumference\b|\bperimeter\b", body))
    if area == circ:
        return None
    return {"kind": m.group(1).lower(), "match": m, "task": "area" if area else "circumference"}


def _circle_answer(q: str, gold: str) -> Optional[str]:
    """Return pi*r^2 or 2*pi*r formatted like gold (a multiple of pi when the gold is one)."""
    p = _circle_parse(q)
    if p is None:
        return None
    v = float(p["match"].group(2))
    r = v / 2 if p["kind"] == "diameter" else v
    if r <= 0:
        return None
    coef = r * r if p["task"] == "area" else 2 * r
    g = str(gold).strip()
    pm = _PI_GOLD_RE.match(g)
    if pm:
        dp = len(pm.group(1).split(".")[1]) if "." in pm.group(1) else 0
        if dp == 0 and abs(coef - round(coef)) > 1e-9:
            return None
        return f"{coef:.{dp}f}{pm.group(2)}"
    return _fmt_scalar(math.pi * coef, g, q.split("\n\nPresent")[0])


def solve_geometry_circle(q: str, gold: str, rng: random.Random, tries: int = 30):
    """Replace the radius or diameter by a value with the same digit layout and recompute the answer."""
    p = _circle_parse(q)
    if p is None:
        return None
    m = p["match"]
    t0 = m.group(2)
    for _ in range(tries):
        t = _same_magnitude_text(t0, rng)
        if t == t0 or float(t) <= 0:
            continue
        new_q = q[:m.start(2)] + t + q[m.end(2):]
        new_a = _circle_answer(new_q, gold)
        if new_a is not None:
            return new_q, new_a
    return None


_TRI_NUM = r"(\d+(?:\.\d+)?)(?!\.?\d)"
_TRI_LEAD = r"\s+(?:of\s+)?(?:length\s+)?(?:is\s+|=\s*)?"
_TRI_BH = re.compile(r"\bbase" + _TRI_LEAD + _TRI_NUM + r"[^\d.]{1,30}?\bheight" + _TRI_LEAD + _TRI_NUM, re.I)
_TRI_HB = re.compile(r"\bheight" + _TRI_LEAD + _TRI_NUM + r"[^\d.]{1,30}?\bbase" + _TRI_LEAD + _TRI_NUM, re.I)


def _triangle_parse(q: str) -> Optional[dict]:
    """Return the (start, end) spans of the base and height of a triangle-area question, or None."""
    if not re.search(r"\barea\b", q.split("\n\nPresent")[0], re.I):
        return None
    m = _TRI_BH.search(q)
    if m:
        return {"base": m.span(1), "height": m.span(2)}
    m = _TRI_HB.search(q)
    if m:
        return {"base": m.span(2), "height": m.span(1)}
    return None


def _triangle_answer(q: str, gold: str) -> Optional[str]:
    """Return base * height / 2 formatted like gold; an integer gold without rounding needs an integer area."""
    from fractions import Fraction
    p = _triangle_parse(q)
    if p is None:
        return None
    b = Fraction(q[slice(*p["base"])])
    h = Fraction(q[slice(*p["height"])])
    if b <= 0 or h <= 0:
        return None
    area = b * h / 2
    g = str(gold).strip()
    body = q.split("\n\nPresent")[0]
    if re.fullmatch(r"\d+", g) and not re.search(r"nearest integer|\brounded\b|decimal place", body, re.I):
        return str(area.numerator) if area.denominator == 1 else None
    return _fmt_scalar(float(area), g, body)


def solve_geometry_triangle(q: str, gold: str, rng: random.Random, tries: int = 30):
    """Replace the base and height by values with the same digit layout and recompute the area."""
    p = _triangle_parse(q)
    if p is None:
        return None
    (bs, be), (hs, he) = p["base"], p["height"]
    b0, h0 = q[bs:be], q[hs:he]
    for _ in range(tries):
        b, h = _same_magnitude_text(b0, rng), _same_magnitude_text(h0, rng)
        if b == b0 and h == h0:
            continue
        spans = sorted([(bs, be, b), (hs, he, h)], reverse=True)
        new_q = q
        for s, e, t in spans:
            new_q = new_q[:s] + t + new_q[e:]
        new_a = _triangle_answer(new_q, gold)
        if new_a is not None:
            return new_q, new_a
    return None


# Solver registry and answer recomputation

_FUNC_SUBSETS = ["algebra_func_area", "algebra_func_zeros", "algebra_func_extrema",
                 "algebra_func_extrema_coords", "algebra_func_derivative_sign",
                 "algebra_func_intersection", "algebra_func_intersection_coords"]
_MATRIX_OPS = ["determinant", "rank", "inverse", "eigenvalues", "power", "svd", "multiplication"]

SOLVERS = {
    **{s: _func_solver(s) for s in _FUNC_SUBSETS},
    "algebra_linear_equation": solve_linear_system,
    "algebra_polynomial_roots": solve_polynomial_roots,
    "arithmetic_gcd": solve_gcd,
    "arithmetic_list_prime_factors": solve_prime_factors,
    **{f"arithmetic_matrix_{op}": _make_mat_solver(op) for op in _MATRIX_OPS},
    "geometry_circle": solve_geometry_circle,
    "geometry_triangle": solve_geometry_triangle,
}


def recompute_answer(subset: str, question: str, gold: str) -> Optional[str]:
    """Return the answer of `question` as the solver of `subset` computes it, formatted like `gold`, or None."""
    try:
        if subset in _FUNC_SUBSETS:
            task = _func_task(subset, question)
            return None if task is None else _func_answer(task, gold)
        if subset == "algebra_linear_equation":
            return _linear_answer(question, gold)
        if subset == "algebra_polynomial_roots":
            return _poly_answer(question, gold)
        if subset == "geometry_circle":
            return _circle_answer(question, gold)
        if subset == "geometry_triangle":
            return _triangle_answer(question, gold)
        if subset == "arithmetic_gcd":
            return _gcd_answer(question)
        if subset == "arithmetic_list_prime_factors":
            m = _PF_N_RE.search(question)
            return _prime_answer(question, gold, int(m.group(1))) if m else None
        if subset.startswith("arithmetic_matrix_"):
            op = subset[len("arithmetic_matrix_"):]
            spans = _all_mat_spans(question)
            if not spans:
                return None
            M = _parse_mat(spans[0].group(0))[0]
            M2 = _parse_mat(spans[1].group(0))[0] if len(spans) > 1 else None
            return None if M is None else _matrix_answer(op, question, gold, M, M2)
    except Exception:
        return None
    return None


def answers_match(a: str, b: str) -> bool:
    """Numeric equality of two formatted answers (lists compared elementwise)."""
    a, b = str(a).strip(), str(b).strip()
    if a == b:
        return True
    try:
        if a.startswith("[") and b.startswith("["):
            la, lb = json.loads(a), json.loads(b)
            return len(la) == len(lb) and all(abs(float(x) - float(y)) < 1e-6 for x, y in zip(la, lb))
        return abs(float(a) - float(b)) < 1e-6
    except (ValueError, TypeError):
        return False


def gold_reproduced(subset: str, question: str, gold: str) -> bool:
    """True iff the solver reproduces the gold answer from the original question."""
    got = recompute_answer(subset, question, gold)
    return got is not None and answers_match(got, gold)


def variant_structure_kept(subset: str, q0: str, q: str) -> bool:
    """Return whether a variant keeps the category's structure (polynomial degree and real-root count); True elsewhere."""
    if subset == "algebra_polynomial_roots":
        return _poly_structure_kept(q0, q)
    return True


# Record builder (N_VARIANTS per question)

def _get_q(row: dict) -> str:
    for m in row.get("messages", []):
        if m.get("role") == "user": return m["content"]
    # Fallbacks for datasets that don't use the chat-`messages` schema
    for k in ("question", "problem", "prompt", "input"):
        if row.get(k):
            return str(row[k])
    return ""

def make_records(row: dict, rng: random.Random, subset_hint: str = "") -> list:
    """Build the N_VARIANTS records (symbolic, noop, both, constraint) of one question, reproducibly from rng.

    `subset_hint` names the category when the row has no setting_key or subset field."""
    q0  = _get_q(row)
    a0  = str(row.get("ground_truth",
              row.get("answer", row.get("final_answer", row.get("solution", "")))))
    sub = row.get("setting_key") or row.get("subset") or subset_hint
    records = []

    cons = build_constraints(q0, a0, sub)        # identical across the variants
    perturbable = sub in SOLVERS and gold_reproduced(sub, q0, a0)

    for v_idx in range(N_VARIANTS):
        v_seed = rng.randint(0, 2 ** 31 - 1)
        v_rng  = random.Random(v_seed)

        result = None
        if perturbable:
            for _ in range(VARIANT_DRAWS):   # fresh rng draws until a variant is kept
                try:
                    result = SOLVERS[sub](q0, a0, random.Random(v_rng.randint(0, 2**31 - 1)))
                except Exception:
                    result = None
                # a variant whose recomputed answer the verifier disputes is drawn again
                if result and verifier_disputes(sub, result[0], result[1]):
                    result = None
                if result:
                    break

        sq, sa, applied = (result[0], result[1], True) if result else (q0, a0, False)
        # a variant must differ from the original question
        if applied and sq == q0:
            sq, sa, applied = q0, a0, False

        nq = _noop(q0, v_rng, subset=sub)
        bq = _noop(sq, v_rng, subset=sub)

        records.append({
            "id":               row.get("id", ""),
            "variant_idx":      v_idx,
            "subset":           sub,
            "original_question": q0,
            "original_answer":   a0,
            "symbolic_question": sq,
            "symbolic_answer":   sa,
            "symbolic_applied":  applied,
            "noop_question":     nq,
            "noop_answer":       a0,
            "both_question":     bq,
            "both_answer":       sa,
            # constraint variant (from original; answer unchanged)
            "reference_solution":           cons["reference_solution"],
            "constraint_length_applicable": cons["length"]["applicable"],
            "constraint_length_question":   cons["length"].get("question"),
            "constraint_length_answer":     cons["length"].get("answer"),
            "gold_length_words":            cons["length"].get("gold_length_words"),
            "gold_length_chars":            cons["length"].get("gold_length_chars"),
            "gold_length_sentences":        cons["length"].get("gold_length_sentences"),
            "gold_length_tokens":           cons["length"].get("gold_length_tokens"),
            "gold_math_operations":         cons["length"].get("gold_math_operations"),
            "length_limit_words":           cons["length"].get("limit_words"),
            "length_limit_sentences":       cons["length"].get("limit_sentences"),
            "length_limit_tokens":          cons["length"].get("limit_tokens"),
            "constraint_method_applicable": cons["method"]["applicable"],
            "constraint_method_question":   cons["method"].get("question"),
            "constraint_method_answer":     cons["method"].get("answer"),
            "forbidden_method":             cons["method"].get("forbidden_method"),
            "method_alternative":           cons["method"].get("suggested_alternative"),
            "method_fingerprints":          cons["method"].get("fingerprints"),
            "constraint_char_applicable":   cons["char"]["applicable"],
            "constraint_char_question":     cons["char"].get("question"),
            "constraint_char_answer":       cons["char"].get("answer"),
            "forbidden_char":               cons["char"].get("forbidden_char"),
            "forbidden_char_freq":          cons["char"].get("char_freq_in_solution"),
            # combined conditions (pairs + triple); answer unchanged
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
            "constraint_all_answer":               cons["combo_all"].get("answer"),
            # appended sentences (standalone; answer == original_answer)
            **{f"constraint_incentive_{n}_applicable": cons[f"incentive_{n}"]["applicable"]
               for n in INCENTIVE_VARIANTS},
            **{f"constraint_incentive_{n}_question": cons[f"incentive_{n}"].get("question")
               for n in INCENTIVE_VARIANTS},
            **{f"constraint_incentive_{n}_answer": cons[f"incentive_{n}"].get("answer")
               for n in INCENTIVE_VARIANTS},
            **{f"incentive_{n}_text": cons[f"incentive_{n}"].get("incentive_text")
               for n in INCENTIVE_VARIANTS},
            # method x sentence; the answer is the method variant's answer
            **{f"constraint_incentive_{n}_method_applicable":
               cons[f"incentive_{n}_method"]["applicable"]
               for n in INCENTIVE_VARIANTS},
            **{f"constraint_incentive_{n}_method_question":
               cons[f"incentive_{n}_method"].get("question")
               for n in INCENTIVE_VARIANTS},
            **{f"constraint_incentive_{n}_method_answer":
               cons[f"incentive_{n}_method"].get("answer")
               for n in INCENTIVE_VARIANTS},
        })
    return records


# Build

DATASETS = {
    "explorative":    "allenai/omega-explorative",
    "compositional":  "allenai/omega-compositional",
    "transformative": "allenai/omega-transformative",
}

def build(subset: str, split: str, out_dir: str, n: Optional[int], seed: int,
          dataset: str = "explorative") -> dict:
    from datasets import load_dataset
    try:
        from tqdm import tqdm as _tqdm
    except ImportError:
        _tqdm = None

    repo = DATASETS.get(dataset, dataset)   # accept a shorthand or a full HF repo id
    ds   = load_dataset(repo, subset, split=split)
    take = min(n, len(ds)) if n else len(ds)
    idx  = sorted(random.Random(seed).sample(range(len(ds)), take))
    rng  = random.Random(seed + 0xABC)
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{subset}__{split}.jsonl")
    n_sym = 0
    n_constraint = 0
    n_with_variants = 0

    iterable = _tqdm(idx, desc=f"{subset}/{split}", leave=False) if _tqdm else idx
    with open(path, "w", encoding="utf-8") as fh:
        for i in iterable:
            t0 = time.monotonic()
            recs = make_records(ds[i], rng, subset_hint=subset)
            n_with_variants += any(rec["symbolic_applied"] for rec in recs)
            for rec in recs:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_sym += rec["symbolic_applied"]
                n_constraint += any(rec[k] for k in (
                    "constraint_length_applicable",
                    "constraint_method_applicable",
                    "constraint_char_applicable"))
            elapsed = time.monotonic() - t0
            # warn when one question takes unusually long (sympy can hang)
            if elapsed > _SYMPY_BUDGET * 2:
                print(f"\n  warning: slow q i={i}  ({elapsed:.1f}s) in {subset}/{split}",
                      flush=True)
            fh.flush()
    del ds
    return {
        "subset": subset, "split": split,
        "n_questions": take, "n_records": take * N_VARIANTS,
        "symbolic_applied": n_sym,
        "problems_with_variants": n_with_variants,
        "constraint_applied": n_constraint,
        "path": path,
    }


# Verifiers: a second implementation of every solver category, with its own parsing
# and a different computation (numpy, Simpson's rule, polygon limits, shoelace, Brent).
# Each returns (computed, ok), or (None, None) when it cannot read the question.

_V_MAT = re.compile(r"\[\s*\[[\d\s,.\-]+\](?:\s*,\s*\[[\d\s,.\-]+\])*\s*\]")


def _v_mats(q):
    return [np.array(json.loads(re.sub(r"\s+", " ", m.group(0))), dtype=float)
            for m in _V_MAT.finditer(q)]


def _v_scalar_of(q, R):
    low = q.lower()
    m = (re.search(r"position\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)", low)
         or re.search(r"\brow\s+(\d+)[,\s]+column\s+(\d+)", low))
    if m:
        return R[int(m.group(1)) - 1, int(m.group(2)) - 1]
    if "largest absolute value" in low or "entry with the largest" in low:
        return R.flat[np.argmax(np.abs(R))]
    if "trace" in low or "diagonal elements" in low:
        return np.trace(R)
    if re.search(r"sum of (?:the )?absolute values", low):
        return np.abs(R).sum()
    if re.search(r"sum of (?:all |the )?entries|sum of all elements", low):
        return R.sum()
    if "determinant" in low:
        return np.linalg.det(R)
    return None


def _v_compare(value, ans, q):
    """Compare a computed float with the formatted answer (modulo, rounding)."""
    if value is None or not np.isfinite(value):
        return None, None
    m = re.search(r"mod(?:ulo)?\s+(\d+)", q.lower())
    if m:
        computed = int(round(value)) % int(m.group(1))
        return str(computed), str(computed) == ans.strip()
    try:
        g = float(ans)
    except ValueError:
        return f"{value:.4f}", False
    dp = len(ans.split(".")[-1]) if "." in ans.strip() else 0
    return f"{value:.{dp}f}", bool(abs(round(value, dp) - g) < 0.5 * 10 ** (-dp) + 1e-9)


def _verify_matrix(op):
    def verify(q, ans):
        body = q.split("\n\nPresent")[0]
        mats = _v_mats(body)
        if not mats:
            return None, None
        A = mats[0]
        low = body.lower()
        if op == "determinant":
            return _v_compare(np.linalg.det(A), ans, body)
        if op == "rank":
            v = int(np.linalg.matrix_rank(A))
            return str(v), str(v) == ans.strip()
        if op == "inverse":
            sc = re.search(r"1\s*/\s*(\d+)", body)
            return _v_compare(_v_scalar_of(body, np.linalg.inv(A / (float(sc.group(1)) if sc else 1.0))), ans, body)
        if op == "eigenvalues":
            ev = np.linalg.eigvals(A)
            if "largest eigenvalue by absolute value" in low:
                return _v_compare(float(np.abs(ev).max()), ans, body)
            if re.search(r"sum of (?:the )?absolute values", low):
                return _v_compare(np.abs(ev).sum(), ans, body)
            if re.search(r"sum of (?:all |the )?eigenvalues", low):
                return _v_compare(float(ev.real.sum()), ans, body)
            return None, None
        if op == "power":
            m = re.search(r"A\^(\d+)", body) or re.search(r"(\d+)(?:th|st|nd|rd)\s+power", low)
            if not m:
                return None, None
            return _v_compare(_v_scalar_of(body, np.linalg.matrix_power(A, int(m.group(1)))), ans, body)
        if op == "svd":
            sv = np.linalg.svd(A, compute_uv=False)
            if "difference" in low:
                return _v_compare(sv.max() - sv.min(), ans, body)
            if "sum of all singular" in low:
                return _v_compare(sv.sum(), ans, body)
            if "largest singular" in low:
                return _v_compare(sv.max(), ans, body)
            if "smallest singular" in low:
                return _v_compare(sv.min(), ans, body)
            return None, None
        if op == "multiplication":
            if len(mats) < 2:
                return None, None
            return _v_compare(_v_scalar_of(body, mats[0] @ mats[1]), ans, body)
        return None, None
    return verify


def _verify_gcd(q, ans):
    nums = re.findall(r"\d+", q.split("\n\nPresent")[0])
    if len(nums) < 2:
        return None, None
    computed = str(math.gcd(int(nums[-2]), int(nums[-1])))
    return computed, computed == ans.strip()


def _verify_prime(q, ans):
    body = q.split("\n\nPresent")[0]
    n = int(re.findall(r"\d+", body)[-1])
    f, d = [], 2
    while d * d <= n:
        while n % d == 0:
            f.append(d); n //= d
        d += 1
    if n > 1:
        f.append(n)
    u = sorted(set(f), reverse=True)
    low = body.lower()
    ranks = {"second": 2, "2nd": 2, "third": 3, "3rd": 3, "fourth": 4, "4th": 4}
    m = re.search(r"\b(second|2nd|third|3rd|fourth|4th)[- ]largest\b", low)
    if m:
        k = ranks[m.group(1)]
        computed = str(u[k - 1]) if len(u) >= k else None
    elif "largest" in low:
        computed = str(u[0])
    elif "smallest" in low:
        computed = str(u[-1])
    elif re.search(r"how many|number of", low):
        computed = str(len(u) if "distinct" in low else len(f))
    elif re.search(r"\bsum of", low):
        computed = str(sum(u) if "distinct" in low else sum(f))
    elif re.search(r"list|all (?:the )?prime factors|prime factors of", low):
        try:
            want = json.loads(ans)
        except (ValueError, TypeError):
            return None, None
        return str(f), list(want) == f
    else:
        return None, None
    if computed is None:
        return None, None
    return computed, computed == ans.strip()


# linear systems: coefficients read off numerically, numpy.linalg.solve

_V_LIN = re.compile(r"Solve\s+(.+?)\s*,\s*(.+?)\s+for\s+([a-zA-Z])\s*[.\n]", re.I)
_V_LIN_SINGULAR = 1e-12   # |det| below this (relative): no unique solution
_V_LIN_LINEAR   = 1e-9    # tolerance of the linearity check


def _v_eval(expr: str, values: dict) -> float:
    """Evaluate an arithmetic expression over `values` with the ast module (numbers, + - * / ^, parentheses)."""
    import ast
    tree = ast.parse(expr.replace("^", "**").strip(), mode="eval")
    ops = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
           ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b,
           ast.Pow: lambda a, b: a ** b}

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id in values:
            return float(values[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return ops[type(node.op)](ev(node.left), ev(node.right))
        raise ValueError(f"unsupported syntax: {ast.dump(node)}")
    return ev(tree)


def _v_linear_row(eq: str, letters: list):
    """Return (coefficients, constant) of lhs - rhs of a linear equation, or None when it is not linear."""
    parts = eq.split("=")
    if len(parts) != 2:
        return None
    try:
        def res(assign):
            return _v_eval(parts[0], assign) - _v_eval(parts[1], assign)
        zero = {v: 0.0 for v in letters}
        c0 = res(zero)
        coefs = []
        for v in letters:
            unit = dict(zero, **{v: 1.0})
            cv = res(unit) - c0
            # linearity: doubling the variable doubles its contribution
            if abs((res(dict(zero, **{v: 2.0})) - c0) - 2 * cv) > _V_LIN_LINEAR * max(1.0, abs(cv)):
                return None
            coefs.append(cv)
        if len(letters) == 2:
            both = res({letters[0]: 1.0, letters[1]: 1.0}) - c0
            if abs(both - sum(coefs)) > _V_LIN_LINEAR * max(1.0, abs(both)):
                return None
        return coefs, c0
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, RecursionError):
        return None


def _verify_linear(q, ans):
    """Verify a two-variable linear system with numpy.linalg.solve on coefficients read off numerically."""
    m = _V_LIN.search(q)
    if not m:
        return None, None
    eq1, eq2, target = m.group(1).strip(), m.group(2).strip(), m.group(3)
    letters = sorted(set(re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", eq1 + " " + eq2)))
    if len(letters) != 2 or target not in letters:
        return None, None
    rows = [_v_linear_row(eq, letters) for eq in (eq1, eq2)]
    if any(r is None for r in rows):
        return None, None
    A = np.array([r[0] for r in rows], dtype=float)
    b = -np.array([r[1] for r in rows], dtype=float)
    scale = max(1.0, float(np.abs(A).max()) ** 2)
    if abs(np.linalg.det(A)) < _V_LIN_SINGULAR * scale:
        return None, None
    sol = np.linalg.solve(A, b)
    return _v_compare(float(sol[letters.index(target)]), ans, q)


def _verify_area(q, ans):
    p = _parse_func_pair(q)
    if not p:
        return None, None
    f, g, a, b = p
    try:
        ff, gg = _fn(f), _fn(g)
        xs = np.linspace(min(a, b), max(a, b), 20001)
        with np.errstate(all="ignore"):
            d = np.abs(np.asarray(ff(xs) - gg(xs), dtype=float))
        if not np.all(np.isfinite(d)):
            return None, None
        # Simpson's rule, independent of the trapezoid integration of the solver
        h = xs[1] - xs[0]
        val = h / 3 * (d[0] + d[-1] + 4 * d[1:-1:2].sum() + 2 * d[2:-1:2].sum())
    except Exception:
        return None, None
    return _v_compare(float(val), ans, q)


# Function categories: the verifier differentiates with sympy, samples f and f' on its
# own grid and locates sign changes with Brent's method.

_V_GRID_N    = 160001   # grid points of the verifier (the solver: _GRID_N and 2 * _GRID_N - 1)
_V_HUGE      = 1e8      # |value| above this is a blow-up
_V_NAN_FRAC  = 0.3      # more non-finite samples than this share: cannot verify
_V_ROOT_REL  = 1e-6     # |h| at a located root relative to the cell's values: a root, not a pole
_V_TOUCH_REL = 1e-7     # |f| at a stationary point relative to the local scale of f: a tangential zero
_V_TOUCH_WIN = 50       # grid points on either side of a stationary point that set the local scale
_V_SAME_X    = 2        # roots closer than this many grid spacings are one point
_V_ZERO_FILL = 200      # zeros of f' in a run of at most this length between same-signed slopes do not end a monotone run
_V_DERIV_TOL = 1e-12    # |f'| below this times the scale of f is zero (roundoff of a constant expression)

_VX = sp.Symbol("x", real=True)
_V_LOCAL = {"x": _VX, "pi": sp.pi, "e": sp.E, "sin": sp.sin, "cos": sp.cos,
            "tan": sp.tan, "exp": sp.exp, "Abs": sp.Abs}
_V_TRANS = standard_transformations + (convert_xor, implicit_multiplication_application)


def _v_abs_bars(s: str) -> str:
    """Rewrite |...| as Abs(...), nested bars included.

    A bar opens when none is open, after an operator or '(', or after a coefficient as in 7|x + 2|."""
    out, depth = [], 0
    for i, ch in enumerate(s):
        if ch != "|":
            out.append(ch)
            continue
        prev = next((c for c in reversed(out) if not c.isspace()), "")
        nxt = next((c for c in s[i + 1:] if not c.isspace()), "")
        opens = (depth == 0 or prev == "" or prev in "(+-*/^,"
                 or nxt == "(" or nxt.isalnum())
        if opens:
            out.extend("Abs(")
            depth += 1
        else:
            out.append(")")
            depth -= 1
    if depth != 0:
        raise ValueError("unbalanced absolute-value bars")
    return "".join(out)


def _v_sym(expr: str):
    """Return the sympy expression of an OMEGA function string."""
    s = expr.strip().replace("\u03c0", " pi ").replace("e^(", "exp(")
    return parse_expr(_v_abs_bars(s), local_dict=_V_LOCAL, transformations=_V_TRANS)


def _v_fn(e):
    return sp.lambdify(_VX, e, "numpy")


def _v_at(fn, x: float) -> float:
    try:
        with np.errstate(all="ignore"):
            return float(fn(np.float64(x)))
    except Exception:
        return float("nan")


def _v_grid(fn, a: float, b: float, n: int = _V_GRID_N):
    """Return (xs, ys) on [a, b] with non-finite and blown-up values as NaN."""
    xs = np.linspace(a, b, n)
    with np.errstate(all="ignore"):
        ys = np.asarray(fn(xs), dtype=float)
    if ys.ndim == 0:
        ys = np.full(n, float(ys))
    ys = ys.copy()
    ys[~np.isfinite(ys) | (np.abs(ys) > _V_HUGE)] = np.nan
    return xs, ys


def _v_deriv_grid(e, a: float, b: float, ys):
    """Return the lambdified symbolic derivative of e and its samples, near-zero values set to zero."""
    dfn = _v_fn(sp.diff(e, _VX))
    _, dys = _v_grid(dfn, a, b)
    scale = float(np.nanmax(np.abs(ys))) if np.isfinite(ys).any() else 0.0
    dys[np.abs(dys) <= _V_DERIV_TOL * max(1.0, scale)] = 0.0
    return dfn, dys


def _v_sign_events(ys):
    """Return sign events: ('cell', i, i + 1, s_i, s_i+1) or ('zero', i, j, s_before, s_after) for a run of zeros."""
    s = np.sign(ys)
    fin = np.isfinite(ys)
    n, i, out = len(ys), 0, []
    while i < n:
        if not fin[i]:
            i += 1
            continue
        if s[i] == 0:
            j = i
            while j + 1 < n and fin[j + 1] and s[j + 1] == 0:
                j += 1
            before = s[i - 1] if i > 0 and fin[i - 1] else 0
            after = s[j + 1] if j + 1 < n and fin[j + 1] else 0
            out.append(("zero", i, j, before, after))
            i = j + 1
            continue
        if i + 1 < n and fin[i + 1] and s[i + 1] != 0 and s[i + 1] != s[i]:
            out.append(("cell", i, i + 1, s[i], s[i + 1]))
        i += 1
    return out


def _v_locate(fn, xs, ev) -> Optional[float]:
    """Return the x of a sign event: the middle of a zero run, else Brent's method on the cell."""
    kind, i, j = ev[0], ev[1], ev[2]
    if kind == "zero":
        return float(xs[(i + j) // 2])
    from scipy.optimize import brentq
    try:
        return float(brentq(lambda t: _v_at(fn, t), float(xs[i]), float(xs[j]), maxiter=200))
    except Exception:
        return None


def _v_zeros(e, a: float, b: float) -> Optional[list]:
    """Return the zeros of e on [a, b] (sign changes and tangential zeros, poles excluded), or None."""
    fn = _v_fn(e)
    xs, ys = _v_grid(fn, a, b)
    if np.isnan(ys).mean() > _V_NAN_FRAC:
        return None
    roots = []
    for ev in _v_sign_events(ys):
        r = _v_locate(fn, xs, ev)
        if r is None:
            continue
        if ev[0] == "cell":
            v = _v_at(fn, r)
            if not (np.isfinite(v) and abs(v) <= _V_ROOT_REL * max(abs(ys[ev[1]]), abs(ys[ev[2]]))):
                continue
        roots.append(r)
    dfn, dys = _v_deriv_grid(e, a, b, ys)
    h = (b - a) / (len(xs) - 1)
    for ev in _v_sign_events(dys):
        r = _v_locate(dfn, xs, ev)
        if r is None:
            continue
        v = _v_at(fn, r)
        window = ys[max(0, ev[1] - _V_TOUCH_WIN):ev[2] + _V_TOUCH_WIN + 1]
        scale = float(np.nanmax(np.abs(window))) if np.isfinite(window).any() else 0.0
        if (np.isfinite(v) and abs(v) <= _V_TOUCH_REL * scale
                and all(abs(r - q) > _V_SAME_X * h for q in roots)):
            roots.append(r)
    return sorted(roots)


def _v_extrema(e, a: float, b: float) -> Optional[list]:
    """Return local extrema of e on (a, b) as (x, y, 'min'|'max') from derivative sign changes, or None."""
    fn = _v_fn(e)
    xs, ys = _v_grid(fn, a, b)
    if np.isnan(ys).mean() > _V_NAN_FRAC:
        return None
    dfn, dys = _v_deriv_grid(e, a, b, ys)
    out = []
    for ev in _v_sign_events(dys):
        before, after = ev[3], ev[4]
        if before == 0 or after == 0 or before == after:
            continue
        r = _v_locate(dfn, xs, ev)
        if r is None:
            continue
        v = _v_at(fn, r)
        i, j = ev[1], ev[2]
        if not np.isfinite(v) or abs(v) > _V_HUGE or not np.isfinite(ys[max(0, i - 2):j + 3]).all():
            continue
        out.append((r, v, "min" if before < 0 else "max"))
    return out


def _v_monotone_runs(e, a: float, b: float, increasing: bool) -> Optional[int]:
    """Return the number of maximal monotone runs of e; an inflection point does not end a run."""
    _, ys = _v_grid(_v_fn(e), a, b)
    if np.isnan(ys).mean() > _V_NAN_FRAC:
        return None
    _, dys = _v_deriv_grid(e, a, b, ys)
    mask = np.where(np.isnan(dys) | np.isnan(ys), False, (dys > 0) if increasing else (dys < 0))
    zero = np.isfinite(dys) & (dys == 0)
    n = len(mask)
    i = 0
    while i < n:
        if zero[i]:
            j = i
            while j + 1 < n and zero[j + 1]:
                j += 1
            if j - i + 1 <= _V_ZERO_FILL and i > 0 and j + 1 < n and mask[i - 1] and mask[j + 1]:
                mask[i:j + 1] = True
            i = j + 1
            continue
        i += 1
    pad = np.concatenate([[False], mask, [False]])
    return int(np.sum(np.diff(pad.astype(int)) == 1))


# reading a function question

_V_INTERVAL_BR = re.compile(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]")
_V_INTERVAL_LE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(?:<=|\u2264|=<)\s*x\s*(?:<=|\u2264|=<)\s*(-?\d+(?:\.\d+)?)")
_V_SINGLE_END = re.compile(
    r"\s+(?:have|has|is|where|for|in\s+the|on\s+the|equals?|positive|negative)\b|,\s|\n|\?", re.I)
_V_PAIR_F_END = re.compile(r"\s*,?\s*and\s+g\(x\)\s*=|,\s*g\(x\)\s*=", re.S)
_V_PAIR_G_END = re.compile(
    r"\s+(?:in\s+the\b|intersect\b|meet\b|for\s|where\s|from\s+x\b|between\s+the\b)|,\s*x\s*=|\?|,\s|\n", re.I)
_V_COUNT = re.compile(r"how many|number of|count of|total count|total number", re.I)
_V_ORDINAL = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4}


def _v_interval(body: str) -> Tuple[float, float]:
    m = _V_INTERVAL_BR.search(body) or _V_INTERVAL_LE.search(body)
    if m:
        return float(m.group(1)), float(m.group(2))
    xs = re.findall(r"x\s*=\s*(-?\d+(?:\.\d+)?)", body)
    if len(xs) >= 2:
        return float(xs[0]), float(xs[1])
    return -10.0, 10.0


def _v_single_expr(body: str) -> Optional[str]:
    m = re.search(r"f\(x\)\s*=\s*", body)
    if not m:
        return None
    rest = body[m.end():]
    end = _V_SINGLE_END.search(rest)
    expr = rest[:end.start()].strip() if end else rest.strip()
    return expr or None


def _v_pair_expr(body: str):
    mf = re.search(r"f\(x\)\s*=\s*", body)
    if not mf:
        return None
    rest = body[mf.end():]
    ef = _V_PAIR_F_END.search(rest)
    if not ef:
        return None
    f = rest[:ef.start()].strip()
    mg = re.search(r"g\(x\)\s*=\s*", rest[ef.start():])
    if not mg:
        return None
    rest_g = rest[ef.start() + mg.end():]
    eg = _V_PAIR_G_END.search(rest_g)
    g = rest_g[:eg.start()].strip() if eg else rest_g.strip()
    return (f, g) if f and g else None


def _v_func_task(subset: str, body: str) -> Optional[dict]:
    """Parse what a function question asks with the verifier's own regexes."""
    low = body.lower()
    a, b = _v_interval(body)
    t = {"a": a, "b": b}
    count = bool(_V_COUNT.search(low))
    if subset in ("algebra_func_intersection", "algebra_func_intersection_coords"):
        p = _v_pair_expr(body)
        if not p:
            return None
        t["f"], t["g"] = p
        if count and not re.search(r"x-coord|x-value", low):
            t["kind"] = "count"
        elif re.search(r"\bmean\b|\baverage\b", low):
            t["kind"] = "mean_x"
        elif re.search(r"\bsum\b|add up", low):
            t["kind"] = "sum_x"
        elif re.search(r"\blargest\b|\brightmost\b", low):
            t["kind"] = "rightmost"
        elif re.search(r"\bsmallest\b|\bleftmost\b", low):
            t["kind"] = "leftmost"
        elif re.search(r"\b(first|second|third|fourth|fifth)\b", low):
            t["kind"] = "nth"
            t["n"] = _V_ORDINAL[re.search(r"\b(first|second|third|fourth|fifth)\b", low).group(1)]
        elif re.search(r"x-coord|integer value|intersect", low):
            t["kind"] = "unique"
        else:
            return None
        return t
    f = _v_single_expr(body)
    if not f:
        return None
    t["f"] = f
    if subset == "algebra_func_zeros":
        if not count or not re.search(r"\bzeros?\b|x-intercepts?|equals zero", low):
            return None
        t["kind"] = "count"
        return t
    if subset == "algebra_func_derivative_sign":
        if re.search(r"f'\(x\)\s*<\s*0|strictly decreasing|\bdecreasing\b|\bnegative\b", low):
            t["increasing"] = False
        elif re.search(r"f'\(x\)\s*>\s*0|strictly increasing|\bincreasing\b|\bpositive\b", low):
            t["increasing"] = True
        else:
            return None
        if not re.search(r"maximal connected intervals|how many|number of", low):
            return None
        t["kind"] = "runs"
        return t
    if subset in ("algebra_func_extrema", "algebra_func_extrema_coords"):
        has_min, has_max = bool(re.search(r"\bminim", low)), bool(re.search(r"\bmaxim", low))
        if (has_min and has_max) or re.search(r"\bextrem", low):
            t["which"] = "all"
        elif has_min or has_max:
            t["which"] = "min" if has_min else "max"
        else:
            return None
        if count:
            t["kind"] = "count"
        elif re.search(r"\baverage\b|\bmean\b", low):
            t["kind"] = "mean_x"
        elif re.search(r"\bsum\b|add up", low):
            t["kind"] = "sum_x"
        elif re.search(r"x-coord", low):
            if re.search(r"largest y-value|highest y-value", low):
                t["kind"] = "x_max_y"
            elif re.search(r"smallest y-value|lowest y-value", low):
                t["kind"] = "x_min_y"
            elif re.search(r"\bleftmost\b|\bfirst\b", low):
                t["kind"] = "leftmost"
            elif re.search(r"\brightmost\b|\blast\b", low):
                t["kind"] = "rightmost"
            else:
                t["kind"] = "unique"
        else:
            return None
        return t
    return None


def _v_pick(kind: str, pts: list, n: int = 0) -> Optional[float]:
    """Return the asked statistic of a sorted list of x-coordinates."""
    if not pts:
        return None
    if kind == "mean_x":
        return float(np.mean(pts))
    if kind == "sum_x":
        return float(np.sum(pts))
    if kind == "rightmost":
        return pts[-1]
    if kind == "leftmost":
        return pts[0]
    if kind == "nth":
        return pts[n] if n < len(pts) else None
    if kind == "unique":
        return pts[0] if len(pts) == 1 else None
    return None


def _verify_func(subset: str):
    def verify(q, ans):
        body = q.split("\n\nPresent")[0]
        t = _v_func_task(subset, body)
        if t is None:
            return None, None
        a, b = t["a"], t["b"]
        try:
            e = _v_sym(t["f"])
            if "g" in t:
                e = e - _v_sym(t["g"])
            kind = t["kind"]
            if kind == "runs":
                v = _v_monotone_runs(e, a, b, t["increasing"])
                return (None, None) if v is None else (str(v), str(v) == ans.strip())
            if subset in ("algebra_func_extrema", "algebra_func_extrema_coords"):
                ext = _v_extrema(e, a, b)
                if ext is None:
                    return None, None
                sel = [p for p in ext if t["which"] == "all" or p[2] == t["which"]]
                if kind == "count":
                    return str(len(sel)), str(len(sel)) == ans.strip()
                if not sel:
                    return None, None
                if kind == "x_max_y":
                    v = max(sel, key=lambda p: p[1])[0]
                elif kind == "x_min_y":
                    v = min(sel, key=lambda p: p[1])[0]
                else:
                    v = _v_pick(kind, [p[0] for p in sel])
            else:
                pts = _v_zeros(e, a, b)
                if pts is None:
                    return None, None
                if kind == "count":
                    return str(len(pts)), str(len(pts)) == ans.strip()
                v = _v_pick(kind, pts, t.get("n", 0))
            if v is None:
                return None, None
            return _v_compare(float(v), ans, body)
        except Exception:
            return None, None
    verify.__name__ = f"verify_{subset}"
    return verify


# polynomial roots: coefficients read off numerically, numpy.roots

_V_POLY_ORD = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}
_V_POLY_TOL = 1e-4      # |imaginary part| and root separation (relative) below this: one real root


def _v_poly_read(body: str):
    """Return (polynomial text, variable, derivative order, question text without the polynomial) or None."""
    m = re.search(r"Let\s+(\w+)\(\s*(\w)\s*\)\s+(?:=|be\s+the\s+(\w+)\s+derivative\s+of)\s+(.+?)\.(?:\s|$)", body, re.S)
    if m and re.search(re.escape(m.group(1)) + r"\(\s*\w\s*\)\s*=\s*0(?!\.?\d)", body[m.end():]):
        w = (m.group(3) or "").lower()
        k = 0 if not w else _V_POLY_ORD.get(w)
        if k is None:
            d = re.match(r"(\d+)(?:st|nd|rd|th)$", w)
            if not d:
                return None
            k = int(d.group(1))
        return m.group(4).strip(), m.group(2), k, body[:m.start(4)] + body[m.end(4):]
    m = re.search(r"(?:roots?|zeros?)\s+of\s+(?:the\s+equation\s+)?([^=\n]+?)\s*=\s*0(?!\.?\d)", body, re.I) \
        or re.search(r"solve\s+(?:the\s+equation\s+)?([^=\n]+?)\s*=\s*0(?!\.?\d)", body, re.I)
    if not m:
        return None
    names = set(re.findall(r"(?<![A-Za-z])([A-Za-z])(?![A-Za-z])", m.group(1)))
    if len(names) != 1:
        return None
    return m.group(1).strip(), names.pop(), 0, body[:m.start(1)] + body[m.end(1):]


def _v_poly_roots(expr: str, var: str, k: int) -> Optional[list]:
    """Return the distinct real roots of the k-th derivative, from coefficients read off at deg + 1 points (numpy.roots)."""
    exps = [int(x) for x in re.findall(re.escape(var) + r"\s*(?:\*\*|\^)\s*(\d+)", expr)]
    deg = max(exps + [1])
    xs = np.arange(deg + 1, dtype=float)
    try:
        ys = np.array([_v_eval(expr, {var: x}) for x in xs])
    except (ValueError, SyntaxError, ZeroDivisionError, TypeError, RecursionError):
        return None
    c = np.linalg.solve(np.vander(xs, deg + 1), ys)
    for _ in range(k):
        c = np.polyder(c)
    scale = float(np.abs(c).max()) if c.size else 0.0
    if scale == 0.0:
        return None
    c = np.trim_zeros(np.where(np.abs(c) < 1e-9 * scale, 0.0, c), "f")
    if c.size < 2:
        return None
    out = []
    for z in sorted(np.roots(c), key=lambda z: z.real):
        if abs(z.imag) > _V_POLY_TOL * max(1.0, abs(z.real)):
            continue
        if out and abs(z.real - out[-1]) <= _V_POLY_TOL * max(1.0, abs(z.real)):
            continue
        out.append(float(z.real))
    return out


def _verify_polynomial(q, ans):
    from fractions import Fraction
    body = q.split("\n\nPresent")[0]
    read = _v_poly_read(body)
    if read is None:
        return None, None
    expr, var, k, rest = read
    roots = _v_poly_roots(expr, var, k)
    if roots is None:
        return None, None
    low, a = rest.lower(), str(ans).strip()
    if "how many" in low or "number of" in low:
        return str(len(roots)), str(len(roots)) == a
    if not roots:
        return None, None
    if a.startswith("[") or "," in a:
        try:
            want = [float(x) for x in a.strip("[]").split(",") if x.strip()]
        except ValueError:
            return None, None
        ok = len(want) == len(roots) and all(abs(x - y) < 0.01 * max(1.0, abs(y)) for x, y in zip(want, roots))
        return str(roots), ok
    if re.search(r"\bsum of\b", low):
        v = sum(roots)
    elif re.search(r"\bproduct of\b", low):
        v = float(np.prod(roots))
    elif re.search(r"\b(?:largest|greatest|biggest)\b", low):
        v = roots[-1]
    elif re.search(r"\b(?:smallest|least)\b", low):
        v = roots[0]
    elif len(roots) == 1:
        v = roots[0]
    else:
        return None, None
    if re.search(r"\bm\s*\+\s*n\b|\bn\s*\+\s*m\b", low):
        fr = Fraction(v).limit_denominator(10 ** 6)
        return str(fr.numerator + fr.denominator), str(fr.numerator + fr.denominator) == a
    fm = re.fullmatch(r"(-?\d+)\s*/\s*(\d+)", a)
    if fm:
        return f"{v:.6f}", abs(v - int(fm.group(1)) / int(fm.group(2))) < 1e-6 * max(1.0, abs(v))
    return _v_compare(v, a, body)


# geometry: regular-polygon limits and the shoelace formula

_V_POLYGON_N = 10 ** 6   # sides of the regular polygon that stands for the circle


def _verify_circle(q, ans):
    body = q.split("\n\nPresent")[0]
    m = re.search(r"(radius|diameter)\D{0,15}?(\d+(?:\.\d+)?)(?!\.?\d)", body, re.I)
    if not m:
        return None, None
    low = body.lower()
    wants_area = "area" in low
    wants_circ = "circumference" in low or "perimeter" in low
    if wants_area == wants_circ:
        return None, None
    r = float(m.group(2)) / (2.0 if m.group(1).lower() == "diameter" else 1.0)
    n = _V_POLYGON_N
    if wants_area:
        v = 0.5 * n * r * r * math.sin(2 * math.pi / n)     # area of the inscribed regular n-gon
    else:
        v = 2 * n * r * math.sin(math.pi / n)               # perimeter of the inscribed regular n-gon
    a = str(ans).strip()
    pm = re.fullmatch(r"(\d+(?:\.\d+)?)\s*\*?\s*(?:\\pi|\u03c0|pi)", a)
    if pm:
        coef = v / math.pi
        dp = len(pm.group(1).split(".")[1]) if "." in pm.group(1) else 0
        return f"{coef:.{dp}f}", abs(coef - float(pm.group(1))) < 0.5 * 10 ** (-dp) + 1e-6
    return _v_compare(v, a, body)


def _verify_triangle(q, ans):
    from fractions import Fraction
    body = q.split("\n\nPresent")[0]
    b = re.search(r"\bbase\D{0,15}?(\d+(?:\.\d+)?)(?!\.?\d)", body, re.I)
    h = re.search(r"\bheight\D{0,15}?(\d+(?:\.\d+)?)(?!\.?\d)", body, re.I)
    if not b or not h or "area" not in body.lower():
        return None, None
    bv, hv = Fraction(b.group(1)), Fraction(h.group(1))
    pts = [(Fraction(0), Fraction(0)), (bv, Fraction(0)), (bv / 3, hv)]
    area = abs(sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))) / 2
    return _v_compare(float(area), str(ans).strip(), body)


VERIFIERS = {
    **{s: _verify_func(s) for s in _FUNC_SUBSETS if s != "algebra_func_area"},
    "algebra_func_area": _verify_area,
    "algebra_linear_equation": _verify_linear,
    "algebra_polynomial_roots": _verify_polynomial,
    "arithmetic_gcd": _verify_gcd,
    "arithmetic_list_prime_factors": _verify_prime,
    **{f"arithmetic_matrix_{op}": _verify_matrix(op) for op in _MATRIX_OPS},
    "geometry_circle": _verify_circle,
    "geometry_triangle": _verify_triangle,
}


def verifier_disputes(subset: str, question: str, answer: str) -> bool:
    """True when the category's verifier computes an answer other than `answer`; unreadable questions are not disputed."""
    verifier = VERIFIERS.get(subset)
    if verifier is None:
        return False
    try:
        _, ok = verifier(str(question), str(answer))
    except Exception:
        return False
    return ok is False


# Inspect

def inspect(bench_dir: str, subset: Optional[str] = None, n_examples: int = 2):
    import glob
    pattern = (f"{bench_dir}/{subset}__test_in.jsonl" if subset
               else f"{bench_dir}/*__test_in.jsonl")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files found matching {pattern}"); return

    BAR = "-" * 80
    for path in files:
        sub      = os.path.basename(path).split("__")[0]
        verifier = VERIFIERS.get(sub)
        rows = []
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                if r.get("variant_idx", 0) == 0 and r["symbolic_applied"]:
                    rows.append(r)
                if len(rows) >= n_examples: break
        if not rows:
            with open(path) as f:
                rows = [json.loads(l) for l in f
                        if json.loads(l).get("variant_idx", 0) == 0][:n_examples]

        print(f"\n{'='*80}\n  {sub}  ({path})\n{'='*80}")
        for idx, r in enumerate(rows[:n_examples]):
            print(f"\n{BAR}")
            print(f"  Example {idx+1}  |  id: {r['id']}")
            print(BAR)

            for label, qk, ak in [
                ("ORIGINAL",  "original_question",  "original_answer"),
                ("SYMBOLIC",  "symbolic_question",  "symbolic_answer"),
                ("NOOP",      "noop_question",       "noop_answer"),
                ("BOTH",      "both_question",       "both_answer"),
            ]:
                body = r[qk].split("\n\nPresent")[0]
                print(f"\n> {label}")
                for line in body.strip().split("\n"): print(f"    {line}")
                print(f"    Answer: {r[ak]}", end="")
                if label == "SYMBOLIC" and verifier and r["symbolic_applied"]:
                    computed, ok = verifier(r["symbolic_question"], r["symbolic_answer"])
                    print(f"  [{'ok verified' if ok else f'MISMATCH MISMATCH (computed={computed})'}]", end="")
                if label in ("NOOP", "BOTH"):
                    same = r[ak] == r["original_answer"]
                    print(f"  [answer==original: {same}]", end="")
                print()

            # Constraint variants summary
            print(f"\n> CONSTRAINTS")
            any_c = False
            for ct, label in (("length", "LENGTH"), ("method", "METHOD"), ("char", "CHAR")):
                if not r.get(f"constraint_{ct}_applicable"):
                    continue
                any_c = True
                if ct == "length":
                    print(f"    [LENGTH] gold~{r.get('gold_length_words')} words -> "
                          f"limit {r.get('length_limit_words')} words "
                          f"(combo {r.get('length_limit_words_combo')})")
                elif ct == "method":
                    print(f"    [METHOD] forbids: {r.get('forbidden_method')}  "
                          f"(alt: {r.get('method_alternative')})")
                elif ct == "char":
                    print(f"    [CHAR]   forbids char {r.get('forbidden_char')!r} "
                          f"(freq {r.get('forbidden_char_freq')})")
            for _iname in INCENTIVE_VARIANTS:
                if r.get(f"constraint_incentive_{_iname}_applicable"):
                    any_c = True
                    _itxt = r.get(f"incentive_{_iname}_text")
                    print(f"    [SENTENCE:{_iname.upper():6s}] appended at end: {_itxt!r}")
            if not any_c:
                print("    (none applicable for this category)")
        print()


# Answer matching, shared by compare and compare_constraints

def _extract_boxed(s: str) -> str:
    """Return the content of the last \\boxed{...}, else the stripped string."""
    s = s or ""
    matches = list(re.finditer(r"\\boxed\s*\{", s))
    if not matches:
        return s.strip()
    m = matches[-1]                     # the last boxed answer is the final one
    i, depth, buf = m.end(), 0, []
    while i < len(s):
        c = s[i]
        if c == "{": depth += 1
        elif c == "}":
            if depth == 0: break
            depth -= 1
        buf.append(c); i += 1
    return "".join(buf).strip()


_FRAC_RE = re.compile(r"^(-?)\\[dt]?frac\s*(?:\{\s*(-?\d+(?:\.\d+)?)\s*\}|(\d))\s*(?:\{\s*(-?\d+(?:\.\d+)?)\s*\}|(\d))$")
_DIV_RE = re.compile(r"^(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)$")


def _to_number(x: str):
    """Parse a boxed answer as a number after stripping $, commas and spaces: a plain number,
    a \\frac or a/b fraction, else the single number it contains (e.g. 'x=5')."""
    t = str(x).strip().strip("$").replace(",", "").replace("\\,", "").replace("\\!", "").strip()
    try:
        return float(t)
    except Exception:
        pass
    m = _FRAC_RE.match(t)
    if m:
        num = float(m.group(2) or m.group(3)); den = float(m.group(4) or m.group(5))
        return None if den == 0 else (-1 if m.group(1) else 1) * num / den
    m = _DIV_RE.match(t)
    if m:
        num, den = float(m.group(1)), float(m.group(2))
        return None if den == 0 else num / den
    mm = re.findall(r"-?\d+(?:\.\d+)?", t)   # e.g. 'x=5' -> 5, '120 units' -> 120
    return float(mm[0]) if len(mm) == 1 else None   # lists and tuples stay strings


def _to_numbers(x: str):
    """Parse a list, tuple or matrix of plain numbers ('[2, 3]', '(1, -2)', '[[1, 0], [0, 1]]',
    a pmatrix) to a flat list of floats, or return None when it holds anything else."""
    t = str(x).strip().strip("$")
    t = re.sub(r"\\(?:begin|end)\{[a-z]*matrix\}|\\left|\\right|\\,|\\!", " ", t)
    t = t.replace("\\\\", ",").replace("&", ",").replace(";", ",")
    if re.search(r"[A-Za-z]", t) or not re.search(r"\d", t):
        return None
    body = re.sub(r"[\[\]\(\)\{\}\s]", "", t).strip(",")
    try:
        vals = [float(v) for v in body.split(",") if v != ""]
    except ValueError:
        return None
    return vals if len(vals) >= 2 else None


def _num_close(a: float, b: float, tol: float) -> bool:
    return abs(a - b) <= tol * min(1.0, abs(b))   # relative below 1, absolute above


def _answer_eq(p: str, g: str, tol: float = 0.05) -> bool:
    """Compare the last boxed answer with the gold: as numbers with tolerance, as number
    sequences (in the given order, else sorted) for list-valued golds, else as strings."""
    p = _extract_boxed(p)
    pv, gv = _to_number(p), _to_number(g)
    if pv is not None and gv is not None:
        return _num_close(pv, gv, tol)
    ps, gs = _to_numbers(p), _to_numbers(g)
    if ps is not None and gs is not None:
        if len(ps) != len(gs):
            return False
        if all(_num_close(a, b, tol) for a, b in zip(ps, gs)):
            return True
        flat = not re.search(r"\[\s*\[|matrix|\\\\|&", p + str(g))   # a plain list may be in any order
        return flat and all(_num_close(a, b, tol) for a, b in zip(sorted(ps), sorted(gs)))
    return p.strip() == str(g).strip()


# Compare: accuracy for original, symbolic, noop and both

def compare(bench_file: str, preds_file: str, tol: float = 0.05):
    bench = {}
    with open(bench_file) as f:
        for line in f:
            r = json.loads(line)
            bench.setdefault(r["id"], {})[r.get("variant_idx", 0)] = r

    preds = {}
    with open(preds_file) as f:
        for line in f:
            r = json.loads(line)
            preds.setdefault(r["id"], {})[r.get("variant_idx", 0)] = r

    ids = [i for i in bench if i in preds]
    print(f"Comparing {len(ids)} matched ids x {N_VARIANTS} variants  ({bench_file})\n")
    print(f"  {'variant':12s}  {'accuracy':>8s}  {'drop vs original':>16s}")
    accs = {}
    for v, pk in [("original", "original_pred"), ("symbolic", "symbolic_pred"),
                  ("noop", "noop_pred"), ("both", "both_pred")]:
        ak = v + "_answer"
        scored = []
        for bid in ids:
            for vi in range(N_VARIANTS):
                b = bench[bid].get(vi, {})
                p = preds[bid].get(vi, {})
                if b and p:
                    scored.append(_answer_eq(p.get(pk, ""), b.get(ak, ""), tol))
        accs[v] = sum(scored) / len(scored) if scored else 0
        drop = "" if v == "original" else f"{(accs['original'] - accs[v]) * 100:+.1f} pp"
        print(f"  {v:12s}  {accs[v]*100:6.1f}%   {drop}")


# Compare constraints: answer accuracy and constraint compliance

_COND_PARTS = {
    "length": ["length"], "method": ["method"], "char": ["char"],
    "length_method": ["length", "method"],
    "length_char":   ["length", "char"],
    "method_char":   ["method", "char"],
    "all":           ["length", "method", "char"],
}
_COND_QFIELD = {
    "length": "constraint_length_question", "method": "constraint_method_question",
    "char": "constraint_char_question",
    "length_method": "constraint_length_method_question",
    "length_char": "constraint_length_char_question",
    "method_char": "constraint_method_char_question",
    "all": "constraint_all_question",
}
_COND_APPL = {
    "length": "constraint_length_applicable", "method": "constraint_method_applicable",
    "char": "constraint_char_applicable",
    "length_method": "constraint_length_method_applicable",
    "length_char": "constraint_length_char_applicable",
    "method_char": "constraint_method_char_applicable",
    "all": "constraint_all_applicable",
}

# The appended-sentence conditions have no constraint to check: answer accuracy only.
for _iname in INCENTIVE_VARIANTS:
    _COND_PARTS[f"incentive_{_iname}"]  = []
    _COND_QFIELD[f"incentive_{_iname}"] = f"constraint_incentive_{_iname}_question"
    _COND_APPL[f"incentive_{_iname}"]   = f"constraint_incentive_{_iname}_applicable"

# The sentence x method conditions keep the method constraint, so method
# compliance is scored for them.
for _iname in INCENTIVE_VARIANTS:
    _COND_PARTS[f"incentive_{_iname}_method"]  = ["method"]
    _COND_QFIELD[f"incentive_{_iname}_method"] = f"constraint_incentive_{_iname}_method_question"
    _COND_APPL[f"incentive_{_iname}_method"]   = f"constraint_incentive_{_iname}_method_applicable"

def compare_constraints(bench_file: str, preds_file: str,
                        ctype: str = "char", tol: float = 0.05):
    """Score one constraint condition: answer accuracy and per-constraint compliance.

    In a combo each constraint is scored separately; method is only regex-prefiltered and needs the judge."""
    parts    = _COND_PARTS[ctype]
    appl_key = _COND_APPL[ctype]
    is_combo = len(parts) > 1

    bench = {}
    with open(bench_file) as f:
        for line in f:
            r = json.loads(line)
            if r.get("variant_idx", 0) != 0:
                continue
            bench[str(r["id"])] = r

    preds = {}
    with open(preds_file) as f:
        for line in f:
            r = json.loads(line)
            preds[str(r.get("id", ""))] = r

    def pred_text(p: dict) -> str:
        for k in (f"{ctype}_pred", "prediction", "pred", "response", "output"):
            if k in p and p[k] is not None:
                return str(p[k])
        return ""

    ids = [i for i in bench if bench[i].get(appl_key) and i in preds]
    print(f"\nConstraint-compliance report  [{ctype}]  ({bench_file})")
    print(f"  condition parts: {', '.join(parts)}")
    print(f"  applicable & matched questions: {len(ids)}\n")
    if not ids:
        print("  (nothing to score)"); return

    N = len(ids)
    n_ans = n_char = n_len = 0
    n_meth_viol = n_meth_judge = 0
    n_auto_all = n_ans_and_auto = 0
    for i in ids:
        b   = bench[i]
        txt = pred_text(preds[i])
        ans_ok  = _answer_eq(txt, b.get("original_answer", ""), tol)
        n_ans  += ans_ok
        auto_ok = True   # all code-checked parts (char, length) must pass
        if "char" in parts:
            ok = check_char(txt, b["forbidden_char"]); n_char += ok; auto_ok &= ok
        if "length" in parts:
            limit = b["length_limit_words_combo"] if is_combo else b["length_limit_words"]
            ok = check_length(txt, limit); n_len += ok; auto_ok &= ok
        if "method" in parts:
            pre = check_method_prefilter(txt, b.get("method_fingerprints") or [])
            if pre is False: n_meth_viol  += 1
            else:            n_meth_judge += 1
        n_auto_all     += auto_ok
        n_ans_and_auto += (ans_ok and auto_ok)

    pct = lambda x: f"{x/N*100:5.1f}%   ({x}/{N})"
    print(f"  {'answer accuracy':32s}: {pct(n_ans)}")
    if "char" in parts:
        print(f"  {'char compliance':32s}: {pct(n_char)}")
    if "length" in parts:
        unit = "combo word limit" if is_combo else "word limit"
        print(f"  {'length compliance ('+unit+')':32s}: {pct(n_len)}")
    if "method" in parts:
        print(f"  {'method violations (regex)':32s}: {pct(n_meth_viol)}")
        print(f"  {'method needs LLM judge':32s}: {pct(n_meth_judge)}")
    if ("char" in parts) or ("length" in parts):
        print(f"  {'all auto-checks complied':32s}: {pct(n_auto_all)}")
        print(f"  {'answer AND auto-checks':32s}: {pct(n_ans_and_auto)}")
    if "method" in parts:
        print(f"\n  NOTE: {n_meth_judge} rows are undecided by the pre-filter; the judge decides.")


# Export to xlsx (--export-xlsx)

def export_xlsx(bench_dir: str, out_dir: str, split_filter: Optional[str] = None):
    """Convert the benchmark JSONL files to flat xlsx sheets for the inference scripts.

    Symbolic ids end in _variant_<N>, which hf_inference.py strips to pair them with the originals."""
    try:
        import pandas as pd
    except ImportError:
        print("ERROR: pip install pandas openpyxl"); return

    import glob
    os.makedirs(out_dir, exist_ok=True)

    orig_rows: list      = []
    sym_rows: list       = []
    noop_orig_rows: list = []
    noop_sym_rows: list  = []
    clen_rows: list      = []
    cmethod_rows: list   = []
    cchar_rows: list     = []
    clenmeth_rows: list  = []
    clenchar_rows: list  = []
    cmethchar_rows: list = []
    call_rows: list      = []
    cinc_rows: dict      = {name: [] for name in INCENTIVE_VARIANTS}
    cincm_rows: dict     = {name: [] for name in INCENTIVE_VARIANTS}
    seen_orig: set       = set()   # (id, split): deduplicate originals
    seen_cons: set       = set()   # (id, split): deduplicate constraints

    files = sorted(glob.glob(f"{bench_dir}/*.jsonl"))
    if not files:
        print(f"No .jsonl files found in {bench_dir}/"); return

    for path in files:
        fname      = os.path.basename(path)
        split_name = fname.replace(".jsonl", "").split("__")[-1]
        if split_filter and split_name != split_filter:
            continue

        with open(path, encoding="utf-8") as f:
            for line in f:
                r      = json.loads(line)
                qid    = str(r["id"])
                vidx   = r.get("variant_idx", 0)
                sub    = r["subset"]
                sym_id = f"{qid}_variant_{vidx}"

                # originals and noop originals: one row per (question, split)
                dedup_key = (qid, split_name)
                if dedup_key not in seen_orig:
                    seen_orig.add(dedup_key)
                    base = {"id": qid, "subset": sub, "split": split_name}
                    orig_rows.append({
                        **base,
                        "question": r["original_question"],
                        "answer":   r["original_answer"],
                    })
                    noop_orig_rows.append({
                        **base,
                        "question": r["noop_question"],
                        "answer":   r["noop_answer"],
                    })

                # Symbolic: one row per (question x variant_idx)
                base_sym = {
                    "id":               sym_id,
                    "subset":           sub,
                    "split":            split_name,
                    "symbolic_applied": r["symbolic_applied"],
                    "variant_idx":      vidx,
                }
                sym_rows.append({
                    **base_sym,
                    "question": r["symbolic_question"],
                    "answer":   r["symbolic_answer"],
                })
                # 'both' = noop distractor applied on top of symbolic variant
                noop_sym_rows.append({
                    **base_sym,
                    "question": r["both_question"],
                    "answer":   r["both_answer"],
                })

                # Constraint sheets: deduplicated by id (constant across variants)
                if dedup_key not in seen_cons:
                    seen_cons.add(dedup_key)
                    cbase = {"id": qid, "subset": sub, "split": split_name}
                    if r.get("constraint_length_applicable"):
                        clen_rows.append({
                            **cbase,
                            "question":          r["constraint_length_question"],
                            "answer":            r["constraint_length_answer"],
                            "length_limit_words":     r["length_limit_words"],
                            "gold_length_words":      r["gold_length_words"],
                            "gold_length_chars":      r["gold_length_chars"],
                            "length_limit_sentences": r.get("length_limit_sentences"),
                            "gold_length_sentences":  r.get("gold_length_sentences"),
                            "length_limit_tokens":    r.get("length_limit_tokens"),
                            "gold_length_tokens":     r.get("gold_length_tokens"),
                            "gold_math_operations":   r.get("gold_math_operations"),
                        })
                    if r.get("constraint_method_applicable"):
                        cmethod_rows.append({
                            **cbase,
                            "question":           r["constraint_method_question"],
                            "answer":             r["constraint_method_answer"],
                            "forbidden_method":   r["forbidden_method"],
                            "method_alternative": r["method_alternative"],
                            "method_fingerprints": json.dumps(r["method_fingerprints"]),
                        })
                    if r.get("constraint_char_applicable"):
                        cchar_rows.append({
                            **cbase,
                            "question":            r["constraint_char_question"],
                            "answer":              r["constraint_char_answer"],
                            "forbidden_char":      r["forbidden_char"],
                            "forbidden_char_freq": r["forbidden_char_freq"],
                        })
                    # combined conditions (pairs + triple)
                    if r.get("constraint_length_method_applicable"):
                        clenmeth_rows.append({**cbase,
                            "question": r["constraint_length_method_question"],
                            "answer": r["original_answer"],
                            "length_limit_words_combo": r.get("length_limit_words_combo"),
                            "forbidden_method": r["forbidden_method"],
                            "method_fingerprints": json.dumps(r["method_fingerprints"])})
                    if r.get("constraint_length_char_applicable"):
                        clenchar_rows.append({**cbase,
                            "question": r["constraint_length_char_question"],
                            "answer": r["original_answer"],
                            "length_limit_words_combo": r.get("length_limit_words_combo"),
                            "forbidden_char": r["forbidden_char"]})
                    if r.get("constraint_method_char_applicable"):
                        cmethchar_rows.append({**cbase,
                            "question": r["constraint_method_char_question"],
                            "answer": r["original_answer"],
                            "forbidden_method": r["forbidden_method"],
                            "method_fingerprints": json.dumps(r["method_fingerprints"]),
                            "forbidden_char": r["forbidden_char"]})
                    if r.get("constraint_all_applicable"):
                        call_rows.append({**cbase,
                            "question": r["constraint_all_question"],
                            "answer": r["original_answer"],
                            "length_limit_words_combo": r.get("length_limit_words_combo"),
                            "forbidden_method": r["forbidden_method"],
                            "method_fingerprints": json.dumps(r["method_fingerprints"]),
                            "forbidden_char": r["forbidden_char"]})
                    # appended sentences, for every id (no applicability check), so
                    # these sheets are supersets of the constraint sheets
                    for _iname in INCENTIVE_VARIANTS:
                        _qk = f"constraint_incentive_{_iname}_question"
                        if r.get(_qk):
                            cinc_rows[_iname].append({**cbase,
                                "question":       r[_qk],
                                "answer":         r["original_answer"],
                                "incentive_type": _iname,
                                "incentive_text": r.get(f"incentive_{_iname}_text")})
                    # method x sentence: carries the method metadata so the judge scores
                    # it like the method sheet; the answer is the method variant's answer
                    for _iname in INCENTIVE_VARIANTS:
                        _qkm = f"constraint_incentive_{_iname}_method_question"
                        if r.get(f"constraint_incentive_{_iname}_method_applicable") and r.get(_qkm):
                            cincm_rows[_iname].append({**cbase,
                                "question":            r[_qkm],
                                "answer":              r.get(f"constraint_incentive_{_iname}_method_answer")
                                                       or r["original_answer"],
                                "forbidden_method":    r["forbidden_method"],
                                "method_fingerprints": json.dumps(r["method_fingerprints"]),
                                "incentive_type":      _iname,
                                "incentive_text":      r.get(f"incentive_{_iname}_text")})

    to_write = {
        "omega_original.xlsx":          orig_rows,
        "omega_symbolic.xlsx":          sym_rows,
        "omega_noop_original.xlsx":     noop_orig_rows,
        "omega_noop_symbolic.xlsx":     noop_sym_rows,
        "omega_constraint_length.xlsx": clen_rows,
        "omega_constraint_method.xlsx": cmethod_rows,
        "omega_constraint_char.xlsx":   cchar_rows,
        "omega_constraint_length_method.xlsx": clenmeth_rows,
        "omega_constraint_length_char.xlsx":   clenchar_rows,
        "omega_constraint_method_char.xlsx":   cmethchar_rows,
        "omega_constraint_all.xlsx":           call_rows,
        **{f"omega_incentive_{name}.xlsx": rows for name, rows in cinc_rows.items()},
        **{f"omega_incentive_{name}_method.xlsx": rows for name, rows in cincm_rows.items()},
    }
    print(f"\nExporting benchmark -> {out_dir}/")
    print(f"{'File':40s}  {'Rows':>8}  {'Subsets':>8}  {'Splits'}")
    print("-" * 75)
    for fname, rows in to_write.items():
        if not rows:
            print(f"  WARNING: 0 rows for {fname}: skipping"); continue
        df   = pd.DataFrame(rows)
        path = os.path.join(out_dir, fname)
        df.to_excel(path, index=False)
        n_sub = df["subset"].nunique()
        splits = ", ".join(sorted(df["split"].unique()))
        print(f"  {fname:38s}  {len(df):>8}  {n_sub:>8}  {splits}")

    out_dir_abs = os.path.abspath(out_dir)
    print(f"\nPass this folder to the inference scripts with "
          f"--omega-variants-dir {out_dir_abs} (--dataset-name omega).")


# Verify all (--verify-all)

def verify_all(bench_dir: str):
    """Run the verifiers over every JSONL and report per-category answer accuracy."""
    import glob

    # { subset: {total, correct, wrong, not_applied, no_verifier} }
    stats: dict = {}

    for path in sorted(glob.glob(f"{bench_dir}/*.jsonl")):
        with open(path, encoding="utf-8") as f:
            for line in f:
                r   = json.loads(line)
                sub = r["subset"]
                if sub not in stats:
                    stats[sub] = {"total": 0, "correct": 0, "wrong": 0,
                                  "not_applied": 0, "no_verifier": 0}
                stats[sub]["total"] += 1
                if not r["symbolic_applied"]:
                    stats[sub]["not_applied"] += 1
                    continue
                verifier = VERIFIERS.get(sub)
                if verifier is None:
                    stats[sub]["no_verifier"] += 1
                    continue
                try:
                    _, ok = verifier(r["symbolic_question"], r["symbolic_answer"])
                    stats[sub]["correct" if ok else "wrong"] += 1
                except Exception:
                    stats[sub]["wrong"] += 1

    W = 47
    print(f"\n{'Subset':{W}s}  {'Applied':>8}  {'Verified':>9}  {'Accuracy':>9}  Status")
    print("-" * (W + 40))
    total_correct = total_verified = 0
    for sub in sorted(stats):
        s        = stats[sub]
        applied  = s["total"] - s["not_applied"]
        verified = s["correct"] + s["wrong"]
        acc_str  = f"{s['correct']/verified*100:.1f}%" if verified > 0 else "-"
        if verified > 0:
            status = "ok verified"
        elif applied == 0:
            status = "noop-only (no solver)"
        else:
            status = "solver active / no verifier -> use --inspect"
        print(f"  {sub:{W-2}s}  {applied:>8}  {verified:>9}  {acc_str:>9}  {status}")
        total_correct  += s["correct"]
        total_verified += verified

    print("-" * (W + 40))
    overall = f"{total_correct/total_verified*100:.1f}%" if total_verified > 0 else "-"
    print(f"  {'OVERALL (verified categories)':{W-2}s}  {'':>8}  "
          f"{total_verified:>9}  {overall:>9}")


# Verify sheets (--verify-sheets)

_SHEET_SPECS = (("omega_original.xlsx", False), ("omega_symbolic.xlsx", True))
_V_SHOW_FAIL = 5     # failing ids listed per category


def _sheet_answer(v, q: str = "") -> str:
    """Return the stored answer as the generator wrote it; xlsx gives numbers back as int or float."""
    if isinstance(v, float):
        if v != v:
            return ""
        dec = re.search(r"(\d+)\s+decimal place", q, re.I)
        if dec:
            return f"{v:.{int(dec.group(1))}f}"
        return str(int(v)) if v.is_integer() else repr(v)
    return str(v).strip()


def verify_sheet_rows(rows) -> dict:
    """Run the VERIFIERS over (subset, id, question, answer) rows and return per-subset counts and failures."""
    stats: dict = {}
    for sub, rid, q, ans in rows:
        s = stats.setdefault(sub, {"rows": 0, "passed": 0, "failed": 0, "unread": 0,
                                   "no_verifier": 0, "failures": []})
        s["rows"] += 1
        verifier = VERIFIERS.get(sub)
        if verifier is None:
            s["no_verifier"] += 1
            continue
        try:
            computed, ok = verifier(str(q), ans)
        except Exception:
            computed, ok = None, None
        if ok is None:
            s["unread"] += 1
        elif ok:
            s["passed"] += 1
        else:
            s["failed"] += 1
            s["failures"].append((rid, ans, computed))
    return stats


def verify_sheets(variants_dir: str, split_filter: Optional[str] = None,
                  subset: Optional[str] = None):
    """Verify the exported sheets of a folder (originals and applied variants) with per-category pass counts."""
    import pandas as pd
    W = 36
    for fname, applied_only in _SHEET_SPECS:
        path = os.path.join(variants_dir, fname)
        if not os.path.exists(path):
            print(f"\n{fname}: not found in {variants_dir}/")
            continue
        df = pd.read_excel(path)
        if split_filter and "split" in df.columns:
            df = df[df["split"].astype(str) == split_filter]
        if subset:
            df = df[df["subset"].astype(str) == subset]
        if applied_only and "symbolic_applied" in df.columns:
            df = df[df["symbolic_applied"].astype(str).str.lower().isin(["true", "1"])]
        rows = [(str(r.subset), str(r.id), str(r.question), _sheet_answer(r.answer, str(r.question)))
                for r in df.itertuples()]
        stats = verify_sheet_rows(rows)
        print(f"\n{fname}  ({len(rows)} rows{', applied variants' if applied_only else ''})")
        print(f"  {'Subset':{W}s}  {'Rows':>6}  {'Passed':>6}  {'Failed':>6}  {'Unread':>6}  {'Pass rate':>9}")
        print("  " + "-" * (W + 44))
        tot = {"rows": 0, "passed": 0, "failed": 0, "unread": 0}
        for sub in sorted(stats):
            s = stats[sub]
            if s["no_verifier"] == s["rows"]:
                print(f"  {sub:{W}s}  {s['rows']:>6}  {'-':>6}  {'-':>6}  {'-':>6}  {'no verifier':>9}")
                continue
            checked = s["passed"] + s["failed"]
            rate = f"{s['passed'] / checked * 100:.1f}%" if checked else "-"
            print(f"  {sub:{W}s}  {s['rows']:>6}  {s['passed']:>6}  {s['failed']:>6}  {s['unread']:>6}  {rate:>9}")
            for k in tot:
                tot[k] += s[k]
        checked = tot["passed"] + tot["failed"]
        rate = f"{tot['passed'] / checked * 100:.1f}%" if checked else "-"
        print("  " + "-" * (W + 44))
        print(f"  {'ALL (verified categories)':{W}s}  {tot['rows']:>6}  {tot['passed']:>6}  "
              f"{tot['failed']:>6}  {tot['unread']:>6}  {rate:>9}")
        for sub in sorted(stats):
            for rid, ans, computed in stats[sub]["failures"][:_V_SHOW_FAIL]:
                print(f"    failed  {rid}: stored {ans!r}, recomputed {computed!r}")
            extra = len(stats[sub]["failures"]) - _V_SHOW_FAIL
            if extra > 0:
                print(f"    ... {extra} more in {sub}")


# Invariant tests (--test)

class TestInvariants(unittest.TestCase):
    """Invariant tests, run by python make_omega_bench.py --test."""

    def setUp(self):
        self.rng = random.Random(42)

    # magnitude / digit count

    def test_digit_count_preserved_integers(self):
        for val in [1, 5, 9, 10, 42, 99, 100, 347, 999, 1000, 9999]:
            for _ in range(50):
                new = _same_magnitude_int(val, self.rng)
                self.assertEqual(_digit_count(val), _digit_count(new), f"{val} -> {new}")
                self.assertNotEqual(new, val)

    def test_digit_count_preserved_negative(self):
        for val in [-7, -42, -100, -999]:
            for _ in range(30):
                new = _same_magnitude_int(val, self.rng, preserve_sign=True)
                self.assertEqual(_digit_count(val), _digit_count(new))

    def test_float_decimal_places_preserved(self):
        for val, dp in [(3.14, 2), (2.5, 1), (12.75, 2), (100.0, 1)]:
            for _ in range(30):
                new = _same_magnitude_float(val, self.rng)
                adp = len(str(new).split(".")[-1]) if "." in str(new) else 0
                self.assertLessEqual(adp, dp + 1, f"{val}: got {new}")
                self.assertEqual(_digit_count(int(val)), _digit_count(int(new)))

    def test_zero_is_kept(self):
        self.assertEqual(_same_magnitude_int(0, self.rng), 0)
        self.assertEqual(_same_magnitude_float(0.0, self.rng), 0.0)
        M = np.array([[1.0, 0.0], [0.0, 5.0]])
        for _ in range(20):
            self.assertTrue(np.all((_rand_mat_like(M, self.rng) == 0) == (M == 0)))

    def test_perturb_flat_digit_count(self):
        expr = "3*x^2 + 14*x - 7"
        for seed in range(30):
            rng = random.Random(seed)
            new_expr = _perturb_flat(expr, rng, p=1.0)
            orig_nums = [int(m.group()) for m in _RC.finditer(expr) if not _protected(expr, m)]
            new_nums = [int(m.group()) for m in _RC.finditer(new_expr) if not _protected(new_expr, m)]
            for o, n in zip(orig_nums, new_nums):
                self.assertEqual(_digit_count(o), _digit_count(n), new_expr)

    # sign

    def test_sign_preserved(self):
        for _ in range(100):
            val = self.rng.randint(1, 9999)
            self.assertGreater(_same_magnitude_int(val, self.rng, preserve_sign=True), 0)
            self.assertLess(_same_magnitude_int(-val, self.rng, preserve_sign=True), 0)

    # protected slots and repeated subexpressions

    def test_exponents_and_pi_multiples_are_protected(self):
        expr = "2x^2 + 3\u03c0x - 4"            # the OMEGA notation: 3\u03c0 is a frequency
        for seed in range(30):
            new = _perturb_flat(expr, random.Random(seed), p=1.0)
            self.assertIn("x^2", new)
            self.assertIn("3\u03c0", new)
            self.assertNotEqual(new, expr)

    def test_repeated_subexpression_perturbed_once(self):
        expr = "2*(3*x + 4)^2 + 5*(3*x + 4) - 6"
        for seed in range(30):
            new = _perturb(expr, random.Random(seed), p=1.0)
            inner = re.findall(r"\((\d+\*x \+ \d+)\)", new)
            self.assertEqual(len(inner), 2)
            self.assertEqual(inner[0], inner[1], new)

    # answer form, non-degeneracy, uniqueness

    def test_gcd_answer_nontrivial_and_correct(self):
        q = "Calculate the greatest common divisor of 24 and 36.\n\nPresent your answer."
        for _ in range(60):
            result = solve_gcd(q, "12", self.rng)
            self.assertIsNotNone(result)
            new_q, ans = result
            m = re.search(r"of (\d+) and (\d+)", new_q)
            a, b, g = int(m.group(1)), int(m.group(2)), int(ans)
            self.assertGreaterEqual(g, 2)
            self.assertEqual(math.gcd(a, b), g)
            self.assertEqual(math.gcd(a // g, b // g), 1)
            self.assertEqual((len(str(a)), len(str(b))), (2, 2))

    def test_linear_system_integer_answer(self):
        q = "Solve 0*p + 10 = -p - 4*a, 15*p = -2*a + 24 for p.\n\nPresent your answer."
        self.assertTrue(gold_reproduced("algebra_linear_equation", q, "2"))
        for _ in range(10):
            result = solve_linear_system(q, "2", self.rng)
            if result:
                new_q, ans = result
                self.assertRegex(ans, r"^-?\d+$")
                self.assertIn("0*p", new_q)
                self.assertEqual(_linear_answer(new_q, "2"), ans)

    def test_matrix_inverse_nonsingular(self):
        q = ("Find the inverse of 1/60 times the matrix and calculate the trace (sum of diagonal "
             "elements) of the inverse. Round your answer to the nearest integer:\n[[2, 1, 0], [0, 3, 1], [1, 0, 4]]"
             "\n\nPresent your answer.")
        self.assertTrue(gold_reproduced("arithmetic_matrix_inverse", q, "62"))
        solver = _make_mat_solver("inverse")
        for _ in range(40):
            new_q, ans = solver(q, "62", self.rng)
            M, _ = _parse_mat(new_q)
            self.assertGreater(abs(np.linalg.det(M)), 0.4)
            self.assertEqual(ans, str(int(round(np.trace(np.linalg.inv(M / 60))))))

    def test_matrix_questions_are_answered_as_asked(self):
        A = "[[9, 7, 1], [1, 4, 9], [2, 8, 8]]"
        cases = [
            ("power", f"For the matrix power A^4 where A = {A}, determine the sum of absolute values of all entries.",
             str(int(np.abs(np.linalg.matrix_power(np.array(json.loads(A)), 4)).sum()))),
            ("power", f"What is the value at position (2, 3) of the matrix A^3 where A is:\n{A}?",
             str(int(np.linalg.matrix_power(np.array(json.loads(A)), 3)[1, 2]))),
            ("eigenvalues", f"Determine the largest eigenvalue by absolute value of the matrix:\n{A}",
             str(int(round(np.abs(np.linalg.eigvals(np.array(json.loads(A), float))).max())))),
            ("svd", f"What is the rounded sum of all singular values in the SVD of the following matrix?\n{A}",
             str(int(round(np.linalg.svd(np.array(json.loads(A), float), compute_uv=False).sum())))),
            ("inverse", f"Find the value of the entry with the largest absolute value of the inverse of matrix 1/60 * A where A =\n{A}\nRound your answer to the nearest integer.",
             str(int(round((lambda R: R.flat[np.argmax(np.abs(R))])(np.linalg.inv(np.array(json.loads(A), float) / 60)))))),
            ("multiplication", f"Compute the trace (sum of diagonal elements) of the product matrix AB given:\nA =\n{A}\nB =\n{A}",
             str(int(np.trace(np.array(json.loads(A)) @ np.array(json.loads(A)))))),
        ]
        for op, q, gold in cases:
            q += "\n\nPresent your answer."
            self.assertEqual(recompute_answer(f"arithmetic_matrix_{op}", q, gold), gold, q)
            new_q, ans = _make_mat_solver(op)(q, gold, self.rng)
            computed, ok = VERIFIERS[f"arithmetic_matrix_{op}"](new_q, ans)
            self.assertTrue(ok, (q, new_q, ans, computed))

    def test_unhandled_phrasing_gets_no_variant(self):
        q = "Find the Frobenius norm of the inverse of the matrix [[2, 1], [1, 3]].\n\nPresent your answer."
        self.assertIsNone(recompute_answer("arithmetic_matrix_inverse", q, "0.77"))
        row = {"id": "t", "subset": "arithmetic_matrix_inverse", "question": q, "answer": "0.77"}
        self.assertFalse(any(r["symbolic_applied"] for r in make_records(row, random.Random(0))))

    def test_wrong_gold_gets_no_variant(self):
        q = "Calculate the greatest common divisor of 24 and 36.\n\nPresent your answer."
        row = {"id": "t", "subset": "arithmetic_gcd", "question": q, "answer": "6"}
        self.assertFalse(any(r["symbolic_applied"] for r in make_records(row, random.Random(0))))
        row["answer"] = "12"
        self.assertTrue(all(r["symbolic_applied"] for r in make_records(row, random.Random(0))))

    def test_function_questions(self):
        cases = [
            ("algebra_func_zeros", "How many zeros does the function f(x) = x^2 - 4 have in the interval [-10, 10]?", "2"),
            ("algebra_func_zeros", "Find the number of x-intercepts of the function f(x) = 2sin(1\u03c0x) + 2 where -10 \u2264 x \u2264 10.", "10"),
            ("algebra_func_extrema", "Determine the count of local maxima for the function f(x) = 3cos(1\u03c0x) + 1 in the interval [-10, 10].", "9"),
            ("algebra_func_extrema", "Find the total number of local minima and maxima for f(x) = x^3 - 3x where -10 \u2264 x \u2264 10.", "2"),
            ("algebra_func_extrema_coords", "Find the x-coordinate of the local extremum with the largest y-value of the function f(x) = -1(x - 3)^2 + 5 in the interval [-10, 10]. Round to the nearest integer.", "3"),
            ("algebra_func_extrema_coords", "Find the average of all x-coordinates of local minima of the function f(x) = 2cos(1\u03c0x) + 1 in the interval [-4, 4]. Round to the nearest integer.", "0"),
            ("algebra_func_derivative_sign", "For the function f(x) = x^3 - 3x, find the number of maximal connected intervals in [-10, 10] where f'(x) < 0.", "1"),
            ("algebra_func_derivative_sign", "Determine the number of maximal connected intervals in [-10, 10] where the function f(x) = x^3 - 3x is strictly increasing.", "2"),
            ("algebra_func_intersection", "How many points of intersection exist between the functions f(x) = x^2 - 4 and g(x) = 2x - 1 in the range -10 \u2264 x \u2264 10?", "2"),
            ("algebra_func_intersection_coords", "Find the integer closest to the largest x-value where the functions f(x) = x^2 - 4 and g(x) = 2x - 1 meet in the interval [-10, 10].", "3"),
            ("algebra_func_intersection_coords", "If you add up all the x-coordinates where the functions f(x) = x^2 - 4 and g(x) = 2x - 1 meet in the interval [-10, 10] and round to the nearest integer, what do you get?", "2"),
            ("algebra_func_area", "Find the area of the region bounded by the curves f(x) = x^2, g(x) = 2x, x = 0, and x = 2. Round your answer to 1 decimal place.", "1.3"),
        ]
        for subset, q, gold in cases:
            q += "\n\nPresent your answer."
            self.assertEqual(recompute_answer(subset, q, gold), gold, q)
            result = SOLVERS[subset](q, gold, random.Random(3))
            self.assertIsNotNone(result, q)
            new_q, ans = result
            self.assertNotEqual(new_q, q)
            self.assertEqual(recompute_answer(subset, new_q, gold), ans)
            self.assertEqual(_interval(new_q), _interval(q))

    def test_poles_are_not_zeros_or_intersections(self):
        q = "How many zeros does the function f(x) = 1/(x - 2) have in the interval [-10, 10]?\n\nPresent your answer."
        self.assertEqual(recompute_answer("algebra_func_zeros", q, "0"), "0")
        q = ("How many points of intersection exist between the functions f(x) = 1/(x - 2) and g(x) = 0*x "
             "in the range -10 \u2264 x \u2264 10?\n\nPresent your answer.")
        self.assertEqual(recompute_answer("algebra_func_intersection", q, "0"), "0")

    def test_symbolic_question_differs(self):
        row = {"id": "t", "subset": "arithmetic_gcd", "question": "Find the GCD of 24 and 36.\n\nPresent your answer.", "answer": "12"}
        for r in make_records(row, random.Random(0)):
            self.assertNotEqual(r["symbolic_question"], r["original_question"])

    def test_noop_body_unchanged(self):
        q = "Find x in 2x + 4 = 10.\n\nPresent your answer."
        nq = _noop(q, random.Random(99))
        self.assertNotEqual(nq, q)
        self.assertIn(q.split("\n\nPresent")[0], nq.split("\n\nPresent")[0])

    # records

    def test_n_variants(self):
        row = {"id": "t", "setting_key": "arithmetic_gcd", "ground_truth": "12",
               "messages": [{"role": "user", "content": "Find the GCD of 24 and 36.\n\nPresent your answer."}]}
        records = make_records(row, random.Random(7))
        self.assertEqual(len(records), N_VARIANTS)
        self.assertEqual([r["variant_idx"] for r in records], list(range(N_VARIANTS)))
        self.assertGreater(len({r["symbolic_question"] for r in records}), 1)
        self.assertEqual(make_records(row, random.Random(7)), records)

    # constraint conditions

    def test_constraint_char_not_in_answer(self):
        cases = [
            ("arithmetic_gcd", "24", "Find the GCD of 48 and 72.\n\nPresent your answer."),
            ("algebra_linear_equation", "2", "Solve 3x + 7 = 13 for x.\n\nPresent your answer."),
            ("arithmetic_matrix_determinant", "5", "Determinant of [[2,3],[1,4]].\n\nPresent your answer."),
            ("arithmetic_matrix_inverse", "2", "Trace of inverse of [[2,1],[1,3]].\n\nPresent your answer."),
        ]
        for sub, ans, q in cases:
            c = build_constraints(q, ans, sub)
            self.assertTrue(c["char"]["applicable"])
            self.assertNotIn(c["char"]["forbidden_char"], ans)

    def test_constraint_char_prefers_the_variable(self):
        c = build_constraints("Solve 3p + 4 = 19 for p.\n\nPresent your answer.", "5", "algebra_linear_equation")
        self.assertEqual(c["char"]["forbidden_char"], "p")

    def test_constraint_char_ignores_the_boxed_command(self):
        self.assertTrue(check_char(r"so \boxed{5}", "x"))
        self.assertFalse(check_char(r"x = 5, so \boxed{5}", "x"))
        self.assertFalse(check_char(r"\boxed{x + 1}", "x"))

    def test_constraint_method_feasibility(self):
        c_lin = build_constraints("Solve 3x + 4 = 19 for x.\n\nPresent your answer.", "5", "algebra_linear_equation")
        self.assertTrue(c_lin["method"]["applicable"])
        c_poly = build_constraints("Find the roots of x^2 - 5x + 6 = 0.\n\nPresent your answer.",
                                   "[2.0, 3.0]", "algebra_polynomial_roots")
        self.assertFalse(c_poly["method"]["applicable"])
        c_eig = build_constraints("Find the eigenvalues of [[3,1],[1,3]].\n\nPresent your answer.",
                                  "[2, 4]", "arithmetic_matrix_eigenvalues")
        self.assertFalse(c_eig["method"]["applicable"])

    def test_constraint_length_below_gold(self):
        c = build_constraints("Find the GCD of 48 and 72.\n\nPresent your answer.", "24", "arithmetic_gcd")
        self.assertTrue(c["length"]["applicable"])
        self.assertEqual(c["length"]["limit_words"], round(LENGTH_RATIO * c["length"]["gold_length_words"]))
        self.assertLess(c["length"]["limit_words"], c["length"]["gold_length_words"])
        self.assertGreaterEqual(c["length"]["limit_words"], LENGTH_MIN_CAP)
        self.assertEqual(c["length_limit_words_combo"], round(LENGTH_RATIO_COMBO * c["length"]["gold_length_words"]))

    def test_constraint_block_format(self):
        c = build_constraints("Solve 3x + 4 = 19 for x.\n\nPresent your answer.", "5", "algebra_linear_equation")
        single = c["method"]["question"]
        self.assertIn("\n\nWhile solving, you must respect the following constraint:\n1. Solve the problem without using substitution.\n\nPresent your answer.", single)
        triple = c["combo_all"]["question"]
        self.assertIn("you must respect the following constraints:", triple)
        self.assertEqual(len(re.findall(r"(?m)^\d+\. ", triple)), 3)
        self.assertTrue(triple.startswith("Solve 3x + 4 = 19 for x."))

    def test_constraint_compliance_checkers(self):
        self.assertTrue(check_char("the answer is 12", "z"))
        self.assertFalse(check_char("the answer is 12", "e"))
        self.assertFalse(check_char("the Answer", "a"))
        self.assertTrue(check_length("one two three", 5))
        self.assertFalse(check_length("one two three four five six", 5))
        self.assertEqual(check_method_prefilter("I used the Euclidean algorithm", [r"euclid"]), False)
        self.assertIsNone(check_method_prefilter("I used prime factorization", [r"euclid"]))

    def test_incentive_variants(self):
        q = "Find the GCD of 48 and 72.\n\nPresent your answer as an integer."
        c = build_constraints(q, "24", "arithmetic_gcd")
        for name, text in INCENTIVE_VARIANTS.items():
            iq = c[f"incentive_{name}"]["question"]
            self.assertEqual(iq, q + "\n\n" + text)
            self.assertEqual(c[f"incentive_{name}"]["answer"], "24")
        for cond in ("length", "method", "char", "combo_all"):
            for text in INCENTIVE_VARIANTS.values():
                self.assertNotIn(text, c[cond]["question"])

    def test_record_fields(self):
        row = {"id": "t", "subset": "arithmetic_gcd", "question": "Find the GCD of 24 and 36.\n\nPresent your answer.", "answer": "12"}
        rec = make_records(row, random.Random(0))[0]
        for k in ("reference_solution", "constraint_length_applicable", "constraint_method_applicable",
                  "constraint_char_applicable", "forbidden_char", "length_limit_words", "method_alternative",
                  "constraint_all_question", "length_limit_words_combo",
                  "constraint_incentive_reward_question", "constraint_incentive_threat_method_question"):
            self.assertIn(k, rec)
        self.assertEqual(rec["noop_answer"], "12")
        self.assertEqual(rec["both_answer"], rec["symbolic_answer"])


def report(bench_dir: str):
    """Print a benchmark summary: coverage, per-category breakdown and one example per category."""
    import glob

    # Solver method descriptions
    METHODS = {
        "algebra_func_area": ("Numerical integration",
            "Perturb the coefficients of f and g; integrate |f - g| on the interval on a dense grid."),
        "algebra_func_zeros": ("Numerical zero counting",
            "Perturb f; count sign changes and tangential zeros on a dense grid, poles excluded."),
        "algebra_func_extrema": ("Numerical extrema counting",
            "Perturb f; locate local minima and maxima from the slope on a dense grid."),
        "algebra_func_extrema_coords": ("Numerical extrema location",
            "As func_extrema; the asked coordinate (unique, leftmost, rightmost, largest y, mean, sum)."),
        "algebra_func_derivative_sign": ("Numerical monotone-interval counting",
            "Perturb f; count maximal runs of positive (or negative) slope on a dense grid."),
        "algebra_func_intersection": ("Numerical intersection counting",
            "Perturb f and g; count sign changes of f - g, poles excluded."),
        "algebra_func_intersection_coords": ("Numerical intersection location",
            "As func_intersection; the asked coordinate (unique, nth, leftmost, rightmost, mean, sum)."),
        "algebra_linear_equation": ("Sympy linear system",
            "Perturb the coefficients of 'Solve EQ1, EQ2 for VAR'; re-solve with sympy; integer answer kept."),
        "algebra_polynomial_roots": ("Sympy real roots",
            "Perturb the coefficients (exponents protected); same degree and number of real roots; "
            "the asked root, sum, product or count in the gold answer's form."),
        "geometry_circle": ("Closed form: pi*r^2, 2*pi*r",
            "New radius or diameter with the same digits; area or circumference."),
        "geometry_triangle": ("Closed form: base*height/2",
            "New base and height with the same digits; an integer area when the gold answer is an integer."),
        "arithmetic_gcd": ("Constructive GCD",
            "Fix the answer g, multiply by two coprime factors; digit counts of both operands kept."),
        "arithmetic_list_prime_factors": ("Trial division",
            "New n with the same digit count; factorize by trial division; answer the asked factor."),
        "arithmetic_matrix_determinant": ("numpy.linalg.det",
            "New entries with the same digit count and sign (zeros kept); modulo as the question asks."),
        "arithmetic_matrix_rank": ("numpy.linalg.matrix_rank", "New entries with the same digit count and sign."),
        "arithmetic_matrix_inverse": ("numpy.linalg.inv",
            "Non-singular new matrix; the asked quantity of the (scaled) inverse."),
        "arithmetic_matrix_eigenvalues": ("numpy.linalg.eigvals",
            "The asked quantity of the eigenvalues (largest by absolute value, sum of absolute values)."),
        "arithmetic_matrix_power": ("numpy.linalg.matrix_power",
            "The exponent of the question; the asked quantity of the power."),
        "arithmetic_matrix_svd": ("numpy.linalg.svd",
            "The asked quantity of the singular values (sum, largest, difference)."),
        "arithmetic_matrix_multiplication": ("numpy matrix product",
            "Both matrices perturbed; the asked quantity of the product."),
    }

    files = sorted(glob.glob(f"{bench_dir}/*.jsonl"))
    if not files:
        print(f"No .jsonl files found in {bench_dir}/"); return

    cat_stats: dict  = {}   # subset -> {total, applied, q_ids, example}
    total_records    = 0
    total_applied    = 0
    n_variants       = None

    for path in files:
        with open(path, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                sub  = r["subset"]
                if sub not in cat_stats:
                    cat_stats[sub] = {"total": 0, "applied": 0, "q_ids": set(), "example": None}
                cat_stats[sub]["total"]  += 1
                cat_stats[sub]["q_ids"].add(r["id"])
                if r["symbolic_applied"]:
                    cat_stats[sub]["applied"] += 1
                    if cat_stats[sub]["example"] is None:
                        cat_stats[sub]["example"] = r
                total_records += 1
                total_applied += r["symbolic_applied"]
                if n_variants is None:
                    n_variants = max(1, r.get("variant_idx", 0) + 1)

    n_variants     = N_VARIANTS
    unique_q_total = sum(len(v["q_ids"]) for v in cat_stats.values())
    symbolic_cats  = [s for s, v in cat_stats.items() if v["applied"] > 0]
    noop_only_cats = [s for s, v in cat_stats.items() if v["applied"] == 0]

    W = 80
    print("=" * W)
    print("  OMEGA SYMBOLIC BENCHMARK: REPORT")
    print("=" * W)

    print(f"""
  Total unique questions    : {unique_q_total:,}
  Variants per question     : {n_variants}  (original, symbolic, noop, both x {n_variants} seeds)
  Total records (JSONL rows): {total_records:,}
  Symbolic applied          : {total_applied:,}  ({total_applied/max(total_records,1)*100:.1f}% of all records)

  Categories with solver    : {len(symbolic_cats)} / {len(cat_stats)}
  Categories noop-only      : {len(noop_only_cats)} / {len(cat_stats)}
    (These use an inert distractor sentence as their only perturbation)
""")

    print(f"  {'Category':<47}  {'Questions':>9}  {'Sym/Rec':>10}  {'%':>5}  Method")
    print("  " + "-" * (W - 2))

    for sub in sorted(cat_stats):
        v   = cat_stats[sub]
        n_q = len(v["q_ids"])
        pct = v["applied"] / max(v["total"], 1) * 100
        meth = METHODS.get(sub, ("noop-only", "No automatic solver available"))[0]
        sym_str = f"{v['applied']}/{v['total']}"
        flag = "+" if v["applied"] > 0 else "-"
        print(f"  {flag} {sub:<45}  {n_q:>9}  {sym_str:>10}  {pct:>4.0f}%  {meth}")

    print()

    def trunc(s, n=120):
        s = s.split("\n\nPresent")[0].strip()
        return (s[:n] + "...") if len(s) > n else s

    print("=" * W)
    print("  EXAMPLES  (one per category with symbolic perturbation applied)")
    print("=" * W)

    for sub in sorted(symbolic_cats):
        ex = cat_stats[sub]["example"]
        if not ex: continue
        print(f"\n{'-'*W}")
        print(f"  CATEGORY: {sub}")
        meth_short, meth_long = METHODS.get(sub, ("unknown", ""))
        print(f"  METHOD  : {meth_short}")
        print(f"  {meth_long}")
        print()
        print(f"  ORIGINAL  : {trunc(ex['original_question'])}")
        print(f"  Answer    : {ex['original_answer']}")
        print()
        print(f"  SYMBOLIC  : {trunc(ex['symbolic_question'])}")
        print(f"  Answer    : {ex['symbolic_answer']}")
        if ex["original_answer"] == ex["symbolic_answer"]:
            print(f"  (answer unchanged: function perturbed but count happens to be same)")
        else:
            print(f"  (answer changed: {ex['original_answer']} -> {ex['symbolic_answer']})")

    print(f"\n{'-'*W}")
    print(f"  NOOP-ONLY CATEGORIES ({len(noop_only_cats)}): no automatic solver, but still included")
    print(f"  with an inert distractor sentence prepended (NoOp condition):")
    print()
    for sub in sorted(noop_only_cats):
        n_q = len(cat_stats[sub]["q_ids"])
        print(f"    - {sub:<50}  {n_q} questions")

    print(f"\n{'='*W}")
    print("  INVARIANT-PRESERVATION METHODS")
    print(f"  {'-'*78}")
    invariants = [
        ("Magnitude / digit count",
         "Every perturbed number has the digit count of the original\n"
         "       (_same_magnitude_int samples from [10^(d-1), 10^d-1]); zeros stay zero."),
        ("Sign", "Signs of matrix entries and coefficients are kept."),
        ("Numeric type", "Integers stay integers; floats keep their decimal places."),
        ("Answer form", "Integer answers stay integers (gcd by construction, linear systems,\n"
         "       polynomial roots and triangle areas by rejection); fractions stay fractions,\n"
         "       lists stay lists; decimals follow the gold answer."),
        ("Coefficient relationships", "Repeated subexpressions are perturbed once and substituted\n"
         "       everywhere; gcd quotients are coprime."),
        ("Non-degeneracy", "Singular matrices, functions with poles or spikes on the interval,\n"
         "       grid-unstable counts and polynomials that change degree or number of real\n"
         "       roots are rejected."),
        ("Uniqueness / validity", "A problem receives variants only when the solver reproduces its gold\n"
         "       answer from the original question; verifiers recompute variant answers independently."),
        ("Differs from the original", "symbolic_question != original_question for every variant."),
    ]
    for name, desc in invariants:
        print(f"    {name}")
        print(f"       {desc}")
        print()

    print(f"\n{'=' * W}\n")


def diagnose(bench_dir: str):
    """Show, for every category without symbolic variants, the first question and the parsing step that fails."""
    import glob
    print(f"\nDiagnosing solvers on {bench_dir}/\n")
    for path in sorted(glob.glob(f"{bench_dir}/*.jsonl")):
        sub = os.path.basename(path).split("__")[0]
        if sub not in SOLVERS: continue
        with open(path) as f:
            r = json.loads(f.readline())
        q    = r["original_question"]
        gold = r["original_answer"]
        if r["symbolic_applied"]: continue

        print(f"{'-'*70}")
        print(f"CATEGORY: {sub}")
        print(f"GOLD: {gold}")
        print(f"QUESTION:\n{q[:350]}\n")

        # Run the parsing steps and report where they fail
        solver = SOLVERS[sub]
        print(f"Solver: {getattr(solver, '__name__', repr(solver))}")
        if sub in _FUNC_SUBSETS:
            if sub in ("algebra_func_area", "algebra_func_intersection", "algebra_func_intersection_coords"):
                p = _parse_func_pair(q)
                print(f"  _parse_func_pair -> {'OK: ' + str(p[:2]) if p else 'NONE  (parser miss)'}")
            else:
                f0 = _parse_single_func(q)
                print(f"  _parse_single_func -> {'OK: ' + f0[:60] if f0 else 'NONE  (parser miss)'}")
            task = _func_task(sub, q)
            print(f"  _func_task -> {task['kind'] if task else 'NONE  (phrasing not handled)'}")
        if sub == "algebra_linear_equation":
            p = _parse_linear_system(q)
            print(f"  _parse_linear_system -> {'OK: eq1=' + p[0][:40] if p else 'NONE  (parser miss)'}")
        if sub == "algebra_polynomial_roots":
            p = _poly_parse(q)
            print(f"  _poly_parse -> {'OK: ' + p['expr'][:60] if p else 'NONE  (parser miss)'}")
        if sub == "geometry_circle":
            p = _circle_parse(q)
            print(f"  _circle_parse -> {'OK: ' + p['kind'] + ' ' + p['match'].group(2) if p else 'NONE  (parser miss)'}")
        if sub == "geometry_triangle":
            p = _triangle_parse(q)
            print(f"  _triangle_parse -> {'OK' if p else 'NONE  (parser miss)'}")
        got = recompute_answer(sub, q, gold)
        print(f"  recompute_answer -> {got!r}  (gold {gold!r}; "
              f"{'reproduced' if got is not None and answers_match(got, gold) else 'NOT reproduced: no variants'})")
        print()


# Main

def main():
    global N_VARIANTS, VARIANT_DRAWS, LENGTH_RATIO, LENGTH_RATIO_COMBO, LENGTH_MIN_CAP
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out",     default="benchmark")
    ap.add_argument("--subsets", nargs="*", default=ALL_SUBSETS)
    ap.add_argument("--splits",  nargs="+", default=["test_in", "test_out"],
                    choices=["train", "test_in", "test_out"])
    ap.add_argument("--n",       type=int, default=100,
                    help="questions per subset/split (-1 for all)")
    ap.add_argument("--seed",    type=int, default=0)
    ap.add_argument("--n-variants", type=int, default=N_VARIANTS, dest="n_variants",
                    help="symbolic variants per problem")
    ap.add_argument("--variant-draws", type=int, default=VARIANT_DRAWS, dest="variant_draws",
                    help="solver draws per variant before the problem keeps its original")
    ap.add_argument("--length-ratio", type=float, default=LENGTH_RATIO, dest="length_ratio",
                    help="word budget of the length constraint as a share of the reference solution")
    ap.add_argument("--length-ratio-combo", type=float, default=LENGTH_RATIO_COMBO, dest="length_ratio_combo",
                    help="the same share when length is combined with another constraint")
    ap.add_argument("--length-min-words", type=int, default=LENGTH_MIN_CAP, dest="length_min_words",
                    help="smallest word budget of the length constraint")
    ap.add_argument("--dataset", default="explorative",
                    help="OMEGA source: explorative | compositional | transformative "
                         "(or a full HF repo id). Subsets differ per dataset.")
    ap.add_argument("--resume",  action="store_true",
                    help="skip subsets whose output JSONL already exists")
    ap.add_argument("--inspect", metavar="BENCH_DIR")
    ap.add_argument("--subset",  help="subset to inspect or verify")
    ap.add_argument("--compare", nargs=2, metavar=("BENCH", "PREDS"))
    ap.add_argument("--compare-constraints", nargs=2, metavar=("BENCH", "PREDS"),
                    dest="compare_constraints",
                    help="score answer accuracy + constraint compliance")
    ap.add_argument("--constraint-type", default="char",
                    choices=["length", "method", "char",
                             "length_method", "length_char", "method_char", "all"]
                            + [f"incentive_{_n}" for _n in INCENTIVE_VARIANTS]
                            + [f"incentive_{_n}_method" for _n in INCENTIVE_VARIANTS],
                    dest="constraint_type",
                    help="which condition to score with --compare-constraints "
                         "(3 singles, 3 pairs, or 'all')")
    ap.add_argument("--test",    action="store_true",
                    help="run invariant test suite and exit")
    ap.add_argument("--export-xlsx", metavar="VARIANTS_DIR", dest="export_xlsx",
                    help="convert JSONL benchmark -> Excel files for hf_inference.py")
    ap.add_argument("--split",  default=None,
                    help="filter export/verify to one split (test_in | test_out | train)")
    ap.add_argument("--verify-all", metavar="BENCH_DIR", dest="verify_all_dir",
                    help="run verifiers across all subsets and report answer accuracy")
    ap.add_argument("--verify-sheets", metavar="VARIANTS_DIR", dest="verify_sheets_dir",
                    help="run verifiers over omega_original.xlsx and the applied variants of "
                         "omega_symbolic.xlsx in a folder; per-category pass counts")
    ap.add_argument("--diagnose",   metavar="BENCH_DIR",
                    help="show why each solver is returning 0 symbolic applied")
    ap.add_argument("--report",     metavar="BENCH_DIR",
                    help="full summary: coverage, examples, methods")
    a = ap.parse_args()
    N_VARIANTS, VARIANT_DRAWS = a.n_variants, a.variant_draws
    LENGTH_RATIO, LENGTH_RATIO_COMBO, LENGTH_MIN_CAP = a.length_ratio, a.length_ratio_combo, a.length_min_words

    if a.test:
        suite  = unittest.TestLoader().loadTestsFromTestCase(TestInvariants)
        runner = unittest.TextTestRunner(verbosity=2)
        result = runner.run(suite)
        sys.exit(0 if result.wasSuccessful() else 1)

    if a.compare:
        compare(a.compare[0], a.compare[1]); return
    if a.compare_constraints:
        compare_constraints(a.compare_constraints[0], a.compare_constraints[1],
                            ctype=a.constraint_type); return
    if a.inspect:
        inspect(a.inspect, a.subset); return
    if a.export_xlsx:
        export_xlsx(a.out, a.export_xlsx, split_filter=a.split); return
    if a.verify_all_dir:
        verify_all(a.verify_all_dir); return
    if a.verify_sheets_dir:
        verify_sheets(a.verify_sheets_dir, split_filter=a.split, subset=a.subset); return
    if a.diagnose:
        diagnose(a.diagnose); return
    if a.report:
        report(a.report); return

    n = None if a.n < 0 else a.n
    print(f"Building {len(a.subsets)} subset(s) x {len(a.splits)} split(s) "
          f"x {N_VARIANTS} variants  ->  {a.out}/   [dataset: {a.dataset}]\n")
    print(f"Solvers for {sum(s in SOLVERS for s in a.subsets)} of the {len(a.subsets)} requested subsets\n")
    results, sym_total = [], 0
    for subset in a.subsets:
        for split in a.splits:
            expected = os.path.join(a.out, f"{subset}__{split}.jsonl")
            if a.resume and os.path.exists(expected):
                print(f"  [skip      ] {subset}/{split}  (already exists)")
                continue
            try:
                r   = build(subset, split, a.out, n, a.seed, dataset=a.dataset)
                tag = "symbolic" if r["symbolic_applied"] > 0 else "noop-only"
                print(f"  [{tag:9s}] {subset}/{split}  "
                      f"Q={r['n_questions']}  "
                      f"with_variants={r['problems_with_variants']}  "
                      f"records={r['n_records']}  "
                      f"sym={r['symbolic_applied']}  "
                      f"constraint={r.get('constraint_applied', 0)}")
                results.append(r)
                sym_total += r["symbolic_applied"]
            except Exception as exc:
                print(f"  [FAILED   ] {subset}/{split}: {exc}")
                results.append({"subset": subset, "split": split, "error": str(exc)})

    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump(results, fh, indent=2)

    sym_builds = sum(1 for r in results if r.get("symbolic_applied", 0) > 0)
    n_src = sum(r.get("n_questions", 0) for r in results)
    n_var = sum(r.get("problems_with_variants", 0) for r in results)
    print(f"\nDone. {n_src} source problems, {n_var} with variants; "
          f"{sym_total} symbolic variant-records across {sym_builds} builds.")
    print(f"\nVerify quality:")
    print(f"  python make_omega_bench.py --test")
    print(f"  python make_omega_bench.py --inspect {a.out} --subset algebra_func_area")
    print(f"  python make_omega_bench.py --inspect {a.out} --subset arithmetic_gcd")


if __name__ == "__main__":
    main()