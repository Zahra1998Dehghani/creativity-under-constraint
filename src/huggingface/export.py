#!/usr/bin/env python3
"""
Turn the generated OMEGA-Constraint and Omni-MATH-Constraint benchmarks into
Hugging Face dataset folders: one subset (config) per condition of the
constraint grid, Parquet files, and a dataset card (README.md) for each.

Every row is checked before anything is written. If a check fails, the script
stops and writes nothing.

Usage (called by build.py):
  python export.py --root <folder>

<folder> holds omega_constraint/all_three__curated.jsonl and omnimath_bench/*.jsonl;
the dataset folders are written to <folder>/upload/.
"""
import argparse, glob, json, os, shutil, sys
from collections import Counter

import pyarrow as pa
import pyarrow.parquet as pq

ARXIV = "https://arxiv.org/abs/2612.35267"
CODE = "https://github.com/Zahra1998Dehghani/creativity-under-constraint"
PAGE = "https://llm-creativity.github.io/"

# condition -> (question field, length?, method?, char?)
CONDITIONS = [
    ("baseline",           "original_question",               False, False, False),
    ("length",             "constraint_length_question",      True,  False, False),
    ("method",             "constraint_method_question",      False, True,  False),
    ("char",               "constraint_char_question",        False, False, True),
    ("length_method",      "constraint_length_method_question", True, True, False),
    ("length_char",        "constraint_length_char_question",  True, False, True),
    ("method_char",        "constraint_method_char_question",  False, True, True),
    ("length_method_char", "constraint_all_question",          True,  True,  True),
]
APPLICABLE = {"length": "constraint_length_applicable", "method": "constraint_method_applicable",
              "char": "constraint_char_applicable", "length_method": "constraint_length_method_applicable",
              "length_char": "constraint_length_char_applicable", "method_char": "constraint_method_char_applicable",
              "length_method_char": "constraint_all_applicable"}
CONSTRAINT_HEADER = "While solving, you must respect the following constraint"

BIBTEX = """@article{dehghanighobadi2026constraint,
  title   = {Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity},
  author  = {Dehghanighobadi, Zahra and Rue{\\ss}, Kilian and Tuominen, Jarno and
             Eger, Steffen and Hertrich, Christoph and Asano, Yuki M.},
  journal = {arXiv preprint arXiv:2612.35267},
  year    = {2026}
}"""


class CheckError(Exception):
    pass


def check(cond, msg):
    if not cond:
        raise CheckError(msg)


def char_in_prompt(q, c):
    return any(f"{a}{c}{b}" in q for a, b in [("'", "'"), ("\u2019", "\u2019"), ("\u2018", "\u2019"), ('"', '"')])


# Reference text of the linear systems: names the banned method (substitution).
LINEAR_REFERENCE = ("Solve one equation for a variable and substitute the expression into the other equations. "
                    "Repeat until one unknown remains, then solve for it. The value is {a}.")


def omega_reference(r):
    ref = r["reference_solution"]
    if r["subset"] == "arithmetic_matrix_determinant":   # the answer is the determinant modulo 1000
        check(ref.count("The determinant is") == 1, f"{r['id']}: unexpected reference text")
        return ref.replace("The determinant is", "The answer is")
    if r["subset"] != "algebra_linear_equation":
        return ref
    new = LINEAR_REFERENCE.format(a=r["original_answer"])
    check(len(new.split()) == len(ref.split()), f"{r['id']}: the word limits would not fit the reference text")
    return new


N_PROBLEMS = 600   # problems per dataset


def build_rows(records, spec):
    """spec: dict with keys name, group_field, group_col, problem_of, answer_of, extra(list of (col, fn, pa type))"""
    out, problems = {}, []
    ids = [str(r["id"]) for r in records]
    check(len(ids) == len(set(ids)), f"{spec['name']}: duplicate ids")
    check(len(ids) == N_PROBLEMS, f"{spec['name']}: {len(ids)} problems, expected {N_PROBLEMS}")
    ans_with_char = 0
    for cond, qkey, use_len, use_meth, use_char in CONDITIONS:
        rows = []
        for r in records:
            rid = str(r["id"])
            if cond != "baseline":
                check(r.get(APPLICABLE[cond]) is True, f"{spec['name']}/{cond}/{rid}: condition not applicable")
            q = r.get(qkey)
            check(isinstance(q, str) and q.strip(), f"{spec['name']}/{cond}/{rid}: empty question")
            problem = spec["problem_of"](r)
            check(problem in q, f"{spec['name']}/{cond}/{rid}: prompt does not contain the problem text")
            ans = spec["answer_of"](r)
            check(isinstance(ans, str) and ans.strip(), f"{spec['name']}/{cond}/{rid}: empty answer")
            if cond == "baseline":
                check(CONSTRAINT_HEADER not in q, f"{spec['name']}/baseline/{rid}: baseline prompt has a constraint")
            else:
                check(CONSTRAINT_HEADER in q, f"{spec['name']}/{cond}/{rid}: constraint block missing")
            n_words = None
            if use_len:
                n_words = r["length_limit_words_combo"] if (use_meth or use_char) else r["length_limit_words"]
                check(isinstance(n_words, int) and n_words > 0, f"{spec['name']}/{cond}/{rid}: bad word limit")
                check(f"at most {n_words} words" in q, f"{spec['name']}/{cond}/{rid}: word limit {n_words} not in prompt")
            method = alt = fps = None
            if use_meth:
                method, alt = r["forbidden_method"], r.get("method_alternative")
                fps = r.get("method_fingerprints")
                check(isinstance(method, str) and method, f"{spec['name']}/{cond}/{rid}: no banned method")
                check(isinstance(alt, str) and alt, f"{spec['name']}/{cond}/{rid}: no alternative method")
                check(f"without using {method}" in q, f"{spec['name']}/{cond}/{rid}: banned method not in prompt")
                if fps is not None:
                    check(isinstance(fps, list) and all(isinstance(x, str) for x in fps),
                          f"{spec['name']}/{cond}/{rid}: method_fingerprints not a list of strings")
            ch = None
            if use_char:
                ch = r["forbidden_char"]
                check(isinstance(ch, str) and len(ch) == 1, f"{spec['name']}/{cond}/{rid}: banned character is not one character")
                check(char_in_prompt(q, ch), f"{spec['name']}/{cond}/{rid}: banned character not in prompt")
                if cond == "char" and ch.lower() in ans.lower():
                    ans_with_char += 1
            row = {"id": rid, spec["group_col"]: r[spec["group_field"]], "condition": cond,
                   "question": q, "answer": ans, "reference_solution": spec["reference_of"](r),
                   "length_limit_words": n_words, "forbidden_method": method,
                   "method_alternative": alt, "method_fingerprints": fps, "forbidden_char": ch}
            for col, fn, _ in spec["extra"]:
                row[col] = fn(r)
            rows.append(row)
        out[cond] = rows
    return out, ans_with_char


def schema(spec):
    fields = [("id", pa.string()), (spec["group_col"], pa.string()), ("condition", pa.string()),
              ("question", pa.string()), ("answer", pa.string()), ("reference_solution", pa.string())]
    fields += [(col, t) for col, _, t in spec["extra"]]
    fields += [("length_limit_words", pa.int32()), ("forbidden_method", pa.string()),
               ("method_alternative", pa.string()), ("method_fingerprints", pa.list_(pa.string())),
               ("forbidden_char", pa.string())]
    return pa.schema(fields)


def write_parquet(rows_by_cond, spec, folder):
    sch = schema(spec)
    for cond, rows in rows_by_cond.items():
        d = os.path.join(folder, "data", cond)
        os.makedirs(d, exist_ok=True)
        cols = {f.name: [r.get(f.name) for r in rows] for f in sch}
        pq.write_table(pa.table(cols, schema=sch), os.path.join(d, "test.parquet"))


def yaml_configs():
    lines = ["configs:"]
    for i, (cond, *_rest) in enumerate(CONDITIONS):
        lines.append(f"- config_name: {cond}")
        if i == 0:
            lines.append("  default: true")
        lines += ["  data_files:", "  - split: test", f"    path: data/{cond}/test.parquet"]
    return "\n".join(lines)


def card(spec, n, counts, ans_with_char):
    char_sentence = " and the character never occurs in the gold answer" if ans_with_char == 0 else ""
    extra_lines = "".join(f"- `{col}`: {desc}\n" for col, desc in spec["extra_desc"])
    return f"""---
license: {spec['license']}
language:
- en
pretty_name: {spec['pretty']}
size_categories:
- 1K<n<10K
task_categories:
- question-answering
tags:
- math
- creativity
- constraints
- benchmark
- llm-evaluation
{yaml_configs()}
---

# {spec['pretty']}

- **Paper:** [Getting It Right, Under Constraint: Evaluating and Improving LLM Creativity]({ARXIV})
- **Repository:** {CODE}
- **Project page:** {PAGE}

### Dataset Summary

{spec['pretty']} contains {n} math problems from {spec['source_md']}, {spec['problems_note'](counts)} Each problem comes with and without constraints that close the conventional route to its solution. The answer is the same in all versions.

```python
from datasets import load_dataset

ds = load_dataset("FunAILab/{spec['repo']}", "length_method_char", split="test")
```

### Constraints

- **Length:** a word limit of 50% of the reference solution's word count, or 80% when combined with another constraint. Words are counted with `len(response.split())`.
- **Method:** {spec['method_note']} An LLM judge decides whether a response uses the banned method, also in disguise or under another name ([judge code]({CODE}/tree/main/src/common)).
- **Character:** one character is banned in upper and lower case: a variable of the problem or a frequent letter. The command `\\boxed` itself does not count{',' if char_sentence else ''}{char_sentence}.

There are 8 subsets with the same {n} problems: `baseline` (no constraint), `length`, `method`, `char`, `length_method`, `length_char`, `method_char` and `length_method_char`. A response is correct when its answer is right and it respects every constraint in the prompt.

### Data Fields

- `id`: problem id, the same in every subset
- `{spec['group_col']}`: {spec['group_desc']}
- `condition`: name of the subset
- `question`: full prompt, to be sent unchanged and without a system prompt
- `answer`: gold answer, to be compared by value. {spec['answer_note']}
- `reference_solution`: {spec['ref_desc']}
{extra_lines}- `length_limit_words`, `forbidden_method`, `forbidden_char`: the constraints in the prompt, empty if not used
- `method_alternative`, `method_fingerprints`: an allowed method and regular expressions that hint at the banned one; for the judge, not part of the prompt

### Source Data

{spec['build_note']} The code that builds the dataset is in [`src/huggingface`]({CODE}/tree/main/src/huggingface).

### Licensing Information

{spec['license_note']}

### Citation Information

```bibtex
{BIBTEX}

{spec['source_bib']}
```
"""


OMEGA_BIB = """@inproceedings{sun2026omega,
  title     = {OMEGA: Can LLMs Reason Outside the Box in Math? Evaluating Exploratory, Compositional, and Transformative Generalization},
  author    = {Sun, Yiyou and Hu, Shawn and Zhou, Georgia and Zheng, Ken and Hajishirzi, Hanna and Dziri, Nouha and Song, Dawn},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {38},
  year      = {2026}
}"""

OMNI_BIB = """@inproceedings{gao2025omnimath,
  title     = {Omni-MATH: A Universal Olympiad Level Mathematic Benchmark for Large Language Models},
  author    = {Gao, Bofei and Song, Feifan and Yang, Zhe and Cai, Zefan and Miao, Yibo and Dong, Qingxiu and Li, Lei and Ma, Chenghao and Chen, Liang and Tang, Zhengyang and others},
  booktitle = {International Conference on Learning Representations},
  year      = {2025}
}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="the output folder of build.py")
    a = ap.parse_args()
    up = os.path.join(a.root, "upload")

    omega = [json.loads(l) for l in open(os.path.join(a.root, "omega_constraint", "all_three__curated.jsonl"), encoding="utf-8")]
    omni_files = sorted(glob.glob(os.path.join(a.root, "omnimath_bench", "*.jsonl")))
    omni = [json.loads(l) for f in omni_files for l in open(f, encoding="utf-8")]

    omega_spec = dict(
        name="OMEGA-Constraint", repo="OMEGA-Constraint", pretty="OMEGA-Constraint", license="mit",
        group_field="subset", group_col="category", group_desc="OMEGA problem category",
        problem_of=lambda r: r["original_question"].split("\n\nPresent the answer")[0],
        answer_of=lambda r: str(r["original_answer"]), reference_of=omega_reference,
        extra=[], extra_desc=[],
        source_md="[OMEGA](https://huggingface.co/datasets/allenai/omega-explorative)",
        problems_note=lambda c: (f"{c['arithmetic_gcd']} each on linear equations, greatest common divisors, matrix determinants "
                                 "and matrix inverses."),
        source_name="OMEGA",
        answer_note=("When a problem asks for rounding, halves go away from zero; a value modulo 1000 is never negative."),
        ref_desc="short description of the conventional method, ending in the gold answer",
        method_note="the reference solution's method is banned, one per category. Every banned method has a standard alternative.",
        build_note=("The problems and answers are taken from the `test_in` and `test_out` splits of OMEGA's explorative set. The "
                    "reference solutions are written for this benchmark. For linear equations, the banned method is substitution "
                    "between the equations; evaluating a function or constant that the problem defines is allowed."),
        license_note="MIT, the license of OMEGA.",
        source_bib=OMEGA_BIB,
    )
    omni_spec = dict(
        name="Omni-MATH-Constraint", repo="Omni-MATH-Constraint", pretty="Omni-MATH-Constraint", license="apache-2.0",
        group_field="subset", group_col="domain", group_desc="Omni-MATH domain",
        problem_of=lambda r: r["problem"],
        answer_of=lambda r: str(r["answer"]), reference_of=lambda r: r["reference_solution"],
        extra=[("source", lambda r: r.get("source"), pa.string()),
               ("difficulty", lambda r: None if r.get("difficulty") is None else float(r["difficulty"]), pa.float64())],
        extra_desc=[("source", "competition the problem comes from, as given in Omni-MATH"),
                    ("difficulty", "Omni-MATH difficulty rating (1 to 10)")],
        source_md="[Omni-MATH](https://huggingface.co/datasets/KbsdJames/Omni-MATH)",
        problems_note=lambda c: ("a reviewed selection with a single numerical answer: "
                                 f"{c['geometry']} in geometry, {c['algebra']} in algebra, {c['combinatorics']} in combinatorics and "
                                 f"{c['number_theory']} in number theory."),
        source_name="Omni-MATH",
        answer_note=("Some answers are very close to a simpler number, such as 1005/1006."),
        ref_desc="the conventional solution, on which the word limit and the banned method are based",
        method_note="a method that the reference solution uses is banned. Each problem can be solved another way.",
        build_note=("The problems are taken from Omni-MATH, and the answers and reference solutions are adapted from it. "
                    "The banned method of each problem and its alternative were selected and cross-checked per problem with LLM assistance."),
        license_note="Apache-2.0, the license of Omni-MATH.",
        source_bib=OMNI_BIB,
    )

    built = []
    try:
        for recs, spec in [(omega, omega_spec), (omni, omni_spec)]:
            check(len(recs) > 0, f"{spec['name']}: no records found")
            rows, ans_with_char = build_rows(recs, spec)
            built.append((spec, recs, rows, ans_with_char))
    except CheckError as e:
        print(f"CHECK FAILED: {e}\nNothing was written.")
        sys.exit(1)

    for spec, recs, rows, ans_with_char in built:
        folder = os.path.join(up, spec["repo"])
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder)
        write_parquet(rows, spec, folder)
        counts = Counter(r[spec["group_field"]] for r in recs)
        with open(os.path.join(folder, "README.md"), "w", encoding="utf-8") as fh:
            fh.write(card(spec, len(recs), counts, ans_with_char))
        print(f"{spec['name']}: {len(recs)} problems x {len(rows)} subsets -> {folder}")
        for g, c in sorted(counts.items()):
            print(f"    {g:34s} {c}")
        print(f"    answers containing their banned character: {ans_with_char}")

    # read every file back, the way load_dataset will
    print("\nRe-reading every file:")
    for spec, recs, rows, _ in built:
        folder = os.path.join(up, spec["repo"])
        for cond, *_rest in CONDITIONS:
            t = pq.read_table(os.path.join(folder, "data", cond, "test.parquet"))
            assert t.num_rows == len(recs), (spec["name"], cond, t.num_rows)
        print(f"  {spec['name']}: all {len(CONDITIONS)} subsets have {len(recs)} rows  OK")
    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
