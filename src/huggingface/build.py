#!/usr/bin/env python3
"""
Build the Hugging Face datasets OMEGA-Constraint and Omni-MATH-Constraint from their
source benchmarks, with the generators in Omega-Symbolic/ and Omni-Math-Constraint/.

Usage (from src/):
  python huggingface/build.py <folder>      # writes <folder>/upload/, takes about a minute
"""
import argparse, hashlib, json, os, random, runpy, shutil, subprocess, sys, time

import datasets

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
OMEGA, OMNI = os.path.join(SRC, "Omega-Symbolic"), os.path.join(SRC, "Omni-Math-Constraint")

# The source datasets, at a fixed revision
REVISIONS = {"allenai/omega-explorative": "b04ae8d4757a2229e8ed65ac6a923e502d0bbb95",
             "KbsdJames/Omni-MATH": "40ba231d8f16e29ecd40e6407e2c8640145a8f62"}
OMEGA_SUBSETS = ["algebra_linear_equation", "arithmetic_gcd", "arithmetic_matrix_determinant",
                 "arithmetic_matrix_inverse"]
ANSWER_LINE = "Present the answer in LaTex format: \\boxed{Your answer}"   # the line of the OMEGA problems

_load = datasets.load_dataset


def load_at_revision(repo, *args, **kwargs):
    """load_dataset at the fixed revision, with a few retries."""
    kwargs.setdefault("revision", REVISIONS[repo])
    for wait in (10, 30, 60, None):
        try:
            return _load(repo, *args, **kwargs)
        except Exception:
            if wait is None:
                raise
            time.sleep(wait)


def run_script(path, *argv):
    """Run a generator script with the given command line."""
    old = sys.argv
    sys.argv = [path, *argv]
    try:
        runpy.run_path(path, run_name="__main__")
    finally:
        sys.argv = old


def build_omega(root):
    bench = os.path.join(root, "omega_bench")
    run_script(os.path.join(OMEGA, "make_omega_bench.py"), "--out", bench, "--splits", "test_in", "test_out",
               "--n", "-1", "--seed", "0", "--subsets", *OMEGA_SUBSETS)
    with open(os.path.join(bench, "summary.json"), encoding="utf-8") as fh:
        if '"error"' in fh.read():
            sys.exit("OMEGA could not be downloaded completely; run the script again.")
    run_script(os.path.join(OMEGA, "select_all_three.py"), "--bench", bench,
               "--out", os.path.join(root, "omega_constraint"), "--n", "600")


def edit(text, pairs, where=None):
    """Apply (old, new) pairs; with `where`, every old text must occur."""
    for old, new in pairs:
        if where and old not in text:
            sys.exit(f"{where}: text not found: {old!r}")
        text = text.replace(old, new)
    return text


def build_omni(root):
    """The problems listed in bans.json, with the banned method given there."""
    sys.path.insert(0, OMNI)
    import make_omnimath_bench as om
    with open(os.path.join(HERE, "bans.json"), encoding="utf-8") as fh:
        bans = {e["id"]: e for e in json.load(fh)}
    with open(os.path.join(HERE, "solution_edits.json"), encoding="utf-8") as fh:
        edits = json.load(fh)
    common = edits.pop("_all")["replace"]

    current = {}
    om.ANSWER_INSTRUCTION = ANSWER_LINE
    om._method_constraint = lambda subset, solution, problem="": {
        "forbidden_method": current["method"], "alternative": current["alternative"],
        "fingerprints": current["fingerprints"], "detected_via": "bans.json"}

    out = os.path.join(root, "omnimath_bench")
    shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
    built = 0
    for domain in om.DEFAULT_DOMAINS:
        rows = om._load_rows(domain, "test", "KbsdJames/Omni-MATH", None)
        with open(os.path.join(out, f"{domain}__test.jsonl"), "w", encoding="utf-8") as fh:
            for i in random.Random(0).sample(range(len(rows)), len(rows)):
                rid = f"{domain}_test_{i}"
                if rid not in bans:
                    continue
                current = bans[rid]
                row = dict(rows[i], id=rid)
                if hashlib.sha256(row["problem"].encode()).hexdigest()[:12] != current["sha"]:
                    sys.exit(f"{rid}: not the problem listed in bans.json")
                e = edits.get(rid, {})
                solution = edit(row["solution"], common)
                if "solution_until" in e:
                    solution = solution.partition(e["solution_until"])[0].rstrip()
                row["solution"] = edit(solution, e.get("solution", []), rid)
                row["answer"] = edit(edit(str(row["answer"]), common), e.get("answer", []), rid)
                rec = om.make_record(row, subset_hint=domain, force_length=True, force_char=True)
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                built += 1
    if built != len(bans):
        sys.exit(f"{built} of {len(bans)} Omni-MATH problems built")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="output folder")
    root = os.path.abspath(ap.parse_args().folder)
    os.makedirs(os.path.join(root, "omega_bench"), exist_ok=True)

    datasets.load_dataset = load_at_revision
    build_omega(root)
    build_omni(root)
    sys.stdout.flush()
    subprocess.run([sys.executable, os.path.join(HERE, "export.py"), "--root", root], check=True)
    subprocess.run([sys.executable, os.path.join(HERE, "fingerprint.py"), os.path.join(root, "upload")], check=True)


if __name__ == "__main__":
    main()
