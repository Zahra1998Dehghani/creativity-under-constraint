#!/usr/bin/env python3
"""Paired significance of the appended-sentence conditions against the plain prompt.

Accuracy uses an exact McNemar test; response length uses a paired sign-flip permutation test.

Usage:
  python analysis/incentive_signif.py                               # OMEGA, all models, plain regime
  python analysis/incentive_signif.py --regime method               # incentive_*_method vs method
  python analysis/incentive_signif.py --subdir omnimath_constraint
"""
import argparse
import importlib
import os
import re
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))
COMMON_DIR = Path(__file__).resolve().parents[1] / "common"

TAGS = ["gptoss120b", "gpt54mini", "deepseekv4", "mistral24b", "phi4mini"]
# tag -> {grid folder: folder under --root holding <grid>/<condition>/}
LAYOUT = {t: {"omega_constraint": f"outputs_replication_2048/{t}",
              "omnimath_constraint": f"outputs_replication_2048/{t}"} for t in TAGS}
LAYOUT["gpt54mini"] = {"omega_constraint": "outputs_replication/gpt54mini",
                       "omnimath_constraint": "outputs_omni_incentive/gpt54mini/rep0"}
# tag -> substring of the answer-file names that selects the model's files
MODEL_FILE = {"gptoss120b": "gpt-oss-120b", "gpt54mini": "gpt-5.4-mini", "deepseekv4": "DeepSeek-V4",
              "mistral24b": "Mistral-Small-3.2-24B", "phi4mini": "Phi-4-mini"}
LABEL = {"gptoss120b": "gpt-oss-120b", "gpt54mini": "gpt-5.4-mini", "deepseekv4": "DeepSeek-V4",
         "mistral24b": "Mistral-24B", "phi4mini": "Phi-4-mini"}
# grid folder -> (--which of score_constraint.py, default bench under --root)
GRIDS = {"omega_constraint": ("omega", "bench200_all3/all_three__curated.jsonl"),
         "omnimath_constraint": ("omnimath", "Omni-Math-Constraint/omnimath_bench")}
CONDS = ["incentive_neutral", "incentive_threat", "incentive_dose1", "incentive_reward", "incentive_dose1m"]
# regime -> (plain condition folder, suffix appended to the threat/reward condition folders)
REGIME = {"base": ("baseline", ""), "method": ("method", "_method"), "all": ("all", "_all")}
PRETTY = {"incentive_neutral": "neutral", "incentive_threat": "threat", "incentive_dose1": "$1",
          "incentive_reward": "$100", "incentive_dose1m": "$1M"}


# the runs: folders and answer files
def parse_pairs(items, what):
    """Parse ['tag=value', ...] into {tag: value}."""
    out = {}
    for it in items or []:
        if "=" not in it:
            raise SystemExit(f"{what} expects TAG=VALUE, got {it!r}")
        k, v = it.split("=", 1)
        out[k] = v
    return out


def model_root(root, tag, subdir, model_dirs=None):
    """Return the folder holding <subdir>/<condition>/ for this model."""
    rel = (model_dirs or {}).get(tag) or LAYOUT[tag][subdir]
    return Path(root) / rel


def answer_files(folder, model=None, exclude=()):
    """Return the *_answers.xlsx files in `folder` that match `model` (any when None) and none of `exclude`."""
    return sorted(f for f in Path(folder).glob("*_answers.xlsx")
                  if (model is None or model in f.name) and not any(x in f.name for x in exclude))


def select_answer_file(folder, model=None, exclude=()):
    """Return the one answer file of `model` in `folder`; raise when there is none or several."""
    files = answer_files(folder, model, exclude)
    if not files:
        raise FileNotFoundError(f"no answer file{'' if model is None else ' of ' + repr(model)} in {folder}")
    if len(files) > 1:
        raise ValueError(f"several answer files{'' if model is None else ' of ' + repr(model)} in {folder}; "
                         f"pick one with --model-file TAG=SUBSTRING or drop the others with --exclude:\n  "
                         + "\n  ".join(str(f) for f in files))
    return files[0]


def model_stem(mroot, subdir, model, exclude=()):
    """Return the model string of the answer-file names, from the model's baseline file."""
    f = select_answer_file(Path(mroot) / subdir / "baseline", model, exclude)
    m = re.search(rf"{re.escape(subdir)}_baseline_(.+?)_n\d+_seed\d+_answers\.xlsx$", f.name)
    if not m:
        raise ValueError(f"unexpected answer-file name {f.name}")
    return m.group(1)


# accuracy: the per-problem outcome of the constraint tables
def load_score_constraint():
    if str(COMMON_DIR) not in sys.path:
        sys.path.insert(0, str(COMMON_DIR))
    return importlib.import_module("score_constraint")


def strict_scores(P, which, mroot, stem, conds, bench, extra=(), allow_missing_judge=False, exclude=()):
    """Return {condition: {rid: 0/1}} for `conds` with score_constraint's strict outcome (baseline always)."""
    argv = ["--which", which, "--model", stem, "--outputs", str(mroot), "--conditions", *conds]
    if exclude:
        argv += ["--exclude", *exclude]
    if allow_missing_judge:
        argv.append("--allow-missing-judge")
    argv += list(extra) + ["--report", "route_table"]
    if "--bench" not in extra:
        argv += ["--bench", str(bench)]
    args = P.parse_args(argv)
    P.EXCLUDE_SUBSTRINGS[:] = list(getattr(args, "exclude", None) or [])
    gold, scope, scored, _ = P._score_conditions(args)
    return P.strict_outcomes(args, gold, scored, scope)


# length
def load_words(cond_dir, model=None, exclude=()):
    """Return {id: word count of model_answer, None when empty} from the condition's answer file."""
    f = select_answer_file(cond_dir, model, exclude)
    df = pd.read_excel(f).fillna("")
    idc = next(c for c in ["id", "problem_id", "question_id", "idx"] if c in df.columns)
    txt = next((c for c in ["model_answer", "response", "output", "answer_text"] if c in df.columns), None)
    out = {}
    for r in df.to_dict("records"):
        text = str(r.get(txt, "") or "") if txt else ""
        out[str(r[idc])] = len(text.split()) if text.strip() else None
    return out


# tests
def mcnemar_exact_p(nb, nw):
    n = nb + nw
    if n == 0:
        return 1.0
    k = min(nb, nw)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def signflip_p(d, n_perm=10000, seed=0):
    d = np.asarray(d, float)
    if len(d) == 0 or np.all(d == 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    perm = np.abs((rng.choice([-1.0, 1.0], size=(n_perm, len(d))) * d).mean(axis=1))
    return float((np.sum(perm >= obs) + 1) / (n_perm + 1))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = []
    if "--" in argv:
        k = argv.index("--"); extra = argv[k + 1:]; argv = argv[:k]
    ap = argparse.ArgumentParser(epilog="arguments after '--' are forwarded to common/score_constraint.py")
    ap.add_argument("--subdir", default="omega_constraint", choices=list(GRIDS))
    ap.add_argument("--models", nargs="+", default=TAGS, choices=TAGS)
    ap.add_argument("--regime", choices=list(REGIME), default="base",
                    help="compare the incentive conditions within this regime: base (plain prompt), "
                         "method (incentive_*_method vs method) or all (incentive_*_all vs all)")
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder holding the outputs roots and the bench (default: BENCH_ROOT or the repo)")
    ap.add_argument("--bench", default=None,
                    help="bench of the grid (default: <root>/bench200_all3/all_three__curated.jsonl for OMEGA, "
                         "<root>/Omni-Math-Constraint/omnimath_bench for Omni-MATH)")
    ap.add_argument("--model-dir", nargs="+", default=[], metavar="TAG=PATH",
                    help="folder (under --root) holding <subdir>/<condition>/ for a model, replacing LAYOUT")
    ap.add_argument("--model-file", nargs="+", default=[], metavar="TAG=SUBSTRING",
                    help="substring of the answer-file names that selects a model's files, replacing MODEL_FILE")
    ap.add_argument("--exclude", nargs="+", default=[], help="skip answer files whose name contains any of these")
    ap.add_argument("--allow-missing-judge", action="store_true",
                    help="count the rows of a method-bearing condition without a judge file as method-compliant")
    ap.add_argument("--n-perm", type=int, default=10000, help="sign flips of the length test")
    ap.add_argument("--seed", type=int, default=0, help="seed of the sign flips")
    ap.add_argument("--out-dir", default=None, help="where the CSV goes (default: --root)")
    args = ap.parse_args(argv)
    root = Path(args.root)
    out_dir = Path(args.out_dir) if args.out_dir else root
    which, bench_rel = GRIDS[args.subdir]
    bench = Path(args.bench) if args.bench else root / bench_rel
    model_dirs = parse_pairs(args.model_dir, "--model-dir")
    model_file = {**MODEL_FILE, **parse_pairs(args.model_file, "--model-file")}
    plain_cond, suffix = REGIME[args.regime]
    P = load_score_constraint()

    recs = []
    for m in args.models:
        mroot = model_root(root, m, args.subdir, model_dirs)
        try:
            stem = model_stem(mroot, args.subdir, model_file[m], args.exclude)
        except FileNotFoundError:
            print(f"[skip] {m}: no baseline under {mroot / args.subdir}"); continue
        present = [c + suffix for c in CONDS
                   if answer_files(mroot / args.subdir / (c + suffix), stem, args.exclude)]
        for c in CONDS:
            if c + suffix not in present:
                print(f"[skip] {m}/{c + suffix}: missing")
        if not (mroot / args.subdir / plain_cond).is_dir():
            print(f"[skip] {m}: no {plain_cond} under {mroot / args.subdir}"); continue
        strict = strict_scores(P, which, mroot, stem, [plain_cond] + present, bench, extra,
                               args.allow_missing_judge, args.exclude)
        base_w = load_words(mroot / args.subdir / plain_cond, stem, args.exclude)
        a_all = strict[plain_cond]
        for c in CONDS:
            cond = c + suffix
            if cond not in present:
                continue
            b_all = strict[cond]
            cond_w = load_words(mroot / args.subdir / cond, stem, args.exclude)
            ids = sorted(set(a_all) & set(b_all))
            a = np.array([a_all[i] for i in ids]); b = np.array([b_all[i] for i in ids])
            d = b - a
            nb, nw = int((d > 0).sum()), int((d < 0).sum())
            rec = {"model": LABEL[m], "condition": PRETTY[c], "n": len(ids),
                   "acc_plain": a.mean() * 100, "acc_cond": b.mean() * 100, "delta_acc": d.mean() * 100,
                   "n_better": nb, "n_worse": nw, "p_acc": mcnemar_exact_p(nb, nw)}
            wd = np.array([cond_w[i] - base_w[i] for i in ids
                           if cond_w.get(i) is not None and base_w.get(i) is not None], float)
            if len(wd) > 1:
                se = wd.std(ddof=1) / np.sqrt(len(wd))
                rec.update({"delta_words": wd.mean(), "words_ci95": 1.96 * se,
                            "p_words": signflip_p(wd, args.n_perm, args.seed)})
            recs.append(rec)
    df = pd.DataFrame(recs)
    if df.empty:
        print("nothing found"); return
    df["sig_acc"] = np.where(df.p_acc < .05, "*", "")
    df["sig_words"] = np.where(df.get("p_words", 1.0) < .05, "*", "")
    pd.set_option("display.width", 200)
    fmt = {"acc_plain": "{:.1f}".format, "acc_cond": "{:.1f}".format, "delta_acc": "{:+.1f}".format,
           "p_acc": "{:.4f}".format, "delta_words": "{:+.1f}".format, "words_ci95": "{:.1f}".format,
           "p_words": "{:.4f}".format}
    print(f"\n=== {args.subdir}, regime={args.regime}: incentive condition vs '{plain_cond}' "
          f"(McNemar for accuracy as in the constraint tables, sign-flip permutation for words) ===")
    print(df.to_string(index=False, formatters=fmt))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (f"incentive_signif_{args.subdir}.csv" if args.regime == "base"
                     else f"incentive_signif_{args.subdir}_{args.regime}.csv")
    df.to_csv(out, index=False)
    print(f"\nsaved -> {out}")
    n_w = int((df.get("p_words", pd.Series(dtype=float)) < .05).sum())
    print(f"accuracy: {int((df.p_acc < .05).sum())} of {len(df)} cells significant; "
          f"length: {n_w} of {len(df)} significant")


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        raise SystemExit(f"[incentive_signif] ERROR: {e}")
