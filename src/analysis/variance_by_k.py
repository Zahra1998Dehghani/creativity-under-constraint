#!/usr/bin/env python3
"""Per-k variance of the symbolic variants, the original-vs-variant gap and its trend across k.

The gap at each k is tested with a paired sign-flip permutation test; the trend uses a
Friedman test and the same test on adjacent levels. The score is the judge rating or token recall.

Usage:
    # MacGyver, judge rating
    python analysis/variance_by_k.py --dataset macgyver_combo --sample-tag _n200_seed42 \\
        --model gpt-4.1 --max-k 4 \\
        --rubrics tool_use_score step_quality_score goal_achievement_score
    # token recall instead of the judge
    python analysis/variance_by_k.py --dataset macgyver_combo --sample-tag _n200_seed42 \\
        --model Qwen3-32B --max-k 4 --score-col ""
"""
import argparse
import glob
import os
import re
import string
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from scipy import stats as sps
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

PROJECT_ROOT = Path(os.environ.get("BENCH_ROOT", Path(__file__).resolve().parents[1]))

# per-dataset configuration: baseline k, id column, gold columns per arm, fallback gold file
DATASETS = {
    "macgyver_combo": {
        "baseline_k": 0,
        "id_cols": ("base_ID", "ID"),
        "gold": {"original": ("Solution",),
                 "symbolic": ("Solution_variant", "Solution")},
        "fallback_gold_file": "MacGyver-Symbolic/data/problem_solution_pair.xlsx",
        "fallback_id": "ID", "fallback_sol": "Solution",
        "rubrics": ["tool_use_score", "step_quality_score", "goal_achievement_score"],
    },
    "creativitybench_combo": {
        "baseline_k": 1,
        "id_cols": ("task_id",),
        "gold": {"original": ("solution", "Solution"),
                 "symbolic": ("solution_variant", "Solution_variant",
                              "solution", "Solution")},
        "fallback_gold_file": "CreativityBench-Symbolic/creativitybench/CreativityBench.xlsx",
        "fallback_id": "task_id", "fallback_sol": "solution",
        "rubrics": ["tool_selection_score", "method_quality_score",
                    "constraint_respect_score"],
    },
}

STOPWORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "is","are","was","were","be","been","being","have","has","had","do","does",
    "did","will","would","could","should","may","might","shall","can","need",
    "i","you","he","she","it","we","they","me","him","her","us","them",
    "my","your","his","its","our","their","this","that","these","those",
    "not","no","nor","so","yet","both","either","neither","each","few",
    "more","most","other","some","such","than","then","too","very","just",
    "only","also","into","from","by","as","if","how","what","which","who",
    "up","down","out","off","over","under","again","further","once","here",
    "there","when","where","why","all","any","every","same",
}


def normalize_text(text):
    text = str(text).lower().translate(str.maketrans("", "", string.punctuation))
    return [t for t in text.split() if t not in STOPWORDS and len(t) > 1]


def token_recall(response, gold):
    r = set(normalize_text(response)); g = set(normalize_text(gold))
    return len(r & g) / len(g) if g else 0.0


def cell_text(v):
    """Return a spreadsheet cell as text; an empty cell (NaN / None) gives ''."""
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return ""
    return str(v)


def strip_suffix(rid):
    for sep in ("_recipient_symbolic_", "_symbolic_", "_variant_"):
        if sep in rid:
            rid = rid.split(sep)[0]; break
    return re.sub(r"_(?:combo_)?k\d+(?:_c\d+)?$", "", rid)


ANSWERS_SUFFIX = "_answers.xlsx"
SAMPLE_TAG_RE = re.compile(r"_n\d+_seed\d+$")


def model_field(path):
    """Return the model field of an answer file name <dataset>_<version>_<model><tag>_answers.xlsx."""
    p = Path(path)
    stem = p.name[:-len(ANSWERS_SUFFIX)] if p.name.endswith(ANSWERS_SUFFIX) else p.stem
    prefix = f"{p.parent.parent.name}_{p.parent.name}_"
    if stem.startswith(prefix):
        stem = stem[len(prefix):]
    return SAMPLE_TAG_RE.sub("", stem)


def load(pattern, model=""):
    """Return the successful rows of the one answer file matching `pattern` and `model`, or None; raise when several match."""
    fs = sorted(glob.glob(pattern))
    if model:
        fs = [f for f in fs if model_field(f) == model]
    if not fs:
        return None
    if len(fs) > 1:
        raise ValueError("multiple answer files match, refusing to guess (set --model / "
                         "--sample-tag):\n" + "\n".join(f"  - {f}" for f in fs))
    df = pd.read_excel(fs[0])
    n_all = len(df)
    df = df[df["generation_status"].astype(str).str.strip() == "success"].copy()
    print(f"  [load] {Path(fs[0]).name}: {len(df)} of {n_all} rows with generation_status success")
    return df


def get_id_col(df, cfg):
    for c in cfg["id_cols"]:
        if c in df.columns:
            return c
    return df.columns[0]


def row_scores(df, gl, score_col, cfg, arm):
    """Return per-row (source, variant, score); the gold column is chosen per arm."""
    id_col  = get_id_col(df, cfg)
    var_col = ("uid" if "uid" in df.columns else
               "variant_id" if "variant_id" in df.columns else id_col)

    if score_col and score_col in df.columns:
        out = df.copy()
        out["source"]  = out[id_col].astype(str)
        out["variant"] = out[var_col].astype(str)
        out["score"]   = pd.to_numeric(out[score_col], errors="coerce")
        n_bad = int(out["score"].isna().sum())
        if n_bad:
            print(f"  [score] {arm}: {n_bad} row(s) with no numeric {score_col} dropped")
        return out[["source", "variant", "score"]].dropna(subset=["score"])

    # token recall: the gold column of this arm
    gold_cols = [c for c in cfg["gold"][arm] if c in df.columns]
    if gold_cols:
        gcol = gold_cols[0]
        if arm == "symbolic" and gcol not in cfg["gold"]["symbolic"][:1]:
            print(f"  [warn] symbolic arm scored against gold column '{gcol}'; "
                  f"recall is understated where objects were substituted.")
    else:
        gcol = None
        print(f"  [warn] no gold column for arm='{arm}' in the answer file; "
              f"using the fallback gold file by id.")

    recs, n_skip = [], 0
    for _, r in df.iterrows():
        src  = str(r.get(id_col, ""))
        gold = cell_text(r.get(gcol, "")) if gcol else gl.get(strip_suffix(src), "")
        ans  = cell_text(r.get("model_answer", ""))
        if not ans.strip() or not gold.strip():
            n_skip += 1
            continue
        recs.append((src, str(r.get(var_col, src)), token_recall(ans, gold)))
    if n_skip:
        print(f"  [recall] {arm}: {n_skip} row(s) with an empty answer or gold skipped")
    return pd.DataFrame(recs, columns=["source", "variant", "score"])


# statistics

N_PERM = 10000
SEED = 0


def sign_flip_p(diffs, n_perm=N_PERM, seed=SEED):
    """Return the two-sided sign-flip permutation p-value of mean(diffs) against zero (NaN when empty)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    if not np.any(d != 0):
        return 1.0
    rng = np.random.default_rng(seed)
    obs = abs(float(d.mean()))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, d.size))
    perm = np.abs((signs * d).mean(axis=1))
    return float((np.sum(perm >= obs - 1e-12) + 1) / (n_perm + 1))


def paired_gap_stats(diffs, n_perm=N_PERM, seed=SEED):
    """Return n_pairs, the mean difference and the sign-flip permutation p-value."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    return dict(n_pairs=int(d.size),
                mean_diff=float(d.mean()) if d.size else np.nan,
                p_perm=sign_flip_p(d, n_perm, seed))


def sig_stars(p):
    if not np.isfinite(p): return "--"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "ns"


def fmt_p(v):
    if not np.isfinite(v): return "--"
    return f"{v:.1e}" if v < 1e-3 else f"{v:.3f}"


def trend_across_k(sym_by_k, scale, n_perm=N_PERM, seed=SEED):
    ks = sorted(sym_by_k)
    if len(ks) < 2:
        return None, None
    wide = pd.DataFrame({k: sym_by_k[k] for k in ks}).dropna()
    if len(wide) < 2:
        return None, None
    n, K = len(wide), len(ks)
    friedman = None
    if HAVE_SCIPY and K >= 3:
        try:
            chi2, p = sps.friedmanchisquare(*[wide[k].to_numpy() for k in ks])
            friedman = dict(n=n, levels=K, chi2=float(chi2), df=K - 1,
                            p=float(p), kendall_w=float(chi2 / (n * (K - 1))))
        except Exception:
            pass
    pair_rows = []
    for a, b in zip(ks[:-1], ks[1:]):
        diffs = (wide[a] - wide[b]).to_numpy() * scale
        st = paired_gap_stats(diffs, n_perm, seed)
        st.pop("mean_diff")
        pair_rows.append(dict(pair=f"k{a} vs k{b}", drop=float(np.mean(diffs)), **st))
    pw = pd.DataFrame(pair_rows)
    pw["sig"] = pw["p_perm"].map(sig_stars)
    return friedman, pw


# cohort and per-metric run

def build_intersection_cohort(args, cfg, max_k):
    id_sets = []
    for k in range(1, max_k + 1):
        sdf = load(str(Path(args.outputs) / f"{args.dataset}_k{k}" / "symbolic"
                       / f"*{args.sample_tag}*_answers.xlsx"), args.model)
        if sdf is None or len(sdf) == 0:
            print(f"  [cohort] k={k}: no data, skipping"); continue
        ids = set(sdf[get_id_col(sdf, cfg)].astype(str))
        id_sets.append((k, ids))
        print(f"  [cohort] k={k}: {len(ids)} problems with successful generations")
    if not id_sets:
        return None
    cohort = id_sets[0][1].copy()
    for _, s in id_sets[1:]:
        cohort &= s
    print(f"\n[fixed-cohort] {len(cohort)} problems present at every k "
          f"from {id_sets[0][0]}..{id_sets[-1][0]}; the same set is used for all levels\n")
    return cohort


def run_one(args, cfg, gl, cohort, max_k, cur_col):
    is_judge = bool(cur_col)
    scale = 1.0 if is_judge else 100.0
    scale_label = "(judge units)" if is_judge else "(%)"
    metric = cur_col if cur_col else "token recall"

    rows, per_src_rows, worst_combo, sym_by_k = [], [], None, {}

    odf = load(str(Path(args.outputs) / f"{args.dataset}_k{args.baseline_k}"
                   / "original" / f"*{args.sample_tag}*_answers.xlsx"), args.model)
    if odf is not None and len(odf):
        print(f"  [baseline] original loaded from k{args.baseline_k} "
              f"({len(odf)} rows), reused for every k")
        os_full = row_scores(odf, gl, cur_col, cfg, "original")
        if cohort is not None:
            os_full = os_full[os_full["source"].isin(cohort)]
        om = (os_full.groupby("source")["score"].mean()
              if len(os_full) else pd.Series(dtype=float))
    else:
        print(f"  [baseline] WARNING: no original file at k{args.baseline_k}; "
              f"ori_mean/gap will be blank.")
        om = pd.Series(dtype=float)

    for k in range(1, max_k + 1):
        sdf = load(str(Path(args.outputs) / f"{args.dataset}_k{k}" / "symbolic"
                       / f"*{args.sample_tag}*_answers.xlsx"), args.model)
        if sdf is None or len(sdf) == 0:
            continue
        ss = row_scores(sdf, gl, cur_col, cfg, "symbolic")
        if cohort is not None:
            ss = ss[ss["source"].isin(cohort)]
        if len(ss) == 0:
            continue

        grp = ss.groupby("source")["score"]
        src_mean, src_std = grp.mean(), grp.std(ddof=1)
        sym_by_k[k] = src_mean
        src_min, src_cnt = grp.min(), grp.count()
        multi = src_cnt[src_cnt >= 2].index
        within_std = float(src_std.loc[multi].mean()) if len(multi) else float("nan")
        pooled_std = float(ss["score"].std(ddof=1))

        wrow = ss.loc[ss["score"].idxmin()]
        if worst_combo is None or wrow["score"] < worst_combo[0]:
            worst_combo = (float(wrow["score"]), wrow["source"], wrow["variant"], k)

        sym_mean = float(src_mean.mean()) * scale
        ori_mean = gap = float("nan")
        gap_stats = dict(n_pairs=0, p_perm=np.nan)
        if len(om):
            common = src_mean.index.intersection(om.index)
            if len(common):
                sym_mean = float(src_mean.loc[common].mean()) * scale
                ori_mean = float(om.loc[common].mean()) * scale
                gap = ori_mean - sym_mean
                gap_stats = paired_gap_stats(
                    (om.loc[common] - src_mean.loc[common]).to_numpy() * scale,
                    args.n_perm, args.seed)
                gap_stats.pop("mean_diff")

        rows.append(dict(k=k, n_src=int(len(src_mean)), n_combos=int(len(ss)),
                         sym_mean=sym_mean, within_std=within_std * scale,
                         pooled_std=pooled_std * scale,
                         mean_worst=float(src_min.mean()) * scale,
                         ori_mean=ori_mean, gap=gap, **gap_stats))
        for tid in src_mean.index:
            per_src_rows.append(dict(k=k, source=tid, n_combos=int(src_cnt[tid]),
                                     mean=float(src_mean[tid]) * scale,
                                     std=(float(src_std[tid]) * scale
                                          if src_cnt[tid] >= 2 else np.nan),
                                     worst=float(src_min[tid]) * scale))

    if not rows:
        print(f"  No data found for {metric}."); return None, None, None

    res = pd.DataFrame(rows)
    res["reliable"] = res["n_src"] >= args.min_n
    res["sig"] = res["p_perm"].map(sig_stars)

    pd.set_option("display.width", 170)
    show = res.copy()
    show["flag"] = np.where(show["reliable"], "", f"low-n(<{args.min_n})")
    for c in ["sym_mean", "within_std", "pooled_std", "mean_worst", "ori_mean", "gap"]:
        show[c] = show[c].map(lambda v: f"{v:.3f}" if pd.notna(v) else "--")
    print(f"\n{args.dataset}  (model: {args.model or 'all'};  "
          f"metric: {metric} {scale_label}):\n")
    print(show[["k", "n_src", "n_combos", "sym_mean", "within_std", "pooled_std",
                "mean_worst", "ori_mean", "gap", "flag"]].to_string(index=False))

    sig_tbl = res.copy()
    sig_tbl["p_perm"] = sig_tbl["p_perm"].map(fmt_p)
    sig_tbl["gap"] = res["gap"].map(lambda v: f"{v:.3f}" if pd.notna(v) else "--")
    print("\nGap significance  (paired over problems: ori vs per-problem mean sym; "
          "n_pairs = problems in the test):\n")
    print(sig_tbl[["k", "n_pairs", "gap", "p_perm", "sig"]].to_string(index=False))
    print(f"\n  paired sign-flip permutation test, two-sided, {args.n_perm} sign assignments, "
          f"seed {args.seed}, no multiplicity correction:"
          " *** p<.001  ** p<.01  * p<.05  ns not significant")

    friedman, pw = trend_across_k(sym_by_k, scale, args.n_perm, args.seed)
    if pw is not None:
        print("\nTrend across k  (repeated measures on per-problem mean sym scores):\n")
        if friedman is not None:
            print(f"  Friedman omnibus: chi2({friedman['df']}) = {friedman['chi2']:.2f},"
                  f"  p = {fmt_p(friedman['p'])},  Kendall's W = {friedman['kendall_w']:.3f}"
                  f"  (n = {friedman['n']} problems, {friedman['levels']} levels)")
        elif not HAVE_SCIPY:
            print("  [info] scipy not installed: Friedman test skipped")
        pshow = pw.copy()
        pshow["p_perm"] = pshow["p_perm"].map(fmt_p)
        pshow["drop"] = pshow["drop"].map(lambda v: f"{v:.3f}" if np.isfinite(v) else "--")
        print()
        print(pshow[["pair", "n_pairs", "drop", "p_perm", "sig"]].to_string(index=False))
        print("\n  drop = mean sym(k) - mean sym(k+1); positive = performance falls"
              " as k rises. Same permutation test, no multiplicity correction.")

    rel = res[res["reliable"]]
    if len(rel):
        wk = rel.loc[rel["sym_mean"].idxmin()]
        vk = rel.loc[rel["within_std"].idxmax()]
        print(f"\n(reliable: n_src >= {args.min_n})")
        print(f"Worst level   : k={int(wk['k'])}  sym_mean={wk['sym_mean']:.3f}  (n={int(wk['n_src'])})")
        print(f"Most variable : k={int(vk['k'])}  within_std={vk['within_std']:.3f}  (n={int(vk['n_src'])})")
    if worst_combo is not None:
        print(f"Worst combo   : score={worst_combo[0]*scale:.3f}  k={worst_combo[3]}  "
              f"source={worst_combo[1]}")

    trend = None
    if pw is not None:
        trend = pw.copy()
        if friedman is not None:
            for kk, vv in friedman.items():
                trend[f"friedman_{kk}"] = vv
    return res, pd.DataFrame(per_src_rows), trend


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="macgyver_combo", choices=list(DATASETS))
    ap.add_argument("--root", default=str(PROJECT_ROOT),
                    help="project folder (default: BENCH_ROOT or the repo)")
    ap.add_argument("--outputs", default=None, help="answer-file root (default <root>/outputs)")
    ap.add_argument("--gold", default=None, help="fallback gold xlsx (default: the dataset's, under --root)")
    ap.add_argument("--sample-tag", default="")
    ap.add_argument("--model", default="",
                    help="model field of the answer file names, matched exactly "
                         "(e.g. gpt-4.1, Qwen3-32B, gpt-5.4-mini_effort-low)")
    ap.add_argument("--score-col", default="judge_overall",
                    help="judge score column (default judge_overall, what api_judge.py writes). "
                         "Pass an empty string to use token recall instead.")
    ap.add_argument("--rubrics", nargs="+", default=None,
                    help="extra per-rubric columns; default: this dataset's three")
    ap.add_argument("--max-k", type=int, default=4)
    ap.add_argument("--min-n", type=int, default=30,
                    help="levels with fewer problems are flagged low-n (default: 30)")
    ap.add_argument("--n-perm", type=int, default=N_PERM,
                    help=f"sign assignments of the permutation test (default: {N_PERM})")
    ap.add_argument("--seed", type=int, default=SEED,
                    help=f"seed of the permutation test (default: {SEED})")
    ap.add_argument("--baseline-k", type=int, default=None,
                    help="k folder holding the original baseline (auto by dataset)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--no-fixed-cohort", action="store_true")
    g.add_argument("--fixed-cohort-k", type=int, default=None, metavar="K")
    args = ap.parse_args()
    if args.outputs is None:
        args.outputs = str(Path(args.root) / "outputs")

    cfg = DATASETS[args.dataset]
    if args.baseline_k is None:
        args.baseline_k = cfg["baseline_k"]
    if not args.score_col:
        args.score_col = None
    print(f"dataset {args.dataset} | baseline k{args.baseline_k} | "
          f"score col {args.score_col or 'token recall'}")

    gl = {}
    gold_path = Path(args.gold) if args.gold else Path(args.root) / cfg["fallback_gold_file"]
    try:
        gdf = pd.read_excel(gold_path)
        gid = cfg["fallback_id"] if cfg["fallback_id"] in gdf.columns else gdf.columns[0]
        gsol = cfg["fallback_sol"] if cfg["fallback_sol"] in gdf.columns else gdf.columns[-1]
        gl = dict(zip(gdf[gid].astype(str), gdf[gsol].fillna("").astype(str)))
        print(f"  fallback gold: {gold_path.name} ({len(gl)} entries)")
    except Exception as e:
        print(f"  [info] fallback gold not loaded ({e}); the per-row gold columns "
              f"are used for the combo datasets.")

    max_k, cohort = args.max_k, None
    if args.no_fixed_cohort:
        print("[cohort] disabled: each k uses its own problem set\n")
    elif args.fixed_cohort_k is not None:
        k = args.fixed_cohort_k
        cdf = load(str(Path(args.outputs) / f"{args.dataset}_k{k}" / "symbolic"
                       / f"*{args.sample_tag}*_answers.xlsx"), args.model)
        if cdf is None or len(cdf) == 0:
            raise SystemExit(f"--fixed-cohort-k: no symbolic answers at k={k}.")
        cohort = set(cdf[get_id_col(cdf, cfg)].astype(str))
        max_k = k
        print(f"[fixed-cohort-k] {len(cohort)} problems survive to k={k}\n")
    else:
        cohort = build_intersection_cohort(args, cfg, max_k)

    cols = [args.score_col]
    extra = args.rubrics if args.rubrics is not None else cfg["rubrics"]
    cols += [r for r in extra if r and r.lower() != "none" and r != args.score_col]

    for cur_col in cols:
        if len(cols) > 1:
            print(f"\n{'='*70}\n  {'TOKEN RECALL' if cur_col is None else cur_col}\n{'='*70}")
        res, per_src, trend = run_one(args, cfg, gl, cohort, max_k, cur_col)
        if res is None:
            continue
        tag = ("_cohort" if cohort is not None else "")
        tag += ("_" + re.sub(r"[^0-9A-Za-z.\-]+", "_", cur_col)) if cur_col else ""
        tag += ("_" + re.sub(r"[^0-9A-Za-z.\-]+", "_", args.model)) if args.model else ""
        o = Path(args.outputs)
        res.to_csv(o / f"per_k_variance_{args.dataset}{tag}.csv", index=False)
        per_src.to_csv(o / f"per_source_variance_{args.dataset}{tag}.csv", index=False)
        print(f"\nSaved -> {o}/per_k_variance_{args.dataset}{tag}.csv")
        print(f"Saved -> {o}/per_source_variance_{args.dataset}{tag}.csv")
        if trend is not None:
            trend.to_csv(o / f"per_k_trend_{args.dataset}{tag}.csv", index=False)
            print(f"Saved -> {o}/per_k_trend_{args.dataset}{tag}.csv")


if __name__ == "__main__":
    main()