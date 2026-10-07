#!/usr/bin/env python3
"""Official DRAT score (Schapiro et al., arXiv:2605.13450) of the pipeline outputs.

Mean pairwise embedding distance of the nouns that pass an anchor-relevance
threshold, reported next to the rubric judge score; writes drat/outputs/drat_official_scores.csv.

Usage:  python drat/scripts/drat_official_score.py [composer ...] [--agg mean|rep0]   (default: olmo32 qwen32)
"""
from __future__ import annotations
import argparse, glob, json, os
import numpy as np, pandas as pd

Q, N_MIN, POOL_N, POOL_SEED = 0.90, 3, 5000, 0
MODEL = "sentence-transformers/all-mpnet-base-v2"


def noun_pool(n=POOL_N, seed=POOL_SEED):
    import random, nltk
    try:
        from nltk.corpus import wordnet as wn
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet")
        from nltk.corpus import wordnet as wn
    words = sorted({l.name().replace("_", " ")
                    for s in wn.all_synsets("n") for l in s.lemmas()
                    if l.name().isalpha() and len(l.name()) > 2})
    return random.Random(seed).sample(words, min(n, len(words)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("composers", nargs="*", default=["olmo32", "qwen32"])
    ap.add_argument("--agg", choices=["mean", "rep0"], default="mean",
                    help="DRAT score correlated with the judge: mean over samples or sample 0")
    ap.add_argument("--quantile", type=float, default=Q)
    ap.add_argument("--n-min", type=int, default=N_MIN)
    ap.add_argument("--pool-n", type=int, default=POOL_N)
    ap.add_argument("--pool-seed", type=int, default=POOL_SEED)
    args = ap.parse_args()
    COMPOSERS = args.composers
    from sentence_transformers import SentenceTransformer
    print(f"[drat] loading {MODEL} ...", flush=True)
    enc = SentenceTransformer(MODEL)
    embed = lambda ws: enc.encode(list(ws), batch_size=256, convert_to_numpy=True,
                                  show_progress_bar=False, normalize_embeddings=True)

    pool = noun_pool(args.pool_n, args.pool_seed)
    print(f"[drat] noun pool P: {len(pool)} words", flush=True)
    Pv = embed(pool)

    files = []
    for c in COMPOSERS:
        files += sorted(glob.glob(f"drat/outputs/pipe_mlm_{c}__*.xlsx"))
    if not files:
        raise SystemExit("no pipe_mlm_*.xlsx found")
    print(f"[drat] {len(files)} condition files", flush=True)

    vocab, anchors_by_item, per_file = set(), {}, {}
    for f in files:
        d = pd.read_excel(f); per_file[f] = d
        for r in d.itertuples():
            a = [str(x) for x in (r.a1, r.a2, r.a3, r.a4)]
            anchors_by_item[str(r.id)] = a
            vocab.update(a)
            for rep in json.loads(r.samples):
                vocab.update(str(w) for w in rep if str(w).strip())
    vocab = sorted(vocab)
    print(f"[drat] embedding {len(vocab)} distinct words ...", flush=True)
    V = embed(vocab)
    idx = {w: i for i, w in enumerate(vocab)}

    tau = {}
    for iid, a in anchors_by_item.items():
        A = V[[idx[x] for x in a]]
        tau[iid] = float(np.quantile((Pv @ A.T).max(axis=1), args.quantile))

    def score_response(iid, nouns):
        ws = [str(w) for w in nouns if str(w).strip() and str(w) in idx]
        if not ws:
            return 0.0, 0
        A = V[[idx[x] for x in anchors_by_item[iid]]]
        W = V[[idx[x] for x in ws]]
        keep = (W @ A.T).max(axis=1) > tau[iid]
        S = W[keep]; m = int(keep.sum())
        if m < args.n_min:
            return 0.0, m
        C = S @ S.T
        return float(100.0 * (1.0 - C)[~np.eye(m, dtype=bool)].mean()), m

    rows = []
    for f in files:
        base = os.path.basename(f)[:-5]
        comp, prop = base.replace("pipe_mlm_", "").split("__", 1)
        d = per_file[f]
        rep0, allr, surv, zeros, n_resp = [], [], [], 0, 0
        for r in d.itertuples():
            iid = str(r.id)
            per = [score_response(iid, x) for x in json.loads(r.samples)]
            if per:
                rep0.append(per[0][0])
                allr.append(float(np.mean([p[0] for p in per])))
                surv.append(float(np.mean([p[1] for p in per])))
                zeros += sum(1 for p in per if p[1] < args.n_min)
                n_resp += len(per)
        fin = f"drat/outputs/final/{comp}__{prop}.xlsx"
        judge = (float(pd.read_excel(fin)["avg_anchor_score"].mean())
                 if os.path.exists(fin) else np.nan)
        rows.append(dict(composer=comp, proposer=prop, judge=judge,
                         drat_rep0=float(np.mean(rep0)) if rep0 else np.nan,
                         drat_all=float(np.mean(allr)) if allr else np.nan,
                         survivors=float(np.mean(surv)) if surv else np.nan,
                         pct_floored=100.0 * zeros / max(n_resp, 1)))
        print(f"  {base:44s} judge={judge:6.3f}  DRAT={rows[-1]['drat_all']:6.2f}  "
              f"surv={rows[-1]['survivors']:.1f}/10", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv("drat/outputs/drat_official_scores.csv", index=False)

    for c in COMPOSERS:
        sub = df[df.composer == c].sort_values("judge", ascending=False)
        if sub.empty: continue
        print(f"\n===== {c}: ranked by JUDGE score =====")
        print(f"{'proposer':20s} {'judge':>6s} {'DRAT':>7s} {'DRATrep0':>9s} "
              f"{'surv':>5s} {'%floor':>7s}")
        for r in sub.itertuples():
            print(f"{r.proposer:20s} {r.judge:6.3f} {r.drat_all:7.2f} "
                  f"{r.drat_rep0:9.2f} {r.survivors:5.1f} {r.pct_floored:7.1f}")
        col = "drat_all" if args.agg == "mean" else "drat_rep0"
        v = sub.dropna(subset=["judge", col])
        if len(v) > 2:
            from scipy.stats import spearmanr, pearsonr
            sp = spearmanr(v.judge, v[col])
            print(f"\n  judge vs DRAT ({col}):  spearman rho = {sp.correlation:+.3f} (p = {sp.pvalue:.2g})   "
                  f"pearson r = {pearsonr(v.judge, v[col])[0]:+.3f}   (n = {len(v)})")

    print("\nsaved -> drat/outputs/drat_official_scores.csv")


if __name__ == "__main__":
    main()
