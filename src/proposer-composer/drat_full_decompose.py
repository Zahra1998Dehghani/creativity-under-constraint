#!/usr/bin/env python3
"""Embedding divergence and official DRAT score for every judged (composer, proposer) cell.

Scores the judged sample of each item, so DRAT and judge scores refer to the
same response; writes one table per cell and one per response.

Usage:   python drat_full_decompose.py   (run from the proposer-composer root)
"""
import argparse, glob, json, os, re
import numpy as np, pandas as pd

Q, N_MIN, POOL_N, POOL_SEED = 0.90, 3, 5000, 0
MODEL = "sentence-transformers/all-mpnet-base-v2"
FINAL = "drat/outputs/final"
OUT_CELL = "drat_full_decompose.csv"
OUT_RESP = "drat_full_responses.csv"


def noun_pool(n=POOL_N, seed=POOL_SEED):
    import random, nltk
    try:
        from nltk.corpus import wordnet as wn; wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet"); from nltk.corpus import wordnet as wn
    w = sorted({l.name().replace("_", " ") for s in wn.all_synsets("n")
                for l in s.lemmas() if l.name().isalpha() and len(l.name()) > 2})
    return random.Random(seed).sample(w, min(n, len(w)))


def anchor_table():
    """Return {id: (a1, a2, a3, a4)} read from a pipe_mlm sheet."""
    for f in sorted(glob.glob("drat/outputs/pipe_mlm_*__*.xlsx")):
        d = pd.read_excel(f)
        if {"id", "a1", "a2", "a3", "a4"} <= set(d.columns):
            return {str(r.id): [str(r.a1), str(r.a2), str(r.a3), str(r.a4)] for r in d.itertuples()}
    raise SystemExit("no pipe_mlm sheet with id/a1..a4 columns found")


def parse_nouns(cell):
    try:
        v = json.loads(cell)
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
    except Exception:
        pass
    return [w.strip(" \"'") for w in re.split(r"[,\n]", str(cell)) if w.strip(" \"'")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default=FINAL, help="folder of the judged files")
    ap.add_argument("--quantile", type=float, default=Q)
    ap.add_argument("--n-min", type=int, default=N_MIN)
    ap.add_argument("--pool-n", type=int, default=POOL_N)
    ap.add_argument("--pool-seed", type=int, default=POOL_SEED)
    ap.add_argument("--out-cell", default=OUT_CELL)
    ap.add_argument("--out-resp", default=OUT_RESP)
    args = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(MODEL)
    emb = lambda ws: enc.encode(list(ws), batch_size=256, convert_to_numpy=True,
                                show_progress_bar=False, normalize_embeddings=True)

    anch = anchor_table()
    files = sorted(glob.glob(f"{args.final}/*__*.xlsx"))
    if not files:
        raise SystemExit(f"no sheets in {args.final}/")
    print(f"{len(files)} cells, {len(anch)} items")

    sheets, vocab = {}, set(a for v in anch.values() for a in v)
    for f in files:
        d = pd.read_excel(f)
        sheets[f] = d
        for c in d["nouns"]:
            vocab.update(parse_nouns(c))
    vocab = sorted(vocab)
    V = emb(vocab); idx = {w: i for i, w in enumerate(vocab)}
    Pv = emb(noun_pool(args.pool_n, args.pool_seed))
    print(f"{len(vocab)} unique nouns embedded")

    tau = {}
    for iid, a in anch.items():
        A = V[[idx[x] for x in a]]
        tau[iid] = float(np.quantile((Pv @ A.T).max(axis=1), args.quantile))

    def one(iid, nouns):
        ws = [w for w in nouns if w in idx]
        if not ws or iid not in anch:
            return None
        low = [w.lower() for w in ws]
        A = V[[idx[x] for x in anch[iid]]]; W = V[[idx[x] for x in ws]]
        u = (W @ A.T).max(axis=1)
        d_all, d_min = np.nan, np.nan
        if len(ws) > 1:
            C = W @ W.T
            off = (1 - C)[~np.eye(len(ws), dtype=bool)]
            d_all, d_min = float(off.mean()), float(off.min())
        keep = u > tau[iid]; S = W[keep]; m = int(keep.sum())
        ech = float((u[keep] > 0.99).mean() * 100) if m else np.nan
        drat = 0.0
        if m >= args.n_min:
            C = S @ S.T
            drat = 100 * float((1 - C)[~np.eye(m, dtype=bool)].mean())
        return dict(u=float(u.mean()), m=m, dall=d_all, dmin=d_min, echo=ech, drat=drat,
                    n_nouns=len(ws), dup=1.0 - len(set(low)) / len(low))

    cells, resp = [], []
    for f in files:
        comp, prop = os.path.basename(f)[:-5].split("__", 1)
        d = sheets[f]
        acc = []
        for r in d.itertuples():
            v = one(str(r.id), parse_nouns(r.nouns))
            if v is None:
                continue
            acc.append(v)
            resp.append(dict(composer=comp, proposer=prop, id=str(r.id),
                             judge=float(getattr(r, "avg_anchor_score", np.nan)),
                             div=v["dall"], min_pair=v["dmin"],
                             n_nouns=v["n_nouns"], dup_rate=v["dup"]))
        if not acc:
            continue
        g = lambda k: float(np.nanmean([x[k] for x in acc]))
        cells.append(dict(composer=comp, proposer=prop, n_items=len(acc),
                          judge=float(pd.to_numeric(d["avg_anchor_score"], errors="coerce").mean()),
                          drat=g("drat"), div_all=g("dall"), div_min_item=float(
                              np.nanmin([x["dall"] for x in acc])),
                          surv=g("m"), echo=g("echo")))

    cd = pd.DataFrame(cells).sort_values(["composer", "proposer"])
    rd = pd.DataFrame(resp)
    cd.to_csv(args.out_cell, index=False); rd.to_csv(args.out_resp, index=False)

    print(f"\n-> {args.out_cell}  ({len(cd)} cells)")
    print("  cell-mean div  %.4f - %.4f   (mean %.4f, sd %.4f)" %
          (cd.div_all.min(), cd.div_all.max(), cd.div_all.mean(), cd.div_all.std()))
    print("  judge          %.2f - %.2f" % (cd.judge.min(), cd.judge.max()))

    print(f"\n-> {args.out_resp}  ({len(rd)} responses)")
    q = rd.div.quantile([0.001, 0.01, 0.05, 0.25, 0.5]).round(3).to_dict()
    print("  per-response div: min %.3f  p0.1%% %.3f  p1%% %.3f  p5%% %.3f  median %.3f" %
          (rd.div.min(), q[0.001], q[0.01], q[0.05], q[0.5]))
    for t in (0.40, 0.50, 0.60):
        n = int((rd.div < t).sum())
        print(f"  responses with mean pairwise distance < {t:.2f}: {n} "
              f"({100*n/len(rd):.2f}%)")
    print("  responses containing an exact repeated noun: %d (%.2f%%)" %
          ((rd.dup_rate > 0).sum(), 100 * (rd.dup_rate > 0).mean()))
    print("  closest pair within a response: min %.3f, median %.3f" %
          (rd.min_pair.min(), rd.min_pair.median()))

    try:
        from scipy import stats
        print()
        for lab, s in [("all", cd)] + [(c, cd[cd.composer == c]) for c in sorted(cd.composer.unique())]:
            r, p = stats.pearsonr(s.judge, s.drat)
            rho, pp = stats.spearmanr(s.judge, s.drat)
            print(f"  corr(judge, drat) {lab:8s} n={len(s):3d}  "
                  f"pearson r={r:+.2f} (p={p:.1g})   spearman rho={rho:+.2f} (p={pp:.1g})")
    except ImportError:
        print("scipy not installed; correlations skipped")


if __name__ == "__main__":
    main()