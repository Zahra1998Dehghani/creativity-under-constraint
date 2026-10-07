#!/usr/bin/env python3
"""Inference FLOPs of the proposer-composer harness relative to the composer alone.

With KV caching: alone = P_c (Q + D_a), harness = P_p (Q + S) + P_c (Q + S + D_h).
Writes $DRAT_OUTPUTS/compute_budget2_<bench>.csv.

Usage:
    python3 drat/scripts/compute_budget2.py [bench ...]   (default: omega omnimath)
    python3 drat/scripts/compute_budget2.py omega --composer-params gpt41=200 --n-items 200
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("DRAT_OUTPUTS", "drat/outputs")
PARAMS = {"sm135": 0.135, "gpt2": 0.124, "gpt2_genre": 0.124,
          "olmo1b": 1.0, "q17": 1.7, "sm3": 3.0, "sm3t": 3.0, "phi4mi": 3.8, "phi4mr": 3.8,
          "self_olmo32": 32.0, "self_qwen32": 32.0, "self": 32.0}


def pp(tag):
    base = tag.rsplit("_", 1)[0] if tag.rsplit("_", 1)[-1] in ("plain", "ssot", "ce") else tag
    return PARAMS.get(base)


def parse_params(pairs, default):
    """Return a size lookup from key=billions pairs; unknown keys get the default."""
    out = {}
    for x in pairs or []:
        k, _, v = x.partition("=")
        if not v:
            raise SystemExit(f"--composer-params expects key=billions, got {x!r}")
        out[k.strip()] = float(v)
    return lambda c: out.get(c, default)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", nargs="*", default=["omega", "omnimath"])
    ap.add_argument("--root", default=ROOT, help="output root (default: $DRAT_OUTPUTS or drat/outputs)")
    ap.add_argument("--tokenizer", default="Qwen/Qwen3-32B",
                    help="tokenizer used to count Q and S for every model")
    ap.add_argument("--n-items", type=int, default=40,
                    help="rows of each sketch file used for Q and S (0 = all)")
    ap.add_argument("--default-composer-params", type=float, default=32.0,
                    help="composer size in billions for keys not in --composer-params")
    ap.add_argument("--composer-params", nargs="*", default=[],
                    help="per-composer sizes in billions, key=value (e.g. gpt41=200)")
    args = ap.parse_args()
    PC = parse_params(args.composer_params, args.default_composer_params)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    nt = lambda s: len(tok(str(s), add_special_tokens=False)["input_ids"])

    for bench in args.bench:
        sk = {}
        for f in sorted(glob.glob(f"{args.root}/{bench}/sk/*.xlsx")):
            stem = os.path.basename(f)[:-5]
            if "__" not in stem:
                continue
            v, p = stem.split("__", 1)
            try:
                d = pd.read_excel(f, usecols=["question", "sketches"])
            except Exception:
                continue
            if args.n_items > 0:
                d = d.head(args.n_items)
            sk[(v, p)] = (float(np.mean([nt(x) for x in d["sketches"]])),
                          float(np.mean([nt(x) for x in d["question"]])))
        D = {}
        for f in sorted(glob.glob(f"{args.root}/{bench}/syn/*.xlsx")):
            parts = os.path.basename(f)[:-5].split("__")
            if len(parts) != 3:
                continue
            try:
                d = pd.read_excel(f, usecols=["gen_tokens"])
            except Exception:
                continue
            D[tuple(parts)] = float(pd.to_numeric(d["gen_tokens"], errors="coerce").mean())
        rows = []
        for (v, c, p), Dh in D.items():
            if p == "none" or (v, c, "none") not in D or (v, p) not in sk:
                continue
            Pp = pp(p)
            if Pp is None:
                continue
            Pc = PC(c)
            S, Q = sk[(v, p)]
            Da = D[(v, c, "none")]
            alone = Pc * (Q + Da)
            harness = Pp * (Q + S) + Pc * (Q + S + Dh)
            dec_a, dec_h = Pc * Da, Pp * S + Pc * Dh
            kstar = (harness / Pc - Q) / Da if Da > 0 else np.inf
            rows.append(dict(composer=c, proposer=p, variant=v, P_c=Pc, Q=Q, S=S, D_alone=Da, D_harn=Dh,
                             ratio=harness / alone, dec_ratio=dec_h / dec_a if dec_a > 0 else np.inf,
                             prop_share=Pp * (Q + S) / (harness - alone) if harness > alone else np.nan,
                             prefill_share=Pc * S / (harness - alone) if harness > alone else np.nan,
                             k_matched=kstar))
        R = pd.DataFrame(rows)
        print(f"\n[{bench}] sketch files: {len(sk)}  composer files: {len(D)}  "
              f"(variant, composer, proposer) cells: {len(R)}")
        if R.empty:
            print(f"{bench}: nothing")
            continue
        R.to_csv(f"{args.root}/compute_budget2_{bench}.csv", index=False)
        print(f"########## {bench} (KV-cached) ##########")
        print(f"{'composer':9s} {'P_c':>5s} {'Q':>6s} {'S':>6s} {'D_a':>6s} {'D_h':>6s} "
              f"{'FLOPs x':>8s} {'decode x':>9s} {'prop%':>6s} {'prefill%':>9s} {'k*':>8s}")
        for c, g in R.groupby("composer"):
            print(f"{c:9s} {g.P_c.iloc[0]:5.0f} {g.Q.mean():6.0f} {g.S.mean():6.0f} {g.D_alone.mean():6.0f} "
                  f"{g.D_harn.mean():6.0f} {g.ratio.mean():8.2f} {g.dec_ratio.mean():9.2f} "
                  f"{100*g.prop_share.mean():5.0f}% {100*g.prefill_share.mean():8.0f}% "
                  f"{g.k_matched.mean():8.1f}")


if __name__ == "__main__":
    main()
