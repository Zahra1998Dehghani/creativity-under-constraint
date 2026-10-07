#!/usr/bin/env python3
"""Paired significance of each proposer condition against its composer's __none baseline.

Reports the avg_score lift with a bootstrap CI and a sign-flip permutation
p-value; --pair A B also compares two conditions item by item.

Usage:
    python drat/scripts/stats_report.py   (from the proposer-composer root)
    python drat/scripts/stats_report.py --dir drat/outputs/teacher_ablation/final --pair sm3_ce_t17 sm3_ce_t32
"""
import argparse, glob, json, os
import numpy as np, pandas as pd


def load(f):
    j = pd.read_excel(f)
    per_avg = dict(zip(j["id"], j["avg_anchor_score"].astype(float)))
    per_sum = dict(zip(j["id"], [sum(json.loads(s)) if isinstance(s, str) else 0 for s in j["scores"]]))
    return per_avg, per_sum


def load_dir(d):
    data = {}
    for f in sorted(glob.glob(os.path.join(d, "*.xlsx"))):
        name = os.path.basename(f)[:-5]
        if "__" not in name:
            continue
        c, p = name.split("__", 1)
        data[(c, p)] = load(f)
    return data


def signflip_p(d, rng, n_perm):
    """Two-sided paired sign-flip permutation p-value of the mean of d."""
    signs = rng.choice([-1, 1], size=(n_perm, len(d)))
    return float(np.mean(np.abs((signs * d).mean(1)) >= abs(d.mean())))


def paired(a, b, rng, n_perm):
    """Return the mean of a[i] - b[i] over common items, its permutation p-value and n."""
    ids = [i for i in a if i in b]
    d = np.array([a[i] - b[i] for i in ids])
    return float(d.mean()), signflip_p(d, rng, n_perm), len(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="drat/outputs/final", help="folder of the judged files")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--pair", nargs=2, metavar=("A", "B"), default=None,
                    help="also compare condition A with condition B, paired by item")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    data = load_dir(args.dir)
    comps = sorted({c for c, _ in data})
    for comp in comps:
        if (comp, "none") not in data: print(f"[{comp}] no __none baseline yet"); continue
        bavg, bsum = data[(comp, "none")]
        print(f"\n===== {comp}  (baseline none: avg={np.mean(list(bavg.values())):.3f}, "
              f"wsum={int(sum(bsum.values()))}, wsum_item={sum(bsum.values())/len(bsum):.2f}) =====")
        print(f"{'proposer':16s} {'avg':>6s} {'wsum':>6s} {'ws/it':>6s} {'lift':>7s} {'95% CI':>18s} {'p_perm':>7s}  sig")
        for (c, p), (pavg, psum) in sorted(data.items(), key=lambda kv: -np.mean(list(kv[1][0].values()))):
            if c != comp or p == "none": continue
            ids = [i for i in pavg if i in bavg]
            d = np.array([pavg[i] - bavg[i] for i in ids])
            lift = d.mean()
            bs = d[rng.integers(0, len(d), (args.n_boot, len(d)))].mean(1)
            lo, hi = np.percentile(bs, 2.5), np.percentile(bs, 97.5)
            pperm = signflip_p(d, rng, args.n_perm)
            star = "**" if pperm < 0.01 else "*" if pperm < 0.05 else ""
            print(f"{p:16s} {np.mean(list(pavg.values())):6.3f} {int(sum(psum.values())):6d} "
                  f"{sum(psum.values())/len(psum):6.2f} {lift:+7.3f} [{lo:+.3f},{hi:+.3f}] {pperm:7.4f}  {star}")
    print("\n* p<0.05  ** p<0.01 (paired sign-flip permutation on per-item avg_score vs baseline)")
    print("wsum & wsum_item are the same data rescaled -> same significance as avg_score's test.")

    if args.pair:
        a, b = args.pair
        prng = np.random.default_rng(args.seed)
        print(f"\n===== paired comparison: {a} - {b} "
              f"(sign-flip permutation, {args.n_perm} draws, two-sided, seed {args.seed}) =====")
        print(f"{'composer':16s} {'n':>4s} {'mean A':>7s} {'mean B':>7s} {'A - B':>7s} {'p_perm':>7s}")
        found = False
        for comp in comps:
            if (comp, a) not in data or (comp, b) not in data:
                continue
            found = True
            pa, pb = data[(comp, a)][0], data[(comp, b)][0]
            diff, p, n = paired(pa, pb, prng, args.n_perm)
            print(f"{comp:16s} {n:4d} {np.mean([pa[i] for i in pa if i in pb]):7.3f} "
                  f"{np.mean([pb[i] for i in pb if i in pa]):7.3f} {diff:+7.3f} {p:7.4f}")
        if not found:
            print(f"no composer has both {a} and {b} in {args.dir}")


if __name__ == "__main__":
    main()
