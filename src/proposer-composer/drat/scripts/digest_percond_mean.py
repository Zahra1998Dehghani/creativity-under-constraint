#!/usr/bin/env python3
"""Per-condition transfer table: mean over proposers and best proposer per mode.

Each cell is tested against the composer alone with a paired sign-flip test.
Prints the table and LaTeX rows and writes $DRAT_OUTPUTS/percond_mean_<bench>.csv.

Usage:
    python3 drat/scripts/digest_percond_mean.py [bench ...]   (default: omega omnimath)
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc  # noqa: E402

ROOT = os.environ.get("DRAT_OUTPUTS", "drat/outputs")
MET = {"omega": "strict_success", "omnimath": "strict_success",
       "macgyver": "judge_score", "creativitybench": "judge_score"}
MODES = ["plain", "ssot", "ce"]
COMPOSERS = ["olmo32", "qwen32"]


def load(f):
    s = pd.read_excel(f, sheet_name=None)
    return s.get("per_item", list(s.values())[0])


def perm_p(d, n=10000, seed=0):
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    return float((np.sum(np.abs((signs * d).mean(axis=1)) >= obs) + 1) / (n + 1))


def best_index(per_prop):
    """Return the index of the highest value, the first one on a tie."""
    return int(np.argmax(np.asarray(per_prop, dtype=float)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench", nargs="*", default=["omega", "omnimath"],
                    help="benchmarks (default: omega omnimath)")
    ap.add_argument("--root", default=ROOT, help="output root (default: $DRAT_OUTPUTS or drat/outputs)")
    ap.add_argument("--n-perm", type=int, default=10000, help="sign-flip permutations")
    ap.add_argument("--seed", type=int, default=0, help="seed of the permutation test")
    ap.add_argument("--allow-regex-method", action="store_true",
                    help="use the regex prefilter (final/) for method conditions without a final_mj/ file")
    args = ap.parse_args()
    bad = [b for b in args.bench if b not in MET]
    if bad:
        ap.error(f"unknown benchmark(s) {bad}; expected from {list(MET)}")
    root = args.root

    for bench in args.bench:
        met = MET[bench]
        names = oc.scored_files(root, bench, args.allow_regex_method)
        vec = {}
        for nm, f in names.items():
            p = nm[:-5].split("__")
            if len(p) != 3:
                continue
            try:
                x = load(f)
            except Exception:
                continue
            if met not in x.columns:
                continue
            s = pd.to_numeric(x[met], errors="coerce").astype(float)
            s.index = x["id"].astype(str) if "id" in x.columns else range(len(x))
            vec[tuple(p)] = s

        vs = sorted({v for (v, c, p) in vec if all((v, c, "none") in vec for c in COMPOSERS)})
        recs, latex = [], []
        print(f"\n########## {bench}  (metric={met}) ##########")
        print(f"cells: {len(vec)}  conditions: {len(vs)}")
        print(f"{'condition':<16}" + "".join(f"{c[:4]+'-'+m:>22}" for c in COMPOSERS for m in MODES))
        for v in vs:
            cells, line = [], []
            for c in COMPOSERS:
                b = vec[(v, c, "none")]
                for m in MODES:
                    ps = sorted(p for (vv, cc, p) in vec if vv == v and cc == c
                                and p != "none" and p.rsplit("_", 1)[-1] == m)
                    if not ps:
                        cells.append(None)
                        line.append(f"{'MISSING':>22}")
                        continue
                    al = [vec[(v, c, p)].reindex(b.index) for p in ps]
                    M = pd.concat(al, axis=1)
                    per_prop = M.mean(axis=0) * 100
                    bi = best_index(per_prop.values)
                    base = float(b.mean()) * 100
                    best_v, mean_v = float(per_prop.iloc[bi]), float(per_prop.mean())
                    d_best = (al[bi] - b).dropna().values
                    d_mean = (M.mean(axis=1) - b).dropna().values
                    pb = perm_p(d_best, args.n_perm, args.seed) if len(d_best) else 1.0
                    pm = perm_p(d_mean, args.n_perm, args.seed) if len(d_mean) else 1.0
                    cells.append(dict(base=base, mean=mean_v, best=best_v, win=ps[bi],
                                      lift_mean=mean_v - base, lift_best=best_v - base,
                                      p_mean=pm, p_best=pb, n_prop=len(ps)))
                    line.append(f"{mean_v:8.1f}/{best_v:6.1f}{'*' if pb < .05 else ' '}"
                                f"{'m' if pm < .05 else ' '}".rjust(22))
                    recs.append(dict(bench=bench, condition=v, composer=c, mode=m, **cells[-1]))
            print(f"{v:<16}" + "".join(line))

            def cell(x):
                if x is None:
                    return "--"
                f = lambda val, lift, sig: (r"\bvs{\uph{%.1f}}{%s}" %
                                            (lift, (r"\textbf{%.1f}" % val) if sig else ("%.1f" % val)))
                return f(x["mean"], x["lift_mean"], x["p_mean"] < .05) + r" & " + \
                    f(x["best"], x["lift_best"], x["p_best"] < .05)
            row = v.replace("_", r"\_") + " & "
            row += " & ".join(
                ("%.1f & " % cells[i * 3]["base"]) + " & ".join(cell(cells[i * 3 + j]) for j in range(3))
                if cells[i * 3] else "--" for i in range(len(COMPOSERS)))
            latex.append(row + r" \\")
        pd.DataFrame(recs).to_csv(f"{root}/percond_mean_{bench}.csv", index=False)
        print("\nlegend: mean/best   * = best significant   m = mean significant")
        print(f"\n=== LaTeX rows ({bench}); each mode is two columns: mean, best ===")
        for r in latex:
            print(r)
        print(f"\nsaved -> {root}/percond_mean_{bench}.csv")


if __name__ == "__main__":
    main()
