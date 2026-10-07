#!/usr/bin/env python3
"""Build OMEGA symbolic variants matched to each original on arithmetic difficulty.

Each value slot takes the candidate value whose carries and digit variety are closest to the
original's; the assembled question gets its answer recomputed and must pass the generator's
checks, else the closest whole candidate is kept. Deterministic for a seed.

    python regen_variants_matched.py --src variants5p --dst variants5p_matched --seed 42
"""
from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd

import make_omega_bench as M
import variant_profile as V

VARIETY_WEIGHT = 0.5      # weight of the digit-variety term in the feature distance
AREA_SCALE = 8            # an area variant stays within this factor of the original's (the solver's rule)
GCD_MIN = 2               # the gcd of a variant is non-trivial (the solver's rule)
PASSES = 3                # visits of the slot groups in the per-slot selection
TOL = 0.1                 # feature distance to the original within which no slot is returned to its value
MODES = ("slots", "whole")


def feats(subset, q):
    """Return (mean add carries, mean mul carries, digit variety) of the slot values of q, or None when not parsed."""
    texts = V.slot_texts(subset, q)
    if texts is None:
        return None
    vals = V.slot_ints(texts)
    add, mul, _ = V.pair_carries(vals)
    return (add, mul, V.digit_variety(vals))


def dist(f, g):
    return abs(f[0] - g[0]) + abs(f[1] - g[1]) + VARIETY_WEIGHT * abs(f[2] - g[2])


def group_distance(texts, texts0, group):
    """Return the distance of the current slot values to the original's on the pairs that touch `group`."""
    v, v0 = V.slot_ints(texts), V.slot_ints(texts0)
    add, mul, _ = V.pair_carries(v, set(group))
    add0, mul0, _ = V.pair_carries(v0, set(group))
    return abs(add - add0) + abs(mul - mul0) + VARIETY_WEIGHT * abs(V.digit_variety(v) - V.digit_variety(v0))


def candidate_pool(solver, q0, a0, rng, attempts):
    """Return the distinct candidate variants (question, answer) from `attempts` solver draws, in draw order."""
    out, seen = [], set()
    for _ in range(attempts):
        try:
            res = solver(q0, a0, random.Random(rng.randint(0, 2 ** 31 - 1)))
        except Exception:
            res = None
        if not res or res[0] == q0 or res[0] in seen:
            continue
        seen.add(res[0])
        out.append((res[0], res[1]))
    return out


def slot_groups(subset, texts0, cand_texts):
    """Return the slot groups replaced together (joint gcd operands, repeated values); other slots stand alone."""
    n = len(texts0)
    if subset in V.JOINT_SUBSETS:
        return [list(range(n))]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if texts0[i] == texts0[j] and all(c[i] == c[j] for c in cand_texts):
                parent[find(j)] = find(i)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return [groups[k] for k in sorted(groups, key=lambda k: groups[k][0])]


def total_distance(texts, texts0):
    """Return the feature distance of slot values `texts` to the original's (carries per pair and digit variety)."""
    v, v0 = V.slot_ints(texts), V.slot_ints(texts0)
    add, mul, _ = V.pair_carries(v)
    add0, mul0, _ = V.pair_carries(v0)
    return abs(add - add0) + abs(mul - mul0) + VARIETY_WEIGHT * abs(V.digit_variety(v) - V.digit_variety(v0))


def _place(cur, g, t):
    trial = list(cur)
    for i, ti in zip(g, t):
        trial[i] = ti
    return trial


def _greedy(cur, texts0, pools, passes):
    """Pick, group by group, the replacement with the smallest group_distance; return the slot texts and choices."""
    choice = {}
    for _ in range(passes):
        changed = False
        for g, pool in pools:
            best, best_t, best_d = None, None, None
            for t in pool:
                trial = _place(cur, g, t)
                d = group_distance(trial, texts0, g)
                if best_d is None or d < best_d:
                    best, best_t, best_d = trial, t, d
            if best is not None and best != cur:
                cur, choice[tuple(g)], changed = best, best_t, True
        if not changed:
            break
    return cur, choice


def choose_slot_values(subset, texts0, cand_texts, used=None, passes=PASSES, tol=TOL):
    """Choose a replacement per slot group, then revert groups while that brings the profile closer to the original's.

    Returns the slot texts and {group: chosen values} for the replaced groups."""
    used = used or {}
    pools = []
    for g in slot_groups(subset, texts0, cand_texts):
        orig = tuple(texts0[i] for i in g)
        pool, seen = [], set()
        for c in cand_texts:
            t = tuple(c[i] for i in g)
            if t != orig and t not in seen:
                seen.add(t)
                pool.append(t)
        fresh = [t for t in pool if t not in used.get(tuple(g), set())]
        if pool:
            pools.append((g, fresh or pool))
    cur, choice = _greedy(list(texts0), texts0, pools, passes)
    active = [(g, pool) for g, pool in pools if tuple(g) in choice]
    while len(active) > 1:
        d_cur = total_distance(cur, texts0)
        if d_cur <= tol:
            break
        best_g, best_d = None, d_cur
        for g, _ in active:
            d = total_distance(_place(cur, g, tuple(texts0[i] for i in g)), texts0)
            if d < best_d:
                best_g, best_d = g, d
        if best_g is None:
            break
        cur = _place(cur, best_g, tuple(texts0[i] for i in best_g))
        del choice[tuple(best_g)]
        active = [(g, pool) for g, pool in active if g != best_g]
        cur, again = _greedy(cur, texts0, active, passes)
        choice.update(again)
    return cur, choice


def compose(q0, spans, texts):
    """Return q0 with the slot spans replaced by `texts`."""
    out = q0
    for (s, e), t in sorted(zip(spans, texts), reverse=True):
        out = out[:s] + t + out[e:]
    return out


def accepted(subset, q, a, a0, q0=None):
    """Return whether a variant passes the generator's acceptance rules: gcd, area scale, structure and verifier."""
    if a is None:
        return False
    if q0 is not None and not M.variant_structure_kept(subset, q0, q):
        return False
    try:
        if subset == "arithmetic_gcd" and int(float(a)) < GCD_MIN:
            return False
        if subset == "algebra_func_area" and abs(float(a)) > AREA_SCALE * max(abs(float(a0)), 1.0):
            return False
    except ValueError:
        return False
    return not M.verifier_disputes(subset, q, a)


def assemble(subset, q0, a0, texts0, spans0, cand_texts, used=None, tol=TOL):
    """Return the per-slot variant of q0 as (question, answer, {group: values}), or None when it is not accepted."""
    chosen, choice = choose_slot_values(subset, texts0, cand_texts, used, tol=tol)
    if chosen == list(texts0):
        return None
    q = compose(q0, spans0, chosen)
    if q == q0 or V.slot_texts(subset, q) != chosen or V.structure(chosen) != V.structure(texts0):
        return None
    a = M.recompute_answer(subset, q, a0)
    return (q, a, choice) if accepted(subset, q, a, a0, q0) else None


def matched_variants(subset, q0, a0, rng, n_var, attempts, tol=TOL):
    """Return n_var (question, answer, applied, distance, mode) tuples for one problem.

    mode is 'slots' for an assembled variant, 'whole' for a kept candidate, None when not applied."""
    out, seen, used = [], set(), {}
    solver = M.SOLVERS.get(subset)
    usable = solver is not None and M.gold_reproduced(subset, q0, a0)
    spans0 = V.slot_spans(subset, q0) if usable else None
    texts0 = None if spans0 is None else [q0[s:e] for s, e in spans0]
    f0 = feats(subset, q0) if usable else None
    for _ in range(n_var):
        chosen = None
        if usable:
            cands = candidate_pool(solver, q0, a0, rng, attempts)
            ranked = []
            if texts0:
                aligned = [(c, V.slot_texts(subset, c[0])) for c in cands]
                cand_texts = [t for _, t in aligned if t is not None and len(t) == len(texts0)]
                built = assemble(subset, q0, a0, texts0, spans0, cand_texts, used, tol) if cand_texts else None
                if built is not None and built[0] not in seen:
                    ranked.append((built[0], built[1], "slots", built[2]))
            whole = []
            for c in cands:
                if not accepted(subset, c[0], c[1], a0, q0):
                    continue
                fv = feats(subset, c[0])
                whole.append((0.0 if (f0 is None or fv is None) else dist(fv, f0), c))
            ranked += [(c[0], c[1], "whole", None) for _, c in sorted(whole, key=lambda x: x[0])]
            for q, a, mode, choice in ranked:
                if q not in seen:
                    chosen = (q, a, mode)
                    for g, t in (choice or {}).items():
                        used.setdefault(g, set()).add(t)
                    break
        if chosen:
            q, a, mode = chosen
            seen.add(q)
            fv = feats(subset, q)
            d = 0.0 if (f0 is None or fv is None) else dist(fv, f0)
            out.append((q, a, True, d, mode))
        else:
            out.append((q0, a0, False, None, None))
    return out


def run(src: Path, dst: Path, n_var: int, seed: int, attempts: int, tol: float) -> pd.DataFrame:
    o = pd.read_excel(src / "omega_original.xlsx")
    master = random.Random(seed)
    rows, n_applied, n_matched, n_problems = [], 0, 0, 0
    modes = {m: 0 for m in MODES}
    for r in o.itertuples():
        sub, q0, a0 = str(r.subset), str(r.question), str(r.answer)
        vs = matched_variants(sub, q0, a0, master, n_var, attempts, tol)
        n_problems += any(v[2] for v in vs)
        for v_idx, (sq, sa, applied, d, mode) in enumerate(vs):
            n_applied += applied
            n_matched += bool(applied and d is not None and d <= tol)
            if mode:
                modes[mode] += 1
            rows.append({"id": f"{r.id}_variant_{v_idx}", "subset": sub,
                         "split": getattr(r, "split", "test_in"),
                         "symbolic_applied": applied, "variant_idx": v_idx,
                         "question": sq, "answer": sa})
    df = pd.DataFrame(rows)[["id", "subset", "split", "symbolic_applied", "variant_idx", "question", "answer"]]
    dst.mkdir(parents=True, exist_ok=True)
    df.to_excel(dst / "omega_symbolic.xlsx", index=False)
    if (src / "omega_original.xlsx").resolve() != (dst / "omega_original.xlsx").resolve():
        shutil.copy(src / "omega_original.xlsx", dst / "omega_original.xlsx")
        if (src / "omega_noop_original.xlsx").exists():
            shutil.copy(src / "omega_noop_original.xlsx", dst / "omega_noop_original.xlsx")
    # NoOp distractors for the new symbolic questions, one per row, seeded by id
    noop = df.copy()
    noop["question"] = [M._noop(q, random.Random(f"{seed}|{i}"), subset=s)
                        for q, i, s in zip(df["question"], df["id"], df["subset"])]
    noop.to_excel(dst / "omega_noop_symbolic.xlsx", index=False)
    print(f"wrote {dst}/omega_symbolic.xlsx  rows={len(df)}  problems with variants={n_problems}/{len(o)}  "
          f"variants applied={n_applied}  assembled per slot={modes['slots']}  whole candidates={modes['whole']}  "
          f"within tolerance {tol}={n_matched}")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=Path("variants5p"))
    ap.add_argument("--dst", type=Path, default=Path("variants5p_matched"))
    ap.add_argument("--n-var", type=int, default=M.N_VARIANTS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--attempts", type=int, default=80, help="candidate variants drawn per kept variant")
    ap.add_argument("--tol", type=float, default=TOL,
                    help="feature distance to the original (carries per pair and digit variety) within "
                         "which no slot is returned to its original value")
    a = ap.parse_args()
    run(a.src, a.dst, a.n_var, a.seed, a.attempts, a.tol)


if __name__ == "__main__":
    main()
