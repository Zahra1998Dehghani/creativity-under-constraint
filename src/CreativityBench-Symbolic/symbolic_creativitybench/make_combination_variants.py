#!/usr/bin/env python3
"""
Build combination symbolic variants of CreativityBench: for each sampled source
and k = 1..max_k, rename up to --combos distinct sets of k objects (never the
recipient). Sources with identical problem text are deduplicated first.

Usage:
    python make_combination_variants.py --num-sources 200 --max-k 4 --combos 10 --seed 0
    python make_combination_variants.py --solution-mode exclude ...
    python make_combination_variants.py --input creativitybench.jsonl ...   # offline
"""
import argparse
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import make_symbolic_variants as V
from creativitybench_common import (
    build_problem, build_signature_pools, is_coherent_substitution as is_coherent,
    load_source_examples, normalize_name, print_vocabulary_counts, DATASET_NAME,
)

# Candidate draws per (source, k) before the draw for that k stops.
MAX_ATTEMPTS = 5000

# Default study design: number of distinct sources, max k and combinations per (source, k).
DEFAULT_MAX_K = 4
DEFAULT_COMBOS = 10
DEFAULT_NUM_SOURCES = 200
DEFAULT_SEED = 0


def _make_mapping(subset, rng):
    used, mapping = {}, {}
    for s in subset:
        seen = used.setdefault(s["category"], set())
        cands = [c for c in s["cands"] if normalize_name(c) not in seen]
        if not cands:
            return None
        pick = rng.choice(cands)
        seen.add(normalize_name(pick))
        mapping[s["name"]] = pick
    return mapping


def distinct_combinations(swap, k):
    """Return an upper bound on the distinct size-``k`` combinations over ``swap``."""
    if k > len(swap):
        return 0
    return sum(math.prod(len(s["cands"]) for s in subset)
               for subset in itertools.combinations(swap, k))


def source_is_eligible(ex, swap, max_k, n_combos, min_slots=None,
                       solution_mode=V.SOLUTION_MODE_DEFAULT):
    """Return (eligible, free_slots, reason) for a source; it needs ``n_combos`` combinations at each k."""
    V.check_solution_mode(solution_mode)
    if min_slots is None:
        min_slots = max_k
    free = swap
    if solution_mode == "exclude":
        free, _ = V.partition_by_solution(ex, swap)
    if len(free) < min_slots:
        return False, free, f"{len(free)} swappable slot(s) < {min_slots}"
    if solution_mode == "exclude":
        for k in range(1, max_k + 1):
            d = distinct_combinations(free, k)
            if d < n_combos:
                return False, free, f"{d} distinct combination(s) < {n_combos} at k={k}"
    return True, free, None


def combinations_for_sample(ex, swap, recipient_name, max_k=DEFAULT_MAX_K, n_combos=DEFAULT_COMBOS,
                            seed=DEFAULT_SEED,
                            solution_mode=V.SOLUTION_MODE_DEFAULT, max_attempts=MAX_ATTEMPTS,
                            report=None):
    """Draw the combination variants of one source; per-k draw stats go to ``report`` if given."""
    V.check_solution_mode(solution_mode)
    fixed = []
    if solution_mode == "exclude":
        swap, fixed = V.partition_by_solution(ex, swap)
    fixed_names = [s["name"] for s in fixed]
    N = len(swap)
    Kmax = min(N, max_k) if max_k else N
    levels = range(1, (max_k if max_k else N) + 1)
    rng = random.Random(f"{ex.get('task_id')}|{seed}")
    out = []
    for k in levels:
        stats = {"wanted": n_combos, "made": 0, "attempts": 0,
                 "distinct": distinct_combinations(swap, k), "rejected": Counter(),
                 "n_swappable": N, "n_solution_fixed": len(fixed_names), "shortfall": None}
        if report is not None:
            report[k] = stats
        if k > Kmax:
            stats["shortfall"] = (f"only {N} swappable slot(s)"
                                  + (f" after holding {len(fixed_names)} named in the solution"
                                     if fixed_names else ""))
            continue
        seen_sigs = set()
        while stats["made"] < n_combos and stats["attempts"] < max_attempts \
                and len(seen_sigs) < stats["distinct"]:
            stats["attempts"] += 1
            subset = rng.sample(swap, k)
            mapping = _make_mapping(subset, rng)
            if mapping is None:
                stats["rejected"]["category_collision"] += 1
                continue
            sig = frozenset((normalize_name(n_), normalize_name(v))
                            for n_, v in mapping.items())
            if sig in seen_sigs:
                stats["rejected"]["duplicate"] += 1
                continue
            seen_sigs.add(sig)
            nv = V.apply_mapping(ex, mapping, recipient_name, solution_mode=solution_mode)
            recipient_new = mapping.get(recipient_name, "")
            coherent, reason = is_coherent(nv["task"],
                                           recipient_new or " ".join(mapping.values()),
                                           ex.get("task", ""))
            if not coherent:
                stats["rejected"][f"incoherent:{reason}"] += 1
                continue
            issue = V.readability_issue(V.variant_text(ex), V.variant_text(nv), mapping)
            if issue is not None:
                stats["rejected"][f"unreadable:{issue}"] += 1
                continue
            stats["made"] += 1
            cc = stats["made"]
            sid = f"{ex.get('task_id')}_k{k}_c{cc}"
            nv["task_id"] = sid
            record = {"task_id": sid, "source_task_id": ex.get("task_id"),
                      "n_changes": k, "combo": cc, "n_swappable": N,
                      "n_solution_fixed": len(fixed_names),
                      "scenario": nv.get("scenario"), "task": nv.get("task"),
                      "environment": nv.get("environment"),
                      "solution": nv.get("solution"), "problem": nv.get("problem")}
            meta = {"source_task_id": ex.get("task_id"), "symbolic_task_id": sid,
                    "n_changes": k, "combo": cc, "n_swappable": N,
                    "solution_fixed": list(fixed_names),
                    "changed": dict(mapping)}
            cmp = {"source_task_id": ex.get("task_id"), "symbolic_task_id": sid,
                   "n_changes": k, "combo": cc, "n_swappable": N,
                   "solution_fixed": list(fixed_names),
                   "changed": dict(mapping),
                   "task_before": ex.get("task"), "task_after": nv.get("task"),
                   "solution_before": ex.get("solution"), "solution_after": nv.get("solution")}
            out.append({"k": k, "combo": cc, "record": record, "meta": meta, "cmp": cmp,
                        "changed": dict(mapping)})
        if stats["made"] < n_combos:
            if stats["distinct"] < n_combos:
                stats["shortfall"] = (f"{stats['distinct']} distinct combination(s) exist "
                                      f"for {N} swappable slot(s)")
            elif len(seen_sigs) >= stats["distinct"]:
                stats["shortfall"] = (f"all {stats['distinct']} distinct combinations were "
                                      f"drawn and {stats['distinct'] - stats['made']} rejected")
            elif stats["attempts"] >= max_attempts:
                stats["shortfall"] = f"attempt budget of {max_attempts} exhausted"
            else:
                stats["shortfall"] = "draw stopped early"
    return out


# Dedup
def _problem_key(ex) -> str:
    """Return a key for the prompt text the model sees."""
    p = ex.get("problem") or build_problem(ex)
    return " ".join(str(p).split()).lower()


def dedupe_eligible(eligible, verbose=True):
    """Keep one source per distinct problem (the smallest task_id)."""
    groups = defaultdict(list)
    for tup in eligible:
        groups[_problem_key(tup[0])].append(tup)
    out = []
    for _, g in groups.items():
        g.sort(key=lambda t: str(t[0].get("task_id")))
        out.append(g[0])
    out.sort(key=lambda t: str(t[0].get("task_id")))
    if verbose:
        sizes = Counter(len(g) for g in groups.values())
        print(f"Distinct problems among eligible   : {len(out)}")
        print(f"  duplicate-group sizes            : {dict(sorted(sizes.items()))}")
        print(f"  rows discarded as duplicates     : {len(eligible) - len(out)}")
    return out


def build_parser():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=None,
                   help="local .json/.jsonl export of the dataset (default: download "
                        f"{DATASET_NAME} from Hugging Face)")
    p.add_argument("--out-dir", type=Path, default=V.DEFAULT_OUT_DIR / "combinations_dedup")
    p.add_argument("--max-k", type=int, default=DEFAULT_MAX_K,
                   help=f"levels k = 1..max-k (default {DEFAULT_MAX_K})")
    p.add_argument("--combos", type=int, default=DEFAULT_COMBOS,
                   help=f"combinations per (source, k) (default {DEFAULT_COMBOS})")
    p.add_argument("--num-sources", type=int, default=DEFAULT_NUM_SOURCES,
                   help=f"distinct source problems to sample (default {DEFAULT_NUM_SOURCES})")
    p.add_argument("--min-slots", type=int, default=None,
                   help="eligibility threshold on swappable slots (free slots in exclude mode; "
                        "default: --max-k)")
    p.add_argument("--seed", type=int, default=DEFAULT_SEED,
                   help=f"seed of the source sample and of every per-problem draw (default {DEFAULT_SEED})")
    p.add_argument("--solution-mode", choices=V.SOLUTION_MODES, default=V.SOLUTION_MODE_DEFAULT,
                   help="rewrite (default): every slot is swappable and the solution is "
                        "rewritten with the same map; exclude: objects named in the gold "
                        "solution are held fixed and the solution text is left unchanged")
    p.add_argument("--group-match", choices=V.GROUP_MATCH_MODES, default=V.GROUP_MATCH_DEFAULT,
                   help="head (default): an item is matched to its synonym "
                        "group by its full name, or by its head noun when the full name is not "
                        "a group member, so the head noun is preserved under the swap; full: "
                        "only an item whose full name is a group member is swappable")
    p.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS,
                   help=f"candidate draws per (source, k) (default {MAX_ATTEMPTS})")
    p.add_argument("--no-dedupe", action="store_true",
                   help="keep every eligible row as a separate source")
    p.add_argument("--report-only", action="store_true",
                   help="stop after printing pool sizes; generate nothing")
    return p


def main():
    args = build_parser().parse_args()

    run(load_source_examples(args.input), args.out_dir, max_k=args.max_k,
        n_combos=args.combos, num_sources=args.num_sources, min_slots=args.min_slots,
        seed=args.seed, dedupe=not args.no_dedupe, report_only=args.report_only,
        solution_mode=args.solution_mode, max_attempts=args.max_attempts,
        group_match=args.group_match)


def run(rows, out_dir, max_k=DEFAULT_MAX_K, n_combos=DEFAULT_COMBOS, num_sources=DEFAULT_NUM_SOURCES,
        min_slots=None, seed=DEFAULT_SEED, dedupe=True, report_only=False,
        solution_mode=V.SOLUTION_MODE_DEFAULT,
        max_attempts=MAX_ATTEMPTS, group_match=V.GROUP_MATCH_DEFAULT):
    """Write combination variants for ``rows`` to ``out_dir`` and return {k: n_variants}."""
    import pandas as pd

    V.check_solution_mode(solution_mode)
    V.check_group_match(group_match)
    out_dir = Path(out_dir)
    if min_slots is None:
        min_slots = max_k
    if min_slots < max_k:
        raise SystemExit(f"--min-slots ({min_slots}) must be >= --max-k ({max_k}).")

    print(f"solution mode  : {solution_mode}")
    print(f"group match    : {group_match}")
    print(f"dedupe sources : {dedupe}")
    print(f"output dir     : {out_dir}")
    vocabulary = print_vocabulary_counts()

    # Sampling and per-problem draws use their own generators; the global one
    # is seeded too so nothing else varies between runs.
    random.seed(seed)
    signature_pools = build_signature_pools(rows)

    eligible = []
    ineligible = Counter()
    for ex in rows:
        swap, recipient_name = V.swappable_slots(ex, signature_pools, ordered=True, shuffle=False,
                                                 group_match=group_match)
        ok, _, reason = source_is_eligible(ex, swap, max_k, n_combos, min_slots, solution_mode)
        if ok:
            eligible.append((ex, swap, recipient_name))
        else:
            ineligible[reason.split(" at k=")[0] if "distinct" in reason else "too few slots"] += 1

    rule = (f">= {min_slots} free swappable slots after holding the solution's objects "
            f"and >= {n_combos} distinct combinations at every k <= {max_k}"
            if solution_mode == "exclude" else f">= {min_slots} swappable slots")
    slot_rule = ("an item is matched to its synonym group by its full name or else by its head noun"
                 if group_match == "head" else
                 "an item is a swappable slot only when its full name is a member of a synonym group")
    print(f"Sources total                      : {len(rows)}")
    print(f"Swappable slot (group match {group_match}): {slot_rule}")
    print(f"Eligibility rule                   : {rule}")
    print(f"Eligible                           : {len(eligible)}")
    if solution_mode == "exclude":
        print(f"  not eligible: too few free slots : {ineligible['too few slots']}")
        print(f"  not eligible: too few combos     : "
              f"{sum(c for r, c in ineligible.items() if r != 'too few slots')}")
    n_eligible = len(eligible)

    if dedupe:
        eligible = dedupe_eligible(eligible)

    if len(eligible) < num_sources:
        raise SystemExit(
            f"Only {len(eligible)} {'distinct ' if dedupe else ''}sources available; "
            f"cannot sample {num_sources}. Lower --num-sources or --min-slots.")

    if report_only:
        print(f"\n--report-only: could sample {num_sources} of {len(eligible)}. Stopping.")
        return {}

    rng = random.Random(seed)
    sampled = rng.sample(eligible, num_sources)

    # the sample must be distinct by construction
    keys = {_problem_key(ex) for ex, _, _ in sampled}
    print(f"Sampled sources                    : {len(sampled)}")
    print(f"  distinct problems in the sample  : {len(keys)}"
          f"{'  <-- OK' if len(keys) == len(sampled) else '  *** STILL DUPLICATED ***'}")

    by_k = defaultdict(list)
    metas, cmps = [], []
    n_swap_hist = Counter()
    n_fixed_hist = Counter()
    src_per_k = defaultdict(set)
    rejected = Counter()
    shortfalls = []

    for ex, swap, recipient_name in sampled:
        report = {}
        for v in combinations_for_sample(ex, swap, recipient_name, max_k=max_k,
                                         n_combos=n_combos, seed=seed,
                                         solution_mode=solution_mode,
                                         max_attempts=max_attempts, report=report):
            by_k[v["k"]].append((v["record"], v["changed"]))
            metas.append(v["meta"])
            cmps.append(v["cmp"])
            src_per_k[v["k"]].add(ex.get("task_id"))
        for k, st in sorted(report.items()):
            rejected.update(st["rejected"])
            if st["made"] < st["wanted"]:
                shortfalls.append({"source_task_id": ex.get("task_id"), "k": k,
                                   "made": st["made"], "wanted": st["wanted"],
                                   "n_swappable": st["n_swappable"],
                                   "n_solution_fixed": st["n_solution_fixed"],
                                   "distinct": st["distinct"], "attempts": st["attempts"],
                                   "rejected": dict(st["rejected"]), "reason": st["shortfall"]})
        first = next(iter(report.values()), None)
        n_swap_hist[first["n_swappable"] if first else len(swap)] += 1
        n_fixed_hist[first["n_solution_fixed"] if first else 0] += 1

    n_solution_changed = sum(1 for c in cmps if c["solution_after"] != c["solution_before"])
    if solution_mode == "exclude" and n_solution_changed:
        raise RuntimeError(f"solution_mode='exclude' but {n_solution_changed} variants have a "
                           f"solution that differs from the source")

    out_dir.mkdir(parents=True, exist_ok=True)
    xlsx_dir = out_dir / "xlsx_clean"
    xlsx_dir.mkdir(parents=True, exist_ok=True)

    all_records = []
    for k in sorted(by_k):
        with open(out_dir / f"combos_k{k:02d}.jsonl", "w", encoding="utf-8") as f:
            for r, _ in by_k[k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                all_records.append(r)
        # Slim xlsx for the inference scripts; task_id is the source id so it
        # joins to CreativityBench.xlsx.
        rowsx = [{
            "task_id":          r["source_task_id"],
            "variant_id":       r["task_id"],
            "problem":          r["problem"],
            "num_changes":      r["n_changes"],
            "combo":            r["combo"],
            "n_swappable":      r["n_swappable"],
            "changed":          json.dumps(ch, ensure_ascii=False),
            # gold solution: unchanged in exclude mode, rewritten in rewrite mode
            "solution_variant": (json.dumps(r["solution"], ensure_ascii=False)
                                 if not isinstance(r["solution"], str) else r["solution"]),
        } for r, ch in by_k[k]]
        pd.DataFrame(rowsx).to_excel(xlsx_dir / f"creativitybench_combo_k{k:02d}.xlsx",
                                     index=False)

    with open(out_dir / "combos_all.jsonl", "w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "combinations_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2, ensure_ascii=False)
    with open(out_dir / "combinations_comparison.jsonl", "w", encoding="utf-8") as f:
        for c in cmps:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    # reproducible source list for the inference runs
    src_ids = sorted(str(ex.get("task_id")) for ex, _, _ in sampled)
    (out_dir / f"sample_ids_creativitybench_combo_n{len(src_ids)}_seed{seed}.json").write_text(
        json.dumps({"dataset": "creativitybench_combo", "n": len(src_ids),
                    "seed": seed, "ids": src_ids}, indent=2), encoding="utf-8")

    per_k = {k: len(by_k[k]) for k in sorted(by_k)}
    summary = {
        "settings": {"solution_mode": solution_mode, "group_match": group_match,
                     "max_k": max_k, "combos": n_combos,
                     "num_sources": num_sources, "min_slots": min_slots, "seed": seed,
                     "dedupe": dedupe, "max_attempts": max_attempts},
        "eligibility_rule": rule,
        "vocabulary": vocabulary,
        "sources_total": len(rows), "eligible": n_eligible, "distinct_eligible": len(eligible),
        "sampled": len(sampled),
        "variants_per_k": per_k, "sources_per_k": {k: len(src_per_k[k]) for k in sorted(by_k)},
        "total_variants": sum(per_k.values()),
        "sampled_by_swappable_slots": dict(sorted(n_swap_hist.items())),
        "sampled_by_solution_fixed_slots": dict(sorted(n_fixed_hist.items())),
        "rejected_draws": dict(rejected.most_common()),
        "solution_changed": n_solution_changed,
        "shortfalls": shortfalls,
    }
    with open(out_dir / "combinations_report.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nTotal combination variants         : {summary['total_variants']}")
    print("\nPer level k:  #variants  (#sources)  avg combos/source")
    for k in sorted(by_k):
        nsrc = len(src_per_k[k])
        print(f"  k={k:2d} : {len(by_k[k]):6d}   ({nsrc:5d} sources)   "
              f"{len(by_k[k])/nsrc if nsrc else 0:4.1f}")
    print("\nSampled sources by # swappable slots"
          + (" (after holding the solution's objects)" if solution_mode == "exclude" else "") + ":")
    for n in sorted(n_swap_hist):
        print(f"  {n:2d} swappable : {n_swap_hist[n]}")
    if solution_mode == "exclude":
        print("\nSampled sources by # slots held fixed because the solution names them:")
        for n in sorted(n_fixed_hist):
            print(f"  {n:2d} fixed : {n_fixed_hist[n]}")
    print("\nRejected draws by reason:")
    for r, c in rejected.most_common():
        print(f"  {r}: {c}")
    print(f"\nVariants whose solution differs from the source: {n_solution_changed}")
    print(f"\n(source, k) pairs below --combos={n_combos}: {len(shortfalls)}")
    for s in shortfalls:
        print(f"  {s['source_task_id']} k={s['k']}: {s['made']}/{s['wanted']} - {s['reason']}")
    print(f"\nWritten to : {out_dir}/")
    print(f"xlsx       : {xlsx_dir}/")
    print(f"report     : {out_dir / 'combinations_report.json'}")
    return per_k


if __name__ == "__main__":
    main()
