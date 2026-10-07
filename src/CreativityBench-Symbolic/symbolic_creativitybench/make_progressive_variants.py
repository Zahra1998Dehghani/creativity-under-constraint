#!/usr/bin/env python3
"""
Build progressive symbolic variants of CreativityBench: for a sample with N
swappable slots, variant k renames the first k objects (the recipient is never
renamed). Writes one changes_kNN.jsonl per level plus metadata.

Usage:
    python make_progressive_variants.py [--max-k K] [--input creativitybench.jsonl]
    python progressive_to_xlsx.py
"""
import argparse
import json
import random
from collections import Counter
from pathlib import Path

import make_symbolic_variants as V
from creativitybench_common import (
    build_signature_pools, is_coherent_substitution as is_coherent,
    load_source_examples, normalize_name, print_vocabulary_counts, DATASET_NAME,
)


def _choose(swap_slots):
    """Pick one deterministic replacement per slot, without repeats within a category."""
    chosen = {}
    used = {}
    for s in swap_slots:
        seen = used.setdefault(s["category"], set())
        pick = next((c for c in s["cands"] if normalize_name(c) not in seen), s["cands"][0])
        seen.add(normalize_name(pick))
        chosen[s["name"]] = pick
    return chosen


def progressive_for_sample(ex, signature_pools, max_k=None, solution_mode=V.SOLUTION_MODE_DEFAULT,
                           group_match=V.GROUP_MATCH_DEFAULT):
    V.check_solution_mode(solution_mode)
    swap, recipient_name = V.swappable_slots(ex, signature_pools, ordered=True, group_match=group_match)
    fixed = []
    if solution_mode == "exclude":
        swap, fixed = V.partition_by_solution(ex, swap)
    fixed_names = [s["name"] for s in fixed]
    if not swap:
        return [], "no_swappable_slot"
    chosen = _choose(swap)
    N = len(swap)
    if max_k:
        N = min(N, max_k)

    out = []
    for k in range(1, N + 1):
        active = swap[:k]
        mapping = {s["name"]: chosen[s["name"]] for s in active}
        nv = V.apply_mapping(ex, mapping, recipient_name, solution_mode=solution_mode)

        recipient_new = mapping.get(recipient_name, "")
        coherent, reason = is_coherent(nv["task"], recipient_new or " ".join(mapping.values()), ex.get("task", ""))
        if not coherent:
            continue
        if not V.reads_correctly(V.variant_text(ex), V.variant_text(nv), mapping):
            continue

        sid = f"{ex.get('task_id')}_k{k}"
        nv["task_id"] = sid
        record = {"task_id": sid, "scenario": nv.get("scenario"), "task": nv.get("task"),
                  "environment": nv.get("environment"), "solution": nv.get("solution"),
                  "problem": nv.get("problem")}
        meta = {"source_task_id": ex.get("task_id"), "symbolic_task_id": sid,
                "n_changes": k, "n_swappable": len(swap),
                "is_all": k == len(swap), "solution_fixed": list(fixed_names),
                "changed": dict(mapping)}
        cmp = {"source_task_id": ex.get("task_id"), "symbolic_task_id": sid,
               "n_changes": k, "n_swappable": len(swap), "is_all": k == len(swap),
               "changed": dict(mapping),
               "task_before": ex.get("task"), "task_after": nv.get("task"),
               "solution_before": ex.get("solution"), "solution_after": nv.get("solution")}
        out.append({"k": k, "record": record, "meta": meta, "cmp": cmp})
    return out, None


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--input", type=Path, default=None,
                   help="local .json/.jsonl export of the dataset (default: download "
                        f"{DATASET_NAME} from Hugging Face)")
    p.add_argument("--out-dir", type=Path, default=V.DEFAULT_OUT_DIR / "progressive")
    p.add_argument("--max-k", type=int, default=None, help="cap on k (default: all slots)")
    p.add_argument("--seed", type=int, default=V.DEFAULT_SEED)
    p.add_argument("--solution-mode", choices=V.SOLUTION_MODES, default=V.SOLUTION_MODE_DEFAULT,
                   help="rewrite (default): every slot is swappable and the solution is "
                        "rewritten with the same map; exclude: objects named in the gold "
                        "solution are held fixed and the solution text is left unchanged")
    p.add_argument("--group-match", choices=V.GROUP_MATCH_MODES, default=V.GROUP_MATCH_DEFAULT,
                   help="head (default): an item is matched to its synonym "
                        "group by its full name, or by its head noun when the full name is not "
                        "a group member, so the head noun is preserved under the swap; full: "
                        "only an item whose full name is a group member is swappable")
    args = p.parse_args()
    run(load_source_examples(args.input), args.out_dir, max_k=args.max_k, seed=args.seed,
        solution_mode=args.solution_mode, group_match=args.group_match)


def run(rows, out_dir, max_k=None, seed=V.DEFAULT_SEED, solution_mode=V.SOLUTION_MODE_DEFAULT,
        group_match=V.GROUP_MATCH_DEFAULT):
    """Write progressive variants for ``rows`` to ``out_dir`` and return {k: n_variants}."""
    V.check_solution_mode(solution_mode)
    V.check_group_match(group_match)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)   # candidate-list shuffling inside swappable_slots
    print_vocabulary_counts()
    signature_pools = build_signature_pools(rows)

    by_k = {}          # k -> list[record]
    all_changed = []   # each sample's max-k record
    metas, cmps = [], []
    n_swap_hist = Counter()
    skips = 0
    producing = 0

    for ex in rows:
        variants, reason = progressive_for_sample(ex, signature_pools, max_k=max_k,
                                                  solution_mode=solution_mode,
                                                  group_match=group_match)
        if not variants:
            skips += 1
            continue
        producing += 1
        n_swap_hist[variants[-1]["meta"]["n_swappable"]] += 1
        for v in variants:
            by_k.setdefault(v["k"], []).append(v["record"])
            metas.append(v["meta"])
            cmps.append(v["cmp"])
        # the highest-k variant is the "all replaced" one for this sample
        all_changed.append(variants[-1]["record"])

    for k in sorted(by_k):
        with open(out_dir / f"changes_k{k:02d}.jsonl", "w", encoding="utf-8") as f:
            for r in by_k[k]:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "changes_all.jsonl", "w", encoding="utf-8") as f:
        for r in all_changed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "progressive_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=2, ensure_ascii=False)
    with open(out_dir / "progressive_comparison.jsonl", "w", encoding="utf-8") as f:
        for c in cmps:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    total = sum(len(v) for v in by_k.values())
    n_solution_changed = sum(1 for c in cmps if c["solution_after"] != c["solution_before"])
    if solution_mode == "exclude" and n_solution_changed:
        raise RuntimeError(f"solution_mode='exclude' but {n_solution_changed} variants have a "
                           f"solution that differs from the source")
    print(f"Solution mode                      : {solution_mode}")
    print(f"Group match                        : {group_match}")
    print(f"Source samples producing variants : {producing}")
    print(f"Skipped (no swappable slot)        : {skips}")
    print(f"Total progressive variants         : {total}")
    print(f"Solution differs from source       : {n_solution_changed}")
    print("\nVariants per level k (k objects changed):")
    for k in sorted(by_k):
        print(f"  k={k:2d} : {len(by_k[k]):5d}  -> changes_k{k:02d}.jsonl")
    print(f"\nchanges_all.jsonl (all slots changed per sample): {len(all_changed)}")
    print("\nSamples by # swappable slots:")
    for n in sorted(n_swap_hist):
        print(f"  {n:2d} swappable : {n_swap_hist[n]} samples")
    print(f"\nAll files written to: {out_dir}/")
    return {k: len(v) for k, v in by_k.items()}


if __name__ == "__main__":
    main()
