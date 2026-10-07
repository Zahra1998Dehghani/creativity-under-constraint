#!/usr/bin/env python3
"""
Dry-check the OMEGA constraint batch before submission.

Builds the same requests as inference/closed_source_inference.py and reports rows per
condition, total requests, whether the conditions share one id set, and the estimated cost.
The batch JSONL is written to outputs/ for inspection; nothing is uploaded.

    python preview_omega_constraint.py \\
        --model-name gpt-4.1 --constraint-dir bench200_all3 \\
        --sample-ids-file outputs/sample_ids_omega_constraint_n200_seed42.json \\
        --max-output-tokens 2048 --temperature 0 --top-p 1
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "inference"))
import closed_source_inference as OI  # noqa: E402

GRID_CONDITIONS = ["baseline", "length", "method", "char",
                   "length_method", "length_char", "method_char", "all"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-name", default="gpt-4.1")
    p.add_argument("--constraint-dir", type=Path, default=Path("bench200_all3"))
    p.add_argument("--conditions", nargs="+", default=GRID_CONDITIONS,
                   help="conditions to preview (default: baseline + the 7 constraint conditions)")
    p.add_argument("--sample-ids-file", type=Path, default=None)
    p.add_argument("--sample-n", type=int, default=200)
    p.add_argument("--sample-seed", type=int, default=42)
    p.add_argument("--max-output-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--reasoning-effort", default="low")
    p.add_argument("--output-dir", type=Path, default=Path("outputs"))
    a = p.parse_args()
    a.dataset_name = "omega_constraint"
    a.resume = False
    a.retry_errors_only = False
    a.reasoning_max_tokens = 0
    a.system_prompt = None
    a.system_role = "system"
    a._provider = "openai"
    if a.sample_ids_file and not a.sample_ids_file.exists():
        print(f"[note] {a.sample_ids_file} not found -> falling back to intersection of sheets")
        a.sample_ids_file = None
    return a


def main():
    a = parse_args()
    loaded, output_files = OI.build_omega_constraint_loaded(a)

    print(f"\n{'condition':16s} {'rows':>5}   output_file")
    print("-" * 90)
    total, id_sets = 0, {}
    for c, (df, _) in loaded.items():
        total += len(df)
        id_sets[c] = set(df["id"].astype(str))
        print(f"{c:16s} {len(df):>5}   {output_files[c]}")
    print("-" * 90)
    print(f"TOTAL API REQUESTS : {total}   ({len(loaded)} conditions)")

    base = id_sets[next(iter(id_sets))]
    same = all(s == base for s in id_sets.values())
    print(f"same id set across all conditions: {same}   (|ids| = {len(base)})")
    if not same:
        for c, s in id_sets.items():
            miss = len(base ^ s)
            if miss:
                print(f"  [warn] {c} differs from baseline by {miss} ids")

    payload = []
    for v, (df, pcol) in loaded.items():
        for idx, row in df.iterrows():
            prompt = OI.build_prompt(str(row.get(pcol) or ""), a.dataset_name)
            body   = OI.build_api_kwargs(a, prompt)
            payload.append({"custom_id": f"{v}__idx{idx}", "method": "POST",
                            "url": "/v1/chat/completions", "body": body})

    print(f"\nrequests built     : {len(payload)}")
    try:
        std = OI._estimate_cost(a, len(payload))
        print(f"est cost (standard): ${std:.4f}")
        print(f"est cost (batch)   : ${std * 0.5:.4f}")
    except Exception:
        pass

    a.output_dir.mkdir(parents=True, exist_ok=True)
    prev = a.output_dir / "PREVIEW_omega_constraint_requests.jsonl"
    prev.write_text("\n".join(json.dumps(r) for r in payload), encoding="utf-8")
    print(f"\nwrote preview JSONL -> {prev}   (inspect; NOT uploaded)")

    print("\n--- sample request (first row) ---")
    print(json.dumps(payload[0], indent=2)[:1400])
    print("\n--- sanity: the prompt actually fed to the model (first baseline row) ---")
    first_df = loaded[next(iter(loaded))][0]
    print(OI.build_prompt(str(first_df.iloc[0]["question"]), "omega_constraint")[:800])


if __name__ == "__main__":
    main()
