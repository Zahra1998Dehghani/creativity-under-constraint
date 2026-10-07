#!/usr/bin/env python3
"""Build the TSV manifests for the proposer x composer grid of one benchmark.

The sbatch arrays index these files by $SLURM_ARRAY_TASK_ID.

Usage:
    python drat/scripts/build_omega_manifests.py --variants ce --include-ce
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import models as M
import omega_common as oc

# tag -> (hf id, sketch flags, label), from models.py; same weights as the DRAT run
PROPOSERS = {t: (M.PROPOSERS[t][0], M.PROPOSERS[t][3], M.PROPOSERS[t][4]) for t in M.PROPOSERS}
COMPOSERS = {t: M.COMPOSERS[t][0] for t in M.COMPOSERS}
# DRAT ce checkpoints, reused unchanged here: LoRA adapters go next to the base
# model, full fine-tunes replace the model path.
CE_ADAPTER = {t: M.PROPOSERS[t][2] for t in M.PROPOSERS if M.PROPOSERS[t][1] == "lora"}
CE_FULL = {t: M.PROPOSERS[t][2] for t in M.PROPOSERS if M.PROPOSERS[t][1] == "full"}
CE_SELF = {t: M.COMPOSERS[t][1] for t in M.COMPOSERS}

VARIANT_FLAGS = {"plain": "", "ssot": "--ssot", "ce": ""}

OUT_SK = f"drat/outputs/{oc.BENCH}/sk"
OUT_SYN = f"drat/outputs/{oc.BENCH}/syn"
OUT_FIN = f"drat/outputs/{oc.BENCH}/final"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="drat/manifests")
    ap.add_argument("--variants", default="plain,ssot",
                    help="comma list from plain,ssot,ce")
    ap.add_argument("--include-ce", action="store_true",
                    help="add ce rows (requires OMEGA-trained checkpoints)")
    ap.add_argument("--datasets", default=",".join(oc.VORDER),
                    help="comma list of dataset tags to include")
    ap.add_argument("--n-sketch", type=int, default=5)
    ap.add_argument("--reps", type=int, default=1,
                    help="composer generations per item; omega_synth.py decodes "
                         "greedily by default and then writes one")
    ap.add_argument("--group-size-slow", type=int, default=6,
                    help="conditions per synth job on variants with no "
                         "length constraint; those conditions generate "
                         "several times longer responses")
    ap.add_argument("--group-size", type=int, default=12,
                    help="conditions per synth job on length-constrained "
                         "variants. The composer is loaded once per group, so "
                         "this trades job count against walltime per job.")
    args = ap.parse_args()

    pvars = [v.strip() for v in args.variants.split(",") if v.strip()]
    if args.include_ce and "ce" not in pvars:
        pvars.append("ce")
    if "ce" in pvars and not args.include_ce:
        pvars.remove("ce")
        print("!! 'ce' requested without --include-ce; dropped. "
              "Pass --include-ce for the DRAT->OMEGA transfer rows.")
    tags = [t.strip() for t in args.datasets.split(",") if t.strip()]
    for t in tags:
        if t not in oc.FILES:
            raise SystemExit(f"unknown dataset tag {t!r}")

    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)

    # sketch manifest
    sketch_rows = []
    for tag in tags:
        for pv in pvars:
            for pk, (model, flags, _label) in PROPOSERS.items():
                xf = ""
                if pv == "ce":
                    if pk in CE_ADAPTER:
                        xf = f" --adapter {CE_ADAPTER[pk]}"
                    elif pk in CE_FULL:
                        model = CE_FULL[pk]
                    else:
                        continue
                key = f"{pk}_{pv}"
                sketch_rows.append([tag, key, model,
                                    (flags + " " + VARIANT_FLAGS[pv]
                                     + xf).strip(),
                                    args.n_sketch,
                                    f"{OUT_SK}/{tag}__{key}.xlsx"])
            # self: one sketch file per composer, per variant, per dataset
            for ck, cmodel in COMPOSERS.items():
                xf = f" --adapter {CE_SELF[ck]}" if pv == "ce" else ""
                key = f"self_{ck}_{pv}"
                sketch_rows.append([tag, key, cmodel,
                                    (VARIANT_FLAGS[pv] + xf).strip(),
                                    args.n_sketch,
                                    f"{OUT_SK}/{tag}__{key}.xlsx"])

    _write(out / "omega_sketch_manifest.tsv",
           ["dataset", "sketch_key", "model", "flags", "n_sketch", "out_xlsx"],
           sketch_rows)

    # synth manifest
    synth_rows = []
    for tag in tags:
        for ck, cmodel in COMPOSERS.items():
            # baseline: composer alone
            cond = f"{tag}__{ck}__none"
            synth_rows.append([tag, ck, cmodel, "none", "none", "-",
                               args.reps, f"{OUT_SYN}/{cond}.xlsx"])
            for pv in pvars:
                for pk in PROPOSERS:
                    if (pv == "ce" and pk not in CE_ADAPTER
                            and pk not in CE_FULL):
                        continue
                    key = f"{pk}_{pv}"
                    cond = f"{tag}__{ck}__{key}"
                    synth_rows.append([tag, ck, cmodel, key, pv,
                                       f"{OUT_SK}/{tag}__{key}.xlsx",
                                       args.reps, f"{OUT_SYN}/{cond}.xlsx"])
                key = f"self_{ck}_{pv}"
                cond = f"{tag}__{ck}__{key}"
                synth_rows.append([tag, ck, cmodel, key, pv,
                                   f"{OUT_SK}/{tag}__{key}.xlsx",
                                   args.reps, f"{OUT_SYN}/{cond}.xlsx"])

    # One model load per (dataset, composer) block, chunked to bound job walltime.
    # The `none` baseline comes first, so a group cut short still has its reference.
    groups = {}
    for r in synth_rows:
        groups.setdefault((r[0], r[1]), []).append(r)
    n_groups = 0
    for (tag, ck), block in groups.items():
        # length-constrained variants are cheaper per condition, so groups are bigger
        gs = (args.group_size if "length" in oc.ACTIVE[tag]
              else args.group_size_slow)
        for i in range(0, len(block), gs):
            gname = f"{tag}__{ck}__{i // gs}"
            for r in block[i:i + gs]:
                r.append(gname)
            n_groups += 1

    _write(out / "omega_synth_manifest.tsv",
           ["dataset", "composer_key", "composer_model", "proposer_key",
            "prompt_variant", "sketches", "reps", "out_xlsx", "group"],
           synth_rows)

    # one row per group; the synth sbatch array indexes this file
    seen, group_rows = set(), []
    for r in synth_rows:
        if r[8] in seen:
            continue
        seen.add(r[8])
        group_rows.append([r[8], r[0], r[1], r[2],
                           sum(1 for x in synth_rows if x[8] == r[8])])
    _write(out / "omega_synth_groups.tsv",
           ["group", "dataset", "composer_key", "composer_model",
            "n_conditions"],
           group_rows)

    # score manifest
    score_rows = []
    for r in synth_rows:
        tag, ck, _cm, pk = r[0], r[1], r[2], r[3]
        cond = f"{tag}__{ck}__{pk}"
        score_rows.append([tag, ck, pk, r[7], f"{OUT_FIN}/{cond}.xlsx"])
    _write(out / "omega_score_manifest.tsv",
           ["dataset", "composer_key", "proposer_key", "responses", "out_xlsx"],
           score_rows)

    # report
    n_items = len(tags) * oc.N_ITEMS_EXPECTED
    print(f"datasets       : {len(tags)}  ({', '.join(tags)})")
    print(f"prompt variants: {', '.join(pvars)}")
    print(f"items total    : {n_items}")
    print(f"sketch jobs    : {len(sketch_rows):4d}  (array 0-{len(sketch_rows)-1})")
    print(f"synth conds    : {len(synth_rows):4d}")
    print(f"synth jobs     : {len(group_rows):4d}  (array 0-{len(group_rows)-1}"
          f", <={args.group_size} conditions each, one model load per job)")
    print(f"score jobs     : {len(score_rows):4d}  (array 0-{len(score_rows)-1})  [CPU]")
    gen = len(synth_rows) * oc.N_ITEMS_EXPECTED * args.reps
    print(f"composer generations: {gen:,} "
          f"({len(synth_rows)} conds x {oc.N_ITEMS_EXPECTED} items x {args.reps} reps)")
    print(f"written -> {out}/")


def _write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")  # never CRLF
        w.writerow(header)
        w.writerows(rows)


if __name__ == "__main__":
    main()
