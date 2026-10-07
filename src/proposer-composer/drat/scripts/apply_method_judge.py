#!/usr/bin/env python3
"""Fold the method-judge verdicts into the scored files.

Merges mjudge/<stem>.xlsx into final/<stem>.xlsx and writes final_mj/<stem>.xlsx
with ok_method and the strict-success columns recomputed.

Usage:
    python3 drat/scripts/apply_method_judge.py [bench ...]   (default: omega omnimath)
"""
import glob, os, sys, numpy as np, pandas as pd

benches = sys.argv[1:] or ["omega", "omnimath"]
tot_w = tot_skip = 0

for b in benches:
    src = sorted(glob.glob(f"drat/outputs/{b}/mjudge/*.xlsx"))
    if not src:
        print(f"[{b}] no method-judge files yet"); continue
    os.makedirs(f"drat/outputs/{b}/final_mj", exist_ok=True)
    n_w = n_skip = 0
    for mp in src:
        stem = os.path.basename(mp)
        fp = f"drat/outputs/{b}/final/{stem}"
        op = f"drat/outputs/{b}/final_mj/{stem}"
        if not os.path.exists(fp):
            n_skip += 1; continue
        if os.path.exists(op) and os.path.getmtime(op) >= max(os.path.getmtime(mp),
                                                              os.path.getmtime(fp)):
            continue                      # already up to date
        mj = pd.read_excel(mp)
        d  = pd.read_excel(fp, sheet_name="per_rep") if "per_rep" in pd.ExcelFile(fp).sheet_names else pd.read_excel(fp)
        mj["id"] = mj["id"].astype(str)
        d["id"]  = d["id"].astype(str)
        keys = ["id", "rep"] if ("rep" in mj.columns and "rep" in d.columns) else ["id"]
        v = mj[keys + ["method_complied"]].copy()
        v["method_complied"] = v["method_complied"].fillna(False).astype(bool)
        if keys == ["id"]:
            v = v.groupby("id", as_index=False)["method_complied"].min()

        before = float(pd.to_numeric(d.get("ok_method"), errors="coerce").mean())
        d = d.drop(columns=["method_complied"], errors="ignore").merge(v, on=keys, how="left")
        # rows the judge never saw (method not applicable to that item) keep the regex value
        old = pd.to_numeric(d["ok_method"], errors="coerce")
        d["ok_method"] = np.where(d["method_complied"].notna(),
                                  d["method_complied"].astype(float), old)
        d = d.drop(columns=["method_complied"])

        parts = [pd.to_numeric(d[c], errors="coerce")
                 for c in ("ok_length", "ok_char", "ok_method") if c in d.columns]
        d["ok_constraints"] = np.min(np.vstack([p.values for p in parts]), axis=0)
        corr = pd.to_numeric(d["correct"], errors="coerce")
        d["strict_success"] = np.minimum(corr.values, d["ok_constraints"].values)
        if "ok_char_literal" in d.columns:
            lit = [pd.to_numeric(d[c], errors="coerce")
                   for c in ("ok_length", "ok_char_literal", "ok_method") if c in d.columns]
            okl = np.min(np.vstack([p.values for p in lit]), axis=0)
            d["strict_success_literal"] = np.minimum(corr.values, okl)

        # per_item: the per-rep rows averaged over reps, as omega_score.py writes them
        keys_item = [c for c in ("id", "subset", "variant", "char_clash") if c in d.columns]
        num = [c for c in d.columns if c not in keys_item + ["rep"] and pd.api.types.is_numeric_dtype(d[c])]
        pi = d.groupby(keys_item, as_index=False)[num].mean()
        pi["n_reps"] = d.groupby(keys_item)["id"].size().values
        if "n_words" in pi.columns:
            pi["mean_words"] = pi["n_words"]
        tmp = op + ".part.xlsx"
        with pd.ExcelWriter(tmp, engine="openpyxl") as xw:
            d.to_excel(xw, sheet_name="per_rep", index=False)
            pi.to_excel(xw, sheet_name="per_item", index=False)
        os.replace(tmp, op)
        n_w += 1
        after = float(pd.to_numeric(d["ok_method"], errors="coerce").mean())
        print(f"  {stem:<48} ok_method {before*100:5.1f}% -> {after*100:5.1f}%")
    print(f"[{b}] wrote {n_w}, skipped {n_skip} (no final/ counterpart)")
    tot_w += n_w; tot_skip += n_skip
print(f"\ntotal rewritten: {tot_w}   skipped: {tot_skip}")
