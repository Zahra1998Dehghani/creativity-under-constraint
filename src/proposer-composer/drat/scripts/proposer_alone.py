#!/usr/bin/env python3
"""Score the proposer sketches alone on omega and omnimath with omega_score.py.

Reports pass@1 (mean over samples) and pass@5 (items with a correct sample).

Usage:
    BENCH=omega python3 drat/scripts/proposer_alone.py
"""
import glob, json, os, subprocess, sys
import pandas as pd

BENCH = os.environ.get("BENCH")
if BENCH not in ("omega", "omnimath"):
    raise SystemExit("set BENCH=omega or BENCH=omnimath")

ROOT = f"drat/outputs/{BENCH}"
TMP  = f"{ROOT}/sk_as_syn"
OUTD = f"{ROOT}/sk_scored"
os.makedirs(TMP, exist_ok=True)
os.makedirs(OUTD, exist_ok=True)

rows = []
files = sorted(glob.glob(f"{ROOT}/sk/*.xlsx"))
print(f"[pa] {BENCH}: {len(files)} sketch files")

for i, f in enumerate(files, 1):
    stem = os.path.basename(f)
    variant, proposer = stem[:-5].split("__", 1)
    syn_p, out_p = f"{TMP}/{stem}", f"{OUTD}/{stem}"

    if not os.path.exists(out_p):
        d = pd.read_excel(f)
        recs = []
        for r in d.itertuples():
            sk = json.loads(r.sketches) if isinstance(r.sketches, str) else []
            for rep, s in enumerate(sk):
                recs.append(dict(id=r.id, subset=r.subset, variant=r.variant,
                                 rep=rep, gen_tokens=-1, hit_cap=False,
                                 response=str(s)))
        if not recs:
            print(f"[pa] ({i}/{len(files)}) {stem}: no sketches, skip"); continue
        pd.DataFrame(recs).to_excel(syn_p, index=False)

        cmd = [sys.executable, "drat/scripts/omega_score.py",
               "--responses", syn_p, "--out", out_p, "--allow-partial"]
        env = dict(os.environ, BENCH=BENCH)
        p = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if p.returncode != 0 or not os.path.exists(out_p):
            print(f"[pa] ({i}/{len(files)}) {stem}: SCORER FAILED\n{p.stdout[-500:]}\n{p.stderr[-500:]}")
            continue

    try:
        pr = pd.read_excel(out_p, sheet_name="per_rep")
    except Exception:
        pr = pd.read_excel(out_p)
    c = pd.to_numeric(pr["correct"], errors="coerce").fillna(0)
    g = pr.assign(_c=c).groupby("id")["_c"]
    rows.append(dict(bench=BENCH, variant=variant, proposer=proposer,
                     n_items=int(g.ngroups), n_samples=int(len(pr)),
                     pass1=100 * float(c.mean()),
                     pass5=100 * float((g.max() > 0).mean())))
    print(f"[pa] ({i}/{len(files)}) {stem}: pass@1 {rows[-1]['pass1']:.1f}  pass@5 {rows[-1]['pass5']:.1f}", flush=True)

if not rows:
    raise SystemExit("[pa] nothing scored")

df = pd.DataFrame(rows)
df.to_csv(f"drat/outputs/proposer_alone_{BENCH}_byvariant.csv", index=False)

summ = (df.groupby("proposer")[["pass1", "pass5"]].mean()
          .sort_values("pass1", ascending=False).round(1))
summ.to_csv(f"drat/outputs/proposer_alone_{BENCH}.csv")

print(f"\n===== {BENCH}: proposer alone (pooled over {df['variant'].nunique()} variants) =====")
print(f"{'proposer':22s} {'pass@1':>7s} {'pass@5':>7s}")
for p, r in summ.iterrows():
    print(f"{p:22s} {r['pass1']:7.1f} {r['pass5']:7.1f}")
print(f"\nsaved -> drat/outputs/proposer_alone_{BENCH}.csv (+ _byvariant.csv)")
