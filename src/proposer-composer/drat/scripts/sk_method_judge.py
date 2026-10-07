#!/usr/bin/env python3
"""Method-compliance judging for proposer drafts, so proposer-alone accuracy can
include constraint compliance. Only correct drafts that pass the length and
character checks go to the judge; verdicts are cached.

Usage:
    BENCH=omega python3 drat/scripts/sk_method_judge.py
"""
from __future__ import annotations
import glob, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
from openai import OpenAI

BENCH = os.environ.get("BENCH")
if BENCH not in ("omega", "omnimath"):
    raise SystemExit("set BENCH=omega or BENCH=omnimath")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc
from omega_method_judge import build_prompt, extract_verdict, split_harmony, METHOD_TAGS

GATEWAY = os.environ.get("LLMAPI_BASE_URL", "")   # OpenAI-compatible endpoint
MODEL   = os.environ.get("JUDGE_MODEL", "gpt-oss-120b")
WORKERS = int(os.environ.get("WORKERS", "32"))
EFFORT  = os.environ.get("JUDGE_EFFORT", "low")
MAX_TOK = int(os.environ.get("JUDGE_MAX_TOKENS", "256"))
SYS = ("You are a careful evaluator of mathematical methods. Think briefly, "
       "then output a single line 'Verdict: AVOIDED' or 'Verdict: VIOLATED'.")

ROOT = f"drat/outputs/{BENCH}"
os.makedirs(f"{ROOT}/sk_final_mj", exist_ok=True)
CACHE = Path(f"{ROOT}/sk_final_mj/_verdicts.cache.jsonl")

cache = {}
if CACHE.exists():
    for ln in CACHE.read_text().splitlines():
        if ln.strip():
            d = json.loads(ln)
            cache[d["k"]] = d["v"]
print(f"[skmj] {BENCH}: {len(cache)} cached verdicts", flush=True)

if not os.environ.get("LLMAPI_KEY"):
    sys.exit("set LLMAPI_KEY to the API key")
client = OpenAI(base_url=GATEWAY, api_key=os.environ["LLMAPI_KEY"])
lock = threading.Lock()
fh = CACHE.open("a")


def judge(prompt):
    for a in range(5):
        try:
            r = client.chat.completions.create(
                model=MODEL, max_tokens=MAX_TOK, temperature=0,
                messages=[{"role": "system", "content": SYS},
                          {"role": "user", "content": prompt}],
                extra_body={"reasoning_effort": EFFORT})
            m = r.choices[0].message
            raw = (m.content or "") or str(getattr(m, "reasoning_content", "") or "")
            return extract_verdict(split_harmony(raw)) or extract_verdict(raw)
        except Exception:
            time.sleep(2 * (a + 1))
    return None


files = sorted(f for f in glob.glob(f"{ROOT}/sk_as_syn/*.xlsx")
               if os.path.basename(f).split("__")[0] in METHOD_TAGS)
print(f"[skmj] {len(files)} method-tagged sketch files", flush=True)

items_cache = {}
tot_judged = 0

for n, syn_p in enumerate(files, 1):
    stem = os.path.basename(syn_p)
    out_p = f"{ROOT}/sk_final_mj/{stem}"
    if os.path.exists(out_p):
        print(f"[skmj] ({n}/{len(files)}) {stem}: exists, skip"); continue
    sc_p = f"{ROOT}/sk_scored/{stem}"
    if not os.path.exists(sc_p):
        print(f"[skmj] ({n}/{len(files)}) {stem}: no sk_scored, skip"); continue

    syn = pd.read_excel(syn_p)
    try:
        sc = pd.read_excel(sc_p, sheet_name="per_rep")
    except Exception:
        sc = pd.read_excel(sc_p)
    tag = str(syn["variant"].iloc[0])
    if tag not in items_cache:
        items_cache[tag] = oc.load_variant(tag).set_index("id")
    items = items_cache[tag]

    syn["id"] = syn["id"].astype(str)
    sc["id"] = sc["id"].astype(str)
    resp = {(r.id, int(r.rep)): str(r.response) for r in syn.itertuples()}

    corr = pd.to_numeric(sc["correct"], errors="coerce").fillna(0) > 0
    mask = corr.copy()
    for c in ("ok_length", "ok_char"):
        if c in sc.columns:
            mask &= pd.to_numeric(sc[c], errors="coerce").fillna(0) > 0

    todo = []
    for pos, r in enumerate(sc.itertuples()):
        if not bool(mask.iloc[pos]):
            continue
        rep = int(getattr(r, "rep", 0))
        it = items.loc[r.id]
        fm = it["forbidden_method"]
        if fm is None or (isinstance(fm, float) and pd.isna(fm)) or str(fm) == "<NA>":
            continue
        txt = resp.get((r.id, rep), "")
        k = f"{BENCH}|{tag}|{r.id}|{rep}"
        todo.append((pos, k, str(it["question"]), txt, str(fm)))

    need = [t for t in todo if t[1] not in cache]
    print(f"[skmj] ({n}/{len(files)}) {stem}: candidates={len(todo)} "
          f"to_judge={len(need)}", flush=True)

    if need:
        def run(t):
            _pos, k, q, ans, fm = t
            v = judge(build_prompt(q, ans, fm))
            with lock:
                cache[k] = v
                fh.write(json.dumps({"k": k, "v": v}) + "\n"); fh.flush()
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            list(ex.map(run, need))
        tot_judged += len(need)

    okm = np.zeros(len(sc), dtype=float)
    for pos, k, _q, _a, _f in todo:
        okm[pos] = 1.0 if cache.get(k) == "AVOIDED" else 0.0
    out = sc.copy()
    out["ok_method"] = okm
    parts = [pd.to_numeric(out[c], errors="coerce")
             for c in ("ok_length", "ok_char", "ok_method") if c in out.columns]
    out["ok_constraints"] = np.min(np.vstack([p.values for p in parts]), axis=0)
    out["strict_success"] = np.minimum(
        pd.to_numeric(out["correct"], errors="coerce").fillna(0).values,
        out["ok_constraints"].values)
    with pd.ExcelWriter(out_p, engine="openpyxl") as xw:
        out.to_excel(xw, sheet_name="per_rep", index=False)
    print(f"      -> {out_p}  strict_success={100*out['strict_success'].mean():.1f}%",
          flush=True)

fh.close()
print(f"[skmj] done. new verdicts this run: {tot_judged}")
