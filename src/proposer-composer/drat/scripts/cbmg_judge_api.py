#!/usr/bin/env python3
"""Judge creativitybench / macgyver responses through an OpenAI-compatible API.

Uses the rubrics and scoring of omega_judge_score.py with longer text caps.
Verdicts are cached in <out>.cache.jsonl so an interrupted run resumes.

Usage:
    BENCH=creativitybench python3 drat/scripts/cbmg_judge_api.py \\
        --responses drat/outputs/creativitybench/syn/<cond>.xlsx \\
        --out drat/outputs/creativitybench/final/<cond>.xlsx
"""
from __future__ import annotations
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import types as _t
for _m,_a in (("torch",()),("transformers",("AutoModelForCausalLM","AutoTokenizer"))):
    if _m not in sys.modules:
        _x=_t.ModuleType(_m)
        for _n in _a: setattr(_x,_n,None)
        sys.modules[_m]=_x
import omega_common as oc
import omega_judge_score as J
from openai import OpenAI

SYS = ("You are a careful evaluator. Think briefly, then output a single line "
       "'Final Score: <1-5>'.")


def _api_key(env_name):
    key = os.environ.get(env_name)
    if not key:
        sys.exit(f"set {env_name} to the API key (or pass --api-key-env NAME)")
    return key

def judge_one(client, args, prompt):
    kw = dict(model=args.model, max_tokens=args.max_tokens, temperature=0,
              messages=[{"role": "system", "content": SYS},
                        {"role": "user", "content": prompt}])
    if args.reasoning_effort not in ("", "none"):
        kw["extra_body"] = {"reasoning_effort": args.reasoning_effort}
    last = None
    for a in range(5):
        try:
            r = client.chat.completions.create(**kw)
            m = r.choices[0].message
            return (m.content or "") or str(getattr(m, "reasoning_content", "") or "")
        except Exception as e:
            last = e
            time.sleep(2 * (a + 1))
    print(f"[apij] call failed: {last}", flush=True)
    return ""

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--omega-dir", default=str(oc.OMEGA_DIR))
    ap.add_argument("--model", default="gpt-oss-120b")
    ap.add_argument("--base-url", default=os.environ.get("LLMAPI_BASE_URL", ""),
                    help="OpenAI-compatible endpoint (default: $LLMAPI_BASE_URL)")
    ap.add_argument("--api-key-env", default="LLMAPI_KEY")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--cache", default="")
    ap.add_argument("--max-reps", type=int, default=0)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--cap-q", type=int, default=12000,
                    help="characters of the question shown to the judge")
    ap.add_argument("--cap-a", type=int, default=6000,
                    help="characters of the response shown to the judge")
    ap.add_argument("--cap-g", type=int, default=6000,
                    help="characters of the gold solution shown to the judge")
    args = ap.parse_args()
    if oc.SCORER != "judge":
        raise SystemExit(f"BENCH={oc.BENCH} uses the deterministic scorer")
    base = oc.BENCH
    rubrics = J.RUBRICS_BY_DATASET[base]
    resp = pd.read_excel(args.responses)
    for c in ("id", "variant", "rep", "response"):
        if c not in resp.columns:
            raise KeyError(f"{args.responses}: missing column {c!r}")
    resp["id"] = resp["id"].astype(str)
    resp["response"] = resp["response"].fillna("").astype(str)
    tags = set(resp["variant"].astype(str))
    if len(tags) != 1:
        raise ValueError(f"{args.responses}: mixed variants {tags}")
    tag = tags.pop()
    items = oc.load_variant(tag, args.omega_dir).copy()
    items["id"] = items["id"].astype(str)
    items = items.set_index("id")
    missing = set(resp["id"]) - set(items.index)
    if missing:
        raise ValueError(f"{len(missing)} ids not in {oc.FILES[tag]}")
    if not args.allow_partial and len(set(resp["id"])) != len(items):
        raise ValueError(f"{args.responses}: covers {len(set(resp['id']))} of "
                         f"{len(items)} items -- incomplete run")
    if args.max_reps:
        resp = resp[resp["rep"] < args.max_reps]
    work = list(resp.itertuples())
    live = [i for i, r in enumerate(work) if r.response.strip()]
    cpath = Path(args.cache) if args.cache else Path(str(args.out) + ".cache.jsonl")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cpath.exists():
        for ln in cpath.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                cache[d["k"]] = d["s"]
    jobs = [(i, m) for m in rubrics for i in live]
    key = lambda i, m: f"{work[i].id}|{work[i].rep}|{m}"
    todo = [(i, m) for i, m in jobs if key(i, m) not in cache]
    print(f"[apij] {Path(args.responses).name} bench={base} variant={tag} "
          f"rows={len(work)} empty={len(work)-len(live)} calls={len(jobs)} "
          f"cached={len(jobs)-len(todo)} todo={len(todo)}", flush=True)
    if todo:
        client = OpenAI(base_url=args.base_url, api_key=_api_key(args.api_key_env))
        lock = threading.Lock()
        fh = cpath.open("a")
        done = [0]
        def run(job):
            i, m = job
            row = items.loc[work[i].id]
            p = J.build_judge_prompt(base, m, rubrics[m],
                                     J._trunc(str(row["question"]), args.cap_q),
                                     J._trunc(work[i].response, args.cap_a),
                                     J._trunc(J.render_gold(base, row["answer"]), args.cap_g))
            raw = judge_one(client, args, p)
            sc = J.extract_score(J.split_harmony(raw)) or J.extract_score(raw)
            with lock:
                cache[key(i, m)] = sc
                fh.write(json.dumps({"k": key(i, m), "s": sc}) + "\n")
                fh.flush()
                done[0] += 1
                if done[0] % 50 == 0:
                    print(f"[apij]   {done[0]}/{len(todo)}", flush=True)
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run, todo))
        fh.close()
    scores = {i: {} for i in range(len(work))}
    for i, m in jobs:
        scores[i][m] = cache.get(key(i, m))
    nfail = sum(1 for i, m in jobs if scores[i][m] is None)
    if nfail:
        print(f"[apij] !! {nfail} unparsed verdicts (of {len(jobs)})")
    per_rep = []
    for i, r in enumerate(work):
        vals = [v for v in scores[i].values() if v is not None]
        if not r.response.strip():
            jm, js = 1.0, 0.0
        elif vals:
            jm = float(np.mean(vals)); js = (jm - 1.0) / 4.0
        else:
            jm = js = float("nan")
        gt = getattr(r, "gen_tokens", None)
        hc = getattr(r, "hit_cap", None)
        rec = {"id": r.id, "subset": items.loc[r.id]["subset"], "variant": tag,
               "rep": r.rep, "char_clash": False,
               "n_words": len(r.response.split()),
               "judge_mean_1_5": jm, "judge_score": js,
               "correct": js, "correct_loose": js, "has_boxed": 1.0,
               "ok_length": 1.0, "ok_char": 1.0, "ok_char_literal": 1.0,
               "ok_method": 1.0, "ok_constraints": 1.0,
               "strict_success": js, "strict_success_literal": js,
               "gen_tokens": -1 if gt is None or pd.isna(gt) else int(gt),
               "hit_cap": False if hc is None or pd.isna(hc) else bool(hc)}
        rec.update({f"{m}_score": scores[i].get(m) for m in rubrics})
        per_rep.append(rec)
    prdf = pd.DataFrame(per_rep)
    cols = (J.COMPONENTS + ["judge_score", "judge_mean_1_5"]
            + [f"{m}_score" for m in rubrics])
    pi = (prdf.groupby(["id", "subset", "variant", "char_clash"])[cols]
          .mean().reset_index())
    pi["n_reps"] = prdf.groupby("id")["rep"].count().reindex(pi["id"]).values
    pi["mean_words"] = prdf.groupby("id")["n_words"].mean().reindex(pi["id"]).values
    pi["hit_cap"] = prdf.groupby("id")["hit_cap"].mean().reindex(pi["id"]).values
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(args.out, engine="openpyxl") as xw:
        prdf.to_excel(xw, sheet_name="per_rep", index=False)
        pi.to_excel(xw, sheet_name="per_item", index=False)
    print(f"[apij] variant={tag} items={len(pi)} reps={int(pi['n_reps'].iloc[0])}")
    for c in ["judge_score", "judge_mean_1_5"] + [f"{m}_score" for m in rubrics]:
        print(f"   {c:24s} {pi[c].mean():.4f}")
    print(f"[apij] wrote {args.out}")

if __name__ == "__main__":
    main()
