#!/usr/bin/env python3
"""Method-compliance judge for omega/omnimath through an OpenAI-compatible API.

Uses the prompt and output format of omega_method_judge.py; verdicts are cached
in <out>.cache.jsonl so an interrupted run resumes.

Usage:
    BENCH=omega python3 drat/scripts/omega_method_judge_api.py \\
        --responses drat/outputs/omega/syn/<stem>.xlsx --out drat/outputs/omega/mjudge/<stem>.xlsx
"""
from __future__ import annotations
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc
from omega_method_judge import (
    build_prompt, extract_verdict, extract_reason, split_harmony, trunc_mid,
    METHOD_TAGS,
)

SYS = ("You are a careful evaluator of mathematical methods. Think briefly, "
       "then output a single line 'Verdict: AVOIDED' or 'Verdict: VIOLATED'.")



def _api_key(env_name):
    key = os.environ.get(env_name)
    if not key:
        sys.exit(f"set {env_name} to the API key (or pass --api-key-env NAME)")
    return key

def judge_one(client, args, prompt):
    kw = dict(model=args.judge_model, max_tokens=args.max_tokens, temperature=0,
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
    print(f"[mjudge-api] call failed: {last}", flush=True)
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-model", default="gpt-oss-120b")
    ap.add_argument("--base-url", default=os.environ.get("LLMAPI_BASE_URL", ""),
                    help="OpenAI-compatible endpoint (default: $LLMAPI_BASE_URL)")
    ap.add_argument("--api-key-env", default="LLMAPI_KEY")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--max-answer-chars", type=int, default=0,
                     help="0 = no cap (full answer text sent to the judge)")
    ap.add_argument("--cache", default="")
    ap.add_argument("--only-needs-judge", action="store_true",
                     help="skip rows the regex already flags as violations")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    resp = pd.read_excel(args.responses)
    resp["id"] = resp["id"].astype(str)
    resp["response"] = resp["response"].fillna("")
    tags = set(resp["variant"].astype(str))
    if len(tags) != 1:
        raise SystemExit(f"mixed variants {tags}")
    tag = tags.pop()
    if tag not in METHOD_TAGS:
        print(f"[mjudge-api] variant {tag} has no method constraint -- nothing to do")
        return

    items = oc.load_variant(tag).set_index("id")
    rows = []
    for r in resp.itertuples():
        it = items.loc[r.id]
        fm = it["forbidden_method"]
        if fm is None or (isinstance(fm, float) and pd.isna(fm)) or str(fm) == "<NA>":
            continue
        txt = str(r.response)
        pre_ok = oc.check_method(txt, it["fingerprints"])
        ans = trunc_mid(txt, args.max_answer_chars) if args.max_answer_chars > 0 else txt
        rows.append(dict(id=r.id, rep=int(getattr(r, "rep", 0)),
                          problem=str(it["question"]), answer=ans,
                          forbidden=str(fm),
                          prefilter=("UNDECIDED" if pre_ok else "VIOLATION")))

    n = len(rows)
    n_pre = sum(1 for x in rows if x["prefilter"] == "VIOLATION")
    todo = [x for x in rows if x["prefilter"] == "UNDECIDED"] if args.only_needs_judge else rows
    print(f"[mjudge-api] {Path(args.responses).name}  variant={tag}")
    print(f"[mjudge-api]   applicable rows : {n}")
    print(f"[mjudge-api]   regex-flagged   : {n_pre}")
    print(f"[mjudge-api]   sent to judge   : {len(todo)}")
    if args.dry_run:
        if rows:
            x = rows[0]
            print("[mjudge-api] sample prompt:\n" +
                  build_prompt(x["problem"], x["answer"], x["forbidden"]))
        return
    if not n:
        return

    cpath = Path(args.cache) if args.cache else Path(str(args.out) + ".cache.jsonl")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    key = lambda x: f"{x['id']}|{x['rep']}"
    cache = {}
    if cpath.exists():
        for ln in cpath.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                cache[d["k"]] = (d["v"], d.get("why"))
    need = [x for x in todo if key(x) not in cache]
    print(f"[mjudge-api]   cached already  : {len(todo) - len(need)}")

    if need:
        client = OpenAI(base_url=args.base_url, api_key=_api_key(args.api_key_env))
        lock = threading.Lock()
        fh = cpath.open("a")
        done = [0]

        def run(x):
            prompt = build_prompt(x["problem"], x["answer"], x["forbidden"])
            raw = judge_one(client, args, prompt)
            fin = split_harmony(raw)
            v = extract_verdict(fin) or extract_verdict(raw)
            why = extract_reason(fin) or extract_reason(raw)
            with lock:
                cache[key(x)] = (v, why)
                fh.write(json.dumps({"k": key(x), "v": v, "why": why}) + "\n")
                fh.flush()
                done[0] += 1
                if done[0] % 20 == 0 or done[0] == len(need):
                    print(f"[mjudge-api]   {done[0]}/{len(need)}", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run, need))
        fh.close()

    out = []
    for x in rows:
        k = key(x)
        if x["prefilter"] == "VIOLATION" and args.only_needs_judge:
            v, why = "VIOLATED", "regex fingerprint matched (not judged)"
        else:
            v, why = cache.get(k, (None, None))
        out.append(dict(id=x["id"], rep=x["rep"], variant=tag,
                         forbidden_method=x["forbidden"],
                         regex_prefilter=x["prefilter"], judge_verdict=v,
                         judge_reason=why, method_complied=(v == "AVOIDED")))
    O = pd.DataFrame(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out + ".part.xlsx"
    O.to_excel(tmp, index=False)
    os.replace(tmp, args.out)
    unp = int(O["judge_verdict"].isna().sum())
    print(f"[mjudge-api] method compliance: {O['method_complied'].mean()*100:.1f}% "
          f"({int(O['method_complied'].sum())}/{len(O)})"
          + (f"  [{unp} unparsed -> counted non-compliant]" if unp else ""))
    print(f"[mjudge-api] wrote {args.out}")


if __name__ == "__main__":
    main()
