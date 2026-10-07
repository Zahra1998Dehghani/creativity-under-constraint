#!/usr/bin/env python3
"""API composer for the transfer benchmarks, with the prompts and output schema
of omega_synth.py. Responses are cached in <out>.cache.jsonl.

Usage:
    BENCH=omega python3 drat/scripts/omega_api_synth.py --model gpt-4.1 \\
        --sk drat/outputs/omega/sk/all__phi4mr_plain.xlsx --out drat/outputs/omega/syn/all__gpt41__phi4mr_plain.xlsx
"""
from __future__ import annotations
import argparse, json, os, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd
from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import types as _t
# stub torch and transformers so omega_synth imports without them
for _m, _a in (("torch", ()), ("transformers", ("AutoModelForCausalLM", "AutoTokenizer"))):
    if _m not in sys.modules:
        _x = _t.ModuleType(_m)
        for _n in _a:
            setattr(_x, _n, None)
        sys.modules[_m] = _x
from omega_synth import SYSTEM, build_user, strip_think

REASONING_PREFIXES = ("gpt-5", "o1", "o3", "o4")



def _api_key(env_name):
    key = os.environ.get(env_name)
    if not key:
        sys.exit(f"set {env_name} to the API key (or pass --api-key-env NAME)")
    return key

def is_reasoning(model):
    return any(model.split("/")[-1].startswith(p) for p in REASONING_PREFIXES)


def call_once(client, args, user):
    kw = dict(model=args.model,
              messages=[{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user}])
    if is_reasoning(args.model):
        kw["max_completion_tokens"] = args.max_new
        if args.reasoning_effort not in ("", "none"):
            kw["reasoning_effort"] = args.reasoning_effort
    else:
        kw["max_tokens"] = args.max_new
        kw["temperature"] = args.temperature      # 0.0 = greedy, as omega_synth.py
    last = None
    for a in range(5):
        try:
            r = client.chat.completions.create(**kw)
            m = r.choices[0].message
            u = r.usage
            return ((m.content or "").strip(),
                    int(getattr(u, "completion_tokens", 0) or 0),
                    (r.choices[0].finish_reason == "length"))
        except Exception as e:
            last = e
            time.sleep(2 * (a + 1))
    print(f"[api] call failed: {last}", flush=True)
    return "", 0, False


def _cid(i, rep):
    safe = "".join(ch if ch.isalnum() or ch in "_-" else "-" for ch in str(i))
    return f"om-{safe}-r{rep}"[:64]


def _req_body(args, user):
    kw = dict(model=args.model,
              messages=[{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": user}])
    if is_reasoning(args.model):
        kw["max_completion_tokens"] = args.max_new
        if args.reasoning_effort not in ("", "none"):
            kw["reasoning_effort"] = args.reasoning_effort
    else:
        kw["max_tokens"] = args.max_new
        kw["temperature"] = args.temperature
    return kw


def _write_output(sk, recs, args):
    rows = []
    for r in sk.itertuples():
        for rep in range(args.reps):
            rec = recs.get(f"{r.id}|{rep}", {})
            rows.append({"id": str(r.id),
                         "subset": getattr(r, "subset", ""),
                         "variant": r.variant,
                         "rep": rep,
                         "gen_tokens": rec.get("n", -1),
                         "hit_cap": bool(rec.get("c", False)),
                         "response": strip_think(rec.get("t", "") or "")})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_excel(args.out, index=False)
    empty = int((out["response"].str.strip() == "").sum())
    noboxed = int((~out["response"].str.contains("boxed")).sum())
    print(f"saved -> {args.out} | rows={len(out)} | empty={empty} | "
          f"no-boxed={noboxed} | median_tokens={int(out['gen_tokens'].median())} | "
          f"hit_cap={int(out['hit_cap'].sum())}", flush=True)


def submit_batch(client, jobs, sk, args):
    import tempfile
    payload = [{"custom_id": _cid(i, rep), "method": "POST",
                "url": "/v1/chat/completions", "body": _req_body(args, user)}
               for i, rep, user in jobs]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False,
                                     encoding="utf-8") as f:
        for r in payload:
            f.write(json.dumps(r) + "\n")
        tmp = f.name
    print(f"[batch] uploading {len(payload)} requests ...", flush=True)
    with open(tmp, "rb") as f:
        bf = client.files.create(file=f, purpose="batch")
    b = client.batches.create(input_file_id=bf.id, endpoint="/v1/chat/completions",
                              completion_window="24h")
    info = {"batch_id": b.id, "file_id": bf.id, "model": args.model,
            "out": str(args.out), "sk": args.sk, "reps": args.reps,
            "no_sketches": bool(args.no_sketches)}
    ip = Path(str(args.out) + ".batch_info.json")
    ip.parent.mkdir(parents=True, exist_ok=True)
    ip.write_text(json.dumps(info, indent=2))
    print(f"[batch] submitted: {b.id}\n[batch] info -> {ip}")
    print(f"[batch] collect with:\n  BENCH=$BENCH python3 drat/scripts/omega_api_synth.py "
          f"--collect-batch --batch-info-file {ip} --model {args.model} "
          f"--sk {args.sk} --out {args.out}"
          + (" --no-sketches" if args.no_sketches else ""))
    if args.poll:
        while True:
            time.sleep(30)
            b = client.batches.retrieve(b.id)
            c = getattr(b, "request_counts", None)
            print(f"  {b.status}  completed={getattr(c,'completed',0)} "
                  f"failed={getattr(c,'failed',0)} total={getattr(c,'total',0)}", flush=True)
            if b.status in ("completed", "failed", "expired", "cancelled"):
                break
        if b.status == "completed":
            collect_batch(client, b, sk, args)


def collect_batch(client, b, sk, args):
    print("[batch] downloading results ...", flush=True)
    recs = {}
    for line in client.files.content(b.output_file_id).text.splitlines():
        r = json.loads(line)
        cid = r["custom_id"]
        if r.get("error") or r.get("response", {}).get("status_code") != 200:
            recs[cid] = {"t": "", "n": -1, "c": False}
            continue
        body = r["response"]["body"]
        ch = body["choices"][0]
        recs[cid] = {"t": (ch["message"].get("content") or "").strip(),
                     "n": int((body.get("usage") or {}).get("completion_tokens", 0)),
                     "c": ch.get("finish_reason") == "length"}
    by_key = {}
    for r in sk.itertuples():
        for rep in range(args.reps):
            by_key[f"{r.id}|{rep}"] = recs.get(_cid(r.id, rep), {})
    _write_output(sk, by_key, args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--sk", required=True,
                    help="sk/<variant>__<proposer>.xlsx - supplies items, questions "
                         "and (unless --no-sketches) the drafts")
    ap.add_argument("--no-sketches", action="store_true",
                    help="composer-alone baseline: same items, no draft block")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default=None)
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--use-batch-api", action="store_true")
    ap.add_argument("--collect-batch", action="store_true")
    ap.add_argument("--batch-info-file", default=None)
    ap.add_argument("--poll", action="store_true")
    args = ap.parse_args()

    sk = pd.read_excel(args.sk)
    for c in ("id", "question", "variant"):
        if c not in sk.columns:
            raise SystemExit(f"{args.sk}: missing column {c!r}")

    jobs = []
    for r in sk.itertuples():
        drafts = [] if args.no_sketches else (
            json.loads(r.sketches) if isinstance(r.sketches, str) else [])
        user = build_user(str(r.question), drafts)     # tok=None, per_sketch=0
        for rep in range(args.reps):
            jobs.append((str(r.id), rep, user))

    print(f"[api] model={args.model} items={len(sk)} reps={args.reps} "
          f"calls={len(jobs)} sketches={'NO (baseline)' if args.no_sketches else 'yes'} "
          f"temp={args.temperature} max_new={args.max_new}", flush=True)

    if args.dry_run:
        print("\n--- sample prompt ---\n" + jobs[0][2][:3000])
        return

    if args.collect_batch:
        info = json.loads(Path(args.batch_info_file).read_text())
        client = OpenAI(api_key=_api_key(args.api_key_env),
                        **({"base_url": args.base_url} if args.base_url else {}))
        b = client.batches.retrieve(info["batch_id"])
        print(f"[batch] {info['batch_id']} status: {b.status}")
        if b.status != "completed":
            c = getattr(b, "request_counts", None)
            print(f"  not ready. completed={getattr(c,'completed',0)} "
                  f"failed={getattr(c,'failed',0)} total={getattr(c,'total',0)}")
            return
        collect_batch(client, b, sk, args)
        return

    if args.use_batch_api:
        client = OpenAI(api_key=_api_key(args.api_key_env),
                        **({"base_url": args.base_url} if args.base_url else {}))
        submit_batch(client, jobs, sk, args)
        return

    cpath = Path(args.cache) if args.cache else Path(str(args.out) + ".cache.jsonl")
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cache = {}
    if cpath.exists():
        for ln in cpath.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln)
                cache[d["k"]] = d
    key = lambda i, rep: f"{i}|{rep}"
    todo = [j for j in jobs if key(j[0], j[1]) not in cache]
    print(f"[api] cached={len(jobs)-len(todo)} todo={len(todo)}", flush=True)

    if todo:
        client = OpenAI(api_key=_api_key(args.api_key_env),
                        **({"base_url": args.base_url} if args.base_url else {}))
        lock = threading.Lock()
        fh = cpath.open("a")
        done = [0]

        def run(job):
            i, rep, user = job
            txt, ntok, cap = call_once(client, args, user)
            rec = {"k": key(i, rep), "t": txt, "n": ntok, "c": cap}
            with lock:
                cache[rec["k"]] = rec
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                done[0] += 1
                if done[0] % 20 == 0 or done[0] == len(todo):
                    print(f"[api]   {done[0]}/{len(todo)}", flush=True)

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(run, todo))
        fh.close()

    rows = []
    for r in sk.itertuples():
        for rep in range(args.reps):
            rec = cache.get(key(str(r.id), rep), {})
            rows.append({"id": str(r.id),
                         "subset": getattr(r, "subset", ""),
                         "variant": r.variant,
                         "rep": rep,
                         "gen_tokens": rec.get("n", -1),
                         "hit_cap": bool(rec.get("c", False)),
                         "response": strip_think(rec.get("t", "") or "")})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out = pd.DataFrame(rows)
    out.to_excel(args.out, index=False)
    empty = int((out["response"].str.strip() == "").sum())
    noboxed = int((~out["response"].str.contains("boxed")).sum())
    print(f"saved -> {args.out} | rows={len(out)} | empty={empty} | "
          f"no-boxed={noboxed} | median_tokens={int(out['gen_tokens'].median())} | "
          f"hit_cap={int(out['hit_cap'].sum())}", flush=True)


if __name__ == "__main__":
    main()
