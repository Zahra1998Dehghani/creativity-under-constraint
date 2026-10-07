#!/usr/bin/env python3
"""Self-Refine (Madaan et al., 2023) as a single-model DRAT baseline.

Round 0 is the stored composer-alone answer; each round asks for feedback, then
a refined list. Resumes from a JSONL cache in --outdir.

Usage:
    python drat/scripts/drat_selfrefine.py --model <hf-model> --tag olmo32
"""
from __future__ import annotations
import argparse, json, re, time
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM = ("You are a divergent-thinking engine. Given 4 anchor words, you produce "
          "many nouns that are maximally different from each other, each of which "
          "could be metaphorically applied to all four anchors.")
TASK = ('Given 4 remote anchors ("{a1}", "{a2}", "{a3}", "{a4}"), generate {n} '
        "nouns that are maximally different from each other and each of which "
        "could be metaphorically applied to all of the anchors.")
STOP_MARK = "NO FURTHER REFINEMENT"

def _norm(x):
    return " ".join(re.sub(r"[^A-Za-z ]", " ", x).upper().split())

def is_stop(fb):
    """Return True only when the whole reply is the stop marker."""
    return _norm(fb) == STOP_MARK

def strip_marker(fb):
    """Drop a trailing stop marker (and blank lines) from the feedback text."""
    lines = fb.strip().splitlines()
    while lines and (not lines[-1].strip() or _norm(lines[-1]) == STOP_MARK):
        lines.pop()
    return "\n".join(lines).strip()

def fb_prompt(a, nouns, n):
    lst = "\n".join(f"{i+1}. {w}" for i, w in enumerate(nouns))
    return (TASK.format(n=n, **a) + "\n\nCurrent response:\n" + lst + "\n\n"
            "Critique this response. For EACH noun, state which of the four anchors it "
            "genuinely connects to and which it does not. Then name any pairs of nouns "
            "that are too close in meaning to count as maximally different. Be specific "
            "and actionable: say which nouns should be replaced and why.\n\n"
            f"If the response cannot be improved, reply with exactly: {STOP_MARK}")

def rf_prompt(a, hist, n):
    s = TASK.format(n=n, **a) + "\n"
    for i, (y, fb) in enumerate(hist, 1):
        s += f"\nAttempt {i}: " + ", ".join(y) + "\n"
        if fb is not None: s += f"Feedback {i}: {fb}\n"
    s += (f"\nNow give an improved list of {n} nouns addressing the feedback. "
          f"Reply with ONLY the {n} nouns as a comma-separated list, lowercase, nothing else.")
    return s

def strip_think(t):
    t = re.sub(r"<think>.*?</think>", " ", t, flags=re.S | re.I)
    return re.sub(r"^.*?</think>", " ", t, flags=re.S | re.I) if "</think>" in t else t

def parse_nouns(text, n):
    t = strip_think(text).strip()
    for ln in reversed([l for l in t.splitlines() if l.strip()]):
        if ln.count(",") >= n // 2:
            t = ln; break
    out = []
    for p in re.split(r"[,\n]", t):
        p = re.sub(r"^\s*\d+[\.\)]\s*", "", p).strip().strip('."\'`*').lower()
        if p and len(p) < 40 and all(c.isalpha() or c in " -" for c in p):
            out.append(p)
    return out[:n]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--n-nouns", type=int, default=10)
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--fb-max-new", type=int, default=1024)
    ap.add_argument("--outdir", default="drat/outputs/selfrefine")
    ap.add_argument("--deadline-min", type=float, default=48.0)
    args = ap.parse_args()
    t0 = time.time()

    base = pd.read_excel(f"drat/outputs/pipe_mlm_{args.tag}__none.xlsx")
    y0f = pd.read_excel(f"drat/outputs/final/{args.tag}__none.xlsx")
    y0map = {str(r.id): [str(w).strip().lower() for w in json.loads(r.nouns)] for r in y0f.itertuples()}
    items = [(str(r.id), dict(a1=str(r.a1), a2=str(r.a2), a3=str(r.a3), a4=str(r.a4)), y0map[str(r.id)])
             for r in base.itertuples() if str(r.id) in y0map]
    print(f"[sr] {len(items)} items; y0 from final/{args.tag}__none.xlsx", flush=True)

    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    cpath = Path(args.outdir) / f"{args.tag}.cache.jsonl"
    done = {}
    if cpath.exists():
        for ln in cpath.read_text().splitlines():
            if ln.strip():
                d = json.loads(ln); done[d["id"]] = d
    todo = [x for x in items if x[0] not in done]
    print(f"[sr] cached {len(done)}, to do {len(todo)}", flush=True)

    if todo:
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
        model.eval()
        print(f"[sr] model loaded at {(time.time()-t0)/60:.1f} min", flush=True)

        def gen(user, max_new):
            msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
            try:
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                              enable_thinking=False, return_tensors="pt")
            except TypeError:
                enc = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
            if not torch.is_tensor(enc):
                enc = enc["input_ids"]
            ids = enc.to(model.device)
            with torch.no_grad():
                out = model.generate(ids, max_new_tokens=max_new, do_sample=True,
                                     temperature=args.temp, top_p=args.top_p,
                                     pad_token_id=tok.pad_token_id or tok.eos_token_id)
            new = out[0][ids.shape[-1]:]
            return tok.decode(new, skip_special_tokens=True), int(new.shape[-1])

        fh = cpath.open("a")
        for k, (iid, a, y0) in enumerate(todo, 1):
            if (time.time() - t0) / 60 > args.deadline_min:
                print(f"[sr] deadline hit, {len(todo)-k+1} items left for next job", flush=True); break
            hist, calls, ntok, stopped = [(y0, None)], 0, 0, None
            y = y0
            for t in range(args.rounds):
                raw, nt = gen(fb_prompt(a, y, args.n_nouns), args.fb_max_new); calls += 1; ntok += nt
                fb = strip_think(raw).strip()
                if is_stop(fb):
                    hist[-1] = (hist[-1][0], fb); stopped = t; break
                fb = strip_marker(fb)
                hist[-1] = (hist[-1][0], fb)
                raw, nt = gen(rf_prompt(a, hist, args.n_nouns), args.max_new); calls += 1; ntok += nt
                ny = parse_nouns(raw, args.n_nouns)
                if len(ny) < 3: stopped = t; break
                y = ny; hist.append((y, None))
            rec = dict(id=iid, anchors=a, rounds=[h[0] for h in hist], feedback=[h[1] for h in hist],
                       final=y, calls=calls, gen_tokens=ntok, early_stop=stopped)
            done[iid] = rec
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"[sr] ({k}/{len(todo)}) id={iid} rounds={len(hist)-1} calls={calls} tok={ntok}"
                  f"{' EARLYSTOP' if stopped is not None else ''}", flush=True)
        fh.close()

    anch = {str(r.id): (r.a1, r.a2, r.a3, r.a4) for r in base.itertuples()}
    picks = [("y0", lambda d: d["rounds"][0]), ("yfinal", lambda d: d["final"])] + \
            [(f"y{t}", (lambda t: lambda d: d["rounds"][min(t, len(d["rounds"])-1)])(t))
             for t in range(1, args.rounds + 1)]
    for lbl, pick in picks:
        rows = [dict(id=i, a1=anch[i][0], a2=anch[i][1], a3=anch[i][2], a4=anch[i][3],
                     samples=json.dumps([pick(done[i])])) for i in sorted(done, key=int)]
        if rows: pd.DataFrame(rows).to_excel(f"{args.outdir}/pipe_mlm_sr{args.tag}_{lbl}.xlsx", index=False)
    cost = pd.DataFrame([dict(id=i, calls=done[i]["calls"], gen_tokens=done[i]["gen_tokens"],
                              early_stop=done[i]["early_stop"]) for i in sorted(done, key=int)])
    cost.to_csv(f"{args.outdir}/{args.tag}_cost.csv", index=False)
    print(f"[sr] {len(done)}/{len(items)} done | mean calls {cost.calls.mean():.1f}, "
          f"mean gen tokens {cost.gen_tokens.mean():.0f}", flush=True)
    if len(done) < len(items): print("[sr] INCOMPLETE - next chained job resumes", flush=True)

if __name__ == "__main__":
    main()
