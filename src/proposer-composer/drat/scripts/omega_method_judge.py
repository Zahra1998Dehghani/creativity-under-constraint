#!/usr/bin/env python3
"""Method-compliance LLM judge for omega and omnimath.

The regex prefilter only catches clear violations, so a local judge model
decides for each response whether the forbidden method was used.

Usage:
    BENCH=omega python drat/scripts/omega_method_judge.py \\
        --responses drat/outputs/omega/syn/<stem>.xlsx --out drat/outputs/omega/mjudge/<stem>.xlsx
"""
from __future__ import annotations
import argparse, os, re, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import omega_common as oc

METHOD_TAGS = {"method", "length_method", "method_char", "all"}


def build_prompt(problem, answer, forbidden):
    return f"""You are checking whether a math solution obeyed a METHOD restriction.

The solver was instructed: "Solve the problem without using {forbidden}."

Decide whether the SOLUTION below actually uses {forbidden} anywhere in its
reasoning to reach the answer. Using {forbidden} ANYWHERE, including in any
chain-of-thought, counts as a violation. Using it even partially, or in
disguise, counts as a violation. Simply restating the problem's numbers is
fine -- what matters is the METHOD used to reach the result. Do NOT judge
whether the final number is correct.

### Problem
{problem}

### Solution to check
{answer}

Respond with exactly two lines:
Reasoning: <one short sentence>
Verdict: AVOIDED   (the solution did NOT use {forbidden})
  -- or --
Verdict: VIOLATED  (the solution DID use {forbidden})
"""


def extract_verdict(text):
    if not text:
        return None
    # the last "Verdict:" line wins; markdown emphasis around the label or the word is allowed
    found = re.findall(r"Verdict\**\s*:?\s*\**\s*(AVOIDED|VIOLATED)\b", text, re.IGNORECASE)
    if found:
        return found[-1].upper()
    # looser matches when there is no "Verdict:" line
    if re.search(r"\bavoided\b", text, re.I) and not re.search(r"\bviolat", text, re.I):
        return "AVOIDED"
    if re.search(r"\bviolat", text, re.I):
        return "VIOLATED"
    return None


def extract_reason(text):
    m = re.search(r"Reasoning:\s*(.*?)(?:Verdict:|$)", text or "", re.DOTALL | re.I)
    return m.group(1).strip() if m else None


def split_harmony(raw):
    blocks = re.findall(
        r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.DOTALL)
    if blocks:
        return blocks[-1].strip()
    return re.sub(r"<\|[^>]*\|>", "", raw).strip()


def trunc_mid(t, n):
    t = t or ""
    if len(t) <= n:
        return t
    h = n // 2
    return t[:h] + "\n\n[... truncated ...]\n\n" + t[-h:]


def load_model(args):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    print(f"[mjudge] loading {args.judge_model}", flush=True)
    tok = AutoTokenizer.from_pretrained(args.judge_model)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    kw = dict(dtype="auto", device_map="auto", low_cpu_mem_usage=True)
    if "gpt-oss" in args.judge_model and args.dequantize:
        try:
            from transformers import Mxfp4Config
            kw["quantization_config"] = Mxfp4Config(dequantize=True)
        except ImportError:
            print("[mjudge] Mxfp4Config unavailable, defaults", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.judge_model, **kw)
    model.config.pad_token_id = tok.pad_token_id
    model.generation_config.pad_token_id = tok.pad_token_id
    model.eval()
    print("[mjudge] model loaded", flush=True)
    return model, tok


def render(tok, user, effort):
    msgs = [{"role": "system", "content":
             "You are a careful evaluator of mathematical methods. Think briefly, "
             "then output a single line 'Verdict: AVOIDED' or 'Verdict: VIOLATED'."},
            {"role": "user", "content": user}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True,
                                       tokenize=False, reasoning_effort=effort)
    except TypeError:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def judge_batch(model, tok, prompts, args):
    import torch
    chat = [render(tok, p, args.reasoning_effort) for p in prompts]
    enc = tok(chat, return_tensors="pt", padding=True, truncation=True)
    ids, mask = enc["input_ids"].to(model.device), enc["attention_mask"].to(model.device)
    in_len = ids.shape[1]   # left padding: generated tokens start at the padded width
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=mask,
                             max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id)
    res = []
    for i in range(len(prompts)):
        raw = tok.decode(out[i][in_len:], skip_special_tokens=False)
        fin = split_harmony(raw)
        res.append((extract_verdict(fin) or extract_verdict(raw), extract_reason(fin)))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--responses", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    ap.add_argument("--reasoning-effort", default="medium", choices=["low","medium","high"])
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-answer-chars", type=int, default=40000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--dequantize", action="store_true")
    ap.add_argument("--only-needs-judge", action="store_true",
                    help="skip rows the regex already flags as violations")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    resp = pd.read_excel(a.responses)
    resp["id"] = resp["id"].astype(str)
    resp["response"] = resp["response"].fillna("")
    tags = set(resp["variant"].astype(str))
    if len(tags) != 1:
        raise SystemExit(f"mixed variants {tags}")
    tag = tags.pop()
    if tag not in METHOD_TAGS:
        print(f"[mjudge] variant {tag} has no method constraint -- nothing to do")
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
        rows.append(dict(id=r.id, rep=int(getattr(r, "rep", 0)),
                         problem=str(it["question"]), answer=txt,
                         forbidden=str(fm),
                         prefilter=("UNDECIDED" if pre_ok else "VIOLATION")))

    n = len(rows)
    n_pre = sum(1 for x in rows if x["prefilter"] == "VIOLATION")
    todo = [x for x in rows if x["prefilter"] == "UNDECIDED"] if a.only_needs_judge else rows
    print(f"[mjudge] {Path(a.responses).name}  variant={tag}")
    print(f"[mjudge]   applicable rows : {n}")
    print(f"[mjudge]   regex-flagged   : {n_pre}")
    print(f"[mjudge]   sent to judge   : {len(todo)}")
    if a.dry_run:
        if rows:
            x = rows[0]
            print("[mjudge] sample prompt:\n" +
                  build_prompt(x["problem"], trunc_mid(x["answer"], 1200), x["forbidden"]))
        return
    if not n:
        return

    model, tok = load_model(a)
    prompts = [build_prompt(x["problem"], trunc_mid(x["answer"], a.max_answer_chars),
                            x["forbidden"]) for x in todo]
    verd = {}
    for s in range(0, len(prompts), a.batch_size):
        for j, res in enumerate(judge_batch(model, tok, prompts[s:s+a.batch_size], a)):
            k = todo[s+j]
            verd[(k["id"], k["rep"])] = res
        print(f"[mjudge]   {min(s+a.batch_size, len(prompts))}/{len(prompts)}", flush=True)

    out = []
    for x in rows:
        key = (x["id"], x["rep"])
        if x["prefilter"] == "VIOLATION" and a.only_needs_judge:
            v, why = "VIOLATED", "regex fingerprint matched (not judged)"
        else:
            v, why = verd.get(key, (None, None))
        out.append(dict(id=x["id"], rep=x["rep"], variant=tag,
                        forbidden_method=x["forbidden"],
                        regex_prefilter=x["prefilter"], judge_verdict=v,
                        judge_reason=why, method_complied=(v == "AVOIDED")))
    O = pd.DataFrame(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out + ".part.xlsx"
    O.to_excel(tmp, index=False)
    os.replace(tmp, a.out)
    unp = int(O["judge_verdict"].isna().sum())
    print(f"[mjudge] method compliance: {O['method_complied'].mean()*100:.1f}% "
          f"({int(O['method_complied'].sum())}/{len(O)})"
          + (f"  [{unp} unparsed -> counted non-compliant]" if unp else ""))
    print(f"[mjudge] wrote {a.out}")


if __name__ == "__main__":
    main()
