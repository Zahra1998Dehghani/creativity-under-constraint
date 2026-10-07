#!/usr/bin/env python3
"""Score each noun of a DRAT response 0-4 (anchors it links to) with a chat judge model.

The item score is the summed noun scores over max(--n-targets, nouns given).
--rescore recomputes item scores of judged files from stored noun scores.

Usage:  python drat/scripts/drat_judge_oss2.py --proposals drat/outputs/pipe_mlm_X.xlsx --out drat/outputs/pipe_judge2_mlm_X.xlsx
        python drat/scripts/drat_judge_oss2.py --rescore drat/outputs/final/*.xlsx
"""
import os
import argparse, json, re
from pathlib import Path
import pandas as pd

JUDGE_SYS = ("You are a careful, consistent evaluator for a word-association test. "
             "You apply the rubric exactly as written and output ONLY the requested JSON.")

def judge_user(anchors, nouns):
    a = ", ".join(f'"{x}"' for x in anchors)
    ns = ", ".join(f'"{x}"' for x in nouns)
    return (
        "Background: in the Divergent Remote Association Test, a good candidate noun can be "
        "METAPHORICALLY or CONCEPTUALLY connected to ALL four anchor words.\n\n"
        f"Anchors: {a}\n"
        f"Candidate nouns: [{ns}]\n\n"
        "Rubric - for EACH candidate noun, check each of the 4 anchors separately:\n"
        "- The link COUNTS only if you can state a natural metaphorical or conceptual "
        "connection in one short sentence (example: 'a pump moves fluid the way a heart does').\n"
        "- Superficial links do NOT count (shared letters, 'both are things', 'both exist', "
        "rhymes, or forced multi-step chains).\n"
        "- The noun's score = the number of anchors (0-4) with a genuine link:\n"
        "  0 = none of the anchors   1 = exactly one   2 = two   3 = three   4 = ALL four.\n"
        "- Be strict but fair: neither inflate weak links nor deny clear ones.\n\n"
        f"Output ONLY a JSON array of {len(nouns)} integers, one per noun, in the same "
        "order, e.g. [4, 2, 0, 3, 1, 2, 4, 0, 2, 3]. No other text."
    )

def last_json_array(text, n):
    for m in reversed(re.findall(r"\[[\d,\s]+\]", text)):
        try:
            arr = json.loads(m)
            arr = [max(0, min(4, int(x))) for x in arr][:n]
            return arr + [0] * (n - len(arr))
        except Exception:
            continue
    return None

def item_score(scores, n_targets):
    """Return the summed noun scores over max(n_targets, number of nouns)."""
    return sum(scores) / max(n_targets, len(scores), 1)


def validity(scores, n_targets):
    """Return the count of nouns scored 4 over max(n_targets, number of nouns)."""
    return sum(s == 4 for s in scores) / max(n_targets, len(scores), 1)


def _scores_of(cell):
    if isinstance(cell, str):
        try:
            v = json.loads(cell)
            return v if isinstance(v, list) else None
        except ValueError:
            return None
    return None


def rescore_frame(df, n_targets):
    """Recompute item scores from per-noun scores; return (frame, rows not rescored)."""
    df = df.copy()
    cols = {c: (df[c].astype(object).tolist() if c in df else [None] * len(df))
            for c in ("avg_anchor_score", "wscore", "validity_frac", "n_nouns", "per_rep_avg")}
    skipped = 0
    for i, (_, r) in enumerate(df.iterrows()):
        reps = _scores_of(r.get("per_rep_scores"))
        if reps is None:
            n_judged = r.get("n_reps_judged", 1)
            if pd.notna(n_judged) and int(n_judged) > 1:
                skipped += 1
                continue
            sc = _scores_of(r.get("scores"))
            reps = [sc if sc is not None else []]
        av = [item_score(sc, n_targets) for sc in reps] or [0.0]
        vf = [validity(sc, n_targets) for sc in reps] or [0.0]
        cols["avg_anchor_score"][i] = sum(av) / len(av)
        cols["wscore"][i] = cols["avg_anchor_score"][i] / 4.0
        cols["validity_frac"][i] = sum(vf) / len(vf)
        cols["n_nouns"][i] = len(reps[0])
        cols["per_rep_avg"][i] = json.dumps([round(x, 3) for x in av])
    for c, v in cols.items():
        df[c] = v
    df["avg_anchor_score"] = df["avg_anchor_score"].astype(float)
    return df, skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proposals")
    ap.add_argument("--out")
    ap.add_argument("--n-targets", type=int, default=10,
                    help="nouns per answer; the item score divides the summed noun scores by it")
    ap.add_argument("--rescore", nargs="+", default=None,
                    help="recompute the item scores of these judged files in place")
    ap.add_argument("--judge-model", default="openai/gpt-oss-120b")
    ap.add_argument("--rep-index", type=int, default=0,
                    help="first rep to score (rep 0 when none of the requested reps exists)")
    ap.add_argument("--n-reps", type=int, default=1,
                    help="score N reps from --rep-index on and average the item score")
    ap.add_argument("--max-new", type=int, default=8192)
    ap.add_argument("--reasoning-effort", default="medium",
                    help="reasoning_effort passed to the chat template (gpt-oss)")
    args = ap.parse_args()

    if args.rescore:
        for f in args.rescore:
            df, skipped = rescore_frame(pd.read_excel(f), args.n_targets)
            df.to_excel(f, index=False)
            print(f"rescored {f}: mean item score {df['avg_anchor_score'].mean():.3f}"
                  + (f" ({skipped} rows without per_rep_scores left unchanged)" if skipped else ""))
        return
    if not (args.proposals and args.out):
        ap.error("--proposals and --out are required unless --rescore is given")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    df = pd.read_excel(args.proposals)
    tok = AutoTokenizer.from_pretrained(args.judge_model)
    model = AutoModelForCausalLM.from_pretrained(args.judge_model, dtype="auto", device_map="auto")
    model.eval()

    def score_nouns(anchors, nouns):
        """Return the 0-4 score list for one noun list, retrying once on a parse failure."""
        def ask(extra=None):
            msgs = [{"role": "system", "content": JUDGE_SYS},
                    {"role": "user", "content": judge_user(anchors, nouns)}]
            if extra:
                msgs.append({"role": "user", "content": extra})
            try:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                 reasoning_effort=args.reasoning_effort)
            except TypeError:
                prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors="pt").to(model.device)
            with torch.no_grad():
                out = model.generate(**inputs, do_sample=False, max_new_tokens=args.max_new,
                                     pad_token_id=tok.eos_token_id)
            return tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        scores = last_json_array(ask(), len(nouns))
        if scores is None:
            scores = last_json_array(ask("Stop reasoning. Output ONLY the JSON array of integers now."), len(nouns))
        return scores

    ckpt_path = args.out + ".ckpt.json"
    _done = {}
    if os.path.exists(ckpt_path):
        _ck = json.load(open(ckpt_path))
        if (_ck.get("n_items") == len(df) and _ck.get("n_reps") == args.n_reps
                and _ck.get("n_targets") == args.n_targets):
            _done = {int(k): v for k, v in _ck["rows"].items()}
            print(f"[judge] resuming: {len(_done)}/{len(df)} already judged", flush=True)
        else:
            print("[judge] checkpoint shape mismatch, ignoring it", flush=True)
    _enc = lambda o: o.item() if hasattr(o, "item") else str(o)
    rows, avgs = [], []
    for i, r in enumerate(df.itertuples()):
        if i in _done:
            continue
        anchors = [r.a1, r.a2, r.a3, r.a4]
        samples = json.loads(r.samples)
        n_avail = len(samples)
        reps_to_do = [args.rep_index + k for k in range(args.n_reps)]
        reps_to_do = [k for k in reps_to_do if k < n_avail] or ([0] if n_avail else [])

        per_rep_av, per_rep_scores, per_rep_nouns, val_fracs = [], [], [], []
        for k in reps_to_do:
            nouns = [n for n in samples[k] if n]
            if not nouns:
                per_rep_av.append(0.0); per_rep_scores.append([]); per_rep_nouns.append([])
                val_fracs.append(0.0); continue
            sc = score_nouns(anchors, nouns)
            if sc is None:
                print(f"  PARSE FAIL id={r.id} rep={k}", flush=True)
                sc = [0] * len(nouns)
            per_rep_av.append(item_score(sc, args.n_targets))
            per_rep_scores.append(sc); per_rep_nouns.append(nouns)
            val_fracs.append(validity(sc, args.n_targets))

        av = sum(per_rep_av) / len(per_rep_av) if per_rep_av else 0.0
        vf = sum(val_fracs) / len(val_fracs) if val_fracs else 0.0
        avgs.append(av)
        _row = {
            "id": r.id,
            "nouns": json.dumps(per_rep_nouns[0] if per_rep_nouns else []),
            "scores": json.dumps(per_rep_scores[0] if per_rep_scores else []),
            "n_nouns": len(per_rep_nouns[0]) if per_rep_nouns else 0,
            "avg_anchor_score": av, "wscore": av / 4.0,
            "validity_frac": vf,
            "n_reps_judged": len(reps_to_do),
            "per_rep_avg": json.dumps([round(x, 3) for x in per_rep_av]),
            "per_rep_scores": json.dumps(per_rep_scores),
        }
        rows.append(_row)
        _done[i] = _row
        json.dump({"n_items": len(df), "n_reps": args.n_reps, "n_targets": args.n_targets,
                   "rows": {str(k): v for k, v in _done.items()}},
                  open(ckpt_path, "w"), default=_enc)
        if (i + 1) % 10 == 0:
            print(f"  judged {len(_done)}/{len(df)} total", flush=True)

    rows = [_done[k] for k in sorted(_done)]
    avgs = [x["avg_anchor_score"] for x in rows]
    res = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    res.to_excel(args.out, index=False)
    if os.path.exists(ckpt_path):
        os.remove(ckpt_path)
    print("\n===== JUDGE v2 (rubric) =====")
    print(f"proposals        : {args.proposals}")
    print(f"reps/item judged : {args.n_reps}")
    print(f"item score       : sum of noun scores / max({args.n_targets}, nouns)")
    print(f"mean anchor score: {sum(avgs)/len(avgs):.3f} / 4")
    print(f"weighted score   : {sum(avgs)/len(avgs)/4:.3f}  (0-1)")
    print("saved ->", args.out)

if __name__ == "__main__":
    main()
