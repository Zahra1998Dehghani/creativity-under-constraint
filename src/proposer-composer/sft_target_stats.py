#!/usr/bin/env python3
"""Compare two DRAT SFT target sets side by side.

Reports format, noun reuse, anchor copying, word frequency and embedding
diversity and anchor fit; --no-embed skips the embedding metrics.

Usage:  python sft_target_stats.py drat/data/drat_sft.jsonl drat/data/drat_sft_qwen32.jsonl
"""
import argparse, json, re
import numpy as np

ANCH = re.compile(r'anchors \((.*?)\)')
WORD = re.compile(r"^[a-z][a-z' -]*$")


def load(path):
    rows = []
    for line in open(path):
        m = json.loads(line)["messages"]
        user = next(x["content"] for x in m if x["role"] == "user")
        ans = next(x["content"] for x in m if x["role"] == "assistant")
        anchors = [a.strip().strip('"') for a in ANCH.search(user).group(1).split(",")]
        nouns = [t.strip().lower() for t in ans.strip().split(",")]
        nouns = [t for t in nouns if t]
        rows.append((anchors, nouns, ans))
    return rows


def main(p17, p32, no_embed=False, n_targets=10, labels=("1.7B teacher", "32B teacher")):
    from wordfreq import zipf_frequency
    if not no_embed:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer("all-MiniLM-L6-v2")

    def emb(words):
        return st.encode(words, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

    out = {}
    for name, path in zip(labels, (p17, p32)):
        rows = load(path)
        n = len(rows)
        ten = [r for r in rows if len(r[1]) == n_targets]
        wellformed = [r for r in ten if all(WORD.match(t) and len(t.split()) <= 2 for t in r[1])]
        wf = wellformed
        # share of answers that repeat an anchor verbatim
        copies = np.mean([any(t in r[0] for t in r[1]) for r in rows])
        copy_rate_nouns = np.mean([t in r[0] for r in rows for t in r[1]])
        all_nouns = [t for r in rows for t in r[1]]
        distinct = len(set(all_nouns))
        non_anchor = [t for r in rows for t in r[1] if t not in r[0]]
        distinct_non_anchor = len(set(non_anchor))
        # how often a non-anchor noun recurs across the whole set
        reuse = len(non_anchor) / max(distinct_non_anchor, 1)
        dup_within = np.mean([len(r[1]) - len(set(r[1])) for r in rows])
        zipf = np.mean([zipf_frequency(t, "en") for t in all_nouns])
        # diversity and anchor fit use well-formed answers only
        div, fit_min, fit_mean = [np.nan], [np.nan], [np.nan]
        for r in ([] if no_embed else wf):
            E = emb(r[1]); A = emb(r[0])
            S = E @ E.T
            iu = np.triu_indices(len(r[1]), 1)
            div.append(np.mean(1 - S[iu]))
            SA = E @ A.T                       # nouns x anchors
            fit_min.append(np.mean(SA.min(axis=1)))
            fit_mean.append(np.mean(SA.mean(axis=1)))
        mean_len = np.mean([len(r[2]) for r in rows])
        out[name] = dict(answers=n, ten_nouns=len(ten) / n, well_formed=len(wf) / n,
                         answers_with_anchor_copy=copies, nouns_that_are_anchors=copy_rate_nouns,
                         distinct_nouns=distinct, distinct_nouns_excl_anchors=distinct_non_anchor,
                         uses_per_non_anchor_noun=reuse, dup_within_answer=dup_within,
                         mean_zipf_freq=zipf, mean_chars=mean_len,
                         within_answer_diversity=np.nanmean(div),
                         anchor_fit_min=np.nanmean(fit_min), anchor_fit_mean=np.nanmean(fit_mean))
    keys = list(next(iter(out.values())).keys())
    print(f"{'':28s}" + "".join(f"{k:>16s}" for k in out))
    for k in keys:
        vals = [out[s][k] for s in out]
        fmt = (lambda v: f"{v:16d}") if isinstance(vals[0], (int, np.integer)) else (lambda v: f"{v:16.3f}")
        print(f"{k:28s}" + "".join(fmt(v) for v in vals))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("first")
    ap.add_argument("second")
    ap.add_argument("--no-embed", action="store_true")
    ap.add_argument("--n-targets", type=int, default=10)
    ap.add_argument("--labels", nargs=2, default=["1.7B teacher", "32B teacher"])
    a = ap.parse_args()
    main(a.first, a.second, no_embed=a.no_embed, n_targets=a.n_targets, labels=a.labels)