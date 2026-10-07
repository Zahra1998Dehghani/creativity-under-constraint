#!/bin/bash
# Self-Refine summary table on the DRAT test items: composer alone vs
# Self-Refine (round 0 and final) vs the best harness, plus the Self-Refine
# cost. Reads drat/outputs/final/<composer>__*.xlsx and
# drat/outputs/selfrefine/{<composer>.cache.jsonl, final_sr*.xlsx, *_cost.csv}.
#   bash drat/scripts/selfrefine_report.sh
set -uo pipefail
N_ITEMS=$(python3 -c "import pandas as pd; print(len(pd.read_csv('drat/data/drat_eval_paper.csv')))")
for T in olmo32 qwen32; do
  C=drat/outputs/selfrefine/${T}.cache.jsonl
  N=$([ -f "$C" ] && wc -l < "$C" || echo 0)
  echo "$T: $N/$N_ITEMS items"
  [ "$N" -lt "$N_ITEMS" ] && { echo "  not finished, skipping"; continue; }
done
python3 - <<'PY'
import os, pandas as pd
m = lambda f: float(pd.read_excel(f)["avg_anchor_score"].mean()) if os.path.exists(f) else float("nan")
best = {"olmo32": "sm135_ce", "qwen32": "sm135_ce"}
print(f"\n{'composer':10s} {'alone':>7s} {'SR y0':>7s} {'SR final':>9s} {'harness':>8s} {'SR gain':>8s} {'H gain':>7s}")
for t in ["olmo32", "qwen32"]:
    a  = m(f"drat/outputs/final/{t}__none.xlsx")
    y0 = m(f"drat/outputs/selfrefine/final_sr{t}_y0.xlsx")
    yf = m(f"drat/outputs/selfrefine/final_sr{t}_yfinal.xlsx")
    h  = m(f"drat/outputs/final/{t}__{best[t]}.xlsx")
    print(f"{t:10s} {a:7.3f} {y0:7.3f} {yf:9.3f} {h:8.3f} {yf-a:+8.3f} {h-a:+7.3f}")
    c = f"drat/outputs/selfrefine/{t}_cost.csv"
    if os.path.exists(c):
        d = pd.read_csv(c)
        print(f"           Self-Refine cost: {d.calls.mean():.1f} calls, {d.gen_tokens.mean():.0f} "
              f"generated tokens per item (32B)")
PY
