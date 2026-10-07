#!/usr/bin/env bash
# Run cbmg_judge_api.py over every unscored drat/outputs/<BENCH>/syn/*.xlsx,
# writing to drat/outputs/<BENCH>/final/. Needs LLMAPI_KEY in the environment.
#   BENCH   creativitybench (default) or macgyver
#   W       API worker threads (default 64)
#   BENCH=macgyver W=32 bash drat/scripts/cbmg_judge_api_all.sh
set -uo pipefail
BENCH=${BENCH:-creativitybench}
W=${W:-64}
ROOT=${DRAT_OUTPUTS:-drat/outputs}/$BENCH
n=0; ok=0; bad=0
for f in "$ROOT"/syn/*.xlsx; do
  b=$(basename "$f")
  o="$ROOT/final/$b"
  if [ -f "$o" ]; then continue; fi
  n=$((n+1))
  echo "==== [$n] $b $(date +%H:%M:%S) ===="
  if BENCH=$BENCH python3 drat/scripts/cbmg_judge_api.py --responses "$f" --out "$o" --workers "$W"; then ok=$((ok+1)); else bad=$((bad+1)); echo "FAILED $b"; fi
done
echo "ALL DONE $(date) judged=$ok failed=$bad"
