#!/bin/bash
#SBATCH --job-name=om_chain
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=drat/logs/om_chain_%A_%a_%j.out
#SBATCH --error=drat/logs/om_chain_%A_%a_%j.err
#
# Composer stage in short chained links. One array task = one condition group
# (a row of the groups manifest). Each link resumes from the per-condition
# checkpoint, scores finished conditions and, if work remains, submits the
# next link with afterany on itself; missing sketch files cause a delayed requeue.
#   BENCH, OMEGA_SY_GMAN, OMEGA_SY_CMAN, CHAIN_SECS, CHAIN_TIME, CHAIN_LINK, CHAIN_MAX
#   sbatch --array=0-N --export=ALL,BENCH=omega,OMEGA_SY_GMAN=g.tsv,OMEGA_SY_CMAN=c.tsv drat/scripts/omega_synth_chain.sbatch
set -uo pipefail
START=$(date +%s)
CHAIN_SECS=${CHAIN_SECS:-3600}
CHAIN_TIME=${CHAIN_TIME:-01:00:00}
CHAIN_LINK=${CHAIN_LINK:-1}
CHAIN_MAX=${CHAIN_MAX:-24}
source drat/scripts/env.sh

GMAN=${OMEGA_SY_GMAN:-drat/manifests/${BENCH:-omega}/omega_synth_groups.tsv}
CMAN=${OMEGA_SY_CMAN:-drat/manifests/${BENCH:-omega}/omega_synth_manifest.tsv}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$GMAN")
GROUP=$( echo "$LINE" | cut -f1)
DS=$(    echo "$LINE" | cut -f2)
CK=$(    echo "$LINE" | cut -f3)
CMODEL=$(echo "$LINE" | cut -f4)
test -n "$GROUP" || { echo "no group at index ${SLURM_ARRAY_TASK_ID}"; exit 1; }
echo "===== link ${CHAIN_LINK}/${CHAIN_MAX} | group=$GROUP ds=$DS composer=$CK | $(date) | $(hostname) ====="

requeue () {   # $1 = extra sbatch opts
  NEXT=$((CHAIN_LINK + 1))
  sbatch --parsable $1 \
    --array="${SLURM_ARRAY_TASK_ID}" \
    --time="$CHAIN_TIME" \
    --job-name="ch_${BENCH:-omega}_${DS}_${SLURM_ARRAY_TASK_ID}_L${NEXT}" \
    --export=ALL,BENCH="${BENCH:-omega}",OMEGA_SY_GMAN="$GMAN",OMEGA_SY_CMAN="$CMAN",CHAIN_LINK="$NEXT",CHAIN_MAX="$CHAIN_MAX",CHAIN_SECS="$CHAIN_SECS",CHAIN_TIME="$CHAIN_TIME" \
    drat/scripts/omega_synth_chain.sbatch
}

remaining () {
  awk -F'\t' -v g="$GROUP" 'NR>1 && $9==g {print $8}' "$CMAN" \
  | while read -r o; do test -f "$o" || echo "$o"; done | wc -l
}

REM=$(remaining)
echo ">>> conditions still missing in this group: $REM"
test "$REM" -gt 0 || { echo ">>> group complete, chain ends"; exit 0; }

MISS=$(python - "$CMAN" "$GROUP" <<'PYX'
import csv, os, sys
man, g = sys.argv[1], sys.argv[2]
n = 0
with open(man) as fh:
    rd = csv.DictReader(fh, delimiter="\t")
    fn = rd.fieldnames or []
    gk = next((k for k in fn if "group" in k.lower()), None)
    ok = next((k for k in fn if "out" in k.lower()), None)
    sk = next((k for k in fn if "sketch" in k.lower()), None)
    for r in rd:
        if gk and r.get(gk) != g:
            continue
        if ok and os.path.exists(r.get(ok) or ""):
            continue
        v = (r.get(sk) or "-") if sk else "-"
        if v and v != "-" and not os.path.exists(v):
            n += 1
print(n)
PYX
)
echo ">>> unwritten sketches blocking this group: $MISS"
if [ "${MISS:-0}" -gt 0 ] && [ "$CHAIN_LINK" -lt "$CHAIN_MAX" ]; then
  NID=$(requeue "--begin=now+20minutes")
  echo ">>> sketches not ready, requeued as $NID for +20 min, no GPU wasted"
  exit 0
fi

LOCAL=$(bash drat/scripts/stage_model.sh "$CMODEL")
echo ">>> composer loads from: $LOCAL"

NOW=$(date +%s)
BUDGET=$(( CHAIN_SECS - (NOW - START) - 300 ))
test "$BUDGET" -ge 300 || BUDGET=300
echo ">>> generation budget this link: ${BUDGET}s (staging took $((NOW-START))s)"
timeout -s TERM "${BUDGET}s" python drat/scripts/omega_synth.py \
    --manifest "$CMAN" --group "$GROUP" --model-path "$LOCAL"
RC=$?
echo ">>> synth exit=$RC (124 = hit the link budget, expected)"

SCORER=$(BENCH="${BENCH:-omega}" python -c "import sys;sys.path.insert(0,'drat/scripts');import omega_common as oc;print(oc.SCORER)" 2>/dev/null || echo deterministic)
if [ "$SCORER" != "judge" ]; then
  awk -F'\t' -v g="$GROUP" 'NR>1 && $9==g {print $1"\t"$2"\t"$4"\t"$8"\t"$7}' "$CMAN" \
  | while IFS=$'\t' read -r ds ck pk out reps; do
      FINAL="drat/outputs/${BENCH:-omega}/final/${ds}__${ck}__${pk}.xlsx"
      test -f "$FINAL" && { echo "scored already: $FINAL"; continue; }
      test -f "$out"   || { echo "no responses yet: $out"; continue; }
      python drat/scripts/omega_score.py --responses "$out" --out "$FINAL" \
          --expect-reps "$reps" || echo "!! scoring failed for $out"
    done
else
  echo ">>> scorer=judge, scoring handled by drat/scripts/omega_judge.sbatch"
fi

REM=$(remaining)
echo ">>> after this link, still missing: $REM"
if [ "$REM" -gt 0 ] && [ "$CHAIN_LINK" -lt "$CHAIN_MAX" ]; then
  NID=$(requeue "--dependency=afterany:${SLURM_JOB_ID}")
  echo ">>> queued next link as $NID (waits for ${SLURM_JOB_ID})"
elif [ "$REM" -gt 0 ]; then
  echo "!! CHAIN_MAX=$CHAIN_MAX reached with $REM conditions unfinished"
else
  echo ">>> group complete"
fi
echo "===== link ${CHAIN_LINK} done $(date) ====="
exit 0
