#!/bin/bash
#SBATCH --job-name=om_skchain
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=drat/logs/om_skch_%A_%a_%j.out
#SBATCH --error=drat/logs/om_skch_%A_%a_%j.err
#
# Proposer stage in short chained links. One array task = one sketch
# manifest row. Each link resumes from the per-row checkpoint and, if the
# output xlsx is still missing, submits the next link behind itself with
# afterany. Submitted by run_bench_chain.sh.
#   BENCH, OMEGA_SK_MAN, CHAIN_SECS, CHAIN_TIME, CHAIN_LINK, CHAIN_MAX
#   sbatch --array=0-N --export=ALL,BENCH=omega,OMEGA_SK_MAN=path.tsv drat/scripts/omega_sketch_chain.sbatch
set -uo pipefail
START=$(date +%s)
CHAIN_SECS=${CHAIN_SECS:-3600}
CHAIN_TIME=${CHAIN_TIME:-01:00:00}
CHAIN_LINK=${CHAIN_LINK:-1}
CHAIN_MAX=${CHAIN_MAX:-24}
source drat/scripts/env.sh

MAN=${OMEGA_SK_MAN:-drat/manifests/${BENCH:-omega}/omega_sketch_manifest.tsv}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$MAN")
DS=$(    echo "$LINE" | cut -f1)
KEY=$(   echo "$LINE" | cut -f2)
MODEL=$( echo "$LINE" | cut -f3)
FLAGS=$( echo "$LINE" | cut -f4)
NSK=$(   echo "$LINE" | cut -f5)
OUT=$(   echo "$LINE" | cut -f6)
test -n "$OUT" || { echo "no row at index ${SLURM_ARRAY_TASK_ID} of $MAN"; exit 1; }
echo "===== sk link ${CHAIN_LINK}/${CHAIN_MAX} | ds=$DS key=$KEY | $(date) | $(hostname) ====="
test -f "$OUT" && { echo ">>> $OUT exists, chain ends"; exit 0; }
case "$MODEL" in "<<"*) echo "PLACEHOLDER MODEL ID - fix build_omega_manifests.py"; exit 1;; esac

LOCAL=$(bash drat/scripts/stage_model.sh "$MODEL")
echo ">>> loading from: $LOCAL"

NOW=$(date +%s)
BUDGET=$(( CHAIN_SECS - (NOW - START) - 300 ))
test "$BUDGET" -ge 300 || BUDGET=300
echo ">>> generation budget this link: ${BUDGET}s (staging took $((NOW-START))s)"
timeout -s TERM "${BUDGET}s" python drat/scripts/omega_sketch.py \
    --dataset "$DS" --model "$LOCAL" --out "$OUT" --n-sketch "$NSK" $FLAGS
RC=$?
echo ">>> sketch exit=$RC (124 = hit the link budget, expected)"

if [ -f "$OUT" ]; then
  echo ">>> $OUT written, chain ends"
elif [ "$CHAIN_LINK" -lt "$CHAIN_MAX" ]; then
  NEXT=$((CHAIN_LINK + 1))
  NID=$(sbatch --parsable \
        --array="${SLURM_ARRAY_TASK_ID}" \
        --dependency=afterany:"${SLURM_JOB_ID}" \
        --time="$CHAIN_TIME" \
        --job-name="skch_${BENCH:-omega}_${DS}_${SLURM_ARRAY_TASK_ID}_L${NEXT}" \
        --export=ALL,BENCH="${BENCH:-omega}",OMEGA_SK_MAN="$MAN",CHAIN_LINK="$NEXT",CHAIN_MAX="$CHAIN_MAX",CHAIN_SECS="$CHAIN_SECS",CHAIN_TIME="$CHAIN_TIME" \
        drat/scripts/omega_sketch_chain.sbatch)
  echo ">>> queued link $NEXT as job $NID (waits for ${SLURM_JOB_ID})"
else
  echo "!! CHAIN_MAX=$CHAIN_MAX reached and $OUT still missing"
fi
echo "===== sk link ${CHAIN_LINK} done $(date) ====="
exit 0
