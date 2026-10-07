#!/bin/bash
#SBATCH --job-name=cbmg_jd
#SBATCH --partition=rtxpro6k
#SBATCH --gres=gpu:rtxpro6k:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=08:00:00
#SBATCH --output=drat/logs/om_jd_%a_%j.out
#SBATCH --error=drat/logs/om_jd_%a_%j.err
#
# Judge stage for the judge-scored benchmarks (creativitybench, macgyver).
# Each array task stages the judge once and scores JUDGE_GROUP manifest rows.
#   BENCH (required), OMEGA_JD_MAN (score manifest), JUDGE_GROUP, JM (judge model), JUDGE_BS
#   ALLOW_PARTIAL=1 passes --allow-partial (smoke tests only). Default 0.
#   sbatch --array=0-N --export=ALL,BENCH=macgyver drat/scripts/omega_judge.sbatch
set -uo pipefail
echo "===== om_jd start $(date) | idx ${SLURM_ARRAY_TASK_ID} | $(hostname) ====="
source drat/scripts/env.sh
: "${BENCH:?set BENCH=creativitybench|macgyver}"
MAN=${OMEGA_JD_MAN:-drat/manifests/${BENCH}/omega_score_manifest.tsv}
GS=${JUDGE_GROUP:-4}
JM=${JM:-openai/gpt-oss-120b}
BS=${JUDGE_BS:-16}
PARTIAL=""
test "${ALLOW_PARTIAL:-0}" = "1" && PARTIAL="--allow-partial"
mkdir -p drat/logs "drat/outputs/${BENCH}/final"
START=$(( SLURM_ARRAY_TASK_ID * GS + 2 ))
END=$(( START + GS - 1 ))
ROWS=$(sed -n "${START},${END}p" "$MAN")
test -n "$ROWS" || { echo "no rows for idx ${SLURM_ARRAY_TASK_ID}"; exit 0; }
echo ">>> bench=$BENCH man=$MAN rows ${START}-${END}"
printf '%s\n' "$ROWS" | cut -f5
LOCAL=$(bash drat/scripts/stage_model.sh "$JM")
echo ">>> judge loads from: $LOCAL"
RC=0
while IFS=$'\t' read -r ds ck pk resp out; do
  test -n "${out:-}" || continue
  test -f "$out"  && { echo "scored already, skip: $out"; continue; }
  test -f "$resp" || { echo "no responses, skip: $resp"; continue; }
  echo "######## judging $ds $ck $pk  $(date) ########"
  BENCH="$BENCH" python drat/scripts/omega_judge_score.py \
      --responses "$resp" --out "$out" \
      --judge-model "$LOCAL" --batch-size "$BS" $PARTIAL || RC=1
done <<< "$ROWS"
echo "===== om_jd done $(date) rc=$RC ====="
exit $RC
