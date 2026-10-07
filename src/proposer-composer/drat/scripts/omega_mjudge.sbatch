#!/bin/bash
#SBATCH --job-name=mjudge
#SBATCH --partition=rtxpro6k
#SBATCH --gres=gpu:rtxpro6k:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=drat/logs/mjudge_%a_%j.out
#SBATCH --error=drat/logs/mjudge_%a_%j.err
#
# Method-compliance judge (omega_method_judge.py) for omega / omnimath.
# Each array task loads the judge once and processes MJ_GROUP rows of the
# manifest (columns: bench, variant, composer, proposer, responses, out).
#   MJ_MAN    manifest path (required);  MJ_GROUP rows per task (default 2)
#   JM        judge model (default openai/gpt-oss-120b);  MJ_BS batch size
#   sbatch --array=0-N --export=ALL,MJ_MAN=path.tsv drat/scripts/omega_mjudge.sbatch
set -uo pipefail
echo "===== mjudge start $(date) | idx ${SLURM_ARRAY_TASK_ID} | $(hostname) ====="
source drat/scripts/env.sh
MAN=${MJ_MAN:?set MJ_MAN=path to manifest}
GS=${MJ_GROUP:-2}
JM=${JM:-openai/gpt-oss-120b}
BS=${MJ_BS:-8}
START=$(( SLURM_ARRAY_TASK_ID * GS + 2 ))
END=$(( START + GS - 1 ))
ROWS=$(sed -n "${START},${END}p" "$MAN")
test -n "$ROWS" || { echo "no rows for idx ${SLURM_ARRAY_TASK_ID}"; exit 0; }
echo ">>> man=$MAN rows ${START}-${END}"
RC=0
while IFS=$'\t' read -r bench variant composer proposer resp out; do
  test -n "${out:-}" || continue
  test -f "$out"  && { echo "judged already, skip: $out"; continue; }
  test -f "$resp" || { echo "no responses, skip: $resp"; continue; }
  echo "######## mjudge $bench $variant $composer $proposer  $(date) ########"
  BENCH="$bench" python drat/scripts/omega_method_judge.py \
      --responses "$resp" --out "$out" \
      --judge-model "$JM" --batch-size "$BS" || RC=1
done <<< "$ROWS"
echo "===== mjudge done $(date) rc=$RC ====="
exit $RC
