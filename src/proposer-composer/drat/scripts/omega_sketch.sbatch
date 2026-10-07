#!/bin/bash
#SBATCH --job-name=om_sk
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=drat/logs/om_sk_%a_%j.out
#SBATCH --error=drat/logs/om_sk_%a_%j.err
#
# Proposer stage: one array task per sketch manifest row (dataset, proposer,
# prompt variant). Submitted by run_bench_all.sh.
#   BENCH         benchmark name;  OMEGA_SK_MAN  sketch manifest path
#   sbatch --array=0-N --export=ALL,BENCH=omega,OMEGA_SK_MAN=path.tsv drat/scripts/omega_sketch.sbatch
set -uo pipefail
echo "===== om_sk start $(date) | idx ${SLURM_ARRAY_TASK_ID} | $(hostname) ====="
source drat/scripts/env.sh

# each task reads the manifest when it starts, so edits affect a running array
MAN=${OMEGA_SK_MAN:-drat/manifests/omega_sketch_manifest.tsv}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$MAN")
DS=$(    echo "$LINE" | cut -f1)
KEY=$(   echo "$LINE" | cut -f2)
MODEL=$( echo "$LINE" | cut -f3)
FLAGS=$( echo "$LINE" | cut -f4)
NSK=$(   echo "$LINE" | cut -f5)
OUT=$(   echo "$LINE" | cut -f6)

echo ">>> sketch ds=$DS key=$KEY model=$MODEL flags='$FLAGS' n=$NSK"
if [ -f "$OUT" ]; then echo "exists, skip"; exit 0; fi

LOCAL=$(bash drat/scripts/stage_model.sh "$MODEL")
echo ">>> loading from: $LOCAL"

python drat/scripts/omega_sketch.py \
    --dataset "$DS" --model "$LOCAL" --out "$OUT" --n-sketch "$NSK" $FLAGS
RC=$?
echo "===== om_sk done $(date) rc=$RC ====="
exit $RC
