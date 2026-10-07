#!/bin/bash
#SBATCH --job-name=srjudge
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=drat/logs/srjudge_%j.out
#SBATCH --error=drat/logs/srjudge_%j.err
#
# Rubric judge for the Self-Refine outputs (round 0 and final) of both
# composers. Reads drat/outputs/selfrefine/pipe_mlm_sr<tag>_<y>.xlsx, writes
# drat/outputs/selfrefine/final_sr<tag>_<y>.xlsx; existing outputs are skipped.
#   sbatch drat/scripts/selfrefine_judge.sbatch
set -uo pipefail
source drat/scripts/env.sh
echo "===== srjudge start $(date) ====="
for T in olmo32 qwen32; do
  for Y in y0 yfinal; do
    IN=drat/outputs/selfrefine/pipe_mlm_sr${T}_${Y}.xlsx
    OUT=drat/outputs/selfrefine/final_sr${T}_${Y}.xlsx
    if [ ! -f "$IN" ];  then echo "missing $IN"; continue; fi
    if [ -f "$OUT" ];   then echo "exists $OUT, skip"; continue; fi
    echo ">>> judging $IN"
    python drat/scripts/drat_judge_oss2.py --proposals "$IN" --out "$OUT" --n-reps 1
  done
done
echo "===== srjudge end $(date) ====="
