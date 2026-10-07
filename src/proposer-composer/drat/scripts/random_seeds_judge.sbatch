#!/bin/bash
#SBATCH --job-name=rnd_judge
#SBATCH --partition=rtxpro6k
#SBATCH --gres=gpu:rtxpro6k:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=1-2
#SBATCH --time=04:00:00
#SBATCH --output=drat/logs/rnd_judge_s%a_%j.out
#SBATCH --error=drat/logs/rnd_judge_s%a_%j.err
#
# Rubric judge for the extra random-proposer seeds (array index = seed).
# Reads drat/outputs/pipe_mlm_random_s<seed>.xlsx, writes
# drat/outputs/pipe_judge2_mlm_random_s<seed>.xlsx.
#   sbatch drat/scripts/random_seeds_judge.sbatch
echo "===== Job started: $(date) | seed $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh

S=$SLURM_ARRAY_TASK_ID
python drat/scripts/drat_judge_oss2.py \
    --proposals drat/outputs/pipe_mlm_random_s${S}.xlsx \
    --out drat/outputs/pipe_judge2_mlm_random_s${S}.xlsx
echo "===== Job finished: $(date) ====="