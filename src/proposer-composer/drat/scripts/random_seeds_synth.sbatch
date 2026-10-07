#!/bin/bash
#SBATCH --job-name=rnd_synth
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=1-2
#SBATCH --time=02:30:00
#SBATCH --output=drat/logs/rnd_synth_s%a_%j.out
#SBATCH --error=drat/logs/rnd_synth_s%a_%j.err
#
# Extra seeds of the random-proposer control (array index = seed): random
# sketches, then composition with drat_mlm_synth.py's default composer.
# Writes drat/outputs/pipe_sk_random_s<seed>.xlsx and pipe_mlm_random_s<seed>.xlsx.
#   sbatch drat/scripts/random_seeds_synth.sbatch
echo "===== Job started: $(date) | seed $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh

S=$SLURM_ARRAY_TASK_ID
python drat/scripts/make_random_sketches.py \
    --input drat/data/drat_eval_paper.csv \
    --out drat/outputs/pipe_sk_random_s${S}.xlsx \
    --n-sketches 20 --nouns-per-sketch 10 --seed ${S}

python drat/scripts/drat_mlm_synth.py \
    --input drat/data/drat_eval_paper.csv \
    --sketches drat/outputs/pipe_sk_random_s${S}.xlsx \
    --out drat/outputs/pipe_mlm_random_s${S}.xlsx --reps 5 --temperature 1.0
echo "===== Job finished: $(date) ====="