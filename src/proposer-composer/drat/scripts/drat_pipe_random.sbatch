#!/bin/bash
#SBATCH --job-name=drat_random
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-1
#SBATCH --time=03:30:00
#SBATCH --output=drat/logs/random_%a_%j.out
#SBATCH --error=drat/logs/random_%a_%j.err
#
# Random-proposer control of the DRAT grid, one array task per composer:
# random WordNet noun sets as sketches, composer synthesis, then the rubric judge.
#   sbatch drat/scripts/drat_pipe_random.sbatch

echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh
mkdir -p drat/outputs/final

COMPOSERS=($(python drat/scripts/models.py composers))
C=${COMPOSERS[$SLURM_ARRAY_TASK_ID]}
CHF=$(python drat/scripts/models.py hf "$C")
SK=drat/outputs/pipe_sk_random.xlsx
SYN=drat/outputs/pipe_mlm_${C}__random.xlsx
FIN=drat/outputs/final/${C}__random.xlsx
echo ">>> composer=$C ($CHF)"

[ -f "$SK" ] || python drat/scripts/make_random_sketches.py \
    --input drat/data/drat_eval_paper.csv --out "$SK" \
    --n-sketches 20 --nouns-per-sketch 10 --seed 42

[ -f "$SYN" ] || python drat/scripts/drat_mlm_synth.py --model "$CHF" \
    --input drat/data/drat_eval_paper.csv --sketches "$SK" --out "$SYN" \
    --reps 5 --temperature 1.0 --max-new 160

[ -f "$FIN" ] || python drat/scripts/drat_judge_oss2.py --proposals "$SYN" --out "$FIN"

echo "===== Job finished: $(date) ====="
