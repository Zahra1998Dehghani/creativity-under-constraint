#!/bin/bash
#SBATCH --job-name=drat_gen
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:20:00
#SBATCH --output=drat/logs/gen_%j.out
#SBATCH --error=drat/logs/gen_%j.err
#
# Generate the DRAT training puzzles with generate_drat_train.py, then audit
# them with check_drat_train.py.
# Writes drat/data/drat_train.csv and drat/data/drat_vocab.txt.
#   sbatch drat/scripts/gen_drat.sbatch

echo "===== Job started: $(date) ====="
source drat/scripts/env.sh

python drat/scripts/generate_drat_train.py \
    --out drat/data/drat_train.csv \
    --eval-file drat/data/drat_eval_paper.csv \
    --n-items 1000 --vocab-n 12000 --zipf-lo 4.0 --zipf-hi 6.7 \
    --lo 0.45 --hi 0.95 --seed 0

python drat/scripts/check_drat_train.py \
    --train drat/data/drat_train.csv \
    --eval-file drat/data/drat_eval_paper.csv \
    --vocab drat/data/drat_vocab.txt \
    --expect-n 1000 --lo 0.45 --hi 0.95

echo "===== Job finished: $(date) ====="