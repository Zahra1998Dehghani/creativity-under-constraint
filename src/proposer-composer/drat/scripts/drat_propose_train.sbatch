#!/bin/bash
#SBATCH --job-name=drat_prop_tr
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=00:40:00
#SBATCH --output=drat/logs/prop_train_%j.out
#SBATCH --error=drat/logs/prop_train_%j.err
#
# Sample Qwen3-1.7B answers to the DRAT training puzzles for build_drat_sft.py.
# Reads drat/data/drat_train.csv, writes drat/outputs/propose_train.xlsx.
#   sbatch drat/scripts/drat_propose_train.sbatch

echo "===== Job started: $(date) ====="
source drat/scripts/env.sh

python drat/scripts/drat_propose.py \
    --model Qwen/Qwen3-1.7B \
    --input drat/data/drat_train.csv \
    --out drat/outputs/propose_train.xlsx \
    --n-targets 10 --reps 3 --temperature 1.1 --batch-size 96

echo "===== Job finished: $(date) ====="