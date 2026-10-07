#!/bin/bash
#SBATCH --job-name=selfword
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-3
#SBATCH --time=02:30:00
#SBATCH --output=drat/logs/selfword_%a_%j.out
#SBATCH --error=drat/logs/selfword_%a_%j.err
#
# Self-proposer control on the DRAT eval: each composer composes from its own
# sketches under two prompt framings (DRAT_FRAMING=paper|neutral).
# Array index = composer * 2 + framing.
# Writes drat/outputs/selfword/pipe_mlm_<composer>__self_<framing>.xlsx.
#   sbatch drat/scripts/drat_pipe_selfword.sbatch

echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh

COMPS=(olmo32 olmo32 qwen32 qwen32)
FRAMES=(paper neutral paper neutral)
C=${COMPS[$SLURM_ARRAY_TASK_ID]}; F=${FRAMES[$SLURM_ARRAY_TASK_ID]}
MODEL=Qwen/Qwen3-32B; [ "$C" = olmo32 ] && MODEL=allenai/OLMo-2-0325-32B-Instruct
export DRAT_FRAMING=$F
echo ">>> selfword composer=$C framing=$F model=$MODEL"
python drat/scripts/drat_mlm_synth.py \
    --input drat/data/drat_eval_paper.csv \
    --model $MODEL \
    --sketches drat/outputs/pipe_sk_${C}_plain.xlsx \
    --out drat/outputs/selfword/pipe_mlm_${C}__self_${F}.xlsx \
    --reps 5 --temperature 1.0
echo "===== Job finished: $(date) ====="
