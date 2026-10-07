#!/bin/bash
#SBATCH --job-name=selfword
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-7
#SBATCH --time=04:00:00
#SBATCH --output=drat/logs/selfword_%a_%j.out
#SBATCH --error=drat/logs/selfword_%a_%j.err
#
# Self-proposer wording control on omega: OLMo-2-32B composes from its own
# sketches (sk/<variant>__self_olmo32_plain.xlsx) with a draft block that does
# not describe the drafts as coming from a smaller model
# (SKETCH_BLOCK_OVERRIDE). Array index = variant.
# Writes drat/outputs/omega/syn/<variant>__olmo32__selfword.xlsx.
#   sbatch drat/scripts/selfword.sbatch
set -uo pipefail
source drat/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export BENCH=omega
export SKETCH_BLOCK_OVERRIDE=$'\n\n---\nThese draft attempts were produced by a model. They may be wrong, incomplete, or may themselves violate the constraints. Use them only as raw material; your own response must satisfy every constraint above.\n{drafts}\n---\nNow give your own response.'
VARIANTS=(base char length method length_char length_method method_char all)
V=${VARIANTS[$SLURM_ARRAY_TASK_ID]}
OUT=drat/outputs/omega/syn/${V}__olmo32__selfword.xlsx
[ -f "$OUT" ] && { echo "exists, skip"; exit 0; }
python drat/scripts/omega_synth.py --dataset "$V" --model allenai/OLMo-2-0325-32B-Instruct \
  --sketches drat/outputs/omega/sk/${V}__self_olmo32_plain.xlsx \
  --out "$OUT" --reps 1 --temperature 0.0 --max-new-tokens 2048 --batch-size 2
