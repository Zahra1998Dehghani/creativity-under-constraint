#!/bin/bash
#SBATCH --job-name=bok
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-15
#SBATCH --time=03:00:00
#SBATCH --output=drat/logs/bok_%a_%j.out
#SBATCH --error=drat/logs/bok_%a_%j.err
#
# Best-of-k baseline on omega: the composer alone sampled K times per item
# (read by bestofn_vote.py). Array index = variant (0-7 OLMo, 8-15 Qwen).
# Writes drat/outputs/omega/syn/<variant>__<composer>__bok.xlsx.
#   K_OLMO   samples per item for OLMo-2-32B (default 20)
#   K_QWEN   samples per item for Qwen3-32B (default 8)
#   TEMP     sampling temperature (default 0.7)
#   MAXNEW   generation budget in tokens (default 2048)
#   SEED     generation seed (default 0)
#   BS       composer batch size (default 2)
#   sbatch drat/scripts/bestofn.sbatch
set -uo pipefail
source drat/scripts/env.sh
export BENCH=omega
BS=${BS:-2}
K_OLMO=${K_OLMO:-20}
K_QWEN=${K_QWEN:-8}
TEMP=${TEMP:-0.7}
MAXNEW=${MAXNEW:-2048}
SEED=${SEED:-0}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

VARIANTS=(base char length method length_char length_method method_char all)
i=$SLURM_ARRAY_TASK_ID
if [ "$i" -lt 8 ]; then
  C=olmo32; M=allenai/OLMo-2-0325-32B-Instruct; K=$K_OLMO; V=${VARIANTS[$i]}
else
  C=qwen32; M=Qwen/Qwen3-32B;                   K=$K_QWEN; V=${VARIANTS[$((i-8))]}
fi
OUT=drat/outputs/omega/syn/${V}__${C}__bok.xlsx
echo "===== bok $(date) | $V / $C / k=$K T=$TEMP ====="
if [ -f "$OUT" ]; then echo "exists, skip"; exit 0; fi

python drat/scripts/omega_synth.py --dataset "$V" --model "$M" --out "$OUT" \
    --reps "$K" --temperature "$TEMP" --max-new-tokens "$MAXNEW" --seed "$SEED" --batch-size "$BS"
echo "===== bok done $(date) ====="
