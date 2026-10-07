#!/bin/bash
#SBATCH --job-name=drat_train
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-7
#SBATCH --time=04:00:00
#SBATCH --output=drat/logs/train_%a_%j.out
#SBATCH --error=drat/logs/train_%a_%j.err
#
# Train the tuned mode of each proposer in models.py, one array task per
# trained proposer (sm3t shares the sm3 adapter). Small base models use
# train_gpt2_drat.py, the rest get a LoRA adapter from train_lora_ce.py.
# All train on DATA (default drat/data/drat_sft.jsonl).
#   sbatch drat/scripts/train_proposers.sbatch
#   DATA=drat/data/drat_sft.jsonl sbatch --array=4 drat/scripts/train_proposers.sbatch   # q17 only
echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh
DATA=${DATA:-drat/data/drat_sft.jsonl}

TAGS=($(python drat/scripts/models.py trained))
TAG=${TAGS[$SLURM_ARRAY_TASK_ID]}
HF=$(python drat/scripts/models.py hf "$TAG")
REGIME=$(python drat/scripts/models.py regime "$TAG")
OUT=$(python drat/scripts/models.py ckpt "$TAG")
echo ">>> proposer=$TAG base=$HF regime=$REGIME data=$DATA -> $OUT"

if [ "$REGIME" = "full" ]; then
  python drat/scripts/train_gpt2_drat.py --model "$HF" --data "$DATA" --out "$OUT" \
      --epochs 3 --lr 5e-5 --batch-size 32 --seed 0
else
  python drat/scripts/train_lora_ce.py --model "$HF" --data "$DATA" --out "$OUT" \
      --epochs 3 --lr 2e-4 --batch-size 8 --seed 0
fi
echo "===== Job finished: $(date) ====="
