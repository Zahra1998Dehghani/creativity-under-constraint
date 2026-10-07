#!/bin/bash
#SBATCH --job-name=drat_self
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=drat/logs/self_%j.out
#SBATCH --error=drat/logs/self_%j.err
#
# Train the self-proposal adapter of a composer: the composer answers the
# training puzzles, its answers become its SFT set, and a LoRA adapter is
# trained on them. Steps whose output exists are skipped.
#   COMPOSER=qwen32 sbatch drat/scripts/train_self_adapter.sbatch
#   COMPOSER=olmo32 sbatch drat/scripts/train_self_adapter.sbatch
echo "===== Job started: $(date) ====="
source drat/scripts/env.sh
COMPOSER=${COMPOSER:?set COMPOSER=qwen32 or olmo32}
HF=$(python drat/scripts/models.py hf "$COMPOSER")
OUT=$(python drat/scripts/models.py ckpt "$COMPOSER")
PROP=drat/outputs/propose_train_${COMPOSER}.xlsx
SFT=drat/data/drat_sft_${COMPOSER}.jsonl
echo ">>> composer=$COMPOSER base=$HF data=$SFT"

if [ ! -f "$PROP" ]; then
  echo ">>> step 1: $HF answers the training puzzles -> $PROP"
  python drat/scripts/drat_propose.py --model "$HF" --input drat/data/drat_train.csv \
      --out "$PROP" --n-targets 10 --reps 3 --temperature 1.1 --batch-size 24
fi
if [ ! -f "$SFT" ]; then
  echo ">>> step 2: SFT set -> $SFT"
  python drat/scripts/build_drat_sft.py --input "$PROP" --out "$SFT"
fi
echo ">>> step 3: LoRA adapter -> $OUT"
python drat/scripts/train_lora_ce.py --model "$HF" --data "$SFT" --out "$OUT" \
    --epochs 3 --lr 2e-4 --batch-size 1 --grad-accum 8 --grad-checkpointing --seed 0
echo "===== Job finished: $(date) ====="
