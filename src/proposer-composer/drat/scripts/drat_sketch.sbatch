#!/bin/bash
#SBATCH --job-name=drat_sketch
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-26
#SBATCH --time=02:00:00
#SBATCH --output=drat/logs/sketch_%a_%j.out
#SBATCH --error=drat/logs/sketch_%a_%j.err
#
# Proposer stage of the DRAT grid: candidate noun sets per test item for every
# proposer of models.py in modes plain, ssot and ce (array index = proposer * 3
# + mode). Chat models use drat_slm20.py, base models gpt2_sketch20.py.
# Output: drat/outputs/pipe_sk_<tag>_<mode>.xlsx
#   sbatch drat/scripts/drat_sketch.sbatch
echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh

TAGS=($(python drat/scripts/models.py tags))
MODES=(plain ssot ce)
TAG=${TAGS[$((SLURM_ARRAY_TASK_ID / 3))]}
MODE=${MODES[$((SLURM_ARRAY_TASK_ID % 3))]}
HF=$(python drat/scripts/models.py hf "$TAG")
REGIME=$(python drat/scripts/models.py regime "$TAG")
CKPT=$(python drat/scripts/models.py ckpt "$TAG")
FLAGS=$(python drat/scripts/models.py flags "$TAG")
OUT=drat/outputs/pipe_sk_${TAG}_${MODE}.xlsx
[ -f "$OUT" ] && { echo "exists: $OUT"; exit 0; }
echo ">>> proposer=$TAG mode=$MODE -> $OUT"

EXTRA=""
[ "$MODE" = "ssot" ] && EXTRA="--ssot"
if [ "$REGIME" = "full" ]; then
  MODEL=$HF; [ "$MODE" = "ce" ] && MODEL=$CKPT
  python drat/scripts/gpt2_sketch20.py --model "$MODEL" --input drat/data/drat_eval_paper.csv \
      --out "$OUT" --n-sketches 20 --temperature 0.7 $EXTRA
else
  [ "$MODE" = "ce" ] && EXTRA="--adapter $CKPT"
  [[ "$FLAGS" == *"--thinking"* ]] && EXTRA="$EXTRA --thinking"
  python drat/scripts/drat_slm20.py --model "$HF" --input drat/data/drat_eval_paper.csv \
      --out "$OUT" --n-sketches 20 --temperature 0.7 $EXTRA
fi
echo "===== Job finished: $(date) ====="
