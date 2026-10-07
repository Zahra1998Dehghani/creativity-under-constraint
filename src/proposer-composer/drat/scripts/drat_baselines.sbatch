#!/bin/bash
#SBATCH --job-name=drat_base
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-9
#SBATCH --time=06:00:00
#SBATCH --output=drat/logs/base_%a_%j.out
#SBATCH --error=drat/logs/base_%a_%j.err
#
# Baseline rows of the DRAT grid (array index = composer * 5 + row): none, ssot,
# self_plain, self_ssot, self_ce; judged as in drat_compose.sbatch.
# Output: drat/outputs/final/<composer>__<row>.xlsx
#   sbatch drat/scripts/drat_baselines.sbatch
echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh
mkdir -p drat/outputs/final

COMPOSERS=($(python drat/scripts/models.py composers))
ROWS=(none ssot self_plain self_ssot self_ce)
C=${COMPOSERS[$((SLURM_ARRAY_TASK_ID / 5))]}
ROW=${ROWS[$((SLURM_ARRAY_TASK_ID % 5))]}
CHF=$(python drat/scripts/models.py hf "$C")
CKPT=$(python drat/scripts/models.py ckpt "$C")
SYN=drat/outputs/pipe_mlm_${C}__${ROW}.xlsx
FIN=drat/outputs/final/${C}__${ROW}.xlsx
echo ">>> composer=$C ($CHF) row=$ROW"

if [ ! -f "$SYN" ]; then
  case $ROW in
    none)
      python drat/scripts/drat_mlm_synth.py --model "$CHF" --out "$SYN" --reps 5 --temperature 1.0 --max-new 160 ;;
    ssot)
      python drat/scripts/drat_mlm_synth.py --model "$CHF" --out "$SYN" --reps 5 --temperature 1.0 --max-new 160 --ssot ;;
    self_*)
      MODE=${ROW#self_}
      SK=drat/outputs/pipe_sk_${C}_${MODE}.xlsx
      EXTRA=""
      [ "$MODE" = "ssot" ] && EXTRA="--ssot"
      [ "$MODE" = "ce" ] && EXTRA="--adapter $CKPT"
      [ -f "$SK" ] || python drat/scripts/drat_slm20.py --model "$CHF" --input drat/data/drat_eval_paper.csv \
          --out "$SK" --n-sketches 20 --temperature 0.7 $EXTRA
      python drat/scripts/drat_mlm_synth.py --model "$CHF" --sketches "$SK" --out "$SYN" \
          --reps 5 --temperature 1.0 --max-new 160 ;;
  esac
fi
if [ ! -f "$FIN" ]; then
  python drat/scripts/drat_judge_oss2.py --proposals "$SYN" --out "$FIN"
fi
echo "===== Job finished: $(date) ====="
