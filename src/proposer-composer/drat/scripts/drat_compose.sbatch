#!/bin/bash
#SBATCH --job-name=drat_compose
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-53
#SBATCH --time=06:00:00
#SBATCH --output=drat/logs/compose_%a_%j.out
#SBATCH --error=drat/logs/compose_%a_%j.err
#
# Composer and judge stages of the DRAT grid for one composer and one
# proposer x mode cell (array index = composer * 27 + proposer * 3 + mode).
# Composes with drat_mlm_synth.py, then scores with drat_judge_oss2.py.
# Output: drat/outputs/pipe_mlm_<composer>__<tag>_<mode>.xlsx and
#         drat/outputs/final/<composer>__<tag>_<mode>.xlsx
# Baselines are run by drat_baselines.sbatch.
#   sbatch drat/scripts/drat_compose.sbatch
echo "===== Job started: $(date) | array $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh
mkdir -p drat/outputs/final

COMPOSERS=($(python drat/scripts/models.py composers))
TAGS=($(python drat/scripts/models.py tags))
MODES=(plain ssot ce)
C=${COMPOSERS[$((SLURM_ARRAY_TASK_ID / 27))]}
I=$((SLURM_ARRAY_TASK_ID % 27))
TAG=${TAGS[$((I / 3))]}
MODE=${MODES[$((I % 3))]}
CHF=$(python drat/scripts/models.py hf "$C")
SK=drat/outputs/pipe_sk_${TAG}_${MODE}.xlsx
SYN=drat/outputs/pipe_mlm_${C}__${TAG}_${MODE}.xlsx
FIN=drat/outputs/final/${C}__${TAG}_${MODE}.xlsx
[ -f "$SK" ] || { echo "missing sketches: $SK (run drat_sketch.sbatch)"; exit 1; }
echo ">>> composer=$C ($CHF) proposer=$TAG mode=$MODE"

if [ ! -f "$SYN" ]; then
  python drat/scripts/drat_mlm_synth.py --model "$CHF" --input drat/data/drat_eval_paper.csv \
      --sketches "$SK" --out "$SYN" --reps 5 --temperature 1.0 --max-new 160
fi
if [ ! -f "$FIN" ]; then
  python drat/scripts/drat_judge_oss2.py --proposals "$SYN" --out "$FIN"
fi
echo "===== Job finished: $(date) ====="
