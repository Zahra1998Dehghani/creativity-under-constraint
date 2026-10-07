#!/bin/bash
#SBATCH --job-name=selfref
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-1
#SBATCH --time=01:00:00
#SBATCH --output=drat/logs/selfref_%a_%j.out
#SBATCH --error=drat/logs/selfref_%a_%j.err
#
# Self-Refine baseline on the DRAT test items (drat/data/drat_eval_paper.csv),
# one array task per composer (olmo32, qwen32). Resumes from
# drat/outputs/selfrefine/<tag>.cache.jsonl and exits early once every item
# is done; chain_selfrefine.sh submits links.
#   sbatch drat/scripts/selfrefine.sbatch
set -uo pipefail
echo "===== selfrefine start $(date) | idx $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh

MODELS=(allenai/OLMo-2-0325-32B-Instruct  Qwen/Qwen3-32B)
TAGS=(olmo32 qwen32)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}; T=${TAGS[$SLURM_ARRAY_TASK_ID]}

N_ITEMS=$(python -c "import pandas as pd; print(len(pd.read_csv('drat/data/drat_eval_paper.csv')))")
if grep -q '"id"' drat/outputs/selfrefine/${T}.cache.jsonl 2>/dev/null; then
  N=$(wc -l < drat/outputs/selfrefine/${T}.cache.jsonl)
  if [ "$N" -ge "$N_ITEMS" ]; then echo "$T already complete ($N items), skip"; exit 0; fi
fi

python drat/scripts/drat_selfrefine.py --model "$M" --tag "$T" \
    --rounds 3 --temp 1.0 --top-p 0.95 --max-new 160 --fb-max-new 768 \
    --deadline-min 48
echo "===== selfrefine end $(date) ====="
