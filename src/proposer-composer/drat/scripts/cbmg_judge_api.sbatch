#!/bin/bash
#SBATCH --job-name=cb_apij
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=drat/logs/cb_apij_%j.out
#SBATCH --error=drat/logs/cb_apij_%j.err
#
# Run cbmg_judge_api_all.sh (API judge for the judge benchmarks) as a job.
#   BENCH       creativitybench (default) or macgyver
#   W           API worker threads (default 64)
#   LLMAPI_KEY  exported to the job
#   LLMAPI_KEY=... sbatch --export=ALL,BENCH=macgyver drat/scripts/cbmg_judge_api.sbatch
set -uo pipefail
source drat/scripts/env.sh
: "${LLMAPI_KEY:?LLMAPI_KEY not passed -- submit with sbatch --export=ALL}"
echo "===== cb_apij start $(date) on $(hostname) ====="
BENCH=${BENCH:-creativitybench} W=${W:-64} bash drat/scripts/cbmg_judge_api_all.sh
echo "===== cb_apij end $(date) ====="
