#!/bin/bash
#SBATCH --job-name=teachab
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --array=0-2
#SBATCH --time=08:00:00
#SBATCH --output=drat/logs/teachab_%a_%j.out
#SBATCH --error=drat/logs/teachab_%a_%j.err
#
# Teacher ablation for the SmolLM3-3B proposer. Tasks 0 and 1 train a LoRA
# adapter on Qwen3-1.7B (DATA_T17) or Qwen3-32B (DATA_T32) targets, sketch with
# it, then compose and judge with both composers. Task 2 runs the composers
# alone. Steps whose output exists are skipped.
#
# Environment (defaults in brackets):
#   OUT        output folder [drat/outputs/teacher_ablation]
#   PROPOSER   base model of the adapters [HuggingFaceTB/SmolLM3-3B]
#   N_SKETCHES sketches per item [20]     SK_TEMP  proposer temperature [0.7]
#   REPS       composer samples per item [5]    C_TEMP  composer temperature [1.0]
#   C_MAX_NEW  composer token budget [160]
#   JUDGE      judge model [openai/gpt-oss-120b]
#
# Report:
#   python drat/scripts/stats_report.py --dir drat/outputs/teacher_ablation/final --pair sm3_ce_t17 sm3_ce_t32
#
#   sbatch drat/scripts/teacher_ablation.sbatch
set -uo pipefail
echo "===== start $(date) | task $SLURM_ARRAY_TASK_ID ====="
source drat/scripts/env.sh
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OUT=${OUT:-drat/outputs/teacher_ablation}
B=${PROPOSER:-HuggingFaceTB/SmolLM3-3B}
N_SKETCHES=${N_SKETCHES:-20}
SK_TEMP=${SK_TEMP:-0.7}
REPS=${REPS:-5}
C_TEMP=${C_TEMP:-1.0}
C_MAX_NEW=${C_MAX_NEW:-160}
JUDGE=${JUDGE:-openai/gpt-oss-120b}
EVAL=drat/data/drat_eval_paper.csv
mkdir -p "$OUT/final"

DATA=("${DATA_T17:-drat/data/drat_sft.jsonl}" "${DATA_T32:-drat/data/drat_sft_qwen32.jsonl}")
TAG=(t17 t32)
I=$SLURM_ARRAY_TASK_ID

compose_and_judge() {   # composer tag, condition name, extra composer flags
  local C=$1 COND=$2; shift 2
  local CHF SYN FIN
  CHF=$(python drat/scripts/models.py hf "$C")
  SYN=$OUT/pipe_mlm_${C}__${COND}.xlsx
  FIN=$OUT/final/${C}__${COND}.xlsx
  if [ ! -f "$SYN" ]; then
    python drat/scripts/drat_mlm_synth.py --model "$CHF" --input "$EVAL" --out "$SYN" \
        --reps "$REPS" --temperature "$C_TEMP" --max-new "$C_MAX_NEW" "$@" || exit 1
  fi
  if [ ! -f "$FIN" ]; then
    python drat/scripts/drat_judge_oss2.py --proposals "$SYN" --out "$FIN" \
        --judge-model "$JUDGE" || exit 1
  fi
}

if [ "$I" -eq 2 ]; then
  for C in $(python drat/scripts/models.py composers); do
    echo ">>> composer alone: $C"
    compose_and_judge "$C" none
  done
  echo "===== done $(date) ====="
  exit 0
fi

T=${TAG[$I]}
ADP=drat/models/SmolLM3-3B_ce_${T}_lora
SK=$OUT/pipe_sk_sm3_ce_${T}.xlsx
if [ ! -d "$ADP" ]; then
  echo ">>> train LoRA, teacher=$T, data=${DATA[$I]}"
  python drat/scripts/train_lora_ce.py --model "$B" --data "${DATA[$I]}" \
      --out "$ADP" --epochs 3 --lr 2e-4 --batch-size 8 --seed 0 || exit 1
fi
if [ ! -f "$SK" ]; then
  echo ">>> sketches"
  python drat/scripts/drat_slm20.py --model "$B" --adapter "$ADP" \
      --input "$EVAL" --out "$SK" \
      --n-sketches "$N_SKETCHES" --temperature "$SK_TEMP" || exit 1
fi
for C in $(python drat/scripts/models.py composers); do
  echo ">>> composer $C with the $T proposer"
  compose_and_judge "$C" "sm3_ce_${T}" --sketches "$SK"
done
echo "===== done $(date) ====="
