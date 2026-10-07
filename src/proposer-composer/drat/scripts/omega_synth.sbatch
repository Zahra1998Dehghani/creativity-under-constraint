#!/bin/bash
#SBATCH --job-name=om_syn
#SBATCH --partition=a100
#SBATCH --gres=gpu:a100:1
#SBATCH --constraint=a100_80
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00
#SBATCH --output=drat/logs/om_syn_%a_%j.out
#SBATCH --error=drat/logs/om_syn_%a_%j.err
#
# Composer stage plus scoring. One array task runs one group of conditions that
# share a composer and a dataset, loading the composer once.
#   BENCH, OMEGA_SY_GMAN (groups manifest), OMEGA_SY_CMAN (conditions manifest)
#   sbatch --array=0-N --export=ALL,BENCH=omega,OMEGA_SY_GMAN=g.tsv,OMEGA_SY_CMAN=c.tsv drat/scripts/omega_synth.sbatch
set -uo pipefail
echo "===== om_syn start $(date) | idx ${SLURM_ARRAY_TASK_ID} | $(hostname) ====="
source drat/scripts/env.sh

GMAN=${OMEGA_SY_GMAN:-drat/manifests/omega_synth_groups.tsv}
CMAN=${OMEGA_SY_CMAN:-drat/manifests/omega_synth_manifest.tsv}
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 2))p" "$GMAN")
GROUP=$( echo "$LINE" | cut -f1)
DS=$(    echo "$LINE" | cut -f2)
CK=$(    echo "$LINE" | cut -f3)
CMODEL=$(echo "$LINE" | cut -f4)
NCOND=$( echo "$LINE" | cut -f5)
if [ -z "$GROUP" ]; then echo "no group at index ${SLURM_ARRAY_TASK_ID}"; exit 1; fi
echo ">>> group=$GROUP dataset=$DS composer=$CK ($CMODEL) conditions=$NCOND"

LOCAL=$(bash drat/scripts/stage_model.sh "$CMODEL")
echo ">>> composer will load from: $LOCAL"

python drat/scripts/omega_synth.py \
    --manifest "$CMAN" --group "$GROUP" --model-path "$LOCAL"
SYN_RC=$?
echo ">>> synth stage exit=$SYN_RC"

# score the conditions that have responses, even if synth exited non-zero;
# judge-scored benchmarks go through omega_judge.sbatch instead
SCORER=$(BENCH="${BENCH:-omega}" python -c "import sys;sys.path.insert(0,'drat/scripts');import omega_common as oc;print(oc.SCORER)" 2>/dev/null || echo deterministic)
echo ">>> scorer=$SCORER"
test "$SCORER" = judge && { echo "scorer=judge -> run drat/scripts/omega_judge.sbatch"; echo "===== om_syn done $(date) ====="; exit $SYN_RC; }
awk -F'\t' -v g="$GROUP" 'NR>1 && $9==g {print $1"\t"$2"\t"$4"\t"$8"\t"$7}' "$CMAN" \
| while IFS=$'\t' read -r ds ck pk out reps; do
    FINAL="drat/outputs/${BENCH:-omega}/final/${ds}__${ck}__${pk}.xlsx"
    if [ -f "$FINAL" ]; then echo "scored already: $FINAL"; continue; fi
    if [ ! -f "$out" ]; then echo "no responses, skip: $out"; continue; fi
    python drat/scripts/omega_score.py --responses "$out" --out "$FINAL" \
        --expect-reps "$reps" || echo "!! scoring failed for $out"
done

echo "===== om_syn done $(date) ====="
exit $SYN_RC
