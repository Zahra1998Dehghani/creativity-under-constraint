#!/usr/bin/env bash
# Submit the transfer grid for one benchmark: builds the manifests, then per
# dataset submits two sketch arrays (small proposers; 32B self-proposers) and
# a composer array depending on both. Starts from the proposer-composer root.
#   BENCH (omega|omnimath|creativitybench|macgyver), DATASETS (comma list), DRY=1
#   GS, GS_SLOW, REPS, NSK, SK_FAST_TIME, SK_SLOW_TIME, SY_TIME, NICE, MAILOPT
#   BENCH=omnimath DATASETS=base bash drat/scripts/run_bench_all.sh
set -euo pipefail
test -d drat/scripts || { echo "run me from the proposer-composer root"; exit 1; }

BENCH=${BENCH:-omega}; export BENCH
DRY=${DRY:-0}
NICE=${NICE:-0}
NICEOPT=""
test "$NICE" != "0" && NICEOPT="--nice=$NICE"
MAILOPT=${MAILOPT:-}   # e.g. "--mail-type=FAIL --mail-user=user@example.org"
GS=${GS:-1}; GS_SLOW=${GS_SLOW:-1}; REPS=${REPS:-1}; NSK=${NSK:-5}
SK_FAST_TIME=${SK_FAST_TIME:-04:00:00}
SK_SLOW_TIME=${SK_SLOW_TIME:-08:00:00}
SY_TIME=${SY_TIME:-08:00:00}

MD=${MD:-drat/manifests/$BENCH}
mkdir -p "$MD/perds" "drat/outputs/$BENCH/sk" "drat/outputs/$BENCH/syn" "drat/outputs/$BENCH/final" drat/logs

ALL=$(python3 -c "import sys;sys.path.insert(0,'drat/scripts');import omega_common as oc;print(','.join(oc.VORDER))")
DATASETS=${DATASETS:-$ALL}
echo "### BENCH=$BENCH  datasets=$DATASETS  (available: $ALL)"

python3 drat/scripts/build_omega_manifests.py --outdir "$MD" \
        --variants ce --include-ce --datasets "$DATASETS" \
        --reps "$REPS" --n-sketch "$NSK" \
        --group-size "$GS" --group-size-slow "$GS_SLOW"

SKM=$MD/omega_sketch_manifest.tsv
SYG=$MD/omega_synth_groups.tsv
SYC=$MD/omega_synth_manifest.tsv

submit_tier () {   # $1=manifest $2=walltime $3=jobname -> prints jobid or nothing
  local man=$1 t=$2 name=$3 n
  n=$(( $(wc -l < "$man") - 1 ))
  test "$n" -gt 0 || return 0
  if [ "$DRY" = "1" ]; then echo "DRY:$name:0-$((n-1)):$t"; return 0; fi
  sbatch --parsable ${NICEOPT} ${MAILOPT} --array=0-$((n-1)) --time="$t" --job-name="$name" \
         --export=ALL,BENCH="$BENCH",OMEGA_SK_MAN="$man" \
         drat/scripts/omega_sketch.sbatch
}

for TAG in ${DATASETS//,/ }; do
  H=$(head -1 "$SKM")
  FAST=$MD/perds/sk_${TAG}_fast.tsv
  SLOW=$MD/perds/sk_${TAG}_slow.tsv
  echo "$H" > "$FAST"; echo "$H" > "$SLOW"
  awk -F'\t' -v t="$TAG" 'NR>1 && $1==t && $2 !~ /^(self_|phi4mr|sm3t)/' "$SKM" >> "$FAST"
  awk -F'\t' -v t="$TAG" 'NR>1 && $1==t && $2 ~  /^(self_|phi4mr|sm3t)/' "$SKM" >> "$SLOW"
  NF_=$(( $(wc -l < "$FAST") - 1 )); NS_=$(( $(wc -l < "$SLOW") - 1 ))
  # omega_synth.sbatch reads line TASK_ID+2 of the groups file, so the array
  # index is the row position (NR-2), not the group id in $1
  GIDS=$(awk -F'\t' -v t="$TAG" 'NR>1 && $2==t {print NR-2}' "$SYG" | paste -sd,)
  test -n "$GIDS" || { echo "  $TAG: no synth rows, skipped"; continue; }

  A=$(submit_tier "$FAST" "$SK_FAST_TIME" "sk_${BENCH}_${TAG}_f" || true)
  B=$(submit_tier "$SLOW" "$SK_SLOW_TIME" "sk_${BENCH}_${TAG}_s" || true)
  if [ "$DRY" = "1" ]; then
    echo "  $TAG: fast=$NF_ tasks slow=$NS_ tasks -> synth ids $GIDS"
    continue
  fi
  DEP=""
  test -n "$A" && DEP="afterany:$A"
  test -n "$B" && DEP="${DEP:+$DEP:}afterany:$B"
  DEP=${DEP/afterany:*:afterany:/afterany:}
  SY=$(sbatch --parsable ${NICEOPT} ${MAILOPT} ${DEP:+--dependency=$DEP} --array="$GIDS" --time="$SY_TIME" \
        --job-name="sy_${BENCH}_${TAG}" \
        --export=ALL,BENCH="$BENCH",OMEGA_SY_GMAN="$SYG",OMEGA_SY_CMAN="$SYC" \
        drat/scripts/omega_synth.sbatch)
  echo "  $TAG: sk_fast=$A ($NF_) sk_slow=$B ($NS_) -> sy=$SY ($(echo $GIDS | tr ',' ' ' | wc -w) jobs, ${SY_TIME})"
done
