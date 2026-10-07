#!/usr/bin/env bash
# Same grid as run_bench_all.sh, run as chains of short jobs that resume from
# their checkpoints. Manifests are copied per dataset into <MD>/perds/ because
# array tasks read them at start time.
#   BENCH, DATASETS, PVARS, DRY=1, GS, GS_SLOW, REPS, NSK, CHAIN_TIME, CHAIN_SECS, CHAIN_MAX, MAILOPT
#   BENCH=omega DATASETS=length,char bash drat/scripts/run_bench_chain.sh
set -euo pipefail
test -d drat/scripts || { echo "run me from the proposer-composer root"; exit 1; }
BENCH=${BENCH:-omega}; export BENCH
DRY=${DRY:-0}
GS=${GS:-1}; GS_SLOW=${GS_SLOW:-1}; REPS=${REPS:-1}; NSK=${NSK:-5}
CHAIN_TIME=${CHAIN_TIME:-01:00:00}
CHAIN_SECS=${CHAIN_SECS:-3600}
CHAIN_MAX=${CHAIN_MAX:-24}
MAILOPT=${MAILOPT:-}   # e.g. "--mail-type=FAIL --mail-user=user@example.org"
PVARS=${PVARS:-ce}
CEFLAG=""
case ",$PVARS," in *,ce,*) CEFLAG="--include-ce";; esac
MDTAG=$(echo "$PVARS" | tr "," "-")
MD=${MD:-drat/manifests/${BENCH}__${MDTAG}}
mkdir -p "$MD/perds" "drat/outputs/$BENCH/sk" "drat/outputs/$BENCH/syn" "drat/outputs/$BENCH/final" drat/logs

ALL=$(python3 -c "import sys;sys.path.insert(0,'drat/scripts');import omega_common as oc;print(','.join(oc.VORDER))")
DATASETS=${DATASETS:-$ALL}
echo "### BENCH=$BENCH pvars=$PVARS datasets=$DATASETS link=$CHAIN_TIME max_links=$CHAIN_MAX"

python3 drat/scripts/build_omega_manifests.py --outdir "$MD" \
        --variants "$PVARS" $CEFLAG --datasets "$DATASETS" \
        --reps "$REPS" --n-sketch "$NSK" \
        --group-size "$GS" --group-size-slow "$GS_SLOW"

SKM=$MD/omega_sketch_manifest.tsv
SYG=$MD/omega_synth_groups.tsv
SYC=$MD/omega_synth_manifest.tsv
CE="ALL,BENCH=$BENCH,CHAIN_LINK=1,CHAIN_MAX=$CHAIN_MAX,CHAIN_SECS=$CHAIN_SECS,CHAIN_TIME=$CHAIN_TIME"

for TAG in ${DATASETS//,/ }; do
  # snapshot all three manifests for this dataset
  SKT=$MD/perds/sk_${TAG}.tsv
  head -1 "$SKM" > "$SKT"; awk -F'\t' -v t="$TAG" 'NR>1 && $1==t' "$SKM" >> "$SKT"
  SYGT=$MD/perds/syg_${TAG}.tsv
  head -1 "$SYG" > "$SYGT"; awk -F'\t' -v t="$TAG" 'NR>1 && $2==t' "$SYG" >> "$SYGT"
  SYCT=$MD/perds/syc_${TAG}.tsv
  head -1 "$SYC" > "$SYCT"; awk -F'\t' -v t="$TAG" 'NR>1 && $1==t' "$SYC" >> "$SYCT"

  NSKR=$(( $(wc -l < "$SKT")  - 1 ))
  NSY=$((  $(wc -l < "$SYGT") - 1 ))
  test "$NSY" -gt 0 || { echo "  $TAG: no synth rows, skipped"; continue; }

  if [ "$DRY" = "1" ]; then
    echo "  $TAG: sketch chain 0-$((NSKR-1)) ($NSKR rows) -> synth chain 0-$((NSY-1)) ($NSY groups) [snapshots in $MD/perds/]"
    continue
  fi

  SK=$(sbatch --parsable ${MAILOPT} --array=0-$((NSKR-1)) --time="$CHAIN_TIME" \
       --job-name="skch_${BENCH}_${TAG}" \
       --export="$CE",OMEGA_SK_MAN="$SKT" \
       drat/scripts/omega_sketch_chain.sbatch)

  SY=$(sbatch --parsable ${MAILOPT} --array=0-$((NSY-1)) --time="$CHAIN_TIME" \
       --dependency=afterany:"$SK" \
       --job-name="ch_${BENCH}_${TAG}" \
       --export="$CE",OMEGA_SY_GMAN="$SYGT",OMEGA_SY_CMAN="$SYCT" \
       drat/scripts/omega_synth_chain.sbatch)

  echo "  $TAG: sketch=$SK ($NSKR rows) -> synth=$SY ($NSY groups), ${CHAIN_TIME} links"
done
