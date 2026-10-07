#!/bin/bash
# Copy a Hugging Face snapshot or local model directory to node-local disk and
# print the local path; on any problem it prints the original location instead.
# Diagnostics go to stderr. STAGE_PAR sets the number of parallel copies.
#   LOCAL=$(bash drat/scripts/stage_model.sh Qwen/Qwen3-32B [destroot])
set -uo pipefail

MODEL="${1:?usage: stage_model.sh <hf-id-or-path> [destroot]}"
DESTROOT="${2:-${TMPDIR:-/tmp}}"
PAR="${STAGE_PAR:-4}"
log() { echo "[stage] $*" >&2; }

# resolve the snapshot directory
if [ -d "$MODEL" ]; then
  SNAP="$MODEL"
else
  SNAP=$(python - "$MODEL" <<'PY' 2>/dev/null
import sys
try:
    from huggingface_hub import snapshot_download
    print(snapshot_download(sys.argv[1], local_files_only=True))
except Exception:
    pass
PY
)
fi
if [ -z "${SNAP:-}" ] || [ ! -d "$SNAP" ]; then
  log "cannot resolve '$MODEL' in the local cache - passing through unchanged"
  echo "$MODEL"; exit 0
fi

SLUG=$(echo "$MODEL" | tr '/:' '__')
DEST="$DESTROOT/stage_$SLUG"

# already staged in this allocation?
if [ -f "$DEST/.stage_complete" ]; then
  log "already staged: $DEST"
  echo "$DEST"; exit 0
fi

NEED=$(du -sm --dereference "$SNAP" 2>/dev/null | cut -f1)
FREE=$(df -m --output=avail "$DESTROOT" 2>/dev/null | tail -1 | tr -d ' ')
log "$MODEL: ${NEED:-?} MB needed, ${FREE:-?} MB free in $DESTROOT"
if [ -z "${NEED:-}" ] || [ -z "${FREE:-}" ] || [ "$FREE" -lt "$((NEED + 5000))" ]; then
  log "insufficient node-local space - loading from the shared FS (SLOW)"
  echo "$SNAP"; exit 0
fi

# copy
rm -rf "$DEST"; mkdir -p "$DEST"
LIST=$(mktemp)
( cd "$SNAP" && find . -mindepth 1 -type d -follow -printf '%P\n' ) 2>/dev/null \
  | while IFS= read -r d; do [ -n "$d" ] && mkdir -p "$DEST/$d"; done
( cd "$SNAP" && find . -type f -follow -printf '%P\0' ) 2>/dev/null > "$LIST"

t0=$(date +%s)
xargs -0 -a "$LIST" -P "$PAR" -I{} \
      dd if="$SNAP/{}" of="$DEST/{}" bs=8M status=none
rc=$?
t1=$(date +%s); dt=$((t1 - t0)); [ "$dt" -eq 0 ] && dt=1
rm -f "$LIST"

if [ "$rc" -ne 0 ]; then
  log "copy failed (rc=$rc) - falling back to the shared FS"
  rm -rf "$DEST"; echo "$SNAP"; exit 0
fi

GOT=$(du -sm "$DEST" | cut -f1)
log "staged ${GOT} MB in ${dt}s = $((GOT / dt)) MB/s  (P=$PAR)  -> $DEST"
if [ "$GOT" -lt "$((NEED * 95 / 100))" ]; then
  log "SIZE MISMATCH: got ${GOT} MB, expected ${NEED} MB - falling back"
  rm -rf "$DEST"; echo "$SNAP"; exit 0
fi

touch "$DEST/.stage_complete"
echo "$DEST"
