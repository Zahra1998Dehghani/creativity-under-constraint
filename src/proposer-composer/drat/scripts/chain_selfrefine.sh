#!/bin/bash
# Submit N copies of selfrefine.sbatch chained with afterany; each link
# resumes from the per-composer JSONL cache.
#   bash drat/scripts/chain_selfrefine.sh [N]   (default N=4)
set -euo pipefail
N=${1:-4}
J=$(sbatch --parsable drat/scripts/selfrefine.sbatch)
echo "link 1: $J"
for i in $(seq 2 "$N"); do
  J=$(sbatch --parsable --dependency=afterany:"$J" drat/scripts/selfrefine.sbatch)
  echo "link $i: $J"
done
