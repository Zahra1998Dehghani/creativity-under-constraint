#!/bin/bash
# Settings shared by the SLURM launchers in this folder, taken from the
# environment with these defaults (source it from the proposer-composer folder):
#   PROJECT   the proposer-composer folder (default: the folder above this script's)
#   VENV      virtual environment to activate, if it exists (default: myenv at the repository root)
#   HF_HOME   Hugging Face cache (left as set in the environment)
#   HTTP_PROXY / HTTPS_PROXY  exported as http_proxy / https_proxy when set
PROJECT=${PROJECT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
cd "$PROJECT"
VENV=${VENV:-$PROJECT/../../myenv}
if [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
[ -n "${HTTP_PROXY:-}" ] && export http_proxy="$HTTP_PROXY"
[ -n "${HTTPS_PROXY:-}" ] && export https_proxy="$HTTPS_PROXY"
mkdir -p drat/logs drat/outputs drat/models
