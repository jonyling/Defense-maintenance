#!/usr/bin/env bash
# Launch the local Gradio demo (conda env: saf-demo)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate saf-demo
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Starting SAF mini-demo at http://127.0.0.1:7860"
exec python -m src.app.gradio_app
