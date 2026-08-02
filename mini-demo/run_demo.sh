#!/usr/bin/env bash
# Launch the local Gradio demo (prefers .venv; falls back to conda saf-demo)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
if [[ -x "$ROOT/.venv/bin/python" ]]; then
  # shellcheck disable=SC1091
  source "$ROOT/.venv/bin/activate"
elif command -v conda >/dev/null 2>&1; then
  # shellcheck disable=SC1091
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate saf-demo
else
  echo "No .venv or conda saf-demo found. Create one first." >&2
  exit 1
fi
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
echo "Starting SAF mini-demo at http://127.0.0.1:7860"
exec python -m src.app.gradio_app
