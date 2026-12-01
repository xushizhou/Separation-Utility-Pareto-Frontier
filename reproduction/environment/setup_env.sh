#!/usr/bin/env bash
# Create a virtual environment with the reference training stack.
#
#   bash environment/setup_env.sh                 # Python 3.12 + environment/requirements.txt
#   PYTHON=python3.10 REQ=environment/requirements-py310.txt bash environment/setup_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python3.12}"
REQ="${REQ:-environment/requirements.txt}"
VENV="${VENV:-.venv}"
"$PY" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install --upgrade pip
set --
if [ "$(uname -s)" = Linux ]; then
    set -- --extra-index-url https://download.pytorch.org/whl/cpu
fi
python -m pip install -r "$REQ" "$@"
python -c "import torch, numpy, pandas, sklearn, fairlearn; print('torch', torch.__version__, '| numpy', numpy.__version__, '| pandas', pandas.__version__)"
echo "environment ready: source $VENV/bin/activate; then bash scripts/reproduce_from_results.sh"
