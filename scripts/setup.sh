#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.local/python"
uv python install 3.11
test -f .venv/bin/python || uv venv --python 3.11 .venv
torch_index='https://download.pytorch.org/whl/cu126'
if [[ "${1:-}" == '--cpu' ]]; then torch_index='https://download.pytorch.org/whl/cpu'; fi
uv pip install --python .venv/bin/python torch==2.8.0 --index-url "$torch_index"
uv pip install --python .venv/bin/python -r requirements.txt -r requirements-verification.txt
if [[ ! -f dist/index.html ]]; then
  npm install --no-audit --no-fund
  npm run build
fi
.venv/bin/python scripts/download_models.py
.venv/bin/python scripts/verify_model.py
if command -v ollama >/dev/null; then ollama pull qwen3-vl:4b; else echo 'Install Ollama: https://ollama.com/download, then run: ollama pull qwen3-vl:4b'; fi
echo 'Setup complete. Run bash scripts/launch.sh and open http://127.0.0.1:8765'
