#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
task_python='.venv/bin/python'
if [[ ! -x "$task_python" ]]; then task_python=python3; fi
[[ -f dist/index.html ]] || { echo 'Run npm run build or bash scripts/setup.sh first.'; exit 1; }
echo 'Open http://127.0.0.1:8765 in your browser. Press Ctrl+C to stop.'
exec "$task_python" -m backend.server "$@"
