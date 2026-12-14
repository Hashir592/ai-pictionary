#!/usr/bin/env bash
# macOS / Linux one-click start:   bash run_demo.sh
cd "$(dirname "$0")" || exit 1
if command -v python3 >/dev/null 2>&1; then
  exec python3 run.py "$@"
else
  exec python run.py "$@"
fi
