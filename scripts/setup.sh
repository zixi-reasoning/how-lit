#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d .venv ]; then
  python3 -m venv --system-site-packages .venv
fi
. .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt

echo "setup ok: $(pwd)/.venv"
echo "next: .venv/bin/python scripts/smoke.py"
