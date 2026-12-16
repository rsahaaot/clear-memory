#!/usr/bin/env bash
# CLEAR start script for Linux/macOS. Run from the clear-memory folder.
set -e
if [ ! -d .venv ]; then
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install -r requirements.txt
else
  . .venv/bin/activate
fi
if [ ! -f configs/local.json ]; then
  python -m app.cli init --user "${USER:-me}" --admin
  echo "Copy the token above; you will paste it into the web console."
fi
python -m app.cli doctor || true
python -m app.cli serve
