#!/usr/bin/env sh
# Installs SciSim into .venv the first time, then starts it. For macOS and Linux.
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python
if [ ! -f .venv/installed.txt ]; then
  echo "Setting up SciSim. This needs an internet connection once and takes a few minutes."
  if [ ! -x "$PY" ]; then
    SYSTEM=""
    for NAME in python3.12 python3.11 python3 python3.13 python3.14 python3.15; do
      if "$NAME" -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null; then SYSTEM=$NAME; break; fi
    done
    if [ -z "$SYSTEM" ]; then
      echo "Python 3.11 or newer was not found. Install it, then start this script again." >&2
      exit 1
    fi
    "$SYSTEM" -m venv .venv || { rm -rf .venv; exit 1; }
  fi
  "$PY" -m pip install --upgrade pip
  "$PY" -m pip install -r requirements.txt
  "$PY" -m pip install "numba>=0.59" || echo "Numba could not be installed. SciSim runs without it, only slower."
  echo ready > .venv/installed.txt
fi
exec "$PY" -m scisim "$@"
