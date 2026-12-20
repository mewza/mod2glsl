#!/bin/bash
# install.sh: the package's own Python environment (.venv beside this file) with numpy, scipy, Pillow and scikit-learn.
# PYTHON=/path/to/python3 ./install.sh picks the interpreter (default: python3 on PATH).
# VENV_ARGS=--system-site-packages ./install.sh reuses the packages that Python already has (no downloads for those).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
"$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else "Python 3.9 or newer is needed")'
# the WAV / MP3 toolchain binaries were built locally, not notarised: lift the download quarantine from this folder only
xattr -dr com.apple.quarantine "$HERE" 2>/dev/null || true
"$PY" -m venv $VENV_ARGS "$HERE/.venv"
"$HERE/.venv/bin/python3" -m pip install -q --upgrade pip
"$HERE/.venv/bin/python3" -m pip install -q -r "$HERE/requirements.txt"
echo "ready: $HERE/mod_player.sh SONG.mod"
