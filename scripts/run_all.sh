#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
/usr/bin/python3 scripts/setup.py
/usr/bin/python3 -B -m unittest discover -s tests -v
/usr/bin/python3 scripts/study.py pilot
/usr/bin/python3 scripts/study.py study
/usr/bin/python3 scripts/study.py quality
/usr/bin/python3 scripts/study.py extras
MPLCONFIGDIR="$PWD/tmp/matplotlib" .venv/bin/python scripts/analyze.py
