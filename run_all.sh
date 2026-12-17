#!/usr/bin/env bash
# Reproduce every number, table and figure in the article (about 8-10 minutes on a laptop CPU).
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
OUT="${1:-results}"
python -m pytest -q tests
python -c "from synthapi.experiments import main; main(outdir='$OUT')"
python -m synthapi.revision
python -m synthapi.revision2
python -m synthapi.tables "$OUT/results.json" tables
python -m synthapi.figures "$OUT/results.json" figures
echo "Done: $OUT/results.json, tables/, figures/"
