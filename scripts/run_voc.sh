#!/usr/bin/env bash
# main VOC 2007 table. Usage: bash scripts/run_voc.sh [gpu] [split ...]
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:-0}; shift || true
splits=("$@"); [ ${#splits[@]} -gt 0 ] || splits=(19+1 15+5 10+10 5+15 10-5 5-5 15-1 10-1)
for s in "${splits[@]}"; do python main.py --device "$gpu" --config "configs/voc_$s.json"; done
python scripts/summarize.py
