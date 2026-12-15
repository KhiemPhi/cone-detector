#!/usr/bin/env bash
# COCO 2017, 40+40 and 70+10. Usage: bash scripts/run_coco.sh [gpu]
set -euo pipefail
cd "$(dirname "$0")/.."
ulimit -n 65536 || true
for s in 40+40 70+10; do python main.py --device "${1:-0}" --config "configs/coco_$s.json" --save; done
python scripts/summarize.py
