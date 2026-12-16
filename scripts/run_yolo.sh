#!/usr/bin/env bash
# YOLO26n experiments. Usage: bash scripts/run_yolo.sh [gpu] [robot|public]
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:-0}
case ${2:-robot} in
  robot) configs=(configs/yolo26n/robot_*.json) ;;
  public) configs=(configs/yolo26n/voc_*.json configs/yolo26n/core50_*.json) ;;
esac
for c in "${configs[@]}"; do python main_yolo.py --device "$gpu" --config "$c"; done
python scripts/summarize_yolo.py
