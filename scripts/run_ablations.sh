#!/usr/bin/env bash
# leave-one-out study on VOC 5-5. All runs start from the same first-task detector. Usage: bash scripts/run_ablations.sh [gpu]
set -euo pipefail
cd "$(dirname "$0")/.."
gpu=${1:-0}; run=logs/voc2007/5-5/reproduce/seed0
[ -f "$run/task4.pt" ] || python main.py --device "$gpu" --config configs/voc_5-5.json --seed 0 --save
for a in no_projection no_pseudo_labels no_cone_replay no_feature_hold no_decorrelation no_focus finetune; do
  python main.py --device "$gpu" --config configs/voc_5-5.json --seed 0 --ablation "$a" --first-task "$run/task1.pt"
done
python scripts/summarize.py
