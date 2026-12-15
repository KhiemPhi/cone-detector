#!/usr/bin/env bash
# COCO 2017 train, val and annotations -> data/coco
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data/coco; cd data/coco
for f in zips/train2017.zip zips/val2017.zip annotations/annotations_trainval2017.zip; do
  wget -c "http://images.cocodataset.org/$f"
  unzip -qn "$(basename "$f")"
done
