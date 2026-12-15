#!/usr/bin/env bash
# PASCAL VOC 2007 trainval and test -> data/VOCdevkit/VOC2007
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p data; cd data
for f in VOCtrainval_06-Nov-2007.tar VOCtest_06-Nov-2007.tar; do
  wget -c "http://host.robots.ox.ac.uk/pascal/VOC/voc2007/$f"
  tar -xf "$f"
done
