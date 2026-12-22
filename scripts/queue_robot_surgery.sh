#!/bin/bash
# robot (lab_inc7) and surgery (instrument28_inc7), each within its own task stream; one chain per freed place on GPU $1
cd ~/research/repos/cone-detector; G=$1; PY=~/venvs/research/bin/python
go() { $PY $1 --device $G --config configs/yolo26n/$2.json > logs/$2.out 2>&1; echo EXIT $? >> logs/$2.out; }
chain() { for p in lab_inc7 instrument28_inc7; do for m in "$@"; do go ${m%%:*} ${p}_${m##*:}; done; done; }
until tail -1 logs/core50_val11_native_stream4.out | grep -q "^EXIT"; do sleep 20; done
chain main_cone_native.py:native_anchor5 main_protocol.py:joint_lr002 &
until tail -1 logs/core50_val11_native_shuffled12.out | grep -q "^EXIT 0"; do sleep 20; done
chain main_protocol.py:crop main_anchored_crop.py:anchored_crop main_protocol.py:finetune_lr002 &
wait
