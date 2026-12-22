#!/bin/bash
# validation runs, never more than three programs on a GPU: the shuffled reference now; the two streamed runs when the test-protocol
# runs on the GPU have ended
cd ~/research/repos/cone-detector; R=logs/yolo26n/core50/inc10; G=$1
go() { (~/venvs/research/bin/python main_cone_native.py --device $G --config configs/yolo26n/core50_val11_native_$1.json >> logs/core50_val11_native_$1.out 2>&1; echo EXIT $? >> logs/core50_val11_native_$1.out) & }
go shuffled12
while tmux has-session -t fast12 2>/dev/null || tmux has-session -t v13_stream4 2>/dev/null; do sleep 20; done
for r in stream12 stream4; do
  mkdir -p $R/cone_native_val_$r/seed0/runs && cp -r $R/cone_native_val_shuffled12/seed0/runs/task1 $R/cone_native_val_$r/seed0/runs/ && cp $R/cone_native_val_shuffled12/seed0/memory_task1.pt $R/cone_native_val_$r/seed0/
  go $r
done
wait
