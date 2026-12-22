#!/usr/bin/env bash
# One job list for two GPUs: a GPU takes the next job when its current runs have ended. Longest first within each group.
cd "$(dirname "$0")/.."
py=$HOME/venvs/research/bin/python
list=$(mktemp)
cat > "$list" <<'L'
main_sequence.py seq_hand_core50_gc6d_crop seq_crop
main_sequence.py seq_hand_core50_gc6d_finetune seq_finetune
main_sequence.py seq_hand_core50_gc6d_joint seq_joint
main_yolo.py gc6d_inc10_joint gc6d_inc10_joint
main_yolo.py core50_inc10_joint core50_inc10_joint
L
take() { ( flock 9; head -n 1 "$list"; sed -i 1d "$list" ) 9> "$list.lock"; }
worker() {   # gpu, logs of the runs to wait for
  local gpu=$1 l job script config log code; shift
  for l in "$@"; do until grep -qs '^EXIT' "logs/$l.out"; do sleep 30; done; echo "$(date '+%F %T') $l: $(grep '^EXIT' "logs/$l.out")"; done
  while job=$(take); [ -n "$job" ]; do
    read -r script config log <<< "$job"
    until [ "$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)" -lt 1500 ]; do sleep 30; done
    echo "$(date '+%F %T') GPU $gpu starts $log"
    "$py" "$script" --device "$gpu" --config "configs/yolo26n/$config.json" > "logs/$log.out" 2>&1
    code=$?
    echo "EXIT $code" >> "logs/$log.out"
    echo "$(date '+%F %T') GPU $gpu: $log ended with $code"
  done
  echo "$(date '+%F %T') GPU $gpu: no jobs left"
}
worker 0 gc6d_inc10_finetune core50_inc10_finetune &
worker 1 gc6d_inc10_crop_resume gc6d_inc10_mddetr &
wait
echo "ALL DONE"
