#!/bin/bash
# as night_queue.sh, for the runs that do not use the cone-native trainer: started through scripts/strict_run.py; jobs file $2
cd ~/research/repos/cone-detector; G=$1; J=$2
while true; do
  job=$(flock $J.lock sh -c "head -1 $J; sed -i 1d $J")
  [ -z "$job" ] && break
  IFS='|' read -r main config extra <<< "$job"
  log=logs/${config}$(echo "$extra" | tr -d ' -').out
  ~/venvs/research/bin/python scripts/strict_run.py $main --device $G --config configs/yolo26n/$config.json $extra > $log 2>&1; echo EXIT $? >> $log
done
