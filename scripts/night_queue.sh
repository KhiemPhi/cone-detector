#!/bin/bash
# one worker: takes the first line of the jobs file (script|config|extra arguments), runs it on GPU $1, repeats until the file is empty
cd ~/research/repos/cone-detector; G=$1; J=logs/night_jobs.txt
while true; do
  job=$(flock $J.lock sh -c "head -1 $J; sed -i 1d $J")
  [ -z "$job" ] && break
  IFS='|' read -r main config extra <<< "$job"
  log=logs/${config}$(echo "$extra" | tr -d ' -').out
  ~/venvs/research/bin/python $main --device $G --config configs/yolo26n/$config.json $extra > $log 2>&1; echo EXIT $? >> $log
done
