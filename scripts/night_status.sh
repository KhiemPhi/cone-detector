#!/bin/bash
# one line per run of the night: scores after each task, exit code, memory errors
cd ~/research/repos/cone-detector; date -u +%H:%M
for f in logs/lab_inc7_*.out logs/instrument28_*.out logs/gc6d_inc10_native_anchor5.out logs/gc6d_inc10_anchored_crop.out logs/core50_inc10_native_final*.out logs/core50_val11_native_shuffled30.out "$@"; do
  [ -f "$f" ] || continue
  echo "$(basename $f .out): $(tr '\r' '\n' < $f | grep -aE '=> task [0-9]+: (mean|detector [0-9]|\{)' | sed -E 's/.*fused ([0-9.]+).*boxes_only ([0-9.]+).*/\1/; s/.*=> task [0-9]+: detector ([0-9.]+).*/\1/' | cut -c1-30 | tr '\n' ' ') $(grep -aE '^EXIT' $f | tail -1) $(grep -ac 'out of memory' $f | sed 's/^0$//; s/^[1-9].*/OOM!/')"
done
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader | tr '\n' ' '; echo "jobs left: $(wc -l < logs/night_jobs.txt)"
