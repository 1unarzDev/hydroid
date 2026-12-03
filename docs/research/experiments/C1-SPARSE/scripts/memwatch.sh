#!/bin/bash
# Kill the newest C1-SPARSE python run if MemAvailable drops below 1 GB (memory gate).
while true; do
  a=$(awk '/MemAvailable/ {print $2}' /proc/meminfo)
  if [ "$a" -lt 1000000 ]; then
    p=$(pgrep -n -f "C1-SPARSE/scripts/|scripts/(probe3|cert1d|h1b|moment_check)\.py")
    [ -n "$p" ] && kill "$p" && echo "$(date) killed $p at MemAvailable=$a" >> ~/hydroid/docs/experiments/C1-SPARSE/raw/memwatch.log
  fi
  sleep 10
done
