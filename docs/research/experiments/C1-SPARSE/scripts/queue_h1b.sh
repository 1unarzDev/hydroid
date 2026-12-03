#!/bin/bash
cd ~/hydroid/docs/experiments/C1-SPARSE
export OMP_NUM_THREADS=2 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
V=~/.cache/hydroid-venv/bin/python
memok() { [ $(awk '/MemAvailable/ {print $2}' /proc/meminfo) -gt 2000000 ]; }
while pgrep -f "probe3.py cat 1.0" >/dev/null || ! memok; do sleep 30; done
nohup nice -n 15 $V scripts/h1b.py sdp 0/1 > raw/h1b_sdp.log 2>&1 &
while pgrep -f "cert1d.py lag" >/dev/null || ! memok; do sleep 30; done
nohup nice -n 15 $V scripts/h1b.py traj > raw/h1b_traj.log 2>&1 &
