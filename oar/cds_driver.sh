#!/bin/bash
# CDS download chain for calculco, where compute nodes have internet but no oarsub/oarstat (checked 2026-12-10):
# this light loop runs on the FRONT END and submits one download job at a time (src.download.chain, no --chain);
# the downloading, cropping and splitting happen inside the OAR job. One CDS request at a time is guaranteed by
# the chain's lock + this loop (never more than one job of ours in the queue).
#
# Start (from the repo root):   nohup ./oar/cds_driver.sh >> data/phase3/download/_state/driver.log 2>&1 &
# Progress:                     ~/venvs/weather/bin/python -m src.download.chain status ; tail data/phase3/download/_state/driver.log
# Stop after the current step:  ~/venvs/weather/bin/python -m src.download.chain stop   (the loop then ends too)
set -u
cd /nfs/home/lisic/bschafer/5_weather/weather_classification
PY=/nfs/home/lisic/bschafer/venvs/weather/bin/python
STATE=data/phase3/download/_state

left() {  # number of requests still to do (same rule as the worker: not done, fewer than 3 failed attempts)
    "$PY" -c "
from pathlib import Path
from src.download.chain import DEFAULT_OUT, State, load_plan, remaining
print(len(remaining(load_plan(DEFAULT_OUT), DEFAULT_OUT, State(DEFAULT_OUT))))"
}

echo "[$(date)] driver started on $(hostname), pid $$"
while true; do
    if [ -e "$STATE/STOP" ]; then echo "[$(date)] STOP file: driver ends"; break; fi
    n=$(left) || { echo "[$(date)] could not read the plan, retry in 10 min"; sleep 600; continue; }
    if [ "$n" -eq 0 ]; then echo "[$(date)] nothing left: driver ends"; break; fi
    out=$("$PY" -m src.download.chain submit --no-chain 2>&1); echo "$out"
    job=$(echo "$out" | grep -o 'OAR_JOB_ID=[0-9]*' | cut -d= -f2)
    if [ -z "$job" ]; then echo "[$(date)] submission failed, retry in 10 min"; sleep 600; continue; fi
    echo "[$(date)] job $job submitted, $n requests left"
    while oarstat -s -j "$job" 2>/dev/null | grep -qvE 'Terminated|Error'; do sleep 60; done
    echo "[$(date)] job $job ended: $(oarstat -s -j "$job" 2>/dev/null)"
    sleep 30
done
