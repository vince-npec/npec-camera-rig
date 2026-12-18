#!/bin/bash
# Metrology log 65.6.1: run time_methods.py for every method, one process each, recording the GPU and the
# machine load before each. Outputs in $OUTDIR (timing/<method>.json, conditions.txt, timing.log).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
WT=$(cd "$HERE/../../.." && pwd)
OUTDIR=${TIMING_OUT:-/home/txoof/temp.nobackup/d6-hybrid-repro/compare/timing}
mkdir -p "$OUTDIR"
VENV=/home/txoof/temp.nobackup/npec-camera-rig/.venv/bin/python
ENVSAM=/home/txoof/temp.nobackup/npec-406-nn/env-sam/bin/python
PYLIB=/home/txoof/temp.nobackup/segmentation-plans/runs/plan2/pylib
BASE="$WT/src:$WT/experiments/663-segmentation-plans/harness"
for m in ${METHODS:-grow margin20 margin10 ruleA forest sam3 hybrid}; do
  {
    echo "== $m $(date -u +%FT%TZ)"
    nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv,noheader
    echo "compute processes: $(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader | tr '\n' ';')"
    echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
    lscpu | grep -E 'Model name|^CPU\(s\)' | tr -s ' '
  } >> "$OUTDIR/conditions.txt"
  case $m in
    forest) PY=$VENV; PP="$BASE:$PYLIB" ;;
    sam3|hybrid) PY=$ENVSAM; PP="$BASE" ;;
    *) PY=$VENV; PP="$BASE" ;;
  esac
  (cd "$HERE" && PYTHONPATH="$PP" "$PY" -B time_methods.py "$m") 2>&1 | grep -v Warning | tee -a "$OUTDIR/timing.log"
done
