#!/bin/bash
# Metrology log 65.8: run on the development Pi. Times grow and the frozen pixel forest with 4 jobs, then
# with 2 jobs, each in its own process under `ulimit -v $CAP`, the app left running. Before each method: a
# pause of at least 60 s, then a wait until the 1-minute load average is below 0.5 (at most 15 min). Before
# and after each method: load, CPU temperature, throttling flags, CPU clock and governor, the busiest
# processes and memory, appended to OUT/conditions.txt.
#   run_pi.sh ROOT        ROOT holds venv/ and bundle/ (bundle.py); results in ROOT/out
#   CAP (kB, default 3500000), SPECS (default "grow:4 forest:4 grow:2 forest:2")
set -uo pipefail
ROOT=$1
B=$ROOT/bundle
W=$B/wt
OUT=$ROOT/out
PY=$ROOT/venv/bin/python
CAP=${CAP:-3500000}
COND=$OUT/conditions.txt
mkdir -p "$OUT"

cond() {
  {
    echo "-- $1 $(date -u +%FT%TZ)"
    uptime
    vcgencmd measure_temp
    vcgencmd get_throttled
    for c in 0 1 2 3; do
      echo "cpu$c $(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_cur_freq) kHz" \
           "$(cat /sys/devices/system/cpu/cpu$c/cpufreq/scaling_governor)"
    done
    top -b -n 1 -o %CPU | sed -n '7,12p'
    free -m | sed -n 2p
  } >> "$COND"
}

wait_quiet() {
  local t0
  t0=$(date +%s)
  sleep 60
  while awk '{exit !($1 >= 0.5)}' /proc/loadavg; do
    sleep 10
    [ $(( $(date +%s) - t0 )) -gt 900 ] && break
  done
  echo "waited $(( $(date +%s) - t0 )) s before the method; load average $(cut -d' ' -f1-3 /proc/loadavg)" >> "$COND"
}

echo "== run $(date -u +%FT%TZ), cap $CAP kB, $(nproc) CPUs, $(grep MemTotal /proc/meminfo)" >> "$COND"
echo "app version: $(git -C "$HOME/npec_camera_rig" log --oneline -1)" >> "$COND"
echo "experiments (id, state): $(curl -s localhost:8000/api/experiments \
  | python3 -c 'import json,sys; print([(e["id"], e["state"]) for e in json.load(sys.stdin)])')" >> "$COND"
for spec in ${SPECS:-grow:4 forest:4 grow:2 forest:2}; do
  m=${spec%:*}
  j=${spec#*:}
  wait_quiet
  cond "before $m, $j jobs, ulimit -v $CAP"
  save=""
  [ "$j" = 4 ] && save=1
  (
    ulimit -v "$CAP"
    cd "$W/experiments/d6-hybrid-repro/pi-timing" &&
      BUNDLE=$B SAVE_MASKS=$save PYTHONPATH="$W/src:$W/experiments/663-segmentation-plans/harness" \
      "$PY" -B time_pi.py "$m" "$j" "$OUT"
  ) 2>&1 | grep -v Warning | tee -a "$OUT/timing.log"
  echo "exit status ${PIPESTATUS[0]}" >> "$COND"
  cond "after $m, $j jobs"
done
echo "== done $(date -u +%FT%TZ)" >> "$COND"
