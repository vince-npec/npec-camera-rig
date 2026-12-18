#!/bin/bash
# Metrology log 65.12: 65.8's run_pi.sh, run on the 4 GB controller testpi-02. Times grow and the frozen pixel
# forest with 4 jobs, then with 2 jobs, each in its own process under `ulimit -v $CAP`, with time_pi.py from
# 65.8's bundle unchanged. Changes from run_pi.sh (log 65.12, "What differs"):
#   - no rig app here: the app version and experiment lines are replaced by the machine and its other users;
#   - load rule: at least 60 s pause, then while the 1-minute load average is above 1.0, check every 60 s,
#     at most 10 minutes, then run anyway (recorded);
#   - load record adds `ps` top 10 by CPU, a count of processes above 10% of a core (top, 2nd iteration),
#     and vmstat every 5 s while each method runs (OUT/vmstat_<method>_j<jobs>.txt).
#   run_4gb.sh ROOT        ROOT holds venv/ and bundle/; results in ROOT/out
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
    echo "top (2nd sample, 1 s):"
    top -b -n 2 -d 1 -o %CPU -w 200 | awk '/^top -/{n++} n==2' | sed -n '7,14p'
    echo "processes above 10% of a core (top, 2nd sample, excluding top): $(top -b -n 2 -d 1 -o %CPU -w 200 \
      | awk '/^top -/{n++} n==2 && $1 ~ /^[0-9]+$/ && $9+0 > 10 && $12 != "top"' | wc -l)"
    echo "ps -eo pcpu,rss,comm --sort=-pcpu | head -11:"
    ps -eo pcpu,rss,comm --sort=-pcpu | head -11
    free -m
  } >> "$COND"
}

wait_quiet() {
  local t0
  t0=$(date +%s)
  sleep 60
  while awk '{exit !($1 > 1.0)}' /proc/loadavg; do
    echo "  $(date -u +%T) load $(cut -d' ' -f1-3 /proc/loadavg), waiting" >> "$COND"
    [ $(( $(date +%s) - t0 )) -ge 660 ] && { echo "  load never dropped to 1.0 in 10 min: running anyway" >> "$COND"; break; }
    sleep 60
  done
  echo "waited $(( $(date +%s) - t0 )) s before the method; load average $(cut -d' ' -f1-3 /proc/loadavg)" >> "$COND"
}

echo "== run $(date -u +%FT%TZ), cap $CAP kB, $(nproc) CPUs, $(grep MemTotal /proc/meminfo), $(grep SwapTotal /proc/meminfo)" >> "$COND"
echo "machine: $(tr -d '\0' < /proc/device-tree/model), $(uname -srm), host $(hostname)" >> "$COND"
echo "no rig app on this machine; logged-in users: $(who | wc -l); claude processes: $(pgrep -c -x claude)" >> "$COND"
for spec in ${SPECS:-grow:4 forest:4 grow:2 forest:2}; do
  m=${spec%:*}
  j=${spec#*:}
  wait_quiet
  cond "before $m, $j jobs, ulimit -v $CAP"
  save=""
  [ "$j" = 4 ] && save=1
  vmstat -t 5 > "$OUT/vmstat_${m}_j${j}.txt" &
  vm=$!
  (
    ulimit -v "$CAP"
    cd "$W/experiments/d6-hybrid-repro/pi-timing" &&
      BUNDLE=$B SAVE_MASKS=$save PYTHONPATH="$W/src:$W/experiments/663-segmentation-plans/harness" \
      "$PY" -B time_pi.py "$m" "$j" "$OUT"
  ) 2>&1 | grep -v Warning | tee -a "$OUT/timing.log"
  echo "exit status ${PIPESTATUS[0]}" >> "$COND"
  kill "$vm"
  cond "after $m, $j jobs"
done
echo "== done $(date -u +%FT%TZ)" >> "$COND"
