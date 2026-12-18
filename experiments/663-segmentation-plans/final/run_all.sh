#!/bin/bash
# usage: run_all.sh METHOD   (env.sh sourced here); exp 5 first, then the other sets, one method after the other
source ~/temp.nobackup/segmentation-plans/runs/plan2/env.sh
cd "$(dirname "$0")"
L=~/temp.nobackup/segmentation-plans/runs/final
m=$1
export P2_NJOBS=${P2_NJOBS:-6}
$PY score_exp5.py $m > $L/score_exp5_$m.log 2>&1
for s in log24 log44 log33test log24_4 log36 steady; do
  $PY score_final.py $m $s > $L/score_${s}_$m.log 2>&1
done
echo done > $L/done_$m
