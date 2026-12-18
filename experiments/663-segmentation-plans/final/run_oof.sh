#!/bin/bash
source ~/temp.nobackup/segmentation-plans/runs/plan2/env.sh
cd "$(dirname "$0")"; L=~/temp.nobackup/segmentation-plans/runs/final
export P2_NJOBS=6
$PY oof_variant.py f2 > $L/oof_f2.log 2>&1
$PY oof_variant.py f1 > $L/oof_f1.log 2>&1
