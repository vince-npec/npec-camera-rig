#!/bin/bash
# one scale (1.0) and fold per GPU-lock hold; pass 2 (v1's pieces rule for the corrected cells)
E=~/temp.nobackup/npec-406-nn/env-sam/bin/python
for k in 6 1 2 3 4 5; do
  [ -f ~/temp.nobackup/segmentation-plans/runs/plan2v/cv/form2_s10_f${k}.csv ] && continue
  flock ~/temp.nobackup/segmentation-plans/runs/gpu.lock $E form2.py s10 $k >> ~/temp.nobackup/segmentation-plans/runs/plan2v/form2.log 2>&1
done
