# Tracer pilot results (#665, step 4)

Computed 2026-12-17 11:14 UTC with score_pilot.py, unchanged output, against the rule in METHOD.md (commit c57380c). Interpretation pending review.

```
code  bg        hand_px  IoU A  IoU B IoU AB  A/Hand B/Hand   A/B  conf A / B
P01   blue mat      9738  0.857  0.858  0.902  0.951  0.941  1.010  clear / uncertain
P02   mat          90457  0.890  0.859  0.869  0.986  0.943  1.046  uncertain / uncertain
P03   soil         26719  0.891  0.870  0.913  0.949  0.927  1.023  clear / uncertain
P04   soil         44462  0.931  0.921  0.933  0.968  0.959  1.009  clear / uncertain
P05   blue mat      6292  0.866  0.851  0.884  1.059  1.112  0.952  clear / uncertain
P06   blue mat      7954  0.869  0.825  0.866  0.997  1.025  0.973  clear / clear
P07   blue mat      7421  0.842  0.866  0.855  1.018  1.072  0.950  clear / clear
P08   soil         49574  0.905  0.908  0.911  0.987  0.990  0.997  clear / uncertain
P09   soil         54861  0.869  0.894  0.865  0.931  0.929  1.002  clear / uncertain
P10   blue mat      8281  0.897  0.880  0.921  1.018  1.019  0.999  clear / clear

All crops (n=10)
  A : pooled IoU 0.891, median IoU 0.880, median area ratio 0.986 (range 0.931 to 1.059)
  B : pooled IoU 0.882, median IoU 0.868, median area ratio 0.975 (range 0.927 to 1.112)
  AB: pooled IoU 0.890, median IoU 0.893, median area ratio 1.001 (range 0.950 to 1.046)

Background: blue mat (n=5)
  A : pooled IoU 0.866, median IoU 0.866, median area ratio 1.018 (range 0.951 to 1.059)
  B : pooled IoU 0.856, median IoU 0.858, median area ratio 1.025 (range 0.941 to 1.112)
  AB: pooled IoU 0.886, median IoU 0.884, median area ratio 0.973 (range 0.950 to 1.010)

Background: mat (n=1)
  A : pooled IoU 0.890, median IoU 0.890, median area ratio 0.986 (range 0.986 to 0.986)
  B : pooled IoU 0.859, median IoU 0.859, median area ratio 0.943 (range 0.943 to 0.943)
  AB: pooled IoU 0.869, median IoU 0.869, median area ratio 1.046 (range 1.046 to 1.046)

Background: soil (n=4)
  A : pooled IoU 0.898, median IoU 0.898, median area ratio 0.958 (range 0.931 to 0.987)
  B : pooled IoU 0.901, median IoU 0.901, median area ratio 0.944 (range 0.927 to 0.990)
  AB: pooled IoU 0.903, median IoU 0.912, median area ratio 1.006 (range 0.997 to 1.023)
```

Decision rule outcome: neither 'go' (needs pooled IoU >= 0.90 for both tracers; A 0.891, B 0.882) nor 'stop' (pooled IoU < 0.85 or median area ratio outside 0.80-1.20). In between: left to the project lead.
