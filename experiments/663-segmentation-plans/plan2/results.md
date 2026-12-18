# Plan 2 v0 results (development check, frozen EDGE_W 8, MAX_DEPTH 16, THR 0.2, MIN_MM2 0.5)

Scored once with the committed step 0 harness on media-server (a shared 16-core machine, not a Pi). One forest for every photo. Human floor: IoU 0.915, about 4.0% area per outline. Plans 1 and 3 are their own results files (`runs/plans13/plan1/results`, `plan3/results`).

## Outline sets (hand outlines; items scored with the harness)

| Set | Method | n | median r | p10 | p90 | median abs(r-1) | pooled | mean IoU | median IoU | dropped |
|---|---|---|---|---|---|---|---|---|---|---|
| log24 | plan 2 | 15 | 0.974 | 0.936 | 1.027 | 0.032 | 0.982 | 0.891 | 0.895 | 0 |
| log24 | grow | 15 | 0.941 | 0.878 | 1.042 | 0.061 | 0.963 | 0.874 | 0.878 | 0 |
| log24 | plan 1 | 15 | 0.790 | 0.727 | 0.876 | 0.210 | 0.803 | 0.788 | 0.786 | 0 |
| log24 | plan 3 | 15 | 0.602 | 0.391 | 0.667 | 0.398 | 0.603 | 0.576 | 0.602 | 0 |
| log44 | plan 2 | 8 | 1.415 | 1.037 | 1.890 | 0.415 | 1.064 | 0.718 | 0.658 | 0 |
| log44 | grow | 8 | 1.388 | 0.903 | 1.748 | 0.388 | 0.962 | 0.727 | 0.707 | 0 |
| log44 | plan 1 | 8 | 1.071 | 0.949 | 1.470 | 0.107 | 1.018 | 0.791 | 0.755 | 0 |
| log44 | plan 3 | 8 | 8.562 | 1.564 | 40.168 | 7.562 | 3.341 | 0.278 | 0.120 | 0 |

### Log 44.4 per cell (r / IoU)

| Group | plan 2 | grow | plan 1 | plan 3 |
|---|---|---|---|---|
| development small plant | 1.77 / 0.56 | 1.80 / 0.55 | 1.10 / 0.71 | 10.47 / 0.10 |
| development pale seedling | 1.16 / 0.72 | 1.39 / 0.70 | 0.88 / 0.73 | 1.79 / 0.56 |
| development large plant | 1.04 / 0.95 | 1.01 / 0.93 | 0.98 / 0.93 | 1.03 / 0.92 |
| production tiny seedling | 1.67 / 0.60 | 1.38 / 0.71 | 1.21 / 0.78 | 41.72 / 0.01 |
| production normal small plant | 2.01 / 0.50 | 1.72 / 0.58 | 1.74 / 0.58 | 11.80 / 0.07 |
| production reddish-purple stalk | 1.84 / 0.54 | 1.61 / 0.62 | 1.36 / 0.72 | 39.50 / 0.01 |
| production larger plant | 1.03 / 0.93 | 0.82 / 0.80 | 1.04 / 0.92 | 6.65 / 0.14 |
| production blue mat | 1.05 / 0.94 | 0.94 / 0.92 | 1.02 / 0.95 | 2.36 / 0.42 |

## Log 33 test cells: agreement with grow drafts, not accuracy; not a test of plan 2

All 18 truths began as grow drafts (9 accepted as drawn, 8 corrected, 1 empty, A28 a green printed square). A method that differs from grow scores worse here whether or not it is right. A28 is a false positive, left out of dropped and of the medians; its pixels are shown.

| Method | n with plant | median r | median IoU | mean IoU | dropped | A28 false positive (px) |
|---|---|---|---|---|---|---|
| plan 2 | 17 | 1.079 | 0.878 | 0.858 | 0 | 2747 |
| grow | 17 | 1.000 | 0.999 | 0.958 | 0 | 2416 |
| plan 1 | 17 | 0.831 | 0.810 | 0.787 | 0 | 2725 |
| plan 3 | 17 | 4.530 | 0.082 | 0.168 | 0 | 58919 |

## Log 24.4: squares on mats (change % of the ratio to the calliper area, mat against grey backing; pass within +-5)

| size mm | plan 2 backing / mat | plan 2 change % | grow change % | plan 1 change % | plan 3 change % |
|---|---|---|---|---|---|
| 10 | 1.340 / 1.108 | -17.3 | -23.5 | -10.3 | +170.5 |
| 20 | 1.174 / 1.063 | -9.5 | -12.7 | -5.6 | +106.2 |
| 40 | 1.066 / 1.010 | -5.2 | -6.2 | -3.2 | +46.4 |
| 55 | 1.061 / 1.034 | -2.5 | -2.6 | -1.6 | +22.5 |

## Log 36: tray step on mats, % (design windows; pass within +-3)

| tray | plan 2 before / after px | plan 2 | grow | plan 1 | plan 3 |
|---|---|---|---|---|---|
| 4 | 50920 / 52078 | +2.3 | -22.6 | +19.7 | +1550.1 |
| 5 | 70205 / 74862 | +6.6 | -21.9 | +25.9 | +2849.5 |

## Log 36: tray step on mats, % (no_visit_photos windows; pass within +-3)

| tray | plan 2 before / after px | plan 2 | grow | plan 1 | plan 3 |
|---|---|---|---|---|---|
| 4 | 50883 / 52078 | +2.3 | -21.6 | +22.1 | +1342.7 |
| 5 | 69507 / 74862 | +7.7 | -19.7 | +27.5 | +825.5 |

## Steadiness, exp 18, 13 Nov (a) one-minute change by band (mm2), plan 2 beside grow

| Band | n plan 2 | RMS plan 2 | n grow | RMS grow | ratio |
|---|---|---|---|---|---|
| 0.001-1 | 7 | 1.31 | 63 | 1.04 | 1.26 |
| 1-5 | 53 | 3.55 | 34 | 3.58 | 0.99 |
| 5-10 | 46 | 7.69 | 7 | 12.43 | 0.62 |
| 50-100 | 650 | 2.43 | 1430 | 3.71 | 0.66 |
| 100-200 | 3421 | 2.61 | 4495 | 4.37 | 0.60 |
| 200-500 | 9546 | 2.71 | 8761 | 4.33 | 0.63 |
| 500-1000 | 1615 | 3.71 | 266 | 854.41 | 0.00 |
| 1000-5000 | 476 | 4.28 | 388 | 715.70 | 0.01 |

## (c) Daily swing per tray, 13 Nov, plan 2 beside grow

| Tray | swing plan 2 | hour max plan 2 | swing grow | hour max grow |
|---|---|---|---|---|
| 1 | 1.47 | 17 | 1.54 | 17 |
| 2 | 1.41 | 17 | 1.42 | 17 |
| 3 | 1.43 | 17 | 1.42 | 17 |
| 4 | 1.48 | 17 | 1.51 | 17 |
| 5 | 1.48 | 16 | 1.49 | 16 |
| 6 | 1.45 | 17 | 1.41 | 17 |
| 7 | 1.04 | 17 | 1.04 | 17 |

## Seconds per photo (method call only, media-server, one process, forest n_jobs 8; the machine is shared)

| Photos | plan 2 median s | plan 2 min-max s | grow median s | peak memory MB |
|---|---|---|---|---|
| 4 exp 18 production photos (12 trays each, training photos) | 9.8 | 6.9-9.9 | 0.56 | 791 |
| 4 exp 5 training photos (6 to 7 trays) | 4.0 | 2.6-4.5 | 0.21 | 791 |
| scoring photos of log24 (1) | 10.1 | 10.1-10.1 | | |
| scoring photos of log44 (8) | 4.1 | 3.5-11.3 | | |
| scoring photos of log33test (9) | 9.8 | 9.1-11.1 | | |

## Pass criteria (fixed in docs/metrology-log.md section 64 before any fit), judged now

| # | Verdict | Number |
|---|---|---|
| L1 | pass | mean IoU 0.891 (limit 0.87; grow 0.874; human floor 0.915) |
| L2 | pass | median r 0.974, pooled ratio 0.982 (limit 0.95 to 1.05; grow 0.941) |
| M1 | FAIL | changes 10 mm -17.3%, 20 mm -9.5%, 40 mm -5.2%, 55 mm -2.5% |
| M2 | FAIL | tray 4, 5 steps +2.3%, +6.6% |
| T1 | pass | bands with n >= 30 where plan 2 RMS exceeds 1.10 x grow: none |
| T2 | FAIL | failing trays: tray 7 (swing 1.04, max hour 17 vs 17; grow swing 1.04) |
| N2* | FAIL | median abs(r-1) 0.415 vs grow 0.388; mean IoU 0.718 vs 0.727 (reported, not a plan 2 criterion) |
| E1 (exp 5 crops other than grass) | not judged | waits for Aaron's exp 5 outlines |
| B1 (beat plans 1 and 3 on some crop group) | not judged | needs exp 5 groups; on the sets above plan 2 is compared with plans 1 and 3 in the tables |

Plan 2 v0 fails M1, M2, T2. Small n: log 24 has 15 items, log 44.4 8, log 33 test 17 with plant.
