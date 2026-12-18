# Plan 2 variant: pretrained SAM 2.1 under plan 2's labels (development check; training data only, no test data opened)

Cross-validation only: six folds as plan 2 v0 and v1 (grouped by day and plant), 116 items (56 log 61, 10 log 33 production, 20 log 33 development, 30 corrected exp 5 cells). No exp 5 test outline, log 24, log 44.4 or exp 5 test day was opened. Nothing is frozen: the settings below are the current best, to be re-run when round 2 labels arrive (`build_data.py`, `pix_points.py`, `sam_feats.py`, `cv_form1.py`, `form2.py`, `summary.py`, `report.py`; adding labels is a re-run).

**Model.** SAM 2.1 Hiera base-plus (`sam2.1_hiera_base_plus.pt`), frozen encoder, fp16, one RTX 2060 SUPER. No DINOv2 (not on disk, not fetched).

**How to read.** IoU in the item's window against Aaron's outline (window rule), except the 30 corrected exp 5 cells, which use plan 2 v1's own rule (pieces touching the dashed cell square, tag and paper out, pieces under 0.5 mm2 out). The control is plan 2's forest on pixel features alone, refitted on exactly the same sample points and scored by the same code with v1-interim's recipe (corrected windows weight 3, edge weight 8); it stands in for v1-interim on the window rule. Plan 2 v1-interim's published numbers (cell rule on the 86 older items, so not the same arithmetic) are in the last row.

## Mean IoU per item set, best setting of each method

| Method | setting | log 61 (56) | log 33 prod (10) | log 33 dev (20) | exp 5 corrected, green (30) | all 116 | median abs(r-1) | exp 5 background false-positive share |
|---|---|---|---|---|---|---|---|---|
| Plan 2 pixel forest (control) | threshold 0.4 | 0.861 | 0.785 | 0.775 | 0.931 | 0.858 | 0.042 | 0.0023 |
| Form 1: forest, pixel + SAM features, scale 0.5 | threshold 0.4 | 0.866 | 0.794 | 0.794 | 0.931 | 0.864 | 0.042 | 0.0026 |
| Form 1: small network, scale 1.0 | threshold 0.4 | 0.827 | 0.779 | 0.837 | 0.925 | 0.850 | 0.061 | 0.0018 |
| Form 1: forest, pixel + SAM features, scale 1.0 | threshold 0.4 | 0.866 | 0.795 | 0.791 | 0.932 | 0.864 | 0.040 | 0.0026 |
| Form 2: SAM decoder trained, box = window | 40 epochs, logit cut 0 | 0.887 | 0.795 | 0.836 | 0.906 | 0.875 | 0.046 | n/a (needs a prompt) |
| Form 2 reference: decoder untrained | logit cut -2 | 0.015 | 0.023 | 0.022 | 0.183 | 0.061 | 22.512 | n/a (needs a prompt) |
| Plan 2 v1-interim (published, cell rule on 86 older items) | threshold 0.4 | 0.894 | log 33 all 30: 0.784 | | 0.931 | 0.875 | 0.038 | 0.0013 |

Gray-green and grass crop groups: no cross-validation score exists. Every one of the 30 corrected exp 5 cells is a green plant (the gray-green and grass candidates are test plants and are not opened). A statement about those two groups needs the test, once, later.

## Paired difference against the control (same items, each method at its own best setting)

| Method | all 116: mean diff (SE) | log 61 | log 33 (30) | exp 5 corrected (30) |
|---|---|---|---|---|
| Form 1: forest, pixel + SAM features, scale 0.5 | +0.007 (0.003) | +0.005 (0.005) | +0.015 (0.007) | +0.000 (0.001) |
| Form 1: small network, scale 1.0 | -0.008 (0.007) | -0.033 (0.007) | +0.039 (0.019) | -0.006 (0.002) |
| Form 1: forest, pixel + SAM features, scale 1.0 | +0.006 (0.003) | +0.005 (0.005) | +0.014 (0.008) | +0.001 (0.001) |
| Form 2: decoder trained | +0.018 (0.014) | +0.026 (0.014) | +0.044 (0.047) | -0.025 (0.015) |

The plan's bar for justifying the GPU is +0.030 IoU on some crop group over plan 2 v1. The only crop group scored is green (exp 5 corrected cells).

## Exp 5 background false-positive share by class, form 1 at the chosen threshold (held-out days)

| Method | threshold | table | soil | mat | plastic | pooled |
|---|---|---|---|---|---|---|
| Plan 2 pixel forest (control) | 0.4 | 0.0008 | 0.0052 | 0.0000 | 0.0004 | 0.0023 |
| Form 1: forest, pixel + SAM features, scale 0.5 | 0.4 | 0.0007 | 0.0059 | 0.0000 | 0.0007 | 0.0026 |
| Form 1: small network, scale 1.0 | 0.4 | 0.0008 | 0.0035 | 0.0000 | 0.0012 | 0.0018 |
| Form 1: forest, pixel + SAM features, scale 1.0 | 0.4 | 0.0008 | 0.0060 | 0.0000 | 0.0006 | 0.0026 |

Mats: the held-out mat labels (9 and 13 Dec) are read as plant by 0.0% of their sample points under every method. This is the share of sample points over the mat, not a mat-area test; the mat step tests of log 24.4 and 36 are not rerun (they are plan 2's scored sets).

## Form 2 grid (all 116 items, mean IoU; each cell is epochs x logit cut)

| epochs | cut -2 | cut -1 | cut 0 | cut 1 |
|---|---|---|---|---|
| 0 | 0.061 | 0.042 | 0.025 | 0.008 |
| 5 | 0.747 | 0.779 | 0.788 | 0.741 |
| 15 | 0.843 | 0.853 | 0.857 | 0.852 |
| 40 | 0.877 | 0.878 | 0.875 | 0.871 |
| 80 | 0.876 | 0.874 | 0.870 | 0.864 |

## Seconds per photo, media-server (shared 16-core machine, RTX 2060 SUPER; not a Pi time)

| Photo | tiles (768 px core) | GPU stage, scale 1.0 | GPU stage, scale 0.5 | plan 2 stage (v0 timing, median of 4) | form 1 total, scale 1.0 |
|---|---|---|---|---|---|
| exp 18 photo (12 trays) | 84 | 11.7 s | 14.3 s | 9.8 s | 21.5 s |
| exp 5 photo (5 trays) | 48 | 8.5 s | 8.2 s | 4.0 s | 12.5 s |

GPU stage = SAM encoder on every tile, 352 channels read at the 384 x 384 half-resolution core pixels, projected to 32, copied to the CPU. The plan 2 stage is v0's forest and pixel features timed earlier on training photos; the forest on 74 instead of 42 features costs about the same per pixel (trees, not features, set the cost); the sum is an estimate, not an end-to-end run. Form 2: encoder 0.13 s per 1024 px canvas, decoder 5.6 ms per box, GPU memory peak 700 MB (form 2 caching included) and 880 MB for the form 1 tile loop.

Picture: http://media-server:8001/663-segmentation-plans/plan2v.png (mean IoU per item set, one bar per method).

## Current best settings (not frozen)

- **Form 1**: SAM 2.1 base-plus embedding (+ the decoder's two high-resolution maps), 352 channels reduced to 32, added to plan 2's 42 pixel features; plan 2's forest (100 trees, depth 16, leaf 5, edge weight 8, corrected windows weight 3), threshold 0.4. Scale 1.0 and 0.5 tie (0.864 both; 0.858 for the control). The small network is worse overall (0.850).
- **Form 2**: SAM 2.1 base-plus mask decoder trained on the human outlines, encoder and prompt encoder fixed, box prompt = the item's window, scale 1.0, 40 epochs, logit cut 0 (0.875; 80 epochs 0.870). Tie rule picked cut 0; cut -1 scores 0.878.

## Reading

- Form 1 adds +0.006 (SE 0.003) over the control on all 116 items and +0.001 on the exp 5 green cells. No set reaches the +0.030 the plan asks for, except the small network on log 33 development crops (+0.039, SE 0.019), where the same network loses 0.033 on log 61 and 0.006 on the green cells. SAM features do not clear the bar: the forest already separates plant from background on colour and texture, and the SAM patches are 16 px (scale 1.0) or 32 px (scale 0.5) of the photo, wider than the edge errors being fixed.
- Form 2 scores +0.018 overall (SE 0.014): +0.026 on log 61, +0.044 on log 33 (SE 0.047), -0.025 on the exp 5 green cells (SE 0.015). It is below the control on the one crop group that can be scored. Its prompt is the item's window, a stand-in for the cell square the app knows from the tray geometry; the pieces rule used for the green cells (pieces touching the dashed square) is applied to it too. The untrained decoder with the same box scores 0.06: the training is what makes it work, and it is trained on about 100 items. Its seconds are small (decoder 8.6 ms per box) but each box needs a 1024 px tile through the encoder (0.15 s).
- Edge ring: form 2 was aimed at SAM 3's 1 px edge ring, but no separate edge measure was made; IoU does not isolate a 1 px ring. Not measured.
- Neither form beats plan 2 v1-interim by 0.03 on any crop group. Gray-green and grass have no training outlines, so nothing can be said about them until the one test.

## Pi 5 (4 GB, no GPU, one photo per 60 s with the app running)

Not run on a Pi (no Pi was touched). Form 1 needs the encoder on 48 to 84 tiles per photo: 8 to 14 s on the RTX 2060 SUPER. An estimate, not a measurement: Hiera base-plus at 1024 px is on the order of 0.3 TFLOP per tile, and a Pi 5 CPU sustains about 20 to 50 GFLOPS in torch, so 6 to 15 s per tile and 5 to 20 minutes per photo, against a 60 s budget shared with the rest of the app, and 1.5 to 2 GB of memory for torch and the 324 MB checkpoint out of 4 GB. Form 2 needs one tile per box but uses the same encoder, so a single box would already take 6 to 15 s. Neither runs on the production Pi. Either would need to run offline on media-server (or another GPU box) on a photo already taken.

## What this does not cover

Window rule on 86 of 116 items (v1-interim's numbers for those are on the cell rule); one 30-cell crop group; point samples capped at 12 background tiles per photo; PCA fitted on pooled points including held-out folds (no labels used); the seconds are a GPU-stage measurement added to plan 2's earlier forest timing, not an end-to-end run; SAM 2.1 large and DINOv2 not tried; round 2 labels not in.
