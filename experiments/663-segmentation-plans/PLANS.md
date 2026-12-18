# Segmentation improvement: plans worth exploring (2026-12-13)

High-level proposal. Sources: 4 literature searches and 4 reviews in this folder
(`research/findings.md`, `reviews/colour.md`, `reviews/classifier.md`, `reviews/sam.md`,
`reviews/timeseries.md`). Probabilities are the reviewers' judgement, not measurements.
Numbers marked "log" are in `docs/metrology-log.md`; numbers marked "check" are development
checks run today in `scratch/`, not yet written up.

## Ranking

| Rank | Plan | Fixes | Chance it works (judgement) | Cost |
|---|---|---|---|---|
| 1 | **Background-aware colour model** | Gray-green plants, mat edges | ~65% gray-green, ~50% all success measures | CPU, seconds; can be baked into a lookup table that runs on the Pi |
| 2 | **Trained forest on human labels** | Gray-green, grass, mat edges, dead leaves | ~45% all success measures, ~65% gray-green | CPU on media-server, ~20 s per exp 5 photo, ~45 s per exp 18 photo |
| 3 | **Linear RGB rule fitted from the time series** (a researcher's suggestion) | Per-experiment plant colour, no hand labels for fitting | ~50% potatoes, ~30% gray-green (one straight cutoff may not separate gray leaf from gray table) | CPU; the rule itself is as cheap as today's on the Pi |
| 4 | **SAM as draft maker, then as teacher** | Labelling time; maybe texture cases | ~70% saves Aaron time; ~25% beats plans 1 and 2 | GPU on media-server, 6 to 25 s per photo; setup already installed |

**Outside the ranking: blue margin 10 to 20 (#424, already filed).** Fixes leaf edges lost on
blue mats only: tray 5 step −22.6% → +2.3% (check, reproduces log 36). Recommend Aaron
re-triages it: the mats cut area by 21 to 24% with no warning on the page.

Plans 1 and 3 share a harness and differ in the label source (scribbles against time-series
behaviour) and in the shape of the rule (Gaussians against one linear cutoff); run them side by
side. Plan 2 starts only if plans 1 and 3 leave the gray-green or grass cases unsolved. Plan 4
supplies the drafts Aaron corrects for plan 2.

### What was dropped, and why

- **Time series as a segmenter** (smoothing, a prior that resists drops, per-pixel background
  history, union of neighbouring masks): ~10%. The error is a steady shortfall, not flicker: a
  majority vote over ±5 min gave no gain, and 18% of outline area is missed in every neighbouring
  photo (check). A prior would hide the real 12 to 35% evening fall from leaf movement, harvests
  and wilting. Trays are moved almost daily, mats change the background, watering changes the
  soil and white balance is automatic, so pixel histories do not carry across days.
- **What survives from the time series**: (a) missed pixels match their own plant's core colour
  (AUC 0.998 against the mat ring, check), so a per-plant colour model seeded from cores goes into
  plan 1; cores may be pooled within one undisturbed window. (b) The series as a label source for
  which colours count as plant: plan 3. (c) The series is the steadiness test for every plan:
  1-minute change (log 38.1) and the daily swing must survive.
- **Colour correction from a target in frame**: tag white is near saturation on both rigs; no usable
  reference (check). Fit models per rig or per experiment instead.

## Step 0, shared by plans 1 to 4: one test set, one harness, one baseline

Do this once, before any plan is scored.

1. **Labels split** (fixed now so no plan tunes on another's test data):

   | Set | Count | Use |
   |---|---|---|
   | Log 33 training cells (corrected grow drafts) | 42 | train / tune |
   | Log 61 outlines, exp 18 on mats (seen by today's time-series check) | 60 | train / tune |
   | #589 6 Nov outlines | 9 | train / tune |
   | Exp 5 corrections of machine drafts (new) | ≤50 | train / tune |
   | Log 24 outlines, potato on soil, from scratch | 15 | **test** |
   | Log 44.4 cells, from scratch | 8 | **test** |
   | Log 33 test cells | 18 | test, secondary (drafts lean to grow) |
   | Exp 5 outlines from scratch (new) | 20 leaves | **test** |
   | Log 24.4 calliper squares on mats; log 36 tray 4/5 step | — | **test**, mats |

   Never score against machine output or corrected machine drafts. Test sets are opened once.
2. **Exp 5 test outlines.** A seeded script picks 20 leaves stratified by crop (gray-green
   cucumber and brassica at least 10, grass, green crops), on mat and on blue tray, from days not
   used for training. Package crops for Aaron with no machine output shown. Cost: his whole
   from-scratch budget (~200 min).
3. **Harness.** Per item: IoU and area ratio r = mask ÷ outline (log 61 cell rule); per crop group;
   plus seconds per photo and steadiness (1-minute change, daily swing). Human floor: IoU 0.915,
   ~4% area SD per outline (log 24).
4. **Baseline.** Score grow-from-cores, blue margin 20 and rule A (log 35.20) on every test set.
   The exp 5 baseline is unmeasured today; this is the first number Aaron sees.

## Plan 1. Background-aware colour model

**Idea.** Stop asking "is it green?" and ask "is it more like plant than like the nearest
background?". Gray-green leaves (median RGB 104/109/103, Lab 45/−3/+3) pass the core test on 3.5%
of pixels, so whole plants are dropped for lack of a seed. Inside leaves, per-class Lab Gaussians
separated leaf from mat, tray, empty cell, table and unseen soil at ≥91% (check).

**Brief for the implementing agent.**
> Development check, in `experiments/<n>-colour-classes/` on a worktree of an issue Aaron
> approved; repo `src/` untouched. Read log 24.4, 35.13, 35.20, 36, 39, 46, 61 and
> `segmentation-plans/scratch/colour/` (`make_crop.py`, `qda_map.py`, `mixing.py`). Write the method
> and pass numbers into a new metrology-log section first. Use Step 0's split and harness.
> Fit per-experiment Lab Gaussians (2 to 3 components) for mat, tray, empty cell, table, soil and
> plant, from Aaron's background scribbles (minutes, not counted against the leaf budget) and
> before-mat photos. Add a per-plant plant model seeded from cores (core 0.07), pooled only within
> an undisturbed window (split at visits, shuffles, mats, tray-centre jumps > 5 px). Seed from
> posterior > 0.99 inside a cell with a minimum size; grow by likelihood ratio against the nearest
> background, replacing "not blue". Keep the current rule where greenness > 0.07. If it passes,
> bake it into a 2^24 RGB lookup table and measure the cost on the Pi. Report beside
> grow-from-cores, blue margin 20 and rule A on the same pixels. Stop if log 33 test cells lose
> more than 0.005 IoU. Check in after the baseline.

**Success (proposed, fix in the log before running).** Exp 5 gray-green: no plant dropped whole,
median r 0.90 to 1.10, IoU ≥ 0.85. Mats: 24.4 squares within ±5% (now −23.5%), log 36 step within
±3%. Log 24 and 44.4 no worse. Secondary: log 61 −C vs Fl43 gap from 33% to under 15%.

**Risks.** Dead and yellow tissue (plant or not is Aaron's decision). Table seen through cell
holes is ~14 Lab units from gray leaf. Colour alone over-counts disc rims and the table strip, so
cell limits and a minimum size are part of the method.

## Plan 3. Linear RGB rule fitted from the time series

Suggested by a researcher. Not smoothing: the series decides which colours count as plant, and the
result is one rule applied to each photo on its own.

**Idea.** Helios uses a fixed linear combination, 4G − 3B − R > 0.1 (log 35.4). Fit the weights
and the cutoff per experiment instead, from pixels labelled by how they behave over time, not by
how green they are:
- **Plant samples:** pixels that start as background and then stay a different colour, connected
  to existing plant (new growth). A gray-green leaf is labelled by its change, not its colour.
- **Background samples:** pixels that never change over days: tray, table, mat, disc rims.
- **Pairs from leaf movement:** the daily swing (peak 1.14 to 1.54 times the night low, check)
  shows the background under each leaf edge at night and the leaf on the same pixel in the
  afternoon.

**Brief for the implementing agent.**
> Development check in `experiments/<n>-timeseries-rgb-rule/` on an approved issue's worktree.
> Read log 15.5l, 35.4, 35.20, 38.1, 55, 56 and `reviews/timeseries.md`. Method into the log
> first; Step 0's split and harness. Follow each tray in tray coordinates from its tag placement
> (log 55/56; centre steady to 0.27 mm rms), so a pixel keeps its meaning when the tray is moved.
> Compare only photos from the same lit hour (white balance is automatic). Label plant pixels as
> above; require the change to persist at least a day and to join existing plant, which excludes
> watering (changes, then dries back), mats being laid, passing shadows and hands. Treat yellowing
> (green to yellow) as its own class for Aaron to decide. Fit the weights and cutoff by logistic
> regression on these samples; report the fitted weights beside Helios's. Fit a colour table on
> the same samples too, to show whether one straight cutoff is enough or plan 1's curved model is
> needed. Score once against the hand outlines only, never against the series labels. Report
> grow-from-cores, Helios's fixed rule and rule A beside it on the same pixels.

**Success (proposed).** The same as plan 1's, so the two compare directly. Also: the fitted weights
stay within a stated spread when fitted on different weeks of one experiment.

**Risks.** Gray-green leaf (RGB about 104/109/103) sits close to the gray table and rims; one
straight cutoff may not separate them. Exp 5 started with grown plants, so plant samples come
only from new growth and leaf movement. Labels from the series can learn its own mistakes; the
hand outlines are the only judge.

## Plan 2. Trained forest on human labels, offline

**Idea.** The random forest of log 33.2 was never scored: it was dropped for taking ~10 min per
photo on the Pi. On media-server it takes ~4 s per tray (check). Log 44's U-Net only matched
grow-from-cores because it was trained on grow's own masks; train on human pixels instead.

**Brief for the implementing agent.**
> Development check in `experiments/<n>-pixel-forest/` on an approved issue's worktree; work data
> in `~/temp.nobackup/seg-clf/`. Read log 33, 34, 44 and
> `segmentation-plans/scratch/classifier/` (`clf402_features.py` probe). Method into the log
> first; Step 0's split and harness. Train sklearn RandomForest or HistGradientBoosting on reduced
> multiscale features (sigma ≤ 4, half resolution, tray boxes only), weighting pixels near label
> edges. v0: Step 0 training sets plus ~10 exp 5 scribbles from Aaron (leaf, mat, tray, hole, dead
> leaf). Then Aaron corrects up to 30 v0 proposals from training days (drafts from plan 4 where it
> helps), retrain, then up to 20 more chosen where the forest is least certain. Settings by
> cross-validation grouped by day and plant. Test once. Report seconds per photo and a picture
> sheet per test item. A U-Net only if the remaining errors are texture or context (grass, leaves
> over holes), trained on the same human labels.

**Success (proposed).** Exp 5 crops other than grass: median |r − 1| ≤ 10% and at most half
grow-from-cores' error. Mats: plan 1's mat targets. Log 24: IoU ≥ 0.87, area within ±5%.
Steadiness no worse. Must beat plans 1 and 3 on some crop group to justify the extra cost.
Goal, not a pass condition (Aaron, 2026-12-14): one method for every background, with no switch
between methods by tray, mat or crop. Report whether v1 and the variant meet it, beside the exp 18
-C vs Fl43 gap (grow 1.34, blue margin 20 1.05 with a mat switch, plan 2 v0 out of fold 1.02).

**Risks.** Smoothed features widen edges, and a 1 px ring is ~20% of a seedling's area. Labels are
few and the corrected ones lean to whatever drew the draft. ~45 s per exp 18 photo is tight for one
photo a minute; needs a GPU filter step or a smaller feature set for production use.

### Plan 2 variant: pretrained model, small part trained on top (added 2026-12-14)

**Idea** (a researcher's suggestion, Aaron 2026-12-14). Keep a model trained on millions of
images as it is and train only a small part on top, on the same human labels as plan 2. Same
labels, split, harness and scoring as plan 2; only the features change. Two forms, both tried:

1. **Frozen features, small classifier.** A pretrained image model (SAM's image encoder, or a
   general one such as DINOv2 if it can be had without installing into the shared environments)
   turns each image patch into a list of numbers. Plan 2's forest, or a small logistic or
   one-hidden-layer classifier, learns plant against not-plant from them. The model's patches are
   coarse (16 px for SAM, 14 px for DINOv2), so its output is brought back to full resolution and
   combined with plan 2's colour and blur features at the pixel level, not used alone.
2. **SAM's mask stage adjusted.** SAM's image encoder stays fixed; its mask decoder is trained on
   the human labels, with prompts not taken from grow. Aimed at the ~1 px edge ring of SAM 3
   (plan 4 direct review, 2026-12-13).

**When.** After Aaron's correction round, trained on the same labels as plan 2 v1. Settings by
cross-validation grouped by day and plant, on training data only. Test once, beside plan 2 v1.

**Success.** Plan 2's numbers, and it must beat plan 2 v1 on some crop group by ≥ 0.03 IoU to
justify the GPU. Report seconds per photo on media-server and whether a Pi could run it.
(Aaron, 2026-12-14: running on the Pi is no longer a criterion for any plan. Seconds per photo
are still reported.)

**Risks.** Coarse patches blur edges, the same problem as smoothed features. About 100 to 150
labelled cells may be too few to adjust the decoder without overfitting. GPU only.

## Plan 4. SAM as draft maker, then teacher

**Idea.** Three past tests lost to grow-from-cores (log 24.5 IoU 0.773 vs 0.872; log 44 SAM 3
0.793, SAM 2.1 0.687 vs 0.908). In each, prompts came from the green threshold or grow, so SAM
could not find what they miss, and tiles were shrunk. Never tried: prompts independent of grow,
background filtering, native-scale tray tiles, the exp 5 crops. Everything is installed:
`~/temp.nobackup/npec-406-nn/env-sam` (torch + CUDA, SAM 2.1 tiny to large, SAM 3).

**Brief for the implementing agent.**
> Repo read-only except an approved issue's `experiments/<n>-sam-teacher/`. Use `env-sam` (fp16;
> SAM 2.1 large 0.15 s and 2.5 GB per 1024 tile, SAM 3 0.61 s and 5.2 GB, measured in log 44) and
> `env` (U-Net); install nothing. Method into the log first; Step 0's split and harness. Tile trays
> at native scale from tag placement (2x for small plants); prompt per tray tile, not per cell.
> Generators not seeded by grow: SAM 3 text "plant"/"leaf"; SAM 2.1 with positive points from plan
> 1's plant model and negative points from its background models. Drop masks mostly background or
> spanning more than about 2 cells; remove yellow and brown. Role 1: the drafts for plan 2's
> corrections, as ImageJ ROI zips of cells where generators and grow disagree most; time Aaron's
> corrections against his 10 min per leaf. Role 2, only if plan 2 leaves texture cases: distil
> into log 44's U-Net, corrected cells weighted up, cross-validated by plant. Test once.

**Success (proposed).** Role 1: corrections take clearly less than 10 min per leaf. Role 2: exp 5
mean IoU ≥ best of plans 1 to 3 + 0.03, no crop group worse by > 0.02, log 24 not below 0.86.

**Risks.** SAM takes stems, yellow leaves and shadow, and fills between leaflets; each filter is
another rule. Masks may flicker between photos and add noise to the series.

## Order of work

1. Step 0: Aaron draws the 20 exp 5 test leaves; baseline numbers.
2. #424 in parallel, it touches different code.
3. Plans 1 and 3 side by side on one harness. If either meets its success numbers on exp 5 and
   mats, stop and integrate.
4. Plan 2 with plan 4's drafts for the corrections, only for what plans 1 and 3 leave unsolved.
   Its variant (pretrained model, small part trained on top) on the same labels, scored beside it.
5. Plan 4 role 2 only if plan 2 fails on texture cases.

All runs off the Pi on media-server; #424, plan 3's rule and a plan 1 lookup table could stay on
the Pi.

## Exp 18 group-bias test (added 2026-12-14, Aaron)

**Why.** A supervisor asks for evidence that a mixed experiment can be segmented without bias
between groups. Log 61's gaps are not independent: its 56 plants trained or tuned most methods.

**Claim tested.** Every pair of exp 18's 6 treatment groups reads within ±5% of the hand outlines
(Aaron, 2026-12-14): the 90% bootstrap interval (by plant) of the ratio of group mean r lies
inside 0.95 to 1.05 for all 15 pairs (equivalence; all must pass, so no multiplicity correction).
±5% because 10 plants per group can show it, it is the Helios height effect (log 35) and below the
7-point size bias between the two cameras, and it is about a fifth of the -C vs Fl43 size gap (28%).

**Methods, frozen before any outline is drawn** (1fe3f9d): primary plan 2 v1 (one method, no
switching); secondary variant forms 1 and 2; beside them grow-from-cores, blue margin 20, SAM 3.

**Revised 2026-12-15 (Aaron chose option 2).** Exp 18 has only 10 +C plants, all in log 61, so no
held-out +C plant exists. Items: 10 plants per group on 13 Nov (a day no method trained or tuned
on), log 61 plants allowed. Every method that learns from labels (plan 2 v1, forms 1 and 2) is
retrained with the frozen recipe and settings, leaving out every test plant (by tray and cell, all
days), before any outline returns. Stated limits: the settings were chosen with log 61 in view;
Aaron outlined some of the same plants on 12 Nov. More rigorous, later if needed: a new mixed
experiment set up as the test.

**Items (original text).** One exp 18 day not 6 or 12 Nov and not used in any training or tuning, all 6 groups
present, 10 plants per group (60), none of log 61's plants or any other training plant if
possible. Group hidden from Aaron. SAM 3 drafts corrected by Aaron (SAM 3 is not under test and
reads ~9% large, so any draft pull goes against the methods tested). 10 of the 60 (stratified by
group) also appear as blank crops, drawn from scratch first, to measure how much drafts pull the
outlines.

**Not covered.** Height above the tray (about 0.145% per mm) adds a bias no segmentation removes.
One day, one person. Not other crop mixes: exp 5 grass reads 40 to 60% low with every method.

## Speck filter for the forest (added 2026-12-15, Aaron)

**Why.** Plan 2 v1 and form 1 fail T1 (the 1-minute change) only in the cell band under 1 mm²: 1.16 and 1.10 times grow's noise. In the plant bands (50 to 1,000 mm²) their noise is 0.48 to 0.62 times grow's. The cells under 1 mm² are empty cells or cells holding a few stray pixels, and the noise there comes from specks that appear and disappear between photos a minute apart.

**Based on seen results (Aaron, 2026-12-15).** This whole speck filter test exists because the final scoring was seen: the T1 failure in the band under 1 mm² prompted it. Any improvement it shows is a development check made after the fact, not a pre-registered test result.

**Aaron's decisions (2026-12-15).**
- The rig reports individual plant areas, and only cells with plants matter. Noise in empty cells is not a concern.
- Losing tiny seedlings at the start of an experiment is accepted in exchange for less noise. The camera barely resolves them to a human either.
- Of the two filters offered (a larger minimum patch size, or keeping only the largest patch per cell and what lies near it), use the larger minimum patch size. It cannot remove a large leaf that shows as a separate patch.

**T1 on plant cells (reading changed after the results were seen, Aaron's decision).** From now on T1 is judged on the bands of 1 mm² and above, with the n >= 30 and 1.10 x grow rules unchanged. This reading was set after the final scoring was seen, and it is labelled that way wherever it is used. Read this way, the existing final-scoring numbers give: plan 2 v1 pass (all plant bands 0.51 to 0.62 x grow), form 1 pass (0.48 to 0.60 x), form 2 fail (20-50 mm² 4.27 x, 50-100 2.05 x, 200-500 7.71 x). The verdicts written before the run (T1 fail for all three) stay in the record unchanged.

**Method (written before any filtered number is computed).**
1. **The setting.** MIN_MM2, the smallest plant patch kept, now 0.5 mm². Candidates: 0.5, 1, 2 and 4 mm². The forest itself is not retrained: the filter acts on its mask only.
2. **Choosing the value, on development data only.**
   - Use the 116 development items (86 older outlines and 30 corrections), with the out-of-fold predictions of the cross-validation already run (`plan2/cv_v1.py` folds), so no item is scored by a forest that trained on it.
   - Pick the largest candidate where mean IoU drops by at most 0.005 and median |r - 1| rises by at most 0.005, against 0.5 mm².
   - Seedling loss is reported, not limiting: the number of items whose mask becomes empty, and their outline areas.
   - No exp 5 or exp 18 test outline is opened for this choice.
3. **The steadiness check, on a day not yet used for steadiness.**
   - T1 on an exp 18 day other than 13 Nov, before the first harvest (16 Nov 14:30 UTC), and with no photo of that day in any training item. The agent names the day and checks those conditions before computing anything.
   - Run on plan 2 v1 with 0.5 mm² and with the chosen value, and on grow, with the same pairing rule as the final scoring (log 38.1).
   - Report every band. Judge plant cells (1 mm² and above) by the T1 rule.
   - Also report the share of plant cells whose area changes by more than the 1 mm² band's noise between the two settings, to show the filter touches specks, not plants.
4. **After the fact, labelled as such.** Rescore the exp 5 and exp 18 test outlines with the chosen value. Report the change in mean IoU, median r and the 15 exp 18 group pairs. These sets are already opened, so this only shows the filter does no harm. It is not a test result, and no setting is chosen from it.
5. **Form 1** shares the same filter and is reported beside plan 2 v1. **Form 2** is not filtered: its T1 failure is on plant cells, and specks are not the cause.

**Pass.** The filter is kept if, on the new day, plan 2 v1's plant-cell bands pass T1 and are no worse than without it, and the after-the-fact rescoring moves no exp 5 or exp 18 mean IoU down by more than 0.005.

**Not covered.** One extra day of one experiment. Seedlings in their first days are given up by decision. Whether specks matter on grass or gray-green backgrounds is not tested.

**Decision (Aaron, 2026-12-16): keep MIN_MM2 = 4 mm² for the forest (plan 2 v1, form 1) from now on.** Earlier frozen runs stay at 0.5 mm². Report 1-minute noise in mm² and % of plant area, not as a ratio to grow above 500 mm².
