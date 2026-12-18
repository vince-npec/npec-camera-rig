# Rig ÷ Helios area by treatment group, experiment 18: method

Written 2026-12-11, **before the analysis ran**. No group result had been computed or looked at when
this was written. Development check, issue #658 (task 1). Modelled on metrology log 61's method.

## Question

Do the rig's ArduCam and the lab's Helios disagree on plant area **by treatment group**? That is:
is rig ÷ Helios for one of the six CC groups larger or smaller than for the other five, on the same
date? A shortfall common to every group (the about 10% of 35.20 and 35.21) is not a group
disagreement and cancels here. This does not say which camera is right: Helios is not truth (35).

## Decisions taken before this method (Aaron, 2026-12-03 and 04; not reopened)

- Helios dates only: 6 and 12 November 2026.
- Rig area under test: the app's grow from leaf cores, `cell_reading.grown_area_mm2`, as stored in
  experiment 18's finished reprocess (`~/temp.nobackup/444-reprocess-app/rig.db`, opened read
  only). The fixed green cutoff (`area_mm2`) is not used.
- Helios area: the researcher's own export, `AREA_MM` in
  `helios-658/export/ME_2026_000_Wout/RGB2/Analysis/Rgb_Morpho_Plant.xlsx` (that is the number
  the researcher uses).

## Plants

The 60 plants with Nutrients C and Bacteria C in the researcher's layout
(`experiments/645-exp18-group-bias/data/treatment.csv`), grouped by Soil: +C, -C, Fl43, Fl55,
Gld12, Ze96, 10 per group, on trays 1 to 7 (tray 7: 3 plants). The same 60 as log 61.

## Photos

- Rig: per tray and date, the photo before the Helios scan and the photo after the tray came back,
  as paired in `experiments/round3-helios/bracket.json` (#589, 35.1): 6 Nov captures 23610 (before)
  and 23664 (after); 12 Nov 32285 / 32300 (before) and 32319, 32320 / 32330 (after).
- Helios: one picture per tray and date, `HELIOS_FILE` of `round3-helios` (tray 1 to 7 =
  `PS_Tray_2688` to `PS_Tray_2694`).

## Helios position to rig cell

The export names each plant by a Position (A1 to D5) in the Helios picture. Before use, for each
of the 14 Helios pictures:

1. The 20 squares of the export's `TrayMask` are found and put in order: rows of the picture top to
   bottom = A to D, columns left to right = 1 to 5 (the reading that the export's tray 2694 values
   suggest: its two ~3100 mm² positions A3 and B4 lie where the picture shows the two 55 mm flat
   squares). **Check:** the export's `PlantMask` pixels inside each square must match that
   position's `AREA_PX`. The labelling is accepted if it matches better than the other three
   (180° turn, two mirrors); otherwise stop.
2. The rig's cell labels are placed on the same picture (`FishEyeCorrected`, which the PlantMask
   matches in size) from the tray's AprilTag with `round3-helios/helios_grid.grid` (it handles the
   tray's rotation and stops when the rotation is not set by the tag). Each rig cell takes the
   Position of the TrayMask square its centre falls in. A cell whose centre lies in no square, or
   two cells in one square, stops the run.
3. **Cross-check:** per picture, Helios `AREA_MM` against #589's rule-A Helios area of the same
   cell (`round3-helios/per_tray_scale.csv`, `helios_mm2`): correlation and median ratio, reported.

## Tray 2694 (rig tray 7)

Known before this method was written: the export's tray 2694 holds the flat green targets of 35.14
in 12 cells (A3, B4 are the 55 mm squares, about 3021 mm² each) and an empty pot in D5; its A1 (the
tag, in every tray) is also counted by the Helios mask. None of these is a plant and none is a CC
plant; the 3 CC plants of tray 7 are in B1, A2 and B2. The rule: only the 60 CC plant cells are
read; the target, empty and tag cells are not used. This is confirmed on the PlantMask picture and
reported.

## Per plant

For plant i, date t (6 or 12 Nov), with rig areas B (before photo) and A (after photo) and Helios
area H, all in mm²:

- y_before = ln(B ÷ H), y_after = ln(A ÷ H).
- **Primary: y = (y_before + y_after) ÷ 2** = ln(√(B·A) ÷ H). The rig value is the geometric mean
  of the photos before and after the scan, so leaf movement between them is averaged, not chosen.
- Movement: **m = ln(A ÷ B)**; positive means the leaves look bigger after the scan.

## Per group, per date (primary)

- d_g = mean(y in g) − mean(y in the other five groups). Welch t-test. A 99.17% range (95% with a
  Bonferroni correction over 6 groups), t critical value at the Welch degrees of freedom. Reported
  as e^d − 1 in %.
- **Disagree** if the range excludes 0. **Ruled out above 10%** if the range lies inside
  ln 0.9 to ln 1.1. Otherwise **undecided** (more plants would be needed).
- Across groups: one-way ANOVA on y, Kruskal-Wallis as a check.

## Both dates together (primary)

The two dates differ overall by about 7 points (35.21), so a group effect is taken relative within
its date. For each plant, y_c = mean over the two dates of (y on that date − mean of y over all
plants on that date). Then d_g, Welch, 99.17% range and verdict on the 60 values of y_c, and ANOVA
and Kruskal-Wallis across groups. A plant missing on either date is left out of this pooled analysis
only. **Does the group effect change between dates?** Per plant Δ = y(12 Nov) − y(6 Nov); one-way
ANOVA across groups on Δ (the group × date interaction), Kruskal-Wallis as a check.

## Leaf movement (primary for the movement question)

Per date: the mean m of all plants. Per group and date: mean m with its 99.17% range (one-sample t,
of the group's own mean), and the group's m against the other five (Welch, 99.17% range). Its sign
gives the direction. Also pooled over dates (mean of each plant's two m values, centred by date as
above for the comparison between groups).

## Checks (reported; they do not change the primary verdict)

- The same per-date and pooled analysis on y_before alone and on y_after alone. If a group's verdict
  from the before photo and from the after photo point opposite ways, it is reported as not robust
  to movement.
- Per date, y ~ group + tray (least squares): the F test for group given tray, in case tray-level
  differences (scale, time out of the chamber) explain a group effect. Groups are spread over 6 or 7
  trays in a rotating layout.

## Secondary: same rule on both cameras (#589 rule A), to separate camera from segmentation

Cheap, because the per-plant areas exist: `round3-helios/per_tray_scale.csv` (35.21, rule A, each
rig tray scaled from its own tag). Per plant and date, with the rig value as the geometric mean of
before and after again:

- camera = ln(rig rule A ÷ Helios rule A) (same rule on both cameras);
- rig segmentation = ln(rig grown ÷ rig rule A) (the app's rule against rule A, same rig photos);
- Helios segmentation = ln(Helios rule A ÷ Helios export) (rule A against the researcher's
  mask, same Helios picture).

The three add up to y (up to the constant scale differences between the app's calibration and the
tray's tag, and between rule A's Helios tag scale and the export's, which do not differ by group
within a tray). Each gets the same per-date d_g, range and verdict. Marked **secondary**: rule A was
tuned on 9 plants of 12 Nov (35.20 limit 2).

Also secondary, for the researcher: per date, for each pair of groups, (rig ratio of group means) ÷
(Helios ratio of group means), with a bootstrap 95% range (10 000 resamples within groups), as in 61.

## Exclusions (set in advance)

A plant is left out on a date only if: no `cell_reading` row, or `grown_area_mm2` is null or 0, on
the before or after photo; or Helios `AREA_MM` is missing or 0; or its Helios position cannot be
assigned (above). Every exclusion is listed. **Outliers are not removed.**

## Not done here

No hand outlines of Helios pictures (needs Aaron). If a group disagrees, what outlining would need
is prepared but not started.
