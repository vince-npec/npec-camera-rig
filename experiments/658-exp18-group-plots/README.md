# Experiment 18: six-group area plot from grown_area_mm2 (#658, task 2)

Redraws the 2 Dec 2026 treatment plot (`scratch/exp18-soil-treatment/treatment_area.png`, from
`area_mm2`, fixed green cutoff). No script for it or for `treatment_area_grown.png` (7 Dec) was
found, so `code/group_plots.py` is new. Run with the venv of `~/temp.nobackup/exp18-group-bias-work/`:
`python -I code/group_plots.py OUT_DIR`. It reads rig.db read only (`RIG_DB` overrides its path).

| Path | What |
|---|---|
| `code/group_plots.py` | Query, hourly means, the CSV and the two figures |
| `results/group_series.csv` | Plotted series: `series` (grown_all, fixed_all, grown_t47, fixed_t47), group, day, time UTC, mean, std, n cells |
| `docs/figures/63.1/exp18_group_area_grown.png` | Panel A all cells, panel B trays 4-7 only |
| `docs/figures/63.1/exp18_group_area_before_after.png` | Before (`area_mm2`) left, after (`grown_area_mm2`) right |

**Column used:** `cell_reading.grown_area_mm2`, the app's stored value (grow from leaf cores, the
production rule since #373). It is already in mm2 at the calibration's scale, so nothing is
recomputed from `grown_plant_px`. The "before" panel uses `cell_reading.area_mm2` from the same rows.

**Cells and groups:** `experiments/645-exp18-group-bias/data/treatment.csv`, rows with Nutrients=C,
Bacteria=C and Soil in +C, -C, Fl43, Fl55, Gld12, Ze96: 60 cells, 10 per group, on trays 1-7
(trays 1-3: 28 cells, trays 4-7: 32). Only `holds='plant'` cells.

**Photos:** purpose `capture`, experiment 18, from day 0 (30 Oct 2026 00:00 UTC) to the last
photo before handling, 23 Nov 00:00:53 UTC (capture 47526). Photos with any `exclusion.name` (lights
off, light changing, visit) are left out, as in the old plot. Readings after 23 Nov 00:00:53 are
dropped, not greyed; the hatched band marks that period. Each cell is averaged within the UTC hour,
then the group mean and sample std (ddof 1) are taken across cells (1 sample per hour per cell,
as the old plot).

**The 16 Nov step:** trays 1-3 were last read 14:29 (tray 1), 14:36 (tray 2), 14:37 (tray 3). From
then a group has 5-6 cells, not 10, so the mean of the cells still present steps. Panel A shows
that and says so in its title; panel B restricts to trays 4-7, present throughout, with no step.
Before the removal, n per hour is sometimes 6-8, not 10, because not every photo reads every tray
(see n in the CSV); this makes small dips in panel A on 16 Nov before the removal.

**Not smoothed:** the daily saw-tooth is leaf movement; no smoothing was applied.

**Marked:** blue mats 6 Nov 08:10-09:19 UTC; trays 1-3 removed 16 Nov 14:29-14:37 UTC; trays 4-7
handled and harvested 23 Nov (lights off 00:40-08:00, handling from ~10:11, out by ~13:40 UTC).
The y axis is square-root scaled like the old plot. Groups differ by colour, line style and marker.

**Numbers (mean of the last 3 hours before 23 Nov 00:00 UTC, mm2, grown / fixed):** +C 807 / 745,
Gld12 714 / 608, Ze96 612 / 500, Fl55 586 / 496, Fl43 540 / 431, -C 382 / 367. Group order is the
same for both. Grown is larger for every group, by 4% (-C) to 25% (Fl43).
