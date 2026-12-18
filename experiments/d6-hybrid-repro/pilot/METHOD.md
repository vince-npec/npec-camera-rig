# Tracer pilot: AI-traced outlines against hand outlines (#665, step 4)

Development check. Written and committed on 2026-12-17 after both tracers finished and **before any
tracer outline was compared with the hand outlines**. Results go into `docs/metrology-log.md` unchanged
when computed; interpretation is pending review.

## Question

Can an AI agent tracing plant outlines blind on rig-photo crops stand in for the hand outlines as a
segmentation reference? The D6 study's main placement evidence is a single AI tracer's outlines, never
checked against a person.

## Material

- 10 crops chosen by a fixed rule before their content was looked at: every k-th item in sorted ID order,
  5 from the log 61 set (exp 18, blue mat, `gb01 gb12 gb23 gb34 gb45`) and 5 from the exp 5 set of
  log 64.9 (`plant01 05 09 13 17`). Background: 6 blue mat, 4 soil. Crops are the exact pixels that were hand-
  outlined (482 to 485 px square for exp 18, 582 to 584 px for exp 5), shuffled to codes P01 to P10
  (seed 20261217). Preparation record: `~/temp.nobackup/d6-hybrid-repro/pilot/PREP.md` (outside the
  repository).
- Reference: the original ImageJ outlines (not corrections), rasterised with ImageJ's even-odd fill
  in the crop's pixel frame.
- Two tracers, A and B: separate Claude Opus 5.5 agents, each given only the crops, coordinate-tick copies
  and the tracing rules (written from the D6 study's own rules). They saw no outlines, no source names and
  no purpose beyond "trace the plant". Code was allowed only to enlarge, raise contrast and draw their own
  polygons for checking; no colour rule, edge detector or model picked pixels. B worked in reverse order.

## Rendering

Each tracer JSON is rendered to a mask in the crop frame: the union of all non-hole polygons, minus the
union of hole polygons (pixel centres inside the polygon, so overlapping pieces count once).

## Statistics, per tracer

- IoU with the hand outlines per crop; pooled IoU (sum of intersections over sum of unions over the 10 crops).
- Area ratio tracer / hand outline per crop; median and range.
- The same for tracer A against tracer B, as a measure of tracer-to-tracer spread.
- Each figure also split by background (blue mat, soil). With 6 and 4 crops these splits are descriptive
  only.

## Decision rule (fixed before scoring)

The yardstick is the annotator's own repeat agreement, IoU 0.915 (source as cited in PREP.md: potato plants on
soil, so it is not a like-for-like floor for these crops).

- **Go to all 76 crops** if both tracers have pooled IoU with the hand outlines of at least 0.90 and median area ratio
  between 0.90 and 1.10.
- **Stop** (AI tracing does not stand in for hand outlines at this precision) if either tracer has pooled
  IoU below 0.85 or median area ratio outside 0.80 to 1.20.
- Anything in between: report and leave it to the project lead.

## Known limits

- 10 crops, two tracers from the same model family; one pass each, no repeats.
- For exp 5, the annotator was shown a dashed square marking the cell, the tracers only "central plant".
- Exp 5 plants are large (27k to 90k px) and IoU is less sensitive to edge placement on large plants.
- All 5 exp 5 picks are the gray-green by-eye class; the sample is a narrow slice of exp 5.
- Grid ticks overdraw a 30 px edge band on the tick copies; tracers also had the clean crops.
