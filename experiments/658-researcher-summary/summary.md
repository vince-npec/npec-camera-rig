# Experiment 18: does the rig measure the six soil groups alike?

For the researcher who grew experiment 18 and runs Helios. 2026-12-11. Sources: metrology log
sections 61 and 35.22, with 35.20 and 35.21. A development check, not a validation.

## What was checked

On the rig's photos of 12 November 2026, Aaron outlined 60 plants by hand, 10 per CC soil group,
without seeing the rig's results. Each plant's rig area was divided by its outline area. The rig
finds the clearly green parts of each leaf and grows the plant outward from them. It reads every
plant below its outline (0.51 to 0.95 of it). A shortfall shared equally by all groups cancels in
comparisons; the question is whether it differs by group.

## Result

| Group | Rig ÷ outline, mean | Against the other five | 99.17% range | Verdict |
|---|---|---|---|---|
| -C | 0.845 | +16.3% | +4.7% to +29.1% | reads large |
| +C | 0.808 | +10.5% | +2.3% to +19.5% | reads large |
| Ze96 | 0.758 | +1.7% | −11.5% to +16.8% | undecided |
| Gld12 | 0.731 | −2.6% | −14.7% to +11.1% | undecided |
| Fl55 | 0.712 | −6.0% | −19.9% to +10.2% | undecided |
| Fl43 | 0.643 | −16.4% | −26.0% to −5.5% | reads small |

The 99.17% range is a 95% range widened for testing six groups. Undecided is not "no bias".

![Rig area divided by hand-outline area, one dot per plant, by group](../../docs/figures/61/bias_by_group_60.png)

*Log figure 61. One dot per plant: rig area ÷ hand outline, 12 November 2026. Red: group mean with
its 99.17% range. Every group reads below 1; the verdicts compare each group with the other five.*

The rig ranks the six groups in the outlines' order, but 10 of 15 gaps between groups differ. The
rig makes -C 1.63 times Fl43, the outlines 1.23 times: 33% too wide. +C against Fl43 is 26% too
wide, Fl43 against Ze96 17% too narrow. Fl43 and Fl55 are the same size by hand; the rig reads Fl43
12% smaller. Plant size and position in the photo do not explain this; the cause is not tested.

## What to do with your data

- A group's growth over time, and the order of the groups, can be read from the rig's area.
- Ratios between groups need care: all 10 distorted pairs include -C, +C or Fl43, most of all -C
  or +C against Fl43. A rig difference between Fl43 and Fl55 is not supported by the outlines.
- Per-group correction factors are not advisable: 10 plants on one day, ranges 17 to 30 points
  wide, and the later dates, where the plotted gaps are largest, were not tested.

## Dry weight against area

Your dry weights (trays 4 to 7, harvest 23 November, 60 plants, 12 groups of 5) against the rig's
area just before harvest:

- The area ranks plants by dry weight (Spearman 0.87) and the 12 groups by mean dry weight (0.84).
  Dry weight is about 0.093 × area in mm², in your file's unit, within +28% / −22% for about two
  plants in three.
- Dry weight per area differs by soil: CC plants of Fl43 and Fl55 weigh 14% to 21% less than their
  area predicts, +C, -C and Gld12 14% to 26% more. The rig's bias for Fl43, -C and +C, if it held
  at harvest, works against this, so it does not cause it.
- On 12 November, rig and Helios areas predicted dry weight equally well (0.797 and 0.792). Over
  240 plants the rig reads about 10% smaller than Helios (35.20, 35.21); which is off is not known.

## Rig and Helios by group

The same 60 plants, rig ÷ your Helios export area, on 6 and 12 November (log 63.2). The two
cameras disagree by group: Fl43 reads 12% smaller on the rig than the other groups (range −22% to
−2%), +C 7% larger on 12 November; -C and Fl55 point the same ways, undecided. This matches the
outline result above. Your Helios areas against the same outlines show no group with a verdict
(−6% to +5%), so the disagreement fits the rig's bias. Leaves moved +3% to +7% between the rig
photos before and after each scan, the same in every group. Helios's own bias by group has not yet
been tested on Helios pictures.

## What this covers

One experiment, one date for the bias, one harvest for dry weight, plants on blue mats. The
outlines are one person's, a reference, not the truth. The dry-weight line is not a conversion for
other experiments.
