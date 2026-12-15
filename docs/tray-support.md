# Trays, pots and shelf views

**Use one unique AprilTag per tray.** Keep a run sheet with the chamber, shelf or table,
tray ID, cell or pot position and plant ID. Record changes when pots move. The number on
the tag identifies the tray. A tag dropped into a loose pot moves with that pot.

## Before starting

1. Confirm the rig and view on **Overview**. A preview is shown for the active run.
   The view label comes from rig settings. The camera cannot identify a shelf by itself.
2. With no experiment running, open **Capture** and press **Capture** for a test photo.
   Compare the photo with the actual shelf or table. During a scheduled run, inspect a recent scheduled photo instead. A manual capture during a run
   goes into that experiment.
3. Press **Tags** under the photo. Inspect every label, outline and corner in the enlarged
   view. Close it and press **Info**. Compare the IDs against the run sheet. Check the edges
   as well as the centre. Remove spare prints and keep labels clear of leaves.
4. In **Experiments**, check **Tray height** before the first start. Measure from the table
   surface to the growing medium. The presets in mm are black 40, 4×5 100, 2×2 150 and
   1×1 175. Choose **Other** for a different height. This field locks at first start.
   It records one value for the experiment. It cannot adjust for mixed heights, estimate
   plant height or replace calibration.

## Choose the right tag

The software uses the ID range to select the tray type. Use the current
[hardware guide](../hardware/README.md) for the mounts. Dimensions below refer to the
dark square of a 36h11 tag.

| IDs | Tray and tag | What to check |
|---|---|---|
| 1–75 | Blue 4×5, 40 mm `lip_round` | Centre the tag in A1. Leave A1 unplanted. Up to 19 planting positions remain. With north at the top, A1 is bottom left (SW) or top right (NE) after a half turn. |
| 76–150 | Blue 2×2, 42 mm `lip_bolt` | Bolt the tag to a corner so it cannot turn independently. All four pots can hold plants. The first usable cell reading in the experiment sets A1 at SW. An idle photo cannot establish this reference. Keep that reference photo and the tag fixed to the tray. |
| 151–225 | Blue 1×1, 42 mm `lip_bolt` | Bolt to a corner inside the tray footprint. One well, whole-tray reading only. |
| 226–250 | Black loose-pot tray, 30 mm `disc` | Place in one pot. Record which one and keep it there. Check readability on the actual rig. The hardware guide still lists disc detection as unverified. |
| 251–299 | Other tray, 20 mm `tab` | Mount over the edge. A tag outside the visible outline can be detected alone. No cell grid. |

There is no dedicated grey-tray class. Check the tray inventory and assigned tag before
using an ID. Use distinct tray IDs across shelves within the run to avoid mixing records.
Leave ID 0 unassigned even though old tags can be read. IDs 300–449 belong to calibration
sheets and can repeat there. Use four **different** 50 mm corner tags from 450–499.
Leave 500–586 reserved. See the [tag allocation](../PLAN.md).

## D6 table with the 64 MP Arducam

The [installation guide](../hardware/Installation.md#calibration-and-setup) describes a
maximum of 12 trays, two rows of six, long sides north–south. Keep the drain clear and all
four corner tags visible. Use a single working height for a calibration.

- In **Setup → Focus & Square**, check the magnified image at tray height. Use
  **Autofocus** or adjust the motor manually, then **Lock focus**.
- Follow **Calibration** and **Validation** with measured sheets laid flat inside the rims.
  Complete three counted rounds at least ten minutes apart with the door closed. Move the
  sheets as instructed between rounds. Resolve any **Not consistent** result before using
  areas. Remove the sheets before the run.
- Repeat focus, calibration and validation after a camera, focus, corner, tray height or
  table change, and when changing sheet print runs. See the [operator guide](operator-guide.md).

The finder looks for blue rims. A calibrated, correctly outlined tray can have a projected
area reading. Only 4×5 and 2×2 have per-cell grids and rotation guidance. Check the
overlay before using the numbers, especially where trays touch.

## Reading a suggested layout

1. Use **Randomize** during a running experiment. Compare the source time, tray IDs,
   rows and columns against the latest photo and the actual table before moving anything.
   The map is a schematic. A missing outline or a tag near a corner can create an extra
   inferred row. **Cancel** if the layout does not fit. For example, a three-row suggestion
   cannot be used on a D6 table arranged for two rows. Check the original image, tags
   and rims, then take a fresh photo once the issue is resolved.
2. Count rows from north and columns from west. **Empty** means leave that destination
   clear. When two places share a row and column, the original occupant identifies each
   one. The order of the stacked boxes does not specify their physical separation.
   Scroll down for the move list and sideways for extra columns on a narrow screen.
3. For 4×5 trays put A1 in the marked corner. For 2×2 trays follow **Turn round** or
   **Keep as is**. If the previous orientation was unreadable, use the first photo
   used for cell names and verify all edge rows by eye. **Place only** gives no
   rotation guidance. **Edge again** flags repeated edge exposure for review.
4. After moving the trays, press **Check layout**. A **Missing** tray was not identified
   in that check. Inspect its tag and photo before moving or adding anything. Review
   turning instructions and arrows, resolve each issue and check again.

## Two shelves with a 12 MP super-wide camera

Treat each view as a separate observation. Record which shelf the camera between the
lights actually sees and check the far edges in ordinary running light. Both shelves
need their own visibility and focus checks. The app does not separate overlapping shelves
or apply a different scale to each depth in a photo.

On the hand-focused HQ camera, turn the lens ring while watching the magnified image,
tighten the ring, then press **Lock focus**. **Focus locked by hand** records the operator's
confirmation. There is no autofocus control on this camera.

For black or grey trays, use the saved photos and readable IDs for visual review. A disc
visible in one pot may yield **Tags only**. The location is then the tag position. There
is no automatic pot map or measured area for that sighting. A loose disc can also give
misleading movement or layout results. Verify placement from the original image and the
run sheet. Avoid using automatic layout checks to certify these trays.

**Wide-angle plant areas remain unvalidated.** Setting a lens model does not straighten
the images in the capture and measurement pipeline. The project's
[wide-angle development check in section 62](metrology-log.md)
used one IMX477 setup at 4056×3040. Edge tags remained unreadable in that trial. Its desk
calibration did not apply at chamber height. Do not copy that calibration to a shelf or
assume a model file establishes area accuracy.

## When the reading looks wrong

| What the screen shows | Action |
|---|---|
| **Check tray IDs**, duplicate number, or two tags in one outline | Compare the marked photo to the run sheet. Remove spare prints, verify IDs, expose each rim and take a fresh photo. Ambiguous areas are excluded. **Randomize** refuses a new suggestion or check from such a frame. A pending suggestion stays available for **Check layout** after correction. |
| **Tags only** or **No tray outline** | Review the photo directly. On blue trays check focus, calibration and the visible rim. On a shelf this can be the expected result. A cross marks the tag. |
| **No calibration** | **Tags** can still identify visible prints. Use a fresh photo after the correct setup for tray readings. |
| **Fewer tags than trays**, a tray missing, or no tag | Check occlusion, lighting, focus and touching rims. Compare with the previous clear image before concluding a tray has moved. |
| **Tag outside cell A1** or **names may be swapped** | Check against the first clear image. Preserve the affected time range and consult the run owner before assigning cell names. |
| **Missing** or **Leaves over other cells** | Keep the missing value or overlap warning. A missing reading does not establish zero plant area. |

**Green** is a quick preview of the fixed green threshold. For measurements check the
method in **Info**, keep the same method for comparisons and preserve the warnings.
Algae, green soil, shadows, overlapping leaves and a change of mat can affect interpretation.
The [measurement notes](measurement-trust.md) explain the scope of the uncertainty bands.
Keep originals, metadata and previous exports before intentional reprocessing.

## Offline check for maintainers

From a development checkout with test dependencies installed, run

```sh
uv run pytest -n 0 -q -m integration tests/test_tray_support.py
```

The fixtures render sharp, flat tags, save full-size JPEGs and run the real detector.
One checks twelve mixed-ID trays on a synthetic 9152×6944 table at a single scale.
The other checks two visible disc IDs with no blue outlines on a synthetic 4056×3040
frame. These tests cover software behaviour. Real lenses, printed discs, shelf angles,
lighting, mixed heights and area accuracy need separate checks on site.

For the optional browser check, use a development environment with Playwright and
a local Chrome installation. Run `python tools/check_randomize.py --channel chrome`
or omit `--channel chrome` to use an installed Playwright Chromium. The check serves
the real page template and styles in memory with a synthetic suggestion and checks
for overlapping boxes, clipped text, dropped places and incorrect labels at five
screen sizes. No server, camera or network connection is required.

## Large-archive check for maintainers

Run `uv run python experiments/randomize_latest.py` to reproduce the lookup comparison.
Before it suggests a layout, **Randomize** needs the latest experiment still. The
previous implementation loaded every capture row and kept the last. The new query
uses the existing `capture_experiment` index to fetch the latest ID, path and time,
then compares that time with the latest saved layout check as before.

The script uses a temporary SQLite database of 47,457 synthetic one-minute captures.
Both methods returned the same photo. Results on macOS arm64 with Python 3.11.15 were

| Lookup | Median of five warm calls | Peak Python allocations in a separate call |
|---|---:|---:|
| Full experiment | 106.36 ms | 51,280,981 bytes |
| Newest only | 0.152 ms | 4,214 bytes |

These are host measurements of one metadata lookup. `tracemalloc` excludes much
native memory. The test does not measure image decoding, tag detection, layout
generation, storage speed on the Pi or total process memory.
