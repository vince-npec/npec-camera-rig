# Operator guide to focus, calibration and validation

For everyday use, see [a run from start to handover](daily-use.md) and
[the tray and pot chart](tray-support.md). These calibration and area instructions
cover the supported table workflow. On wide-angle shelves verify the individual
view, hand-set focus, photos and IDs. Shelf area bands have not been established.

For the person setting up an experiment on the rig. No photography background is assumed.

The rig measures plant area from a photograph taken from above. How far each measured area can
be trusted depends on the setup, so every setup is checked with printed targets of known size
before plant data counts. This page explains the three steps, when to repeat them, and what the
uncertainty column in the exported data means.

On the rig this guide is the page `/guide`, and every About page ends with a link to its own
section.

## The three steps

1. **Focus, then lock focus.** On *Setup / Focus & Square*, set the focus for your setup with the
   targets on the trays, until the picture is sharp at tray height. The focus point is your
   choice: pick what suits your plants and trays. Then press **Lock focus**. The rig moves the
   lens to that position in one fixed way and waits until the camera confirms it, which takes a
   few seconds. The status then reads "Focus is locked at" the lens position.
2. **Calibrate.** Run the calibration wizard on *Setup / Calibration* with the calibration sheets
   on the trays. It works out how many pixels make a millimetre across the table, at this focus.
3. **Validate.** On *Setup / Validation*, check that the page shows "Focus: locked" at the
   calibration's lens position, then press **Start validation**. For each of 3 rounds: leave the
   trays where they are, put each sheet on a different tray, 2 to 5 cm from where a sheet lay
   before. Lay each sheet inside the tray rim, not over it. Press it down along all four edges.
   Check that all four corners touch the tray and nothing is under the sheet. A sheet that was not
   flat read up to 9.4% large and widened its slot's error band by up to 0.9 points (metrology
   log 6.1). Step out of view, **close the chamber door**, tick "The sheets are pressed flat and
   the chamber door is closed", then press **Capture round**. Spread the 3 rounds over at least 20
   minutes, first to last, at least 10 minutes apart; a countdown next to Capture round shows when
   the next round is due, and capturing earlier asks first. Readings rise and
   fall on a cycle of about 19 minutes, so rounds taken close together miss part of the real
   spread; a validation with rounds closer together still counts, but its status says so. When
   3 rounds have counted, the status reads **Validated**, or **Not consistent** with the slots
   that disagreed between rounds and a red "Problem" note naming the sheet, tray or round to check.
   A round taken within 60 minutes of the Pi starting is held back, not counted: a cold camera reads
   low for up to about an hour. Wait, or press **Count it anyway** next to the round.

The validation result is a map with one number per tray position (slot), for example "North 2:
±2.1%". That number is the uncertainty attached to every area measured at that position. The
slots are coloured from light yellow (that validation's smallest number) to dark red (its largest),
with the scale under the photo; grey slots had too few tags to be measured.

Photos are given the newest **complete** validation, the one with 3 counted rounds. Starting a
new validation does not change that until the new one completes: the status line then reads, for
example, "Validated 2026-10-14; a newer validation is in progress, 1 of 3 rounds". So a validation
started by mistake, or ended early, costs nothing. If the newest complete validation reads **Not
consistent**, photos taken from then on are flagged as not covered by the bands. To go back to
the previous validation after one was finished by mistake, delete the mistaken one from the
history on the Validation page (a way to set one aside without deleting it is planned, #196).

## When to repeat

Repeat all three steps after any of these:

- **Refocusing**, even slightly. The error in the middle of the table depends on the focus
  position (with this camera, about 1.2 percentage points of area per 0.1 of lens position), so a
  new focus needs its own calibration and validation.
- **Moving or knocking the camera**, or changing the table or tray heights.
- **Moving a corner tag**, or laying one down again. The rig checks the camera against the corner
  tags' places at calibration, so a moved tag needs a new calibration.
- **A validation that reads "Not consistent"** after you have fixed what it named.

While focus is locked the page reads "Focus is locked at" the lens position, and the lens controls
and Autofocus are greyed out: no one can change the focus without pressing Unlock focus first. If
focus is no longer locked (the status reads "Focus is unlocked"), measurements are not covered by
the validation until all three steps are done again.

If the page shows "Lens not responding: press Reset camera" in red, press the **Reset camera**
button next to it. It restarts the camera connection (about 2 seconds) and moves the lens back to
where it was; the focus stays locked if the camera confirms the position. The app has already
tried this once by itself before showing the message. If the reset does not help, the page says so,
and the app itself has to be restarted.

## Keep the corner tags uncovered

The four corner tags (50 mm) show the rig where the table is and whether the camera has moved.
Keep trays, sheets, plants and blue mats off them and clear of them.

A calibration is made on a clear table, and it needs all four corner tags in its photo. If one is
hidden, the calibration is not saved and the page says which one, for example "3 of 4 corner tags
found. Corner tag 452 cannot be seen in the SE corner of the table. Clear the table and run
calibration again." There is no way to run it anyway. Uncover the tag and run the calibration
again. The same holds in the History page: a calibration saved with fewer than 4 corner tags shows
"Cannot be made active" and has no Make active button. A tag that gets covered later, during an
experiment, is a different case and does not stop anything. No distance is set: if a tray hides a
tag, the calibration says which one.

## Keep spare tag prints out of view

The rig reads every printed tag it can see. A spare or cut-off tag print anywhere in the photo, even
in a waste bin at the edge of the frame, is read as a tray (this happened in a test on 2026-10-15,
metrology log section 15.3d). Take spare prints and offcuts out of the chamber. The app is planned to
ignore tags outside the table (#207); until it does, this is the only protection.

## Why validation takes 20 minutes, with the door closed

Validation exists to show how far an area measured in each tray position can be trusted. Its
numbers are only as good as the photographs it is built from, so how the rounds are taken matters.

**Take your time.** With nothing touched, the rig's readings rise and fall on a repeating cycle of
about 19 minutes, by up to about 0.35 percentage points across the table and about 0.6 in a single
tray position (measured 2026-10-06). The cycle goes with the chamber's own climate control: in the
same 2 hours the air temperature rose and fell between 19.8 and 20.3 °C every 19 minutes, and the
readings followed it. What exactly causes the change is not known, and the chamber's cycle depends
on the experiment, so the swing can differ from one experiment to the next. During an experiment, photographs are taken at every point of that cycle. If the 3
rounds are taken within a few minutes, they all see one point of it, and the validation misses
part of the real spread. Spreading the rounds over at least 20 minutes, at least 10 minutes apart,
lets the validation see the cycle, so its numbers describe the photographs an experiment will
actually take. The countdown next to Capture round shows when the next round is due.

**Close the door.** An open door changes the air and light in the chamber. In an earlier test,
readings taken with people working and the door open changed more than readings with the chamber
closed. Closing the door before every round keeps each round to the conditions of an experiment.

What this does to the numbers: they become more trustworthy, not necessarily smaller. A
validation taken over time may show slightly wider ranges than a rushed one, because it includes
the swing a rushed one hides. A rushed validation still counts, but its status says "rounds
spread over N min, under the recommended 20" or "rounds N min apart, under the recommended 10", so
anyone using its numbers can see it.

## What the uncertainty column means

Each tray area comes with a scale error, such as "±2.1, North 2", in the Gallery's tray table
under **Scale error at tray top (±%)** and in the export's `tray-readings.csv` (columns
`scale_error_pct` and `validation_slot`). Read it this way:

- **It belongs to the tray position, not the tray.** A tray takes the number of the validation
  slot nearest its centre. The same tray photographed later on South 5 gets South 5's.
- **Sometimes there is no number.** The cell then says why: **not validated** (no complete
  validation when the photo was taken), **validation not consistent**, **validation not found**
  (its record was deleted or damaged), **photo not covered** (the photo is flagged, for example
  because the lens moved from its lock; Info says why), or **slot not measured** (too few tags on
  that slot). The area is still shown.
- **It is a 95% range, not a standard deviation.** 95% of the reference targets measured at that
  position read within 2.1% of their true area. If you need a standard deviation, it is roughly
  half the number, if the errors are normally distributed.
- **It covers a flat object at tray-top height.** It is the part of the uncertainty that comes from
  the camera and the calibration. Two things add to it for real plants:
  - **Height.** Area reads about 0.145% larger for every millimetre above the tray top: a leaf
    50 mm up reads about 7% larger than it would lying on the tray.
  - **Segmentation.** Deciding which pixels are plant adds its own error at the plant's edges.
    The ± range covers the camera only. It leaves out this error. In a test with flat green
    squares on blue mats (the only test of this error so far), Grow from leaf cores read the area
    too large by about 4% on 55 mm squares and by up to 10.5% on 10 mm squares, against ranges of
    1.2% to 3.1%. The fixed green cutoff did worse and varied by slot (from 93% too small to 18%
    too large). Because the error changes with the size of the object, it bends a growth curve as a
    plant grows. It is not measured for real plants (`docs/metrology-log.md`, sections 51 and 51.1).

  So treat the column as the smallest uncertainty the measurement can have, not the whole of it.
  The Gallery says so under the tray table: "This area is an estimate. The ± range leaves out
  errors in finding the plant's edges, which were larger than the range in tests."

  - **Good for:** comparing trays and treatments photographed the same way. How much the error
    changes a comparison between treatments has not been measured.
  - **Not good for:** exact plant sizes, or growth rates across large changes in plant size.
- **The middle of the table has wider numbers with this camera.** The positions nearest the centre
  of the picture (with the current layout, North 3, North 4, South 3, South 4) typically carry a
  wider range than the rest. This is a measured property of the camera, not a fault in your setup;
  how much wider depends on your focus position, and the validation measures it for you.

## When mats are laid on a tray

Laying a mat over the soil (to suppress weeds or hold moisture) changes how the area is measured,
so a tray's area from before mats are laid is not comparable with its area after. The rig finds
this for you: once enough of a tray reads as blue mat rather than soil, every later photo of that
tray carries the warning "mats laid since \<date\> \<time\> UTC: areas before and after not
comparable", in the Gallery, on the Data page's Growth tab and in time lapse captions, and in the
`warnings` and `tray_warnings` columns of the export. The export also gives the time on its own, in
`mats_since` (`tray-readings.csv` has no column of its own for it yet; read the warning text
there). The mark never clears again, even if the mats are later lifted (#424).

The mat threshold ("blue covers most of the tray") is a placeholder, not yet measured from stored
photos; the exact photo the mark starts from may move slightly once it is measured
(`docs/metrology-log.md`, sections 39 and 42).

## When a tray stays too long in one table location

Light, temperature and airflow differ across the table, so trays are moved around during an
experiment. The rig follows each tray by its tag and warns when one has stayed in one table
location too long.

- **The table locations.** The table is cut into 6 locations: NW, NM, NE along the top of the
  photo, SW, SM, SE along the bottom. A tray's centre decides its location. These are a decision, not a measurement.
- **What counts as a move.** A tray counts as moved only after 1 hour in another location. A
  tray nudged aside, or missing from a few photos, stays in its location.
- **The warning.** While an experiment runs, a tray in one location for longer than the limit
  is listed with a warning sign and the words "too long in", its location and the days, for example
  "Tray 7: too long in NW, 4.2 days". It shows on the Experiments page and in the Gallery. Move
  the tray to another location; the warning clears 1 hour after the move. A tray not found for 48
  hours is taken as removed and is not warned for.
- **The setting.** On the Experiments page, tap Table locations on the experiment, set "Too
  long in one location after" in whole days (default 4) and tap Save. It can be changed while the experiment
  runs.
- **Table locations** also shows, per tray, its hours in each location, where it is now, its
  moves as numbered arrows, and a strip across the experiment named by location. The export
  holds the same hours in `time-in-table-location.csv`.
- **Hide.** A tray that is not a real tray, such as a misread tag, can be hidden with its Hide
  button. It then shows as one line, "Tray 12, hidden", and gives no warning, on every PC, until
  Show is tapped. Its hours stay in the export.

## Randomizing the trays

The Randomize page (left menu) suggests where each tray goes, and which way round, then checks the
table against the suggestion. An experiment must be running. Trays can stand anywhere on the
table: the rig groups them into rows and columns, and every crossing is a place, empty spots too.
The trays are shuffled over those places, so the empty spots move as well.

- **The page starts as the trays stand.** It shows no hints until Randomize is tapped.
- **Randomize.** The rig finds each tray in the latest photo and draws a new place for every
  tray, and which way round it lies. Only the table's own edges count: the north and south rows
  and the west and east columns. A layout is kept only if no row or column of plants that was on
  a table edge is on a table edge again. Under "Put the trays like this" the map shows the table,
  north at the top, each box with the tray that goes there and how it lies; the list below gives,
  for each tray, where it is now and where it goes ("South row, 2nd from west").
  - **4 x 5 trays** (tag IDs 1 to 75, tag in cell A1): a triangle and "A1 SW" or "A1 NE" at the
    corner where cell A1 goes.
  - **2 x 2 trays** (tag IDs 76 to 150, tag bolted to a corner of the tray): "Turn round", with a turning
    arrow, or "Keep as is". The rig reads which way round the tray lies from the tag's angle, so
    the tag must stay fixed to its tray.
  - **Other trays** (1 x 1, black trays): a place only; they may lie either way round.
  - **When no layout keeps the rule**, for example a single row of trays, whose trays are on both
    the north and south edges, the page names each tray that has a row on the edge again and
    marks it "Edge row again" on the map.
- **Cancel** puts the page back to the trays as they stand, with no hints. The layout stays
  saved, marked cancelled.
- **Check layout.** After moving the trays, tap Check layout. The rig takes a photo (not one of
  the experiment's photos) and shows it with a white ring marked "Tray N goes here" where each
  tray goes, an orange arrow from each tray in the wrong place to its ring, a pink turning arrow on
  each tray to turn round, and a green circle with "OK" on each tray in place. A tray is in place
  when its centre is within 150 mm of its place. The table under the photo says what to do for
  each tray, naming the place. Move the trays it marks and check again. When every tray is in
  place the round is done: the page goes back to the trays as they stand, with the last check
  shown.
- **Reporting.** Each suggestion and check is saved with the experiment, with the random seed.
  In the methods: trays were placed by restricted randomization, rejecting any layout that put a
  row or column of plants on an outside edge of the table two rounds in a row.
- **Limits.** Which way round a tray lies is read only for 4 x 5 and 2 x 2 trays, and for a 4 x 5
  tray only when its blue outline is found in the photo. The first round is whatever layout the
  trays were placed in.

## Photo quality and camera settings

All of these are on *Setup / Rig settings*. Set them before an experiment starts and leave them for its
whole run: a change shifts the recorded plant areas from the next photo on, so the page warns and
asks for confirmation while an experiment is running.

- **Photo quality.** Use *Recommended* (JPEG quality 85, full colour). *Smaller files* (75, full
  colour) reads plant areas about 0.6% low instead of 0.4%; *Most detail* (95, full colour) takes
  about twice the disk space for almost no gain. *Override* allows any setting; half colour, the old
  default, reads plant areas about 1.4% low (metrology log 26.1). The page estimates the size of
  each photo, the disk used per day and the days of free disk left, from sizes measured on the
  64 MP camera scaled to the pixels of the photos this camera takes.
- **Rig name and tab icon.** At the foot of *Setup / Rig settings*. The rig name (its hostname) starts the
  title of every page. Tap a colour to change the leaf in the browser tab at once, and give each rig a
  different one: with two rigs open in one browser, the tabs are told apart by icon colour and name.
  It does not affect photos or measurements, so it can be changed during an experiment. Without a
  choice the leaf is green.
- **Auto white balance.** It changes the colours recorded, and may change area values. Leave it as
  it is unless there is a reason to change it.
- **Auto exposure, Exposure and Gain.** They are in the *Camera* card of *Setup / Rig settings*,
  not on the Focus page. With Auto exposure on, the camera chooses exposure and gain and the page
  shows the values it is using. Turn it off to set Exposure and Gain yourself. Keep Auto exposure on
  unless you need fixed settings (see the next section).

## When the rig cannot tell the lights are off

The rig leaves out photos taken with the lights off or while the light is changing. It can tell only
while Auto exposure is on, because it reads how the camera's automatic exposure reacts to the light.
With Auto exposure off, every photo is taken the same way, lit or dark, so dark photos are counted
like the others. The Gallery marks each such photo "Lights not checked: auto exposure was off".
Keep Auto exposure on during an experiment unless you need fixed settings.

## Reprocessing areas (developers and scripts)

Reprocess works out the plant areas of every photo of an experiment again, for example after a
calibration changed or after a fix to the area code. It is not on the Experiments page: it is
started through the API by a developer or a script, because it replaces the saved readings and
keeps no copy of the old ones.

1. **Export the experiment first.** A Reprocess cannot be undone: it replaces the saved readings
   and keeps no copy. An export holds the readings as they are now, so take one whenever the old
   numbers might be wanted again. Copying the database by hand is not a step here; it is emergency
   recovery (`docs/database.md`, *Emergency recovery*).
2. **Count first.** `POST /api/experiments/<id>/reprocess` with `{"dry_run": true}` returns the number
   of photos and, when an earlier Reprocess has finished on this rig, an estimated time. It changes nothing.
3. **Start.** The same call with `{"confirm": <id>}`, the experiment's ID again. Without it nothing starts.
4. **Watch.** `GET /api/experiments/<id>/reprocess` gives the state, photos done of total, and the
   photos left as they were with the reason for each. It reads `rig.db`, so it is the same after a restart.
5. **Stop.** `POST /api/experiments/<id>/reprocess/stop` ends it after the photo it is on. The photos
   done keep their new readings.

Each photo is redone whole or not at all. A photo that cannot be redone completely (its file and
masks are gone, a saved reading was made another way) keeps its saved reading and is listed with
the reason. If the app stops under a Reprocess, the run is marked "interrupted at N of M" when the
app starts again; it is not resumed, and a new one can be started. A run whose last save failed (rig.db was locked) is
marked interrupted the same way at the next progress read, start or Stop, not only when the app starts.

## When Purge says photos have no record

Before Purge, the rig tries to recover missing records from complete photo pairs.
The dialog shows how many photos still have no record. These may never have reached
an export. Copy them off the rig first using [the recovery guide](recovering-photos.md).
Check the copies. Confirming Purge still deletes these files with the folder. If the
count changes between the dialog and final check, review the new warning. A failed
scan needs investigation. Do not retry a destructive action until you know its state.

## Why it is done this way

The project rule is that every certainty is measured, never derived: if a number cannot be shown
with a ruler, a printed target or a repeated observation, it does not ship. The background to the
wider central numbers is in `reference/arducam-central-error-2026-10.md`.
