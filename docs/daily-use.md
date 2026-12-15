# A chamber run from start to handover

**Before touching the screen, match the chamber, the rig name and the view.**
Open the rig's **Overview** bookmark. On a narrow display press **Sections** to
see all seven destinations. Check the latest check time. If the screen says
**Practice**, **View unassigned** or **No current rig data**, verify the installation
before starting. A browser timeout alone cannot tell you whether the camera stopped.

## 1 · Choose the right setup

| Single table, D6 type | Two shelves, wide-angle view |
|---|---|
| Pi 5 and a top-down 64 MP Arducam. A full table can hold 12 trays in two rows of six. Use the actual layout. | Closer samples, a 12 MP camera between lights and black or grey trays. Label each camera view. Confirm which shelf and edges are visible. |
| Check all four fixed perimeter fiducials. The nominal 50 mm markers belong at the north and south table edges. Use unique IDs 450–499. | Check the far edges as well as the centre in normal operating light. The hand-focused HQ lens needs a physical adjustment and lock. |
| Use blue rims and the correct tray tags. Keep the tag in A1 and leave that cell unplanted in a 4×5 tray. Remove spare prints, including any visible beyond the table. | A disc in a pot can identify a tray. Record which pot carries it. If that pot moves, the identity moves with it. Keep a separate map of pots and plants. |
| A calibrated and validated view can support projected canopy area for appropriate trays. Inspect coverage on each photo. | Use photographs and visually confirmed IDs. The wide-angle correction is not applied. An ID can be visible without any measured tray outline, area or per-pot value. |

Use the [tray and tag chart](tray-support.md) for all sizes, loose pots, mixed layouts
and ID ranges. The 40 mm tag described for a 4×5 tray is not a universal size.
Measure the **dark square** on the actual printed calibration sheets. Tray tags,
fixed perimeter fiducials and printed calibration targets serve different purposes.
One view has one current calibration. Never transfer table results to a shelf or
infer plant height from this app.

## 2 · Prepare the view

Check **Setup → Rig settings → Camera** before the run. Keep **Auto exposure** on
unless the approved protocol calls for fixed settings. With it off the app cannot
identify darkness and can count dark-frame areas. Record and review any such frames.
Avoid changing light and camera settings after the run starts.

**Using the wide-angle shelf?** For photo and ID review, use **Setup → Focus & Square**.
On a hand-set lens, adjust and tighten the ring, then tap **Lock focus**. Check centre
and edge detail. Go to the test photo in step 6. The table sheet procedure in steps
1–5 does not validate shelf areas.

**Using the table?** Allow the camera to warm up. Photos within an
hour of Pi startup or a recorded camera recovery can carry a coverage warning.
Use the [full setup guide](operator-guide.md) when anything has changed.

1. In **Setup → Calibration → Sheets**, lay the measured sheets flat inside the
   rims at the working height. Check all edges, all corners and all four perimeter tags.
2. In **Focus**, tap a representative area of the live image. On a motorized lens,
   use **Autofocus** or adjust the focus controls. Inspect the enlarged view. With
   a hand-set lens turn the ring, tighten it, then confirm **Lock focus**. Wait for
   the lock message.
3. In **Square**, align the magenta guides with the table edges. Turn on **Corner
   rings**. Check four green landmarks. If a position or angle needs changing,
   ask the manager to make the adjustment and go back to focus. This check alone
   cannot establish area accuracy.
4. In **Run**, use the measured **calibration** tag width. A practice preset may
   already appear in the field. Clear it before entering the actual measurement.
   Leave **Make this the current baseline** on for normal setup. Turn it off only
   for a comparison. Check every readiness item, then **Run calibration**.
   Read the **Report** and investigate warnings before proceeding.
5. **Start validation** in the report opens the **Validation** page. On that page,
   tap **Start validation** to begin. For each round leave the trays in
   place and move each sheet to another tray, 2–5 cm from the previous position.
   Press all four edges flat inside the rim. Step out and close the door. Tick the
   flat sheets and closed door box and tap **Capture round**. Take three counted
   rounds at least ten minutes apart. Resolve **Not consistent** or held-back rounds.
   Remove every sheet before the study.
6. In **Capture**, inspect an idle test photo with **Tags** and **Info**. Check
   every expected ID, repeated number, edge, outline, empty cell and position
   before accepting a measurement setup. On a shelf, use the photograph to
   verify the pot map even if every ID is readable.

If focus, height, camera, fixed tags, trays or sheet print run change, reassess
the setup before comparing measurements. **Setup → Health check** is an on-demand
corner comparison. The timestamp on Overview tells you when it was performed.

## 3 · Save the experiment, then start it

1. Open **Experiments** and check the running banner. If another study is active,
   do not replace it without the responsible person's agreement.
2. In **New experiment**, enter a recognizable experiment name, researcher and
   notes. Choose **Tray height** or enter the measured height from table to growing
   medium. This field locks at the first start. It records a single value.
3. Set **Photo every** with **+** and **−**. Zero means manual only. Pressing **+**
   once selects one minute. Use the agreed interval from one to six minutes.
4. Tap **Set up**. Scroll to the new row in **All experiments**. Read its settings,
   then tap **Start**. Saving the form alone does not start the schedule.
5. Check the **Running** row. For manual-only work, use **Capture** when needed and
   verify the destination. For scheduled work, check **Next**. Return to **Overview**.
   Wait for the first scheduled opportunity and confirm the last scheduled time advances.
   For an unattended trial verify two successive scheduled shots and review the
   images. Confirm the agreed supervision and team email arrangements.

Correcting notes or a name preserves the schedule. Changing the interval resets
its start time and current counters. If another screen has changed the settings,
the app can refuse an outdated edit. Copy your unsaved text, reload and compare
before trying again. An unusual interval created via the API can be kept as shown.
Only select another value when the protocol requires a new schedule.

## 4 · Read the screen during a run

| On screen | What it means | What to do |
|---|---|---|
| Last scheduled and Next due | Evidence for this schedule. The strip shows up to twelve due slots. | Check new saves against the interval. Experiments counts linked rows and explicit misses for the current schedule. Resume and interval changes reset these counters. |
| Manual photo | Someone took a separate shot. It can be newer than the last automatic one. | Check **Last scheduled**. Manual photos do not fill missed slots. During a run a manual photo belongs to the running experiment. |
| Scheduled photo | The preview is linked to a confirmed scheduled opportunity. | Check the time and image. A saved JPEG can still have a measurement warning. |
| Earlier schedule, Source unconfirmed or Schedule link unconfirmed | The latest file cannot stand in for the latest confirmed slot. | Inspect **Experiments** and **Capture → Info**. Give a saving photo time to finish. |
| Missing, incomplete or unconfirmed | A photo may still be on disk or awaiting recovery. | Preserve both original files. Review camera, storage and clock. Do not purge. |
| Unique tray IDs | IDs seen once in this reading, including tag-only or shared-outline cases. | Compare **Tags** with the run sheet. A dash means unknown. Check placement and rims independently. |
| Reading, excluded or outside validation bands | Image saving and analysis have separate outcomes. | Check **Info** for evidence. A visit, a lighting change or a camera restart can affect measurements. |
| Very little free space | Files may stop saving. | Notify the manager. Verify storage destinations and available space before building anything large. Never delete an original just to clear a warning. |
| No current rig data | The browser cannot confirm the latest status. | Check its network, address and the time of the last good observation. Let it reconnect. Use the independent watcher or contact the manager. |

Overview and Alerts show the browser's local time zone. The Experiments banner
and the exported UTC timestamps use UTC. Check both the date and the displayed
time zone when comparing them.

**Alerts & email** explains each issue and its next step. **Mark seen** records a
local time. It neither fixes the problem nor disables escalation. The rig cannot send
an email while it is off. See the [alert rules](monitoring.md) before relying on mail.

Review **Experiments → Table locations** for tray dwell and movement. When an approved
experiment calls for a new layout, use **Randomize** only after inspecting a recent
photo. Check the source time and compare **Now** to the physical positions. The
source may be a newer layout check. **Cancel** if it is stale or the inferred rows
and places do not fit. Confirm the empty places, IDs and headings. Follow **Goes to**
and **Way round**. Press **Check layout** for a fresh image and resolve each mismatch.
Avoid certifying a shelf or loose disc placement from the automatic suggestion.

**Data → Growth** displays recorded traits where supported. Read photos, exclusions
and validation limits alongside any curve. Missing values and empty cells are not
evidence of zero growth.

## 5 · Stop and verify the handover

1. Use **Experiments → Stop** on the correct row and confirm. Check for **Stopped**
   and **Resume**. A later resume continues in the same folder and starts a fresh
   schedule. A manual shot taken when nothing is running goes to the rig folder.
2. Wait for tray readings and any export or reprocessing to finish. Select the
   stopped study in **Data → Export**. **Export so far** means it is still running.
3. Press **Export**, keep **Data** and **Photos** selected and confirm. Download
   **Part 0** and every photo part. Keep the ZIPs together outside the rig. The word
   **Sent** means the server streamed that part. It cannot verify the receiving disk.
4. On the receiving computer, keep the original unopened ZIPs together in one
   empty folder. Use the [download checker](verify-export.md) from the supplied
   source directory with Python 3.11 or newer. Replace the quoted path with that
   folder. Wait for **Checksums and file lists match** and compare the reported
   counts to the download list. Any failure means the copy is still unverified.

```sh
python3 deploy/verify_export.py "/path/to/one-export"
```

5. Extract this set into a fresh directory. Read README.txt. Inspect the first and last image with their JSON records. Compare timestamps, IDs,
   row counts, gaps, flags and any excluded readings with the run sheet. Record
   the storage location, responsible person and verification date. Maintain the
   team's independent backup.

**Purge is irreversible.** Leave it out of routine handover. If records are missing
or files changed after download, preserve the original folder and contact the rig
manager. See [recovering photos](recovering-photos.md). An override can permanently
remove material that never reached a verified export.
