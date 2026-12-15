# Archive performance and recovery checks

## Before clearing space

1. Stop the experiment and wait for the last photo and tray reading to finish. Check for
   missing readings and review any failed or interrupted [Reprocess](operator-guide.md#reprocessing-areas-developers-and-scripts).
   Reprocess replaces earlier readings. Export first if you need to keep them.
2. On **Data**, choose the experiment and **Export** with **Data** and **Photos** selected.
   Download every part of that one export. Leave the rig running until the transfers finish.
   **Sent** means the server handed off the expected bytes. Check the files on your computer.
3. Run the [download checker](verify-export.md) on the original ZIPs first.
   Unzip the parts into a common directory. Read `README.txt` for missing files or unread
   photos. From inside the unzipped experiment folder, check every `MANIFEST-partNN.sha256`
   with a SHA-256 tool. On Linux, run `sha256sum -c MANIFEST-part*.sha256`. On macOS, run
   `shasum -a 256 -c MANIFEST-part*.sha256`. Verify that every expected part is present,
   including part 00. A missing part would also be missing its manifest.
4. If the experiment resumed, readings changed or the recovery scan found another photo,
   export again. Correct names or notes before making the copy you intend to keep.
   If a photo cannot be linked to its record, [copy it off the rig](recovering-photos.md)
   before Purge. If the scan failed, investigate the storage problem and retry.
5. Use **Experiments → Purge** only after you have checked your copies. The existing
   typed confirmation and explicit override remain. **Purge without a complete export**
   can permanently delete unexported files and readings. A folder cleanup failure can
   occur after the database change. Check the experiment state and remaining folder
   before another attempt.

For storage planning, multiply measured JPEG and JSON bytes per pair by scheduled
photos per day and days remaining. At one pair per minute, 9,900,500 bytes per pair
would require about 14.26 GB per day for those two files alone. Actual image size varies.
Allow separate room for masks, the database, working files, part 00 and videos. Check free
space over a full light and dark cycle at the chosen camera settings.

## What changed

- The scheduler looks up the last slot in the current schedule by index. The operator
  page still has full totals. Recovery queries paths in batches and verifies the owner.
  The idle tray reader uses separate, non-overlapping index ranges for recent and
  running-experiment photos.
- A single chronological append normally needs only the most recent records to
  [update exclusions](database.md#exclusion). The code checks that the window contains
  enough eligible readings for every affected median and visit gap. Insufficient
  history, a restart, a reread or an interrupted write forces a complete calculation.
  Unchanged rows outside the recalculated range keep their previous `worked_out_at`.
- Table location history reads batches of 500 photos, shares timestamps and retains
  at most two experiments. It retries missing sizes and checks calibration changes.
  Readings and calibration edits invalidate cached results. Run a single application
  writer per database. Stop the app before offline edits and restart afterwards.
- The time lapse picker requests one tray’s history through the requested end to
  preserve previous moves. The encoder keeps the chosen tray and the map positions
  for other trays. Duplicate tag IDs stay out of tracking. The Linux child keeps the
  1,536 MiB address-space cap or any stricter inherited limit. macOS skips an aliased
  resident-memory limit that prevented the worker starting on the test host.
- A ready export fixes one unzip folder for every part, including after a rename.
  A new export name includes its ID to avoid same-second collisions. The rig streams
  `captures.csv`, keeps up to eight ready part summaries and refreshes the sent flags
  at each poll. A data export cannot overlap Reprocess of the same experiment.
  If a database lock also delays recording a failed export, a later status request,
  Stop or new export retries saving that result. A restart marks unfinished builds as
  interrupted. An undeletable partial ZIP is logged and stays unavailable for download.
- Purge checks the JPEG and JSON separately, including files missing when the ZIP was
  built. Normal Purge checks the current file lengths before deleting anything. This
  extra filesystem pass runs only on confirmation. The database write transaction
  rechecks reading and period changes since the export started. A storage error
  during the final recovery scan stops normal Purge. A delayed
  recovery scan or tray read cannot attach to a purged or reused capture ID. During
  deletion, SQLite refreshes planner statistics on `export_part_file_capture` to
  avoid repeatedly scanning other exports for foreign-key checks. These changes
  require no new application schema migration.

## Desktop benchmark

The [metrology log, section 41.1](metrology-log.md) records 47,457 capture photos in
one experiment. The synthetic workload uses this count with a deliberately dense
12 trays × 20 cells on **every** photo. That produces 569,484 tray rows and 11,389,680
cell rows in a 1,050,193,920-byte SQLite database. The test stores one repository JPEG
for the shared dimensions. Its export manifest models 9,900,000-byte JPEGs and
500-byte JSON files in 475 photo parts. The fixture uses 100 pairs per part and a 1,000-byte data part. No corresponding 470 GB image archive is
created or transferred.

Medians from three alternating runs per source on macOS 26.5.1 arm64, Python 3.11.15,
SQLite 3.53.1. The base is `2003078ecd71d1c41b6a7e2e42c204f95e1726f5`. [Raw runs](figures/archive-performance.csv)
give individual wall times in seconds. Each first operation ran in a fresh process.
Peak resident memory includes Python and imported libraries. Repeat polls, the
append and the second idle check reused the first process. The separate purge test
reports time only. Filesystem caches were left warm and desktop load varied.
These development measurements isolate database work. The synthetic trays were
stationary with identical centres and no calibration, real masks or image analysis.
Only the number of capture photos comes from the field experiment. The slot lookup
and exclusion append do not measure exposure, decoding or end-to-end delay. Part
counts and byte totals come from a seeded ready record. They cannot predict a
real packer's output or transfer rate. The purge timing excludes physical recovery
and length checks. Later failure handling changes received a separate functional
recheck.

| Operation | Base ms | Revised ms | Base peak MiB | Revised peak MiB |
|---|---:|---:|---:|---:|
| Last scheduled slot | 9.530 | 0.202 | 63.1 | 61.0 |
| Table location history, first load | 1,756 | 1,580 | 548.5 | 175.5 |
| Same location request, no change | 60.658 | 0.042 | — | — |
| List trays for one day | 1,036 | 6.151 | 495.2 | 61.9 |
| Choose one tray’s frames for one day | 1,646 | 440 | 540.0 | 101.8 |
| Ready export status, first load | 661 | 567 | 65.2 | 65.4 |
| Repeat status, same export | 650 | 0.512 | — | — |
| Check sent photo coverage | 208 | 99 | 117.8 | 71.1 |
| Full exclusion calculation | 939 | 664 | 320.5 | 155.5 |
| Update after one steady, lit capture | 936 | 2.040 | — | — |
| Idle tray reader, stopped experiment | 0.311 | 0.314 | 61.1 | 61.1 |
| Same idle check after `ANALYZE capture` | 3.672 | 0.281 | — | — |
| Delete one of two 10,000-photo metadata archives | 2,920 | 36 | — | — |

- Both versions found 12 tray IDs, chose 121 frames and reported 469,881,685,901 bytes
  across all parts. The 24-hour frame window starts partway through a clock bin at
  five frames per hour. It includes both partial end bins. Both versions confirmed
  coverage of all 47,457 photos.
- The steady append changed the calculation timestamp on 47,458 rows in the base
  and seven in the revision. Both left every photo included. The separate purge case
  uses only capture and export metadata. It tests foreign keys, checks that the other
  experiment keeps its 10,000 captures and 20,000 manifest entries, and touches no
  image files.
- A second comparison followed 360 synthetic observations through a long night,
  exposure changes, missing and repeated IDs, shared outlines, unreadable trays,
  validation photos, two late adoptions and two revisions of an old reading. At
  each step it compared the accumulated sequence of capture IDs and stored decisions.
  The same 64,980 successive decisions produced this SHA-256 on both sources
  `82a1af7df91cdbda7303e5abf1452236df783fcb9dc3b1aafe8a45a815c697ae`.
  This checks agreement with the previous rules. It provides no physical validation
  of areas, individual plant identity or height.

## Repeat the checks

Use a development checkout with its dependencies installed and Python environment
active. Run from the revised project root. Both scripts create new temporary databases
and start no server, camera or notifications. Use an offline workstation. The full
benchmark requires about 8 GB free in the temporary filesystem at startup, including
a 5 GB reserve. For a small smoke test, use `--photos 300 --purge-photos 200`.

```sh
PYTHONPATH=src python experiments/archive_decisions.py
PYTHONPATH=src python experiments/archive_growth.py --photos 47457 --purge-photos 10000
python -m pytest -q tests/test_database.py tests/test_exclusions.py tests/test_dwell.py \
    tests/test_timelapse.py tests/test_exports.py tests/test_purge.py
```

For the comparison, set `BASE` to a separate unmodified checkout of the recorded
commit. With both sources on this machine, run the **same scripts** against both.
Check the `source` field of the first benchmark line each time. The scripts use
assertions, so keep Python optimization disabled.

```sh
PYTHONPATH="${BASE:?Set BASE to the original checkout}/src" python experiments/archive_decisions.py
for run in 1 2 3
do
    for source in "$BASE/src" src
    do
        PYTHONPATH="$source" python experiments/archive_growth.py --photos 47457 --purge-photos 10000
    done
done
```

## Remaining on-device checks

Use a spare test rig and disposable experiment. Repeat with representative 64 MP photos
including dark frames, real masks and all tray types. Observe free space, memory,
capture lateness, temperatures, queue depth and recovery after a controlled service
restart. Verify each ZIP and an encoded video on a second machine. Check that the Linux
video worker stays under its address-space limit while scheduled photos continue.
Measure the actual disk and network work separately from the table above.

A long Reprocess still performs full exclusion calculations on older rereads and can
scale quadratically. An idle reader with a large active experiment can still inspect
the running history. Cold dwell, full export setup, coverage checks and long videos
still grow with the number of records or selected frames. The export fixes the list
of photos, while readings can continue changing during a running experiment. Use a
fresh stopped export for archiving. Length checks before transfer and Purge cannot
detect replacement with an equal-length file, or edits after the check. Treat originals
as immutable and retain independent backups.
