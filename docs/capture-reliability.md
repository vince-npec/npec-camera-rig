# Capture reliability and restart checks

## At the chamber

- Run one service per camera with the normal ASGI lifespan enabled. Keep the database on local storage. A second app using the same resolved database path refuses to start. The adjacent `rig.db.instance.lock` file can remain after a stop. Closing the process releases the lock. Never delete the file to bypass a running service. Separate databases, scripts that bypass app startup and other camera programs are outside this guard. Configure the storage roots directly. Nested symbolic links and nonstandard filenames do not appear in the gallery.
- Leave `NPEC_RIG_SYNTHETIC_CAMERA` and `NPEC_RIG_REPLAY_PHOTOS` **unset** in production. Any nonempty synthetic setting, including `0`, selects a test pattern. A missing Picamera2 installation now leaves the camera unavailable. Check the system package, the service's Python environment and camera connection. Confirm the live view is the actual chamber.
- **Capture → Capture** reports the filename and destination. If busy, wait. If the connection drops before confirmation, check the newest photos and the selected experiment before trying again. A save error needs a storage check. A saved photo awaiting its database row can lack readings. See [recovering photos](recovering-photos.md).
- **Setup → Health check → Check tripwire now** compares corner tags with the saved calibration. Duplicate corner IDs cause a failed check without a drift estimate. Remove spare prints, reveal all four mounted tags and try again. A check alone does not establish measurement accuracy.
- **Setup → Calibration** checks the preview and full-size photo independently. A duplicated corner blocks a replacement even with a focus override. Repeated calibration-sheet IDs retain their existing handling. After a lens read failure, check the camera and lock focus again. Preserve the existing baseline during a run unless the change has been agreed and documented.

## What to expect after an interruption

| Risk observed in the original implementation | Behavior in this revision |
|---|---|
| Two app instances could begin the same slot. A normal shutdown could finish before the JPEG and row. | An advisory lock covers startup, restart cleanup and shutdown. Shutdown waits for scheduled work and camera closure within a shared 120-second wait budget. A timeout is logged. Check the latest photo after an interrupted shutdown. |
| Two full-size stills could overlap during encoding and saving. | One capture through file and index write at a time. A manual tap during that work gets HTTP 409. A scheduled attempt waits up to 10 seconds for this gate, then records a failure. Later image processing can still overlap. |
| A restart could spend time and memory building every missed slot before taking a photo. | The original UTC schedule remains anchored to start, resume or interval change. The scheduler looks up the last slot by index, takes at most the current due photo, then writes gaps in groups of up to 1,000 slots. It checks for another due photo between groups. |
| A switch during exposure could file the earlier frame under the new experiment. | A change of owner or running period sends the frame to the rig folder. The original slot records a stop. If a database lock blocks the final lookup, the existing fallback uses the owner read before exposure. Check the sidecar after such a lock. |
| Replacing a calibration during an exposure could associate its predecessor with the new validation session. | The calibration and matching validation are selected together before exposure. The next photo uses the new baseline. A validation lookup error flags the photo and leaves the session empty. Existing records stay unchanged. |
| A database wait or failing lens read could cost the frame. | JPEG settings are read before capture. UTC time is recorded when the frame returns, before database waits. This is a host clock reading. A failed subsequent lens read preserves the JPEG and sensor metadata, records a separate error and leaves the post-capture position empty. A calibration uses its photo's saved position and refuses a failed read. A hand-focused camera legitimately reports no position. |
| A write error could leave a partial file or report a new good photo. | The rig stages both files exclusively, syncs them, publishes the JSON before the JPEG and attempts to sync the day directory. A clock collision refuses to overwrite an existing name. The last good photo advances after the pair is saved. Camera transfer files use unique private names and failed writes are cleaned up. |
| An orphan sidecar could suppress a due photo. A modern manual still could fill an unlinked slot. | Recovery checks the pair, owner, UTC time and slot arithmetic before advancing the active schedule. A scheduled sidecar names its slot. Modern manual photos are excluded from the older time-based fallback. Unknown legacy records can still be ambiguous. |
| Archive discovery loaded a long list of paths and full database rows. | The restart scan checks up to 500 paths at a time, retaining filenames for a day. It yields between batches near the next exposure and after roughly 250 ms of scanning. It restarts on a database error. A single batch, the active schedule's initial sidecar scan and unlinked-slot reconciliation can still wait on slow storage. The newest gallery page reads day directories and stops scanning their contents once full. The hour index still walks all photo names. |

If a storage error prevents the rig from checking the slot due at startup, it retries during that slot to avoid taking a duplicate. If access remains blocked, the scheduler records an unverified slot as missed, logs a warning and proceeds with the next new exposure. Check the latest files and times before using those counts. A later archive scan can restore a photo row without changing a missed slot.

**Recovery limits.** Two renames and an SQLite commit cannot form one transaction. A hard exit can leave a hidden temporary file, an orphan JSON or a complete pair missing its database row. Preserve originals. Automatic row recovery applies to experiment photos. Rig-only photos can still appear in the gallery without a row. For an unindexed JPEG, start and end markers catch obvious truncation but cannot verify the pixels. Existing indexed files are not exhaustively audited. A power cut, media fault or a directory sync warning warrants checking the actual files and a verified backup. No automatic deletion of interrupted photo files was added.

## Reproduce offline

Use a disposable checkout, the test dependencies and the project's OpenCV build. Run from the repository root. The test fixtures use temporary storage and synthetic cameras. The benchmarks create and remove their own scratch directories. Use local storage with at least 2 GB free, space for 260,000 directory entries and hard-link support. Run one benchmark at a time.

```sh
export PYTHONPATH=src
python -m pytest -q -n 2 tests/test_captures.py tests/test_scheduler.py tests/test_camera_process.py \
    tests/test_tripwire.py tests/test_calibration_run.py tests/test_validation.py tests/web/test_calibration_routes.py tests/test_purge.py
python -m pytest -q -n 0 -m timing tests/test_scheduler.py
python experiments/capture_recovery.py --photos 43200
python experiments/capture_recovery.py --photos 129600
python experiments/capture_restart.py --slots 129600
```

For baseline comparisons, keep the same scripts and change `PYTHONPATH` to the original checkout's `src` at commit `2003078ecd71d1c41b6a7e2e42c204f95e1726f5`. The original scheduler requires Linux's boot clock. On macOS add `--simulate-boot-clock` to both restart benchmark commands for a comparable process-local monotonic clock. The revised service itself reports unknown uptime when no boot clock is available.

### Desktop evidence from 15 December 2026

macOS arm64, Python 3.11.15. Wall times exclude generating the archive and deleting the scratch folder. Peak memory is the process high-water mark including setup. Filesystem caches, competing work and the test host affect the values.

| Archive test, one run per version | Original | Revised |
|---|---:|---:|
| 43,200 pairs, reconciliation | 0.687 s | 0.142 s |
| 43,200 pairs, peak process memory | 98.1 MiB | 41.2 MiB |
| 129,600 pairs, reconciliation | 1.645 s | 0.527 s |
| 129,600 pairs, peak process memory | 216.2 MiB | 42.4 MiB |
| 129,600 pairs, newest 12 gallery records | 5.4 ms | 2.9 ms |
| 129,600 pairs, gallery hour index | 215 ms | 200 ms |

Each day uses hard links to one tiny JPEG, separate JSON files and one photo per minute. The final row was missing and recovered in both versions. This measures directory and database work. The sample does not simulate sustained large JPEG writes or card wear.

| 129,600 elapsed one-minute slots, five alternating runs per version, medians | Original | Revised |
|---|---:|---:|
| Scheduler start to entering the synthetic camera | 126.1 ms | 8.7 ms |
| Through completion and scheduler stop | 0.895 s | 0.931 s |
| Peak process memory | 543.4 MiB | 505.5 MiB |

Each restart saved one deterministic 9,152 × 6,944 synthetic image (12,079,458 JPEG bytes on this host), linked one photo and counted 129,599 missed slots. The smaller batches reached the camera sooner and took about 36 ms longer overall. This exercise used the clock option above and a local in-process synthetic camera. It excludes the web server, physical camera, camera worker and image analysis.

Regression tests include real process exits after each rename, a stalled camera subprocess, a post-exposure lens timeout, a partial transfer, a locked database, an inaccessible day directory, a repeated timestamp, damaged metadata, conflicting owners and interrupted recovery during stop, resume and purge. A controlled clock verifies the next exposure takes priority over an old archive. Local browser checks used 800 × 480, 1,024 × 600, 1,280 × 720 and 390 × 844 viewports with synthetic photos and simulated error responses.

## Before field rollout

1. On a spare Pi with a test dataset, confirm the real camera, configured resolution, sensor model, lens behavior, free space on the photo volume and available shared memory in `/dev/shm`. Confirm time synchronization and the actual boot ID. Keep production data and notifications disconnected.
2. Verify whether the installed Pi camera stack supplies metadata for the exact saved frame. The existing hardware path reads the array and metadata separately. The desktop tests cannot establish exposure-level correspondence.
3. At the intended interval, run through a light and dark cycle with the normal display, tray analysis, gallery and an export. Log free space, memory, process restarts, actual JPEG sizes, delay from `schedule.due_at` to `timestamp`, gap reasons and indexing latency. Check the original JPEG, sidecar, database row and export against one another.
4. On that bench, restart the service during a photo and verify each slot exactly once. Repeat with a copied large archive. Verify lock contention, storage warnings and recovery on disposable test storage. Check the journal for directory sync errors or shutdown timeouts. Desktop timings do not predict Pi throughput or power-loss durability.
5. Confirm the operator can read the failure, identify the chamber, find the newest photo, distinguish a missing row from a failed save, and verify an export before freeing space. See [archive checks](archive-performance.md) and [deployment notes](../deploy/README.md).
