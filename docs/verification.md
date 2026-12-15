# Verify this candidate offline

Use a **separate laptop or development machine**. Leave production cameras, service
units, email files and real data disconnected. Use a fresh terminal without inherited
`NPEC_RIG_*` settings. All commands here run from the project root after
[installing the laptop rehearsal](field-release.md). Run each check separately.
Stop on a failure and keep its messages. The evidence alongside the delivery records
the actual host, source identifiers, test results and limitations.

The comparison source is `2003078ecd71d1c41b6a7e2e42c204f95e1726f5`. The project
targets Linux on a Pi. The test host was macOS 26.5.1 arm64, CPython 3.11.15,
SQLite 3.53.1, the committed `uv.lock`, OpenCV headless 5.1.0.95 and FFmpeg tools.
On the unchanged checkout, the default suite had 1,067 passes, 262 failures and
17 errors here. The dominant failures were Linux boot clock assumptions, missing
Linux font resources, a shared-memory path and video worker portability. These
are desktop reproducibility findings. They do not measure failure rates in a chamber.
The candidate reports unknown clock evidence where the host cannot supply it.

## 1 · Test the installed code

```sh
. .venv/bin/activate
python tools/preflight.py --demo
python -m pytest -q -rs -W error::pytest.PytestUnhandledThreadExceptionWarning
python -m pytest -q -rs -n 0 -m integration
python -m pytest -q -rs -n 0 -m timing
```

Read all three summaries. The default tier omits integration and timing. Run the
timing case on an otherwise quiet host. The fixture tier includes six reference crop
checks and two full-frame tray tests. Neither uses a physical sensor. The fault tests
include process death after each file rename, a stalled camera worker, clock collisions,
a transient storage error, a blocked DB, wrong-owner recovery, damaged sidecars,
ambiguous layouts, interrupted exports, restored originals, changes during purge and
a stale observer. A background thread exception should fail the run.

For a slower single-process pass, add `-n 0` to the default command. If the software
is from a ZIP, **About** should report unknown Git details. Use the bundle for
a precise commit record. To confirm the loaded code and identify the replay snapshot,
run

```sh
python -c 'import npec_rig; print(npec_rig.__file__)'
python -c 'from tools.soak import source_id; print(source_id())'
```

The replay hash includes relative paths and SHA-256 file digests under `src/npec_rig`
and `tools`, excluding `__pycache__`. It covers the app, templates, static assets and
replay tools. It excludes dependencies, tests, experiment scripts and documentation.
Adding stray files inside the two hashed trees changes it. Use the Git tree and
delivery checksums for the entire source.

## 2 · Rehearse alerts without a relay

```sh
python -m npec_rig.alert_mail --preview
python experiments/alert_replay.py
python experiments/mail_rehearsal.py
```

The replay advances simulated UTC in ten-second steps. Its 15 quiet rig-days
include idle and manual modes, darkness, a single delayed slot, a camera restart,
a transient free-space dip and a pessimistic forecast. The required result is zero
attempts. It then varies the observation phase across ten offsets, one-minute and
six-minute schedules, and three lost-slot indicators. Each sustained case requires
one opening and one recovery. Delay is measured from the first bad opportunity to
a simulated acceptance. Polling, scheduler or disk stalls and SMTP transit on a
real rig can add time. The simulated results do not estimate the field false alarm rate.

Other scenarios include alternating losses, repeated interruptions, restarts,
coincident storage and capture events, retry exhaustion, a lost SMTP reply and a
recovered schedule before retry. The tests compare the number and order of events.
See [rules and limitations](monitoring.md).

The final command needs the `openssl` executable. It creates a temporary certificate
and connects the actual Python SMTP clients to a private socket pair in the same
process. Eleven cases exercise both TLS modes, host mismatch, a relay lacking
STARTTLS, temporary refusal, rejected recipient and loss of the reply after DATA.
There is no TCP listener or external mailbox. A local pass cannot verify the
site's DNS, certificates, authentication or inbox. Never use `--send-test` in CI.

## 3 · Test the operator screens

With an approved installed Chrome and a disposable test virtual environment, add
Playwright only to the laptop environment. This is optional and may need a package
cache or internet access during installation.

```sh
uv pip install --python .venv/bin/python playwright==1.66.0
python tools/check_dashboard.py --channel chrome --screens ../dashboard-checks
python tools/check_randomize.py --channel chrome
```

The dashboard test serves two temporary setups on loopback. It checks Overview,
alerts, photo origin, stale values, reconnection, settings, navigation and the
Experiments page across 1600 × 1000, 1024 × 600, 800 × 480 and 390 × 844. Inspect
the saved screenshots as well. The schematic test includes overlapping positions
and a missing place. These checks do not replace a real touchscreen trial. On
small desktop widths, a long experiment table may still need horizontal scrolling.

## 4 · Let the actual scheduler run

Reserve at least 12 GiB free on the temporary filesystem and use AC power. Do not
allow sleep. Each command creates its own scratch database, images, settings and
loopback server. The child uses a test camera and email off. The tools check initial
health, stop on resource limits and remove the private archive at the end. Use a
fresh output name for every soak. The first pair takes just over one minute each.

```sh
python tools/soak.py --minutes 1 --output ../pilot.json
python experiments/chamber_load.py --profile table --minutes 1
python tools/soak.py --minutes 60 --output ../replay.json
python experiments/edit_replay.py --minutes 30 --output ../edit-run.json
python experiments/soak_memory.py ../replay.json ../edit-run.json
python experiments/chamber_load.py --profile table --minutes 10
python experiments/chamber_load.py --profile shelf --minutes 10
```

- **Elapsed replay.** One real minute between slots, using reduced repository
  photos. A local client reads two status endpoints every ten seconds, thumbnails
  on change and a gallery page every sixth check. It samples process resident
  memory via `ps` and records first and last five-minute medians. A short run has
  overlapping windows. Compare five-minute buckets from `soak_memory.py` at
  40–55 seconds into each minute, before the next capture, alongside all samples.
  This helps distinguish periodic allocations from longer trends. Background work
  can still be active. A sampled peak may miss short allocations. The initial
  two practice captures are manual. Expect exactly `minutes + 2` physical pairs
  in this version. Check for phase `complete`, unchanged source, exactly one linked
  save per slot, successful decode, matching sidecars, clean SQLite integrity,
  zero app or poll errors and no temporary files. Some local coverage or clock
  notices are normal in practice.
- **Edits during capture.** Uses the same isolated scheduler. About five seconds
  before each slot it saves an experiment note and attempts a conflicting edit with
  the earlier version. Alternate edits include the unchanged interval. The test
  requires every authorized edit to persist, every stale edit to receive 409 and
  the original schedule to remain intact. Existing API clients that omit the edit
  token still work but cannot detect concurrent edits.
- **Full dimensions.** The default 15 local clients request status in concurrent
  bursts every ten seconds, including around the due time. They exercise one rig.
  These are not 15 cameras. The harness also reads thumbnails and samples RSS at
  roughly half-second intervals. Table frames are 9152 × 6944 drawings with
  twelve blue trays, each with a 4×5 grid. Check 12 IDs and 240 cell records per
  frame. A cell record does not imply a plant. Shelf frames are 4056 × 3040 with
  two dark trays. Check IDs 226 and 250 as tag-only, no measured areas and no
  cells. Both use a known synthetic scale for the drawings. Neither represents
  optics, actual JPEG compression load, metrological uncertainty or Pi throughput.

## 5 · Test archive growth, restart and handover

Use local scratch storage with room for at least 260,000 directory entries and
hard links. The large runs create many rows or files. Keep Python assertions
enabled. The following run sequentially.

```sh
PYTHONPATH=src python experiments/archive_decisions.py
PYTHONPATH=src python experiments/archive_growth.py --photos 300 --purge-photos 200
PYTHONPATH=src python experiments/archive_growth.py --photos 47457 --purge-photos 10000
PYTHONPATH=src python experiments/monitor_growth.py --photos 47457
PYTHONPATH=src python experiments/randomize_latest.py
PYTHONPATH=src python experiments/capture_recovery.py --photos 129600
PYTHONPATH=src python experiments/capture_restart.py --slots 129600
PYTHONPATH=src python experiments/export_roundtrip.py
```

For the unmodified base, use [paired archive instructions](archive-performance.md)
and [restart instructions](capture-reliability.md). The 64,980 comparisons are
cumulative snapshots of 360 observations. Agreement with the previous exclusion
rules cannot validate plant biology. The ready-export status test uses synthetic
manifest rows. The last command separately creates twelve full-size random noise
frames, bypasses the asynchronous reader with an explicit uncalibrated state,
uses the real export builder and part streams, and runs the standalone ZIP checker.
Expect exit 0 for the complete set and exit 1 for an intentionally missing part.
These incompressible frames stress I/O. They are unsuitable for storage forecasts.

Before field use, complete the [spare Pi acceptance checks](field-release.md)
and [camera-specific checks](capture-reliability.md) at the actual resolution,
cadence, mount, light cycle and network conditions. Preserve every original.
