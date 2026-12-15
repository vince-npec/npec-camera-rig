# Install, rehearse and roll back the chamber app

**Start with a laptop rehearsal.** This is a local engineering candidate based on
`2003078ecd71d1c41b6a7e2e42c204f95e1726f5`, schema **29**. No live chamber was changed.
The candidate adds a local alert journal and a process lock beside `rig.db`. It uses
the existing schema and service command. No extra production package, cloud account,
Mac, AI service or mail account is required.

The [daily guide](daily-use.md) is for operators. A rig manager handles installation.
[Existing field installation restrictions](../hardware/Installation.md) still apply.
In particular **leave d6-daylight alone**. It is also a manually maintained control
machine. The fleet tooling permits only its health check there. Start with a spare rig.

## 1 · Rehearse on a Mac or Linux laptop

Unzip `NPEC-rig-source.zip`, open Terminal in its `npec-camera-rig` directory and
confirm `ls` shows `pyproject.toml`, `uv.lock`, `tools` and `tests`. Use an installed
`uv` and Git. The first dependency install needs the package cache or approved internet
access. The browser and app then work locally.

```sh
uv sync --frozen --extra dev --python 3.11
uv pip install --python .venv/bin/python opencv-python-headless==5.1.0.95
.venv/bin/python tools/preflight.py --demo
.venv/bin/python tools/demo.py
```

Open [the practice screen](http://127.0.0.1:8765/overview) on the same laptop.
Look for **Practice** and **Team email · Off** under **Alerts & email**. The app binds
only to loopback. It clears inherited rig settings, stores the session under a temporary
directory and never contacts a camera or SMTP relay. Stop with **Control+C**. This
discards the practice session. Start one of the following from the same directory.

| Command after `.venv/bin/python` | What to try |
|---|---|
| `tools/demo.py --setup` | An idle rig with a replay of the calibration sheets. Open Setup → Calibration, then Focus and Square. Switch on Corner rings. |
| `tools/demo.py` | A running one-minute experiment. Inspect Capture, Tags and Info. Try Data → Export. |
| `tools/demo.py --interruption` | Two deliberately missed slots. Mark the incident seen and leave the app open for two more scheduled opportunities. Look for its closure under Recent alerts. |
| `tools/demo.py --shelf` | Synthetic 4056 × 3040 HQ camera, hand focus and two drawn black/grey trays. Check the separate shelf warning. No calibration is installed for this scene. |

The default table rehearsal combines reduced-size images taken at different times and
runs the calibration code on a test sheet image. Its distances, layout, light, clock and
coverage flags are practice examples. Never use its calibration, suggested layout or
values in an experiment. A lecture slide showing a specific tag width is not a measurement
of your printed sheets. A Mac can lack a Linux uptime or clock-sync marker. The app shows
that uncertainty.

Run `.venv/bin/python -m pytest -q -rs` on the laptop. For all video tests,
install `ffmpeg` and `ffprobe` on the test machine. Use the existing environment's
Python directly after installing OpenCV. A subsequent plain `uv run` or `uv sync` can
remove the separate OpenCV wheel. See [verification](verification.md) for heavier checks.

## 2 · Prepare the candidate without touching live data

The ZIP contains the full source and fixtures. **About** reports an unknown revision
when run without Git history. A Git checkout gives **About** and camera
events a precise revision. Use the incremental bundle if the official base commit is
already present. From a separate, clean test clone with that base, set `kit` to the
folder containing the delivered files. Check the supplied checksums from there first.
`sha256sum -c SHA256SUMS` on Linux or `shasum -a 256 -c SHA256SUMS` on a Mac should
succeed for the files in the kit. Do not mix bundle, patch and ZIP in one checkout.

```sh
kit=/path/to/Engineering
base=2003078ecd71d1c41b6a7e2e42c204f95e1726f5
git cat-file -e "$base^{commit}" &&
git bundle verify "$kit/NPEC-rig.bundle" &&
git fetch "$kit/NPEC-rig.bundle" HEAD &&
git switch --detach FETCH_HEAD &&
git log -1 --oneline &&
git status --short
```

The last command should be empty. Compare the revision with the release record. If you
prefer to review a patch, from **another clean clone at the exact base**, run
`git apply --check "$kit/NPEC-rig.patch"` and `git apply --index "$kit/NPEC-rig.patch"`.
Inspect `git diff --cached --stat`. A staged patch still reports the old HEAD until
committed locally. Never apply this patch blindly over a rig's own changes.

## 3 · Install on a new, approved bench Pi

**Already provisioned with the fleet tools?** Skip this section. The fleet
deployment creates the checkout, environment, paths and running service and selects a
published release. Use section 4 with the manager and check the actual installed
revision first. Do not apply a generic Arducam deployment to a shelf camera.
The following steps are for a new, empty, manually managed bench Pi.

The manager must prepare Raspberry Pi OS Lite Trixie with the correct camera
packages, plus Git, uv, rsync, sqlite3 and curl. Review the
[installation guide](../hardware/Installation.md) with the manager. Its private fleet
deployment can start a service. If that path was used, switch to section 4. The 64 MP Arducam requires the
approved Arducam driver stack. Do not apply those package holds, overlays or lens
settings to an IMX477 shelf camera. Check the actual sensor and lens with the manager.
This source kit does not contain OS images, firmware or drivers.

The included service assumes user `pi`, directory `/home/pi/npec_camera_rig` and a single
server on port 8000. On a manually managed spare matching this layout, place the
reviewed checkout there. Check `/usr/bin/python3` is 3.11 or newer. It must see the
tested `python3-picamera2`, `libcamera` and `python3-opencv` packages, including
`cv2.aruco.ArucoDetector`. Include `fonts-dejavu-core`, `ffmpeg` and a working time
service. Build as the service user, from the checkout.

```sh
cd /home/pi/npec_camera_rig
uv venv --system-site-packages --python /usr/bin/python3 .venv
uv sync --frozen --python /usr/bin/python3
.venv/bin/python -c 'import cv2, picamera2, libcamera; print(cv2.__version__)'
```

If data are on separate media, have the manager pin the intended filesystem by UUID
and configure a service dependency **before enabling startup**. The included unit
does not identify the drive. The schema guard permits a missing DB, so a missing
drive can expose an empty folder. For example, only if `/var/lib/npec-rig` is the
actual dedicated mount point, the following section can precede `[Service]` in the
drop-in below.

```ini
[Unit]
RequiresMountsFor=/var/lib/npec-rig
ConditionPathIsMountPoint=/var/lib/npec-rig
```

Adapt this for the actual mount point and every separate media drive. Omit the
mount-point condition for ordinary root filesystem subdirectories. Verify the source
and UUID with `findmnt -T /var/lib/npec-rig -o TARGET,SOURCE,UUID` after a cold start
on the spare. The mount-point test alone cannot identify a swapped drive.

Use these directory creation commands **only on a confirmed empty bench installation**
after mounting the intended storage. Never create an empty data tree to cover a missing
drive. For other units and paths preserve their local installation.

```sh
sudo install -d -o pi -g pi -m 0750 /var/lib/npec-rig
for folder in rig experiments calibration derived masks lens
do
  sudo install -d -o pi -g pi -m 0750 "/var/lib/npec-rig/$folder"
done
sudo mkdir -p /etc/systemd/system/npec-rig.service.d
sudoedit /etc/systemd/system/npec-rig.service.d/80-chamber-view.conf
```

Give each camera a stable, distinct hostname. For a table, the file can contain

```ini
[Service]
Environment="NPEC_RIG_PROFILE=table"
Environment="NPEC_RIG_VIEW=Training table"
```

For an upper shelf use `shelf` and a descriptive label such as `Upper shelf`.
The label identifies one field of view. There is no automatic separation of two
shelves in the same picture. A moved camera needs fresh checks. Profiles do not
change calibration, science settings, camera selection, tray types or database paths.
Without a profile, Overview reports **View unassigned**. Email stays off unless
[explicitly configured](monitoring.md).

Check the same environment in the shell. A systemd drop-in does not set variables in
your terminal. Pass the actual label and any custom data paths directly. Never source
an entire unit file as a shell script.

```sh
NPEC_RIG_PROFILE=table NPEC_RIG_VIEW="Training table" .venv/bin/python tools/preflight.py --rig --new
```

Resolve every **STOP** result. An **OK** confirms a software check only. Verify the
drive, clock, physical installation and the available capacity for the whole run.
On this new, manually managed test rig only, with no existing server or experiment,
`sudo deploy/install.sh` installs the unit, clock wait and schema guard and starts it.
For a managed rig use the manager's matching service, as described in
[service installation](../deploy/README.md). Fleet deployment follows published tags
and will not automatically select this local candidate.

## 4 · Upgrade one already provisioned spare

1. Confirm this is the intended **non-production** rig. Schedule a maintenance window
   between experiments. Confirm no open period, export, video, reprocessing, validation
   or download. A manual experiment is still an open experiment. Check all copies and
   the last scheduled photo with the operator.
2. As the service user, record `git rev-parse HEAD`, `git status --short` and
   `git branch --show-current`. Check the old revision is the recorded base and the
   checkout is clean. This candidate keeps `pyproject.toml` and `uv.lock` unchanged.
   If revisions, paths or interpreter differ, test on a matching clone before proceeding.
3. Review `systemctl cat npec-rig` privately for the user, actual paths, mount
   dependencies, environment and existing overrides. Never attach credentials to a
   ticket. Check `findmnt -T /var/lib/npec-rig` and each media destination. Check
   `timedatectl status`. Save the original unit, drop-ins and deployment inventory
   separately and privately.
4. Only with the rig manager's approval, stop the spare's service using
   `sudo systemctl stop npec-rig`. Wait for a clean stop. Check that no separate
   `uvicorn` process is running. Leave the existing `.venv` in place.
5. Make an offline backup to a **different verified drive** with enough room. Include
   the complete data tree, DB and journals, raw JPEG/JSON pairs, calibration, validation,
   masks, lens files, exports, stored settings and every external path. Preserve links,
   permissions and ownership. For an ordinary single tree, use an empty dated destination
   and check that a second checksum comparison reports no differences.

```sh
backup=/mnt/verified-backup/bench-before-upgrade
sudo rsync -aHAX /var/lib/npec-rig/ "$backup/"
sudo rsync -aHAXnci /var/lib/npec-rig/ "$backup/"
```

6. Rehearse opening the backup on an isolated copy. Verify a sample JPEG and its JSON.
   For a stopped standard DB, run
   `sqlite3 -readonly "$backup/rig.db" 'PRAGMA quick_check'` on the backup copy. It
   should print `ok`. Investigate any other result. Do not remove journals by hand.
7. With the spare still stopped, use the bundle commands in section 2 in the clean service
   checkout. Confirm the new revision. Preserve its system Python environment, camera
   tuning and every per-rig setting. If the service has no view assignment, add the view drop-in described in section 3.
   An environment variable set only in Terminal cannot change the service.
   Run the preflight with the actual service environment and **omit** `--new`. For
   a standard table layout, use

```sh
.venv/bin/python -c 'import cv2, picamera2, libcamera; print(cv2.__version__)' &&
NPEC_RIG_PROFILE=table NPEC_RIG_VIEW="Training table" .venv/bin/python tools/preflight.py --rig &&
sudo systemctl daemon-reload &&
sudo systemctl start npec-rig
```

The commands are chained so a failed preflight prevents startup. Review every NOTE. Do not add a second server,
`--reload`, or additional workers. The process lock protects a single database, not
two different databases pointed at the same camera. Do not unlink the lock file.

## 5 · Accept the installation before a real run

- Check `systemctl is-active npec-rig`, then `journalctl -u npec-rig -n 50 --no-pager`.
  Exit 78 means the [schema guard](../deploy/README.md) refused a newer database.
  Do not disable it. The guard checks compatibility, not experiment recovery.
- On the Pi, use `curl -fsS http://127.0.0.1:8000/api/health`. A brief 503 is
  expected during startup. Check `stale=false`, `demo=false`, `history_ok=true`, the actual profile, the rig name and the
  actual camera state `camera="ok"`. An HTTP success alone does not mean the camera is ready.
- On the approved chamber network, bookmark `http://RIG-ADDRESS:8000/overview`.
  Check the time, view, newest photo, visible IDs, focus and free space. Existing
  bookmarks at `/` still open Capture. Keep the service inside the trusted network.
  The original app has local control routes without user authentication.
- Test one clearly named disposable experiment on the spare. Watch at least two
  one-minute slots, verify JPEG and JSON, read Tags and Info, stop it, export data
  and photos, then [verify every part independently](verify-export.md). From a copy
  of the source on the receiving computer, run
  `.venv/bin/python deploy/verify_export.py "/path/to/one-export"` with the folder of original
  ZIPs. Record the photo pair count and part count. Keep the results for review.
- Before a scientific run, wait out the first hour after boot, repeat the physical
  checks in [daily use](daily-use.md), and commission each view separately. Compare
  both edges and centre under operating light. Never assume a shelf has validated areas.

## 6 · Roll back safely

Stop the test run and preserve **all** new observations and exports. Finish downloading
and verifying every part first. This candidate fixes the multipart folder name when
the export is made and includes a unique export ID. The earlier version recomputes
the name differently. Never resume a candidate download with the earlier software.
If needed, preserve all originals and make a fresh export after rollback.
The earlier version also lacks the latest purge safeguards. Stop the service
cleanly. Record the failure and current revision. On a clean checkout with the same
schema and unchanged dependencies, switch back to the exact recorded former revision.
Restore only the configuration changes made during this pilot. Keep the separate alert
journal and lock on disk. Older code ignores them.

```sh
sudo systemctl stop npec-rig
systemctl show npec-rig -p ActiveState -p MainPID
git status --short
```

Wait for `ActiveState=inactive` and `MainPID=0`. Verify no other rig server is
running. Stop if Git reports changes. Review the previous revision and storage
mounts again. Proceed one command at a time and stop at any error.

```sh
git switch --detach 2003078ecd71d1c41b6a7e2e42c204f95e1726f5
sudo systemctl daemon-reload
sudo systemctl start npec-rig
sudo systemctl status npec-rig --no-pager
curl -fsS http://127.0.0.1:8000/camera/health
```

Use that hash only when it was the actual former version. If the clean original
checkout tracked a branch, the manager can restore it at the recorded commit. Check **About**
for the loaded revision. Recheck the last experiment, photos, settings and
calibration. The previous base can silently use a synthetic camera when Picamera2
is unavailable. Verify no synthetic or replay override, a working camera and a
live, changing view of this particular chamber. A successful health HTTP response
does not establish this. Older code lacks these new alerts. Restore the independent supervision plan. If the schema guard stops startup,
keep both copies and obtain compatible code. A database restore is a separate recovery
decision. Never overwrite newer data to make a rollback appear to work.
