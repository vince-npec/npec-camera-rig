# Running the rig as a service

For the isolated engineering candidate, use [the installation, upgrade and rollback
guide](../docs/field-release.md) on an approved spare. The published deployment
workflow below describes the existing fleet. Preserve each unit's camera settings
and data paths. See [optional team email](../docs/monitoring.md).

`npec-rig.service` starts the web console at boot and restarts it whenever it exits, so a
running experiment carries on after a reboot or a crash (#62). The experiment's state is in
`rig.db`, and the scheduler takes the next scheduled photo from the experiment's start time.

After a reboot the camera starts cold, and a cold start is measured to shift readings
(`docs/metrology-log.md`). Every photo in the first 60 minutes after the Pi starts is flagged as
taken in the cold-start window, so those photos say they are not covered by the validation bands.

The service runs whatever is checked out in `/home/pi/npec_camera_rig`. Keep that checkout on
`main` with no local changes: after a crash or a reboot, the code there is the code that runs.

## Install

Between experiments only, never during one. First check:

1. No experiment is running (Experiments page).
2. No server started by hand is running: `ps -eo pid,args | grep [u]vicorn` shows nothing. If one
   is, stop it with SIGTERM and wait until its PID is gone (CLAUDE.md). Two servers cannot share
   port 8000 or the camera.

Then:

```bash
sudo deploy/install.sh
```

It installs `schema_guard.py` (to `/usr/local/lib/npec-rig/`, outside the checkout, #347),
`npec-rig.service` and `time-wait-limit.conf`, enables them, and starts the service
if it is not running. Run it again after any of these files changes. A running service is not
restarted, so an experiment is not interrupted; the script says when a restart is needed.
It warns when `ffmpeg` is missing (time lapse videos need it, #64); it does not install packages.
On a rig set up with Ansible, run `make packages HOST=<rig>` in `~/ansible-npec` to install it.
Rigs set up with Ansible (`txoof/ansible-npec`) do not run this script. Ansible installs its own
copy of `npec-rig.service`, kept in step with the one here (its header names the commit it was last
synced with), and the same `time-wait-limit.conf`, and enables both. It writes per-rig environment
variables into that copy rather than a drop-in. It also installs the same `schema_guard.py`, kept in
`roles/npec_rig/files/`. When any of these files changes here, the copy in ansible-npec must be
updated by hand (ansible-npec#3 would switch Ansible to this script).

Settings that differ per rig, such as environment variables, go in a drop-in in
`/etc/systemd/system/npec-rig.service.d/`, which the script never changes.

At boot the app waits for the clock to have the network time, for at most 120 s
(`time-wait-limit.conf`). After a power cut the Pi's clock can be wrong until then, and the app
uses it to tell which scheduled photos were missed while it was down. With no network the app
starts after the 120 s on the clock it has, and `systemctl --failed` lists
`systemd-time-wait-sync.service`.

## Check

```bash
systemctl status npec-rig            # active (running)
journalctl -u npec-rig -n 50         # the app's output
```

## The app stops: rig.db is newer than the code

**What you see.** `systemctl status npec-rig` says failed with `status=78/CONFIG`, and
`journalctl -u npec-rig -n 20 --no-pager` shows "npec-rig not started: rig.db ... is at schema
version N, and this code ... knows up to M" with N larger than M.

**Why.** The checked-out code is older than the database: a newer version migrated `rig.db` and
nothing migrates downwards (`docs/database.md`, *Upgrading*). The service runs `schema_guard.py`
first, which stops after one try instead of restarting every 5 s. The guard only reads
`rig.db`, so nothing is lost.

**Putting it right.** Put code at least as new as the database back. That is the branch or commit
the rig ran before the older one went on (`git -C ~/npec_camera_rig reflog -5` lists them), or
`main`.

```bash
# from the controller, with Ansible
make update-app HOST=<rig> ARGS="-e npec_rig_version=<branch or commit>"
# or on the rig
git -C ~/npec_camera_rig checkout <branch or commit>
sudo systemctl restart npec-rig      # works on a failed service
```

**Check.** `systemctl is-active npec-rig` says `active`, `curl -s localhost:8000/camera/health`
answers, and the live view shows a snapshot.

Never delete, move or empty `rig.db` to get past this: it is the rig's whole record
(`docs/database.md`, *Emergency recovery*).

## Stop or restart

```bash
sudo systemctl restart npec-rig      # SIGTERM, the camera is closed cleanly
sudo systemctl stop npec-rig         # stays stopped until started or the next boot
```

## Trying a branch on a rig that runs the service

The service restarts the app 5 s after it exits, so do not stop the app by its PID to run a
branch server: the service would start the main checkout again and the two would fight over port
8000 and the camera. Stop the service instead, run the branch server, then start the service
again when done:

```bash
sudo systemctl stop npec-rig
# run the branch server (CLAUDE.md, Restarting the port 8000 server), try it, stop it with SIGTERM
sudo systemctl start npec-rig
```

A service that cannot start (port taken, an import error) is tried again every 5 s with no limit.
That keeps an experiment going through short faults. Telling someone that it keeps failing is a
later slice of #62.

## Test bench

`test-bench-replay.conf` is a drop-in for the test bench Pi only (#279). Instructions are in the
file.
