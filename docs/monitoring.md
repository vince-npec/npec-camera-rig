# Chamber alerts and optional email

**Look at Overview → Alerts & email first.** The Pi checks itself even when no
browser is open. The screen reports the latest observation time, scheduled evidence,
available space, open checks and recent closures. Email is off by default. It targets
one team mailbox for confirmed interruptions in a scheduled run.

## What calls for action

| Evidence | What the operator sees | Email when enabled |
|---|---|---|
| Idle rig, manual-only run, practice camera or a newly started app | The current mode, any local issues and the latest check time | None while idle, manual or practising. The first 90 seconds after service start are quiet. |
| One missed opportunity, unconfirmed record or incomplete JPEG/JSON pair | Check the latest files, times and camera in Capture and Experiments | None for a single isolated loss. |
| An ongoing scheduled interruption | Urgent on the screen. A manual shot cannot restore scheduled evidence. | One opening once the latest settled slot is bad and two consecutive slots or three of the last six are bad. Two confirmed scheduled shots reset that count. |
| First good scheduled slot after an interruption | Checking capture recovery | Wait. A relapse belongs to the same incident. |
| Two consecutive good scheduled slots | The event moves to Recent alerts | One recovery if the relay accepted the opening and the same schedule is still active. |
| Very low storage on the database or photo volumes | Urgent at 3 decimal GB or less during a scheduled run | One opening after at least 60 seconds of low observations. Recovery requires more than 5 GB for 120 seconds. |
| At most 5 GB or an estimate of 5 days or less | Plan and verify an export. Also check About. | Screen only unless the 3 GB floor persists. |
| Camera restart, incomplete analysis, repeated ID, missing ID evidence, tag without an outline, coverage or focus warning, manual check result | Specific check and action. Recheck originals and setup. | Screen only. If scheduled saving also stalls, the capture rule applies. |
| No connection, stale server or browser timeout | Current values disappear and the display retries | No self-diagnosis of power loss. An independent watcher must check reachability. |

These are pilot operating choices. Review them against each experiment's acceptable
loss and staffing. They are separate from the scientific validation bands. A first
unconfirmed slot at a six-minute cadence may be followed by nearly seven minutes
before the next opportunity and confirmation grace have passed. A trial that cannot
tolerate that delay needs closer supervision.

### How the rules avoid noise

- The observer runs approximately every 10 seconds, independently of screen polls.
  It examines the newest 12 due slots of the current UTC schedule. One slot is one
  opportunity however many people are viewing it. Explicitly recorded misses count
  immediately. A row absent for less than 45 seconds is **In progress**. A later
  absent row means unconfirmed. Adoption can still recover a late file.
- A quick check compares the JPEG start and end markers with the JSON purpose and
  recorded time, plus ownership and schedule metadata where present. It does not
  decode each image on every poll. It cannot certify image quality, completeness of
  every JPEG block or the absence of unseen files. Inspect originals when in doubt.
- A stop, resume or interval change establishes a new scope. An old interruption
  ends without a false recovery. A clock reversal with inconsistent evidence holds
  the schedule incident. Compare the Pi time with a trusted clock and inspect NTP.
- An unresolved condition has no automatic reminder. Two confirmed scheduled shots
  retire the earlier losses. If the same urgent condition returns within 15 minutes
  of an emailed incident clearing, the Pi sends the new opening normally. This time,
  after regular recovery criteria are met, **Checking stability** stays on screen as
  a local check for 15 minutes. A relapse marks the incident urgent again and resets
  that timer. The all-clear waits for stability. This limits repeated email without
  delaying the first or second opening. Another condition or new schedule can still
  trigger its own message. Simultaneously eligible changes share one message per rig.
  There is no cross-rig grouping or absolute mail-volume cap on the Pi.
- **Mark seen** records a local timestamp. The alert stays visible and email rules
  remain in force. Escalation from a local check to an urgent event clears the old
  acknowledgement. Stopping an experiment solely to silence warnings loses evidence
  of the running schedule.
- Missing ID comparisons need four successive completed readings under the same
  calibration. The ID must be unambiguous in the older two and absent in the newer
  two. A repeated ID is reported separately. Known light changes, darkness,
  visits and unchecked automatic exposure suppress that comparison. It is not a
  plant inventory. There is no independent lamp schedule. A dark image can arrive
  on time, and an expected image that fails to arrive at night still matters.
- The storage rate uses file sizes under the data and photo directories modified in
  the previous 24 hours, excluding the main database and its WAL and shared-memory
  files. It is a proxy for recent writes. Exports, deletions and changes in light can
  distort the estimate. The observer rechecks free bytes each cycle and refreshes the
  expensive estimate separately about every ten minutes. Overview withholds optimistic
  first-day projections and shows the tightest drive without a combined projection on
  split volumes. Check each mount and monitor inodes separately.

## Configure one team address

Do this as the rig manager, with permission, between runs. Keep names and passwords
out of the browser, repository and shell command history. The supplied example is
disabled and uses a reserved example domain. Ask the site's mail administrator for
the approved relay, port, TLS method, sender, team alias and, if required, credentials.
The rig must have correct time and trusted CA certificates. Use **one** address per
field. The team can manage membership behind its alias.

1. From the service checkout, preview a fictional message without connecting anywhere.

```sh
.venv/bin/python -m npec_rig.alert_mail --preview
```

2. Use a new private file. The examples below assume the service user is `pi`. Preserve
   any existing file. Do not copy the example over a working configuration.

```sh
sudo mkdir -p /etc/npec-rig
if sudo test -e /etc/npec-rig/alerts.toml || sudo test -L /etc/npec-rig/alerts.toml
then
  echo "STOP. A configuration already exists. Ask the manager to review it privately."
else
  sudo install -m 0600 -o pi -g pi deploy/alerts.example.toml /etc/npec-rig/alerts.toml
  sudo -u pi nano /etc/npec-rig/alerts.toml
fi
```

If the command prints STOP, do not overwrite or follow an existing file or link.

Use `security = "starttls"` for mandatory STARTTLS or `security = "tls"` for TLS from
connection start. There is no plaintext setting. Set both `username` and `password`
or leave both absent for an approved unauthenticated relay. Enable the private copy
with `enabled = true` when ready to check it. Do not add a recipient list.

3. Check permissions and fields **offline**, as the same service user.

```sh
.venv/bin/python -m npec_rig.alert_mail --check --file /etc/npec-rig/alerts.toml
```

This does not test DNS, credentials, TLS negotiation, spam filtering or receipt.
The file must be regular, unsymlinked, at most 16 KiB, owned by root or the service
user, readable by that user and private from group and others. Keep the parent
directory protected. Never put passwords in the unit environment.

4. **Only after the team authorizes a real message**, run the following command
   once. This command sends immediately, even when the service is stopped.

```sh
.venv/bin/python -m npec_rig.alert_mail --send-test --file /etc/npec-rig/alerts.toml
```

Confirm the team received **TEST ONLY** and can identify the correct rig. A relay
acceptance does not establish mailbox delivery. There was no live delivery in the
offline verification of this candidate.

5. To let the app use the file, add the following to a dedicated
   `/etc/systemd/system/npec-rig.service.d/81-team-email.conf` drop-in. Leave every
   existing setting in place.

```ini
[Service]
Environment="NPEC_RIG_EMAIL_FILE=/etc/npec-rig/alerts.toml"
```

While the approved spare is idle, reload systemd and restart the service. Check
**Alerts & email → Team email → Enabled**. A practice camera always displays **Off**.
The app reads the file each check and again before each attempt. A valid
`enabled = false` stops future attempts without a restart once the path is configured.
A missing or invalid configured file shows **Check setup**. Prefer an atomic
replacement of the private file and confirm the screen changes. A message already
submitted cannot be recalled.

## Delivery failures and local records

| Last relay result | What to do |
|---|---|
| Accepted | The relay accepted a message. Confirm actual receipt during commissioning. |
| Retry pending | Check network and relay. Temporary failures retry after approximately 1, 5 and 15 minutes, plus 0–10 seconds spread and a check interval. At most four attempts for a given opening or recovery. |
| Delivery failed | Inspect the local configuration privately and ask the mail administrator. Permanent refusals, TLS verification failures and exhausted retries stop. Do not rely on email until tested. |
| Unconfirmed | A connection or process was lost with an ambiguous submission. Check the mailbox and relay log. The Pi will not automatically repeat that message. |

A detached sender performs SMTP with an eight-second socket timeout. DNS and a series
of operations can take longer. The camera scheduler does not wait on email. A recovery
during a mail outage cancels an unaccepted opening. A recovery is never queued for
an opening with unknown acceptance. An old recovery expires after 30 minutes or
when the same issue reopens. Switching team recipients is best done between runs.
There is no automatic forwarding of an already accepted alert.

The journal `rig.db.alerts.json` resides beside the configured database. It holds
current incidents, pending closures, delivery state and up to 50 closed observations.
The display lists the most recent ten. It contains local identifiers, times and
actions. Protect it like the experiment archive. Only changes are written, via a
private temporary file, fsync and rename. A durable reservation precedes each
submission. A restart during an attempt marks it unconfirmed. This conservative policy
can miss a message if the crash preceded the first byte on the wire.

If the journal cannot be persisted, the screen still shows current evidence when
available. Email waits to avoid a storm. A completely full or failed volume can
therefore prevent notification. If the file is corrupt, preserve it for the manager,
restore a known good copy with the service stopped and verify current incidents.
Do not routinely delete it to rearm delivery. An unwritable DB, hung storage,
lost Pi, broken clock, failed network or stopped app needs independent supervision.

## Read-only status contract for a separate watcher

Use `GET /api/health` on the trusted chamber network. No authentication is added to
the existing app. Isolate the service from untrusted clients. A reverse proxy or
firewall can restrict an off-board watcher to this path only. Never expose the full
control interface publicly. Responses use `Cache-Control: no-store`. Treat non-200,
`stale=true`, timestamps unchanged for 35 seconds or longer and network errors as
unknown. Repeated timestamps within a ten-second check cycle are normal. Do not declare
power loss solely from a timeout. Observe the watcher itself from a different failure
domain. Its role is loss of contact, not a second copy of the Pi's capture notices.

A successful version 1 response has these fields. Times use UTC ISO 8601. Ignore
additional keys for forward compatibility.

| Key | Meaning |
|---|---|
| `version`, `rig`, `profile`, `demo` | Integer 1, hostname, table/shelf/unspecified and practice status. Match a registered hostname independently of its profile. |
| `checked_at`, `stale` | Time at the start of the checks and freshness flag. HTTP 503 during warm-up, an observation failure, a blocked observer lock or when at least 35 seconds old. An unreadable or unwritable journal may still give HTTP 200 with history_ok false and email blocked. A 503 may contain only these fields plus version and rig. |
| `camera`, `model_set` | opening, ok, restarting, no_camera or failed_to_reopen. Model registration is separate from application of any correction. |
| `mode`, `interval_s`, `next_due_at` | idle, manual or scheduled. Interval and next time can be null. |
| `last_saved_at`, `last_scheduled_at` | Quick confirmation of the newest capture in the current running period, and most recent confirmed linked opportunity in the current schedule. Unknown values are null. A manual photo is excluded from the scheduled field. |
| `recent_slots`, `missed_slots`, `pending_slots` | Up to twelve due slots, explicit misses and overdue or incomplete confirmations. A slot inside grace does not increase pending. The difference is not necessarily the saved count. |
| `tray_ids_seen` | Count of unambiguous IDs from the latest photo's tray result, including tag-only sightings. Null while its result is pending or unavailable. |
| `disk` | Level ok/yellow/red, `free_bytes`, nullable `days_left`, `split_volumes` and optional `building_rate`. |
| `alerts` | Array of code, severity (check or critical), since, title and action. Do not use prose as an incident key. |
| `email`, `mail_problem`, `history_ok` | off/enabled/error, last known relay failure or uncertainty and journal health. |

The probe excludes researcher and experiment names, tray number lists, image paths,
private view labels, notes, addresses and credentials. `/api/overview` supplies more
detail for the local screen. Do not send it to an external analysis service. No model
decides whether an email is sent. A separate local tool may explain the restricted
status feed, with no access to the sender, controls or raw photos.
