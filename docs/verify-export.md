# Check a downloaded experiment

**Keep the originals on the rig.** Run this check on the computer holding the
download. It uses standard Python 3.11 or newer. It reads the ZIPs in place,
without extracting files, writing to the archive, contacting the rig or sending mail.

1. In **Experiments**, stop the study and wait for processing to finish. In
   **Data → Export**, select **Data** and **Photos** together. Download part 00
   and every photo part of that one export. Leave other downloads in separate
   folders. Keep the original ZIP filenames. If the browser automatically unpacks
   downloads, save the original ZIPs first.
2. Open a terminal in the supplied `npec-camera-rig` source directory. Replace the
   quoted path below with the folder containing the unopened ZIPs. Keep the quotes.

```sh
python3 deploy/verify_export.py "/path/to/one-export"
```

3. Wait for the final result. Large downloads require a full read of all images.
   A successful check ends with **Checksums and file lists match** and counts
   for the parts and photo pairs. Compare both counts with **Data** and
   `README.txt`. A progress message alone means the check is unfinished.
4. Open the first and last photos and their JSON records. Confirm the experiment
   name, dates, view, expected IDs, gaps and flags against the run sheet. Check
   the exported rows and exclusions. Record where the copies are, who checked
   them and when. Keep an independent backup. See [daily handover](daily-use.md).

## If the check stops

| Message | What to do |
|---|---|
| Missing part, unexpected filename, mixed identity or duplicate | Check the download list. Use a fresh folder and original names. Do not mix exports, even from the same experiment. |
| ZIP, CRC or SHA-256 failure | Preserve the failed set. Download the affected part again from the same export into a separate folder. Retest a complete set. If that export has been replaced, start a new set. |
| Partial export or photos not yet read | Review the run and its processing status. A running snapshot can be useful. For handover, stop the study and export again after the last reading finishes. |
| Missing files, an unmatched record or incorrect count | Check `README.txt` in part 00. An original may already have been missing on the rig. Preserve the archive and ask the rig manager to [check recovery](recovering-photos.md). Repeating the download alone cannot restore a missing original. |
| Unsupported format or safety limit | Keep the files. Ask the manager for a separate review before using the data. |

A zero exit status means the checks below finished successfully. Any other status
or interruption leaves the set unverified. **The result never authorizes Purge.**

## What the check covers

- A single export name, matching internal folder, complete part range from
  `README.txt`, and required data files. The check stops on a running snapshot,
  a reported omission, outstanding readings or a study with no photos.
- A matching `MANIFEST-partNN.sha256` in each ZIP. Every payload must occur once
  in that part and have the listed SHA-256 digest. Reading each entry to the end
  also checks its ZIP CRC, including the manifest's CRC.
- Each `captures.csv` row in time order must match a pair of files. The check
  compares the experiment ID, UUID, folder, UTC capture time and JPEG boundary
  markers. It checks for referenced calibration and validation records.
- Both the original multipart names from base `2003078` and the candidate names
  with an export ID are supported as separate sets. Older records with incomplete
  identifiers or stale experiment state may need manual review. Finish downloading
  before changing software. A part downloaded after rollback can have a different
  internal folder. Never rename it to force a match.

The check cannot find a capture absent from both the app record and the download,
prove every scheduled opportunity was met, decode the images, evaluate readings or
certify scientific validity. Zero outstanding readings can include failed analyses.
Review the original run separately. The manifests travel with the files. They are
unsigned, so someone who changes files and recomputes checksums can evade the check.
Use only trusted exports and leave the folder unchanged while it is being checked.

For predictable resource use, the verifier handles one photo part at a time with
1 MiB payload reads. Limits are 10,000 parts, 32,768 entries and 128 GiB of expanded
data per part, 8 MiB per ZIP directory, 4 MiB each for the manifest, README,
experiment record and photo metadata, and 128 KiB per capture row. It checks
the rig's stored or deflated ZIP format and rejects encrypted entries and links.
