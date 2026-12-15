"""Read-only check of one stopped NPEC Data + Photos download. Python 3.11+, no app imports."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
import stat
import sys
import zipfile
from contextlib import contextmanager
from datetime import datetime, timedelta

# Bounds on one part at a time. Even a large captures.csv is compared one row at a
# time against the JPEG/JSON pairs in the order written by the rig.
CHUNK = 1024 * 1024
METADATA_LIMIT = 4 * CHUNK
DIRECTORY_LIMIT = 8 * CHUNK
ROW_LIMIT = 128 * 1024
MAX_PARTS = 10_000
MAX_ENTRIES = 32_768
MAX_EXPANDED = 128 * 1024 ** 3
DATA = {"README.txt", "experiment.json", "captures.csv", "tray-readings.csv",
        "cell-readings.csv", "time-in-table-location.csv", "datapackage.json"}


class CheckFailed(Exception):
    """Fixed messages only. Do not copy private paths, archive text or parser errors."""


class Arguments(argparse.ArgumentParser):
    def error(self, message):
        # A pasted path with spaces can become several arguments. Do not echo it.
        super().error("Give one download directory. Put quotes around paths containing spaces.")


def require(condition, reason):
    if not condition:
        raise CheckFailed(reason)


def parts(folder):
    files = {}
    identity = None
    with os.scandir(folder) as listing:
        for entry in listing:
            if not entry.name.lower().endswith(".zip"):
                continue
            require(entry.is_file(follow_symlinks=False), "Use regular ZIP files only, without links.")
            match = re.fullmatch(r"([a-z0-9_-]+_export_[0-9]{8}T[0-9]{6}(?:_[0-9]+)?)_part([0-9]{2,4})\.zip",
                                 entry.name)
            require(match, "Unexpected ZIP filename. Use original downloads from just one export.")
            top, label = match.groups()
            require(identity in (None, top), "Mixed export identity. Keep a single set of parts together.")
            identity = top
            n = int(label)
            require(label == f"{n:02d}" and n not in files, "Duplicate or invalid part number.")
            files[n] = Path(entry.path)
    require(0 in files, "Missing part 00. Include the data ZIP.")
    return identity, files


class BoundedReader(io.BufferedReader):
    # ZipFile reads the entire central directory during construction, before we
    # can inspect member counts. Bound that read too, including a ZIP64 size.
    def read(self, size=-1):
        require(size <= DIRECTORY_LIMIT, "ZIP directory exceeds the safety limit.")
        data = super().read(size if size >= 0 else DIRECTORY_LIMIT + 1)
        require(len(data) <= DIRECTORY_LIMIT, "ZIP directory exceeds the safety limit.")
        return data


def metadata(z, info):
    require(info.file_size <= METADATA_LIMIT, "Metadata exceeds the safety limit.")
    with z.open(info) as member:
        data = member.read(METADATA_LIMIT + 1)
    require(len(data) == info.file_size, "Incomplete ZIP metadata.")
    return data


@contextmanager
def archive(path, top, number):
    try:
        with BoundedReader(io.FileIO(path, "r")) as source, zipfile.ZipFile(source) as z:
            require(len(z.infolist()) <= MAX_ENTRIES and sum(i.file_size for i in z.infolist()) <= MAX_EXPANDED,
                    "ZIP contents exceed the safety limit.")
            members = {}
            for info in z.infolist():
                require(info.filename == info.orig_filename and len(info.filename) <= 512
                        and re.fullmatch(r"[a-zA-Z0-9._/-]+", info.filename)
                        and not {"", ".", ".."}.intersection(info.filename.split("/"))
                        and stat.S_IFMT(info.external_attr >> 16) in (0, stat.S_IFREG),
                        "Unsafe or unsupported ZIP member.")
                require(info.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                        and not info.flag_bits & 1, "Unsupported or encrypted ZIP member.")
                root, _, name = info.filename.partition("/")
                require(root == top and name, "ZIP folder disagrees with export identity.")
                require(name not in members, "Duplicate ZIP member.")
                members[name] = info
            manifest = f"MANIFEST-part{number:02d}.sha256"
            require(manifest in members, "Missing or misnumbered manifest.")
            sums = {}
            lines = metadata(z, members.pop(manifest)).decode("utf-8").splitlines()
            for line in lines:
                match = re.fullmatch(r"([a-f0-9]{64})  (.{1,512})", line)
                require(match, "Malformed manifest entry.")
                digest, name = match.groups()
                require(name not in sums, "Duplicate manifest entry.")
                sums[name] = digest
            require(members.keys() == sums.keys(), "Manifest does not match the ZIP contents.")
            del lines
            yield z, members, sums
    except CheckFailed as exc:
        # The part 00 index stays open during the photo checks. Avoid labelling
        # failures from nested photo parts as errors in the index.
        if number == 0:
            raise
        raise CheckFailed(f"Part {number:02d}. {exc}") from None
    except Exception:
        # zipfile, zlib, JSON, CSV and filesystem exceptions can all contain names.
        raise CheckFailed(f"Part {number:02d}. Unreadable ZIP, CRC failure or invalid record.") from None


def payload(z, info, expected, *, keep=False):
    """Read to EOF so zipfile checks the CRC. Retain only bounded records."""
    if keep:
        data = metadata(z, info)
        require(hashlib.sha256(data).hexdigest() == expected, "SHA-256 mismatch.")
        return data
    digest = hashlib.sha256()
    size = 0
    start = end = b""
    with z.open(info) as member:
        while chunk := member.read(CHUNK):
            digest.update(chunk)
            if not size:
                start = chunk[:2]
            end = (end + chunk[-2:])[-2:]
            size += len(chunk)
    require(size == info.file_size, "Truncated ZIP payload.")
    require(digest.hexdigest() == expected, "SHA-256 mismatch.")
    if info.filename.endswith(".jpg"):
        require(size > 4 and start == b"\xff\xd8" and end == b"\xff\xd9", "Invalid JPEG boundary markers.")


def report(text, experiment, top):
    require(not text.startswith("PARTIAL EXPORT") and experiment["state"] == "stopped",
            "Partial export. Stop the study and export again for a final handover.")
    require("Records that were not found on the rig when exporting:" not in text,
            "Missing files reported by the rig. Inspect README.txt before proceeding.")
    prefix = top.rpartition("_export_")[0]
    folder = experiment["folder"]
    require(type(experiment["id"]) is int and experiment["id"] > 0
            and re.findall(r"^Experiment ID: (.+)$", text, re.M) == [experiment["uuid"]]
            and folder and (prefix == folder or prefix.endswith("_" + folder)),
            "Experiment identity does not match README.txt and the export folder.")
    counts = re.findall(r"^Photos: ([0-9]+)$", text, re.M)
    unread = re.findall(r"^Photos not yet read: ([0-9]+)$", text, re.M)
    parts = re.findall(r"^This export comes in ([0-9]+) zip files, part00 to part([0-9]+)\.", text, re.M)
    require(len(counts) == len(unread) == len(parts) == 1, "Missing or ambiguous README.txt counts.")
    require(unread == ["0"], "Photos not yet read. Review Capture and re-export after processing.")
    total, last = parts[0]
    require(1 <= int(total) <= MAX_PARTS and last == f"{int(total) - 1:02d}", "Invalid README.txt part range.")
    require(int(counts[0]) > 0, "No photos reported. Review the study before handover.")
    require(int(total) > 1, "Choose Data and Photos together for a complete handover.")
    return int(total), int(counts[0])


def capture_rows(stream, experiment, members):
    # The rig writes one physical line per capture. JSON embedded in a CSV
    # field has escaped newlines. Refuse ambiguous formats or giant records.
    header = None
    previous = ""
    while data := stream.readline(ROW_LIMIT + 1):
        require(len(data) <= ROW_LIMIT, "A captures.csv row exceeds the safety limit.")
        values = next(csv.reader([data.decode("utf-8")], strict=True))
        if header is None:
            header = values
            require(len(set(header)) == len(header), "Repeated captures.csv column.")
            continue
        require(len(values) == len(header), "Incomplete captures.csv row.")
        row = dict(zip(header, values))
        taken = datetime.fromisoformat(row["taken_at"])
        name = row["file"]
        require(row["purpose"] == "capture" and row["experiment_id"] == str(experiment["id"])
                and name == taken.strftime("stills/%Y-%m-%d/%H%M%S_%f.jpg") and taken.utcoffset() == timedelta(0)
                and row["path"] == f"experiments/{experiment['folder']}/{name[:-4]}" and name > previous,
                "Invalid identity, order or timestamp in captures.csv.")
        for key in ("calibration", "validation"):
            if row[key]:
                require(f"records/{key}s/{row[key]}.json" in members, "Missing calibration or validation record.")
        previous = name
        yield row


def verify(folder):
    top, files = parts(folder)
    with archive(files[0], top, 0) as (data_zip, listing, sums):
        require(DATA <= listing.keys(), "Include Data and Photos together. Required data files are missing.")
        records = {}
        for name, info in listing.items():
            require(name in DATA or re.fullmatch(r"records/(calibrations|validations)/[A-Za-z0-9_-]+\.json", name),
                    "Unexpected data file.")
            keep = name in ("README.txt", "experiment.json")
            records[name] = payload(data_zip, info, sums[name], keep=keep)
        study = json.loads(records["experiment.json"])
        total, count = report(records["README.txt"].decode("utf-8"), study, top)
        for n in range(total):
            require(n in files, f"Missing part {n:02d}. Download it from the same export.")
        require(len(files) == total, "More ZIPs than stated in README.txt.")
        print(f"Checking {total} parts against {count} listed photos.", flush=True)
        checked = 0
        # A second sequential read of captures.csv avoids storing the full
        # photo index or writing a temporary file.
        with data_zip.open(listing["captures.csv"]) as stream:
            rows = capture_rows(stream, study, listing)
            for number in range(1, total):
                with archive(files[number], top, number) as (z, members, hashes):
                    require(members and len(members) % 2 == 0, "Missing or incomplete photo pair.")
                    for _ in range(len(members) // 2):
                        row = next(rows, None)
                        require(row is not None, "More photo pairs than listed in captures.csv.")
                        image = row["file"]
                        record = image[:-4] + ".json"
                        require(image in members and record in members, "Photo pair disagrees with captures.csv.")
                        payload(z, members[image], hashes[image])
                        info = json.loads(payload(z, members[record], hashes[record], keep=True))
                        owner = info.get("experiment")
                        require(info.get("purpose") == "capture" and isinstance(owner, dict)
                                and type(owner.get("id")) is int
                                and all(owner.get(k) == study[k] for k in ("id", "uuid", "folder")),
                                "Photo record belongs to a different experiment.")
                        require(info["timestamp"] == row["taken_at"], "Photo timestamp disagrees with captures.csv.")
                        checked += 1
                if number % 10 == 0:
                    print(f"Checked {number + 1} of {total} parts.", flush=True)
            require(next(rows, None) is None and checked == count, "Photo count disagrees with captures.csv or README.txt.")
    return total, checked


def main(argv=None):
    parser = Arguments(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory with the original ZIPs of a single export")
    args = parser.parse_args(argv)
    try:
        total, checked = verify(args.folder)
    except KeyboardInterrupt:
        print("STOP. Check interrupted. The download has not been verified.", file=sys.stderr)
        return 130
    except (OSError, CheckFailed) as exc:
        reason = str(exc) if isinstance(exc, CheckFailed) else "Cannot read the download directory."
        print(f"STOP. {reason} Keep the originals and investigate.", file=sys.stderr)
        return 1
    print(f"Checksums and file lists match for {total} parts and {checked} photo pairs.")
    print("Compare the study, gaps and images with the run sheet. This check does not authorize Purge.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
