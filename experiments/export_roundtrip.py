"""Offline export check. PYTHONPATH=src python experiments/export_roundtrip.py

Allow 8 decimal GB free on the temporary filesystem and 1 GB of RAM plus the OS.
Seeded RGB noise is deliberately hard to compress. This exercises the real JPEG
writer, export builder, part streams and standalone verifier, without a camera,
server, network transfer, measurements or notifications. All files are disposable.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
PHOTOS, WIDTH, HEIGHT, SEED = 12, 9152, 6944, 42


def need_space(folder: Path, upcoming: int) -> None:
    if shutil.disk_usage(folder).free < 5_000_000_000 + upcoming:
        raise RuntimeError("Insufficient temporary space to leave 5 GB free.")


def run(folder: Path) -> dict:
    need_space(folder, 3_000_000_000)
    if any(folder.iterdir()):
        raise RuntimeError("The test requires an empty scratch directory.")
    for name in list(os.environ):
        if name.startswith("NPEC_RIG_"):
            del os.environ[name]
    for key in ("PHOTOS", "EXPERIMENTS", "CALIBRATION", "DERIVED", "MASKS", "LENS"):
        os.environ[f"NPEC_RIG_{key}_DIR"] = str(folder / key.lower())
    os.environ["NPEC_RIG_DB_PATH"] = str(folder / "rig.db")
    os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"

    import numpy as np
    from npec_rig import captures, database, exports
    from npec_rig.camera import CameraManager, SyntheticBackend

    if (Path(captures.__file__).resolve().parents[2] != ROOT
            or database.db_path() != folder / "rig.db" or captures.experiments_root() != folder / "experiments"):
        raise RuntimeError("Use PYTHONPATH=src and a private temporary directory.")

    class Noise(SyntheticBackend):
        rng = np.random.default_rng(SEED)

        def capture_full_res(self):
            return self.rng.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8), self._sensor_metadata()

    started = time.monotonic()
    CameraManager.set_instance(CameraManager(Noise()))
    study = captures.start_experiment(captures.create_experiment(name="Export trial")["id"])
    for _ in range(PHOTOS):
        need_space(folder, 300_000_000)
        frame, record = captures.take_photo("capture")
        del frame
        # The trial bypasses the asynchronous reader. Record the absence of calibration.
        database.record_tray_readings(record["capture_id"], read_at=record["timestamp"],
                                      status="no calibration", trays=[])
    captures.stop_experiment(study["id"])
    captured = time.monotonic()
    export = exports.start_export(study["id"], data=True, photos=True)
    while not export["finished_at"]:
        if time.monotonic() - captured > 120:
            exports.stop_export(export["id"])
            raise TimeoutError("The export did not finish in two minutes.")
        time.sleep(0.02)
        export = exports.export_with_parts(export["id"])
    if export["error"] or len(export["parts"]) < 3:
        raise RuntimeError("Expected a complete data ZIP and at least two photo ZIPs.")

    downloads = folder / "download"
    downloads.mkdir()
    sizes = []
    for part in export["parts"]:
        name, size, chunks = exports.part_download(export["id"], part["n"])
        need_space(folder, size)
        path = downloads / name
        with path.open("xb") as target:
            for chunk in chunks:
                target.write(chunk)
        if path.stat().st_size != size or size != part["bytes"]:
            raise RuntimeError("Stream length disagrees with the advertised part size.")
        sizes.append(size)
    if database.parts_sent(export["id"]) != set(range(len(sizes))):
        raise RuntimeError("The app did not record every part as sent.")
    downloaded = time.monotonic()

    # -I -S isolates the reader from this checkout and all installed packages.
    command = [sys.executable, "-I", "-S", str(ROOT / "deploy/verify_export.py"), str(downloads)]
    good = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if good.returncode != 0 or f"{len(sizes)} parts and {PHOTOS} photo pairs" not in good.stdout:
        raise RuntimeError("The standalone verifier did not confirm the whole set.")
    verified = time.monotonic()
    path.rename(folder / "withheld.zip")  # hide only the last part from a second check
    incomplete = subprocess.run(command, capture_output=True, text=True, timeout=300)
    if incomplete.returncode != 1 or f"Missing part {len(sizes) - 1:02d}" not in incomplete.stderr:
        raise RuntimeError("The standalone verifier failed to flag the missing final part.")
    return dict(seed=SEED, photos=PHOTOS, width=WIDTH, height=HEIGHT, numpy=np.__version__,
                python=sys.version.split()[0], part_bytes=sizes, total_bytes=sum(sizes),
                capture_s=round(captured - started, 3), build_and_stream_s=round(downloaded - captured, 3),
                verify_s=round(verified - downloaded, 3), complete_exit=good.returncode,
                missing_part=len(sizes) - 1, missing_exit=incomplete.returncode)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory(prefix="npec-roundtrip-") as directory:
        result = run(Path(directory).resolve())
    print(json.dumps({**result, "scratch_removed": not Path(directory).exists()}))
