"""Metrology log 65.11: paths, the two D4 photos and their checks, shared by the d4 scripts.

Inputs were copied read-only from the development rig (`~/temp.nobackup/d6-hybrid-repro/d4/inputs/COPY-LOG.md`).
Outputs go to OUT/<photo>/ (not in the repo).
"""
import hashlib
import os
from pathlib import Path

D4 = Path("/home/txoof/temp.nobackup/d6-hybrid-repro/d4")
INPUTS = D4 / "inputs"
OUT = Path(os.environ.get("D4_OUT", D4 / "masks"))
CAL = INPUTS / "calibration" / "20261113T080210445944.json"
CAL_SHA = "a0b8d5d2c1fdd4c5d333b46f47e877d392796420e34963f75017acd1118a088f"

# name: (file, sha256, label in words)
PHOTOS = {
    "late": ("100115_784342.jpg", "a5908aac86a9af05f704b25fe2fe86806034c9dab361ade7d6d9613160664168",
             "2 Dec 2026 10:01 UTC (last day)"),
    "mid": ("120020_897275.jpg", "252c824790b44718686dc6b56cddda07cab70256fd4aac128c82213a8f729416",
            "23 Nov 2026 12:00 UTC (mid-way)"),
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def photo(name):
    """Path of photo `name`, its JPEG and the calibration checked by sha256 first."""
    f, want, _ = PHOTOS[name]
    p = INPUTS / f
    assert sha(p.read_bytes()) == want, f"{p} sha256 differs"
    assert sha(CAL.read_bytes()) == CAL_SHA, f"{CAL} sha256 differs"
    return p


def out_dir(name):
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def conditions():
    import subprocess
    gpu = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip()
    return dict(load_average=open("/proc/loadavg").read().split()[:3], gpu_compute=gpu)
