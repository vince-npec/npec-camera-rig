"""Verify the ZIPs produced by the real builder and download path, entirely offline."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import zipfile

import pytest

from deploy import verify_export
from npec_rig import captures, database, exports
from npec_rig.camera import CameraManager, SyntheticBackend

pytestmark = pytest.mark.unit


@pytest.fixture
def download(tmp_path, monkeypatch):
    for key in ("PHOTOS", "EXPERIMENTS", "CALIBRATION"):
        monkeypatch.setenv(f"NPEC_RIG_{key}_DIR", str(tmp_path / key))
    monkeypatch.setattr(exports, "PART_BYTES", 1)  # one pair per part
    CameraManager.set_instance(CameraManager(SyntheticBackend(width=128, height=96)))

    def make(*, count=2, stop=True, read=True, missing=False, **choices):
        study = captures.start_experiment(captures.create_experiment(name="Private subject")["id"])
        for _ in range(count):
            _, record = captures.take_photo("capture")
            if read:
                database.record_tray_readings(record["capture_id"], read_at=record["timestamp"],
                                              status="no calibration", trays=[])
        if stop:
            captures.stop_experiment(study["id"])
        if missing:
            captures.photo_file(record["path"]).unlink()
        export = database.create_export(study["id"], now=exports._now(), **choices)
        exports._build(export["id"], threading.Event())
        out = tmp_path / f"private-{study['id']}"
        out.mkdir()
        for part in exports.export_with_parts(export["id"])["parts"]:
            name, size, content = exports.part_download(export["id"], part["n"])
            assert (out / name).write_bytes(b"".join(content)) == size
        return out

    return make


def _part(folder, number):
    return next(folder.glob(f"*_part{number:02d}.zip"))


def _rewrite(path, change, *, rehash=False):
    with zipfile.ZipFile(path) as z:
        files = {member: z.read(member) for member in z.namelist()}
    change(files)
    if rehash:
        manifest = next(key for key in files if "/MANIFEST-" in key)
        files[manifest] = "".join(
            f"{hashlib.sha256(value).hexdigest()}  {name.split('/', 1)[1]}\n"
            for name, value in files.items() if name != manifest
        ).encode()
    with zipfile.ZipFile(path, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)


def _refused(folder, capsys, expected):
    assert verify_export.main([str(folder)]) != 0
    captured = capsys.readouterr()
    assert expected.lower() in captured.err.lower()
    assert "private" not in (captured.err + captured.out).lower()
    assert "Traceback" not in captured.err


def test_standalone_checks_a_real_multipart_download_without_touching_the_folder(download):
    folder = download()

    def snapshot():
        return {p.name: (p.stat().st_mtime_ns, p.read_bytes()) for p in folder.iterdir()}

    before = snapshot()
    cli = [sys.executable, "-I", "-S", str(Path(verify_export.__file__).resolve()), str(folder)]
    result = subprocess.run(cli, capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
    assert "3 parts" in result.stdout and "2 photo pairs" in result.stdout
    assert "private" not in result.stdout.lower() and "purge" in result.stdout.lower()
    assert snapshot() == before


@pytest.mark.parametrize(("choices", "warning"), [
    ({"missing": True}, "missing"),
    ({"read": False}, "not yet read"),
    ({"stop": False}, "partial"),
    ({"count": 0}, "no photos"),
    ({"photos": False}, "Data and Photos"),
    ({"data": False}, "Data and Photos"),
])
def test_export_with_caveats_requires_review(download, capsys, choices, warning):
    _refused(download(**choices), capsys, warning)


@pytest.mark.parametrize("number", [0, 1, 2])
def test_missing_including_last_part_is_detected(download, capsys, number):
    folder = download()
    _part(folder, number).unlink()
    _refused(folder, capsys, f"part {number:02d}")


def test_wrong_batch_detected_even_if_browser_name_was_changed(download, capsys):
    first, second = download(), download()
    shutil.copyfile(_part(second, 1), _part(first, 1))
    _refused(first, capsys, "identity")


def test_extra_download_or_symlink_does_not_count_as_a_part(download, capsys):
    folder = download()
    first = _part(folder, 1)
    shutil.copyfile(first, folder / "private (1).zip")
    _refused(folder, capsys, "filename")
    (folder / "private (1).zip").unlink()
    first.unlink()
    first.symlink_to(_part(folder, 0))
    _refused(folder, capsys, "regular")


@pytest.mark.parametrize("fault", ["truncated", "crc"])
def test_broken_zip_or_crc_is_refused(download, capsys, fault):
    folder = download()
    path = _part(folder, 1)
    data = bytearray(path.read_bytes())
    if fault == "crc":
        # Stored JPEG. Leave the ZIP directory and checksums untouched.
        data[data.index(b"\xff\xd8") + 12] ^= 1
    else:
        del data[-12:]
    path.write_bytes(data)
    _refused(folder, capsys, "ZIP")


@pytest.mark.parametrize(("fault", "warning"), [
    ("missing", "manifest"), ("wrong", "manifest"), ("unlisted", "manifest"),
    ("duplicate", "manifest"), ("malformed", "manifest"), ("checksum", "SHA-256"),
    ("unsafe", "unsafe"),
])
def test_manifests_are_exact_and_path_safe(download, capsys, fault, warning):
    folder = download()

    def change(files):
        manifest = next(key for key in files if "/MANIFEST-" in key)
        image = next(key for key in files if key.endswith(".jpg"))
        if fault == "missing":
            del files[manifest]
        if fault == "wrong":
            files[manifest.replace("part01.", "part06.")] = files.pop(manifest)
        if fault == "unlisted":
            files[image + ".extra"] = b"x"
        if fault == "duplicate":
            files[manifest] *= 2
        if fault == "malformed":
            files[manifest] = b"bad\n"
        if fault == "checksum":
            files[image] = files[image][:8] + b"bad" + files[image][11:]
        if fault == "unsafe":
            files[image.split("/")[0] + "/../private"] = b"unexpected"

    _rewrite(_part(folder, 1), change)
    _refused(folder, capsys, warning)


def test_duplicate_zip_member_even_with_identical_data_is_refused(download, capsys):
    folder = download()
    with zipfile.ZipFile(_part(folder, 1), "a") as z:
        name = z.namelist()[0]
        with pytest.warns(UserWarning):
            z.writestr(name, z.read(name))
    _refused(folder, capsys, "duplicate")


@pytest.mark.parametrize(("fault", "warning"), [
    ("owner", "experiment"), ("timestamp", "timestamp"), ("truncated JPEG", "JPEG"),
    ("lost companion", "pair"), ("wrong names", "captures.csv"),
])
def test_good_hashes_alone_do_not_prove_a_matched_pair(download, capsys, fault, warning):
    folder = download()

    def change(files):
        image = next(key for key in files if key.endswith(".jpg"))
        record = image[:-4] + ".json"
        info = json.loads(files[record])
        if fault == "owner":
            info["experiment"]["uuid"] = "different"
        if fault == "timestamp":
            info["timestamp"] = "2024-01-02T03:04:05+00:00"
        files[record] = json.dumps(info).encode()
        if fault == "truncated JPEG":
            files[image] = files[image][:10]
        if fault == "lost companion":
            del files[record]
        if fault == "wrong names":
            for key in (record, image):
                files[key.rsplit("/", 1)[0] + "/132454_111111." + key.split(".")[-1]] = files.pop(key)

    _rewrite(_part(folder, 1), change, rehash=True)
    _refused(folder, capsys, warning)


def test_large_metadata_is_rejected_before_decompression(download, monkeypatch, capsys):
    folder = download()
    monkeypatch.setattr(verify_export, "METADATA_LIMIT", 128)
    _refused(folder, capsys, "limit")


def test_part_numbering_beyond_99_is_numeric(download, capsys):
    folder = download(count=100)
    assert verify_export.verify(folder) == (101, 100)
    _part(folder, 100).unlink()
    _refused(folder, capsys, "part 100")


def test_calibration_referenced_in_csv_cannot_be_removed_even_with_new_hashes(download, capsys):
    from tests.helpers import table_calibration

    table_calibration()
    folder = download()
    assert verify_export.verify(folder) == (3, 2)

    def remove(files):
        del files[next(name for name in files if "records/calibrations/" in name)]

    _rewrite(_part(folder, 0), remove, rehash=True)
    _refused(folder, capsys, "calibration")


def test_baseline_and_candidate_filenames_do_not_mix(download, monkeypatch, capsys):
    top = exports._top

    def legacy(export):
        return top(export).removesuffix(f"_{export['id']}")

    monkeypatch.setattr(exports, "_top", legacy)
    folder = download()
    assert verify_export.verify(folder) == (3, 2)
    path = _part(folder, 1)
    path.rename(path.with_name(path.name.replace("_part01", "_1_part01")))
    _refused(folder, capsys, "identity")


def test_directory_size_is_capped_before_zipfile_loads_it(download, capsys, monkeypatch):
    folder = download()
    monkeypatch.setattr(verify_export, "DIRECTORY_LIMIT", 300)
    _refused(folder, capsys, "limit")


def test_failure_does_not_disclose_a_missing_directory_name(tmp_path, capsys):
    _refused(tmp_path / "private", capsys, "directory")


def test_hashes_large_photos_in_chunks(download, monkeypatch):
    folder = download()
    monkeypatch.setattr(verify_export, "CHUNK", 128)
    original = zipfile.ZipExtFile.read
    counts = []

    def bounded(self, size=-1):
        if self.name.endswith(".jpg"):
            assert 0 < size <= 128
            counts.append(size)
        return original(self, size)

    monkeypatch.setattr(zipfile.ZipExtFile, "read", bounded)
    assert verify_export.verify(folder) == (3, 2)
    assert len(counts) > 10


def test_unquoted_cli_argument_error_never_echoes_the_directory(capsys):
    with pytest.raises(SystemExit) as exc:
        verify_export.main(["folder", "private"])
    assert exc.value.code != 0
    assert "private" not in capsys.readouterr().err
