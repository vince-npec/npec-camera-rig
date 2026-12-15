"""A disposable local rehearsal. Replays bundled images and never opens a camera or SMTP."""
import argparse
from datetime import UTC, datetime, timedelta
import os
from pathlib import Path
import shutil
import tempfile

import uvicorn


def _shelf_camera():
    """A drawing for identification practice only. No calibration or physical scale."""
    import math
    import cv2
    from npec_rig.camera import SyntheticHQBackend

    class Shelf(SyntheticHQBackend):
        id=250
        def capture_full_res(self):
            frame,metadata = super().capture_full_res()
            frame[:]=(198,198,195)
            for x, shade, tray_id in [(1100, 27, 226), (2950, 120, self.id)]:
                # Schematic loose pots, one disc per tray. No contour cues in blue.
                frame[480:2560, x - 765:x + 765] = shade
                frame[515:2525, x - 730:x + 730] = shade + 22
                for i in [-1,1]:
                    for j in [-1,0,1]:
                        cx,cy = x+i*355,1520+j*653
                        cv2.circle(frame,(cx,cy),313,(20,19,17),-1)
                        cv2.circle(frame,(cx,cy),296,(65,62,60),-1)
                        cv2.circle(frame,(cx,cy),265,(73,48,30),-1)
                        if i==-1 and j==1:
                            cv2.circle(frame,(cx,cy),204,(243,245,243),-1)
                            dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
                            tag = cv2.aruco.generateImageMarker(dictionary, tray_id, 120)
                            frame[cy-60:cy+60, cx-60:cx+60] = tag[:, :, None]
                        else:
                            for k in range(6):
                                angle=(k*60+j*15+i*29)
                                u,v=math.cos(math.radians(angle)),math.sin(math.radians(angle))
                                color=(60,149+k*5,65) if k%2 else (69,179,73)
                                cv2.ellipse(frame,(cx+round(u*122),cy+round(v*122)),(112,60),angle,0,360,color,-1)
                            cv2.circle(frame,(cx,cy),54,(111,190,85),-1)
            metadata["ReplayedFrom"] = "Practice drawing of two trays with loose pots"
            return frame, metadata

    return Shelf()


def demo(root: Path, setup: bool, port: int, shelf: bool, interruption: bool) -> None:
    for key in list(os.environ):
        if key.startswith("NPEC_RIG_"):
            del os.environ[key]
    os.environ["NPEC_RIG_PROFILE"] = "shelf" if shelf else "table"
    os.environ["NPEC_RIG_VIEW"] = "Upper shelf" if shelf else "D6 demo"
    os.environ["NPEC_RIG_DB_PATH"] = str(root / "rig.db")
    for kind in ("PHOTOS", "EXPERIMENTS", "CALIBRATION", "DERIVED", "MASKS", "LENS", "REPLAY_PHOTOS"):
        directory = root / kind.lower()
        directory.mkdir()
        os.environ[f"NPEC_RIG_{kind}_DIR" if kind != "REPLAY_PHOTOS" else "NPEC_RIG_REPLAY_PHOTOS"] = str(directory)
    source = Path(__file__).resolve().parents[1] / "tests/fixtures/trays/blue-finder"
    names = ["sheets-every-tray"] if setup else ["pots-touching", "a1-tags-sheet-on-tray"]
    if shelf:
        os.environ.pop("NPEC_RIG_REPLAY_PHOTOS")
        os.environ["NPEC_RIG_SYNTHETIC_CAMERA"] = "1"
        names = []
    for number, name in enumerate(names):
        shutil.copyfile(source / (name + ".jpg"), root / "replay_photos" / f"{number}-{name}.jpg")

    # Read the environment only after setting all directories, including static mounts.
    from npec_rig.app import app
    from npec_rig import calibration_run, captures, database
    from npec_rig.routes.shared import templates
    from npec_rig.camera import CameraManager, ReplayBackend

    templates.env.globals["rig_name"] = lambda: "NPEC Demo"
    if not setup:
        if shelf:
            CameraManager.set_instance(CameraManager(_shelf_camera()))
        else:
            # Exercise the actual calibration path on the repository's reduced-size
            # fixture. No calibration is installed outside this disposable session.
            sheets = root / "sheets"
            sheets.mkdir()
            shutil.copyfile(source / "sheets-every-tray.jpg", sheets / "sheets-every-tray.jpg")
            CameraManager.set_instance(CameraManager(ReplayBackend(sheets)))
            CameraManager.instance().lock_focus()
            calibration_run.run(calibration_tag_size_mm=30)
            CameraManager.set_instance(CameraManager(ReplayBackend(root / "replay_photos")))
        CameraManager.instance().lock_focus()
        if interruption:
            # Two missed slots, then the real scheduler resumes from the next one.
            # Unlike a stopped study, this fixture has no preceding successful photos.
            start = datetime.now(UTC) - timedelta(seconds=130)
            exp = database.create_experiment(uuid="example-incident", name="Recovery · Demo",
                                             created_at=start.isoformat(), interval_s=60)
            database.start_experiment(exp["id"], now=start.isoformat(), folder="demo")
            database.record_scheduled_photos(exp["id"], start.isoformat(), [
                (i, (start + timedelta(seconds=60 * i)).isoformat(), None, "practice interruption")
                for i in (1, 2)])
        else:
            exp = captures.create_experiment(name="Tray study · Demo", interval_s=60)
            captures.start_experiment(exp["id"])
        for _ in range(max(1, len(names))):
            captures.take_photo("capture")
    print(f"Practice only. Open http://127.0.0.1:{port}/overview . Ctrl+C removes this session.")
    uvicorn.run(app, host="127.0.0.1", port=port, timeout_graceful_shutdown=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true", help="Start idle with calibration sheets in view")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--shelf", action="store_true", help="Draw two dark trays with disc tags using the synthetic HQ camera")
    parser.add_argument("--interruption", action="store_true", help="Begin a practice run with two missed slots")
    opts = parser.parse_args()
    if opts.setup and (opts.interruption or opts.shelf):
        parser.error("Use --setup on its own.")
    with tempfile.TemporaryDirectory(prefix="npec-demo-") as folder:
        demo(Path(folder), opts.setup, opts.port, opts.shelf, opts.interruption)
