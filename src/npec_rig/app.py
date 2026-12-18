import fcntl
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

logger = logging.getLogger(__name__)

from npec_rig.calibration_store import (
    CalibrationNotFoundError,
    CalibrationUnreadableError,
    calibration_root,
)
from npec_rig.camera import CameraBusyError, CameraFaultError, CameraManager
from npec_rig.captures import PhotoSaveError, experiments_root, photos_root, record_app_start, record_app_stop
from npec_rig import exports, images, tags, timelapse, monitor
from npec_rig.routes import overview
from npec_rig.photo_tags import CaptureNotFoundError, CaptureRefError, FrameMissingError
from npec_rig.validation import RoundNotFoundError, ValidationRefusedError
from npec_rig.scheduler import Scheduler
from npec_rig.settings import db_path
from npec_rig import tray_readings
from npec_rig.tray_readings import TrayReader
from npec_rig.validation_store import SessionNotFoundError
from npec_rig.routes import about, calibration, data, experiments, focus, gallery, guide, lens, photo_quality, randomize, shell, tab_colour, validation

STATIC_DIR = Path(__file__).parent / "static"
# The printable sheets themselves (reference/calibration-sheets/), not app code -- served so the
# Setup wizard can hand the operator a direct download link at the point they're needed.
CALIBRATION_SHEETS_DIR = Path(__file__).parent.parent.parent / "reference" / "calibration-sheets"

# Before the app starts its own threads (scheduler, tray reader, requests): a memory pool
# already made is not removed (#348). Threads started by imports keep theirs.
images.limit_allocator()
tags.limit_opencv_threads()
photos_root().mkdir(parents=True, exist_ok=True)
experiments_root().mkdir(parents=True, exist_ok=True)
calibration_root().mkdir(parents=True, exist_ok=True)


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    # Refuse a second server *before* it runs restart cleanup, opens the camera, or takes a
    # duplicate photo. A local file beside rig.db holds an advisory lock, released by closing the
    # file (also on process death). Never unlink it: two workers could then lock different inodes.
    path = db_path().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".instance.lock").open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A camera rig app is already running on {path}. Use one worker.") from exc
        async with _serve():
            yield


@asynccontextmanager
async def _serve() -> AsyncIterator[None]:
    # The gap since the last tick is measured at start, before any photo (captures.py).
    record_app_start()
    # An export cut off by the previous stop can never finish (exports.py).
    exports.fail_unfinished_exports()
    # A Reprocess cut off by the previous stop is marked interrupted, never resumed (#483).
    tray_readings.mark_interrupted_reprocesses()
    # Videos are kept only until downloaded; one cut off by the stop can never finish (#64). A
    # failure here costs only disk space, never the app's start (#503).
    try:
        timelapse.clear()
    except Exception:  # noqa: BLE001 -- logged; the camera and the photos come first
        logger.exception("Time lapse videos cut off by the last stop could not be removed")
    photo_scheduler = Scheduler()
    tray_reader = TrayReader()
    observer = monitor.Monitor()
    app.state.monitor = observer
    photo_scheduler.start()
    try:
        # Reads each photo for its trays after it is saved (#222).
        tray_reader.start()
        # Open in the background so health reports availability before the first photo (#252).
        CameraManager.open_in_background()
        try:
            observer.start()
        except Exception:
            logger.exception("Could not start all rig checks")
        yield
    finally:
        # Share the shutdown budget with closing the camera. Its lock alone only covers
        # getting the frame, not writing the JPEG, its info file and its schedule slot.
        deadline = time.monotonic() + SHUTDOWN_CAMERA_IDLE_WAIT_S
        photo_scheduler.stop(timeout_s=0)
        tray_reader.stop(timeout_s=0)
        await run_in_threadpool(observer.stop)
        app.state.monitor = None
        if not await run_in_threadpool(photo_scheduler.stop, max(0, deadline - time.monotonic())):
            logger.error("Scheduled photo work still running at shutdown. Check the last photo after restart.")
        record_app_stop()
        # An open still under way would start a camera program after the close below (#252).
        open_wait = min(SHUTDOWN_CAMERA_OPEN_WAIT_S, max(0, deadline - time.monotonic()))
        if not await run_in_threadpool(CameraManager.wait_for_open, open_wait):
            logger.warning("The camera was still opening at shutdown; it is not closed cleanly")
        # End the camera program cleanly, so the camera is closed rather than killed (#51).
        manager = CameraManager._instance
        close = getattr(manager._backend, "close", None) if manager is not None else None
        if close is not None:
            await run_in_threadpool(_close_camera_when_idle, manager, close, max(0, deadline - time.monotonic()))


# The launch command's --timeout-graceful-shutdown cancels a live stream that is still open, but a
# frame grab it has started goes on in its worker thread. Closing the camera program under that
# grab would read as a camera fault and restart it (#139), so the close waits for _call_lock. The
# wait is bounded above the longest camera call limit (camera_process.CALL_TIME_LIMITS_S).
SHUTDOWN_CAMERA_IDLE_WAIT_S = 120.0
# Above camera_process.OPEN_TIME_LIMIT_S (30 s) plus the lens replay after an open.
SHUTDOWN_CAMERA_OPEN_WAIT_S = 45.0


def _close_camera_when_idle(manager: CameraManager, close: Callable[[], None], timeout_s: float) -> None:
    """Run `close` holding the manager's call lock, so no camera call is in flight under it."""
    acquired = manager._call_lock.acquire(timeout=timeout_s)
    if not acquired:
        logger.error(
            "A camera call was still running after %.0f s at shutdown; closing the camera anyway",
            SHUTDOWN_CAMERA_IDLE_WAIT_S,
        )
    try:
        close()
    finally:
        if acquired:
            manager._call_lock.release()


app = FastAPI(title="NPEC Camera Rig", lifespan=_lifespan)


@app.exception_handler(CameraFaultError)
async def _camera_fault(_request: Request, exc: CameraFaultError) -> JSONResponse:
    """A camera call that did not finish in time, or a camera restarting or not reopened
    (camera_process.py): one answer for every route, in the shape HTTPException gives, so every
    page shows the message the way it shows its other errors."""
    return JSONResponse({"detail": str(exc)}, status_code=503)


# The errors the photo, calibration and validation modules raise for a request they cannot answer, each with
# the status a route used to give it (#182). Only these classes: a handler on LookupError or
# ValueError itself would turn a KeyError bug into a 404.
_DOMAIN_ERROR_STATUS = {
    CameraBusyError: 409,
    PhotoSaveError: 503,
    CaptureRefError: 422,
    CaptureNotFoundError: 404,
    FrameMissingError: 409,
    CalibrationNotFoundError: 404,
    CalibrationUnreadableError: 422,
    SessionNotFoundError: 404,
    RoundNotFoundError: 404,
    ValidationRefusedError: 409,
}


async def _domain_error(_request: Request, exc: Exception) -> JSONResponse:
    """In the shape HTTPException gives, so every page shows the message as it shows the others."""
    status = next(_DOMAIN_ERROR_STATUS[k] for k in type(exc).__mro__ if k in _DOMAIN_ERROR_STATUS)
    return JSONResponse({"detail": str(exc)}, status_code=status)


for _error in _DOMAIN_ERROR_STATUS:
    app.add_exception_handler(_error, _domain_error)
app.mount("/photos", StaticFiles(directory=str(photos_root())), name="photos")
# Not /experiments: that prefix is the experiments page.
app.mount(
    "/experiment-files", StaticFiles(directory=str(experiments_root())), name="experiment_files"
)
# PLAN.md M2 section A: calibration is "frozen, versioned, exportable" -- this is the export.
# Serves the timestamped artifact JSON and its plots. Its photo is a rig photo, under /photos
# (calibration_store.calibration_frame_url).
app.mount("/calibration/files", StaticFiles(directory=str(calibration_root())), name="calibration_files")
# Shared CSS (and any future shared JS) for the plain multi-page static frontend -- no build step,
# no templating, just files served as-is alongside the page routes below.
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount(
    "/reference/calibration-sheets",
    StaticFiles(directory=str(CALIBRATION_SHEETS_DIR)),
    name="calibration_sheets",
)

# One route file per feature (#181). Each feature's routes keep their order within their file;
# no two files serve the same path.
app.include_router(shell.router)
app.include_router(overview.router)
app.include_router(focus.router)
app.include_router(experiments.router)
app.include_router(gallery.router)
app.include_router(calibration.router)
app.include_router(validation.router)
app.include_router(randomize.router)
app.include_router(photo_quality.router)
app.include_router(tab_colour.router)
app.include_router(lens.router)
app.include_router(about.router)
app.include_router(guide.router)
app.include_router(data.router)
