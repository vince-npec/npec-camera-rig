"""A calibration run: the readiness gate, the run itself, and its comparison with the calibration
it replaces (#182).

The rules live here; the routes in routes/calibration.py only call these. The scale field and
install report come from calibration.py, saved calibrations from calibration_store.py, the tags
of each photo from photo_tags.py.

A refused run and a run whose scale field cannot be built are answered, not raised: `run`
returns a result with an `error` field, which the wizard shows next to the Run button.
"""

from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from npec_rig import database, images, photo_tags, validation_store
from npec_rig.calibration import (
    CalibrationArtifact,
    build_calibration_report,
    build_scale_field,
)
from npec_rig.calibration_store import (
    calibration_frame_path,
    calibration_frame_url,
    load_current_calibration,
    load_saved_calibration,
    save_calibration,
    stem_for_photo,
)
from npec_rig.camera import CameraManager
from npec_rig.captures import take_photo
from npec_rig.tags import (
    ASSUMED_CALIBRATION_TAG_SIZE_MM,
    CALIBRATION_ID_RANGE,
    CORNER_ID_RANGE,
)
from npec_rig.tripwire import build_corner_baseline, duplicate_corner_warning

# Calibration's own readiness gate (TODO.md, "Give Lock focus a real function"): all 4 mounted
# corner tags, not check_tripwire's 2-tag minimum -- that check answers "has something changed
# since a good baseline", this one answers "is the camera positioned well enough to calibrate at
# all", which is a stricter bar by design (Aaron, 2026-09-28).
CORNER_TAGS_REQUIRED = 4


def readiness() -> dict:
    """Live check for calibration's own gate: is focus currently locked, and are all 4 corner
    tags currently detectable. Cheap -- a main-stream frame, not a full-res capture -- so it can
    be polled from the wizard, and re-checked by `run` itself right before the expensive capture
    (the backend never trusts a frontend-only check).
    """
    manager = CameraManager.instance()
    focus_locked = manager.focus_status()["locked"]
    frame = manager.capture_array()
    corner_tags = [d for d in photo_tags.detect_tags(frame) if d.tag_id in CORNER_ID_RANGE]
    # Different tags, not detections: a spare print of one tag is not a fourth corner (#572).
    corner_tags_detected = len({d.tag_id for d in corner_tags})
    warning = duplicate_corner_warning(corner_tags)
    return {
        "focus_locked": focus_locked,
        "corner_tags_detected": corner_tags_detected,
        # Where each was seen, so `run` can name a tag the full-size photo then misses (#349).
        "corner_tag_centres": {d.tag_id: d.centre for d in corner_tags},
        "corner_tags_required": CORNER_TAGS_REQUIRED,
        "ready": focus_locked and corner_tags_detected >= CORNER_TAGS_REQUIRED and not warning,
        **({"corner_problem": warning} if warning else {}),
    }


def gate_refusal(ready: dict, override_focus_gate: bool = False) -> dict | None:
    """The answer to a run the readiness gate refuses, or None when `ready` passes it.

    An unconfirmed focus can be overridden (`override_focus_gate`). Too few corner tags cannot:
    a calibration is made on a clear table (Aaron, 2026-11-29, #572), and the answer says
    `overridable: False` so the page offers no way through.
    """
    required = ready["corner_tags_required"]
    warning = ready.get("corner_problem")
    corners_ok = ready["corner_tags_detected"] >= required and not warning
    if corners_ok and (ready["focus_locked"] or override_focus_gate):
        return None
    if ready["corner_tags_detected"] < required:
        message = (
            f"{ready['corner_tags_detected']} of {required} corner tags detected. "
            f"A minimum of {required} is required for a successful calibration."
        )
        if warning:
            message += " " + warning
    elif warning:
        message = warning
    else:
        message = "Focus is not confirmed -- confirm focus before running calibration."
    return {"error": message, "gate_failed": True, "overridable": corners_ok, **ready}


def experiment_running_message(experiment: dict) -> str:
    """What replacing the current calibration does to the experiment that is running (#647)."""
    if experiment.get("name"):
        label = f'"{experiment["name"]}"'
    else:
        started = datetime.fromisoformat(experiment["periods"][-1]["started_at"])
        label = f"started {started.astimezone(timezone.utc):%Y-%m-%d %H:%M} UTC"
    return (
        f"Experiment {label} is running. Photos from now on are measured against the new "
        "calibration; photos already taken keep the old one. If the two differ, its area series "
        "steps at this point."
    )


def hidden_corner_tags(expected: dict, found: list) -> list[str]:
    """One sentence for each corner tag in `expected` (tag ID to its centre, from another photo of
    the same table) that is not among `found`, naming the table corner it lies in: north is the
    top of the photo and west its left, as for the table locations (dwell.py)."""
    if not expected:
        return []
    mean_x = sum(x for x, _ in expected.values()) / len(expected)
    mean_y = sum(y for _, y in expected.values()) / len(expected)
    found_ids = {d.tag_id for d in found}
    return [
        f"Corner tag {tag_id} cannot be seen in the {'N' if y < mean_y else 'S'}{'W' if x < mean_x else 'E'} "
        "corner of the table."
        for tag_id, (x, y) in sorted(expected.items())
        if tag_id not in found_ids
    ]


def previous_comparison(
    previous: CalibrationArtifact | None,
    *,
    residual_std_pct: float,
    corner_tag_count: int,
    calibration_tag_size_mm: float,
    lens_position: float | None,
    px_per_mm_at_centre: float | None,
    frame_width: int,
    frame_height: int,
) -> dict | None:
    """Compare this run's headline numbers against whatever was the active calibration right
    before this run replaced it (Aaron, 2026-09-28). Cheap, no re-detection: every value here
    already lives on the saved artifact or was just computed for this run's own result -- the
    same caution TODO.md already applies to the history browser (re-detecting tags from every
    saved frame just to show a number is real cost, not a one-line change).
    """
    if previous is None:
        return None

    previous_corner_count = (
        len(previous.corner_baseline.corners_by_id) if previous.corner_baseline else 0
    )
    try:
        previous_px_per_mm = previous.scale_field.px_per_mm(frame_width / 2, frame_height / 2)
    except ValueError:
        previous_px_per_mm = None

    def metric(previous_value: float | None, current_value: float | None) -> dict:
        delta = (
            current_value - previous_value
            if previous_value is not None and current_value is not None
            else None
        )
        return {"previous": previous_value, "current": current_value, "delta": delta}

    return {
        "previous_created_at": previous.created_at,
        "residual_std_pct": metric(previous.scale_field.residual_std_pct, residual_std_pct),
        "corner_tags_detected": metric(previous_corner_count, corner_tag_count),
        "calibration_tag_size_mm": metric(
            previous.calibration_tag_size_mm, calibration_tag_size_mm
        ),
        "lens_position": metric(previous.lens_position, lens_position),
        "px_per_mm_at_centre": metric(previous_px_per_mm, px_per_mm_at_centre),
    }


def run(
    promote: bool = True,
    calibration_tag_size_mm: float | None = None,
    override_focus_gate: bool = False,
    override_experiment_gate: bool = False,
) -> dict:
    """Setup calibration (PLAN.md M2 section A): capture a full-res still, detect tags, build the
    scale field and install report, and save the frame plus the resulting artifact.

    `override_focus_gate=True` skips the focus part of the readiness gate only (Aaron, 2026-09-28,
    see TODO.md's Lock-focus entry). All 4 corner tags must be in view, with or without it, and
    again in the full-size photo (#572). A refused run returns early with `gate_failed` (`true` for the focus and
    corner-tag gate, `"experiment_running"` for the experiment gate, #647) and no capture, so a
    predictably-bad run doesn't cost the ~8.5s full-res round trip.

    Saving the frame, not just the numbers derived from it, matters here: every M2 acceptance
    test (PLAN.md "You verify") is a diff between two calibrations, so a disputed field must be
    re-processable from its original capture without redoing the physical paper-sheet setup.

    `promote=False` (the "set as current baseline" checkbox, unticked) saves this run without
    replacing the active `current.json` -- for a comparison run (the two-baseline/two-height
    tests) taken while a real baseline is still live for `/calibration/tripwire/check` to read.

    `calibration_tag_size_mm`, if given, is the operator's own calliper measurement of *this*
    print run's calibration tags, overriding `ASSUMED_CALIBRATION_TAG_SIZE_MM` -- that constant
    is a placeholder for whoever hasn't measured yet, not a substitute for measuring. A reprint at
    a different size needs a new measurement typed in here, not a source change.
    """
    # Checked before anything below: a refused run (no capture, gate_failed) must have no
    # lasting side effects.
    ready = readiness()
    refusal = gate_refusal(ready, override_focus_gate)
    if refusal is not None:
        return refusal
    # Replacing the current calibration mid-experiment steps its area series (#647): confirmed
    # first, with the consequence stated. A run that is not promoted changes nothing, so it is free.
    running = database.running_experiment() if promote else None
    if running is not None and not override_experiment_gate:
        return {
            "error": experiment_running_message(running),
            "gate_failed": "experiment_running",
            "overridable": True,
            "experiment_name": running["name"],
        }
    expected_corner_tags = ready.get("corner_tag_centres", {})

    tag_size_mm = calibration_tag_size_mm if calibration_tag_size_mm is not None else (
        ASSUMED_CALIBRATION_TAG_SIZE_MM
    )

    # Captured before this run's own save/promote below can overwrite current.json -- the
    # "previous" half of the post-run comparison.
    previous_artifact = load_current_calibration()

    array, photo = take_photo("calibration")
    frame_height, frame_width = array.shape[0], array.shape[1]

    detections = photo_tags.detect_tags(array)
    calibration_detections = [d for d in detections if d.tag_id in CALIBRATION_ID_RANGE]
    corner_detections = [d for d in detections if d.tag_id in CORNER_ID_RANGE]
    corner_tag_count = len({d.tag_id for d in corner_detections})
    tag_sizes_mm = {d.tag_id: tag_size_mm for d in calibration_detections}

    stem = stem_for_photo(photo)

    result: dict = {
        "calibration_tags_detected": len(calibration_detections),
        "corner_tags_detected": corner_tag_count,
        "calibration_tag_size_mm": tag_size_mm,
        "calibration_tag_size_mm_is_default": calibration_tag_size_mm is None,
        "frame_path": str(calibration_frame_path(stem)),
        # Recorded, not a gate (Aaron, 2026-10-08): the run is promoted as before.
        "photo_flags": photo["flags"],
    }

    if photo.get("lens_read_error"):
        # A camera reset during analysis could now report a different position.
        # A hand-focused camera has no reading and no error, and is still valid.
        del result["frame_path"]
        result["error"] = photo["lens_read_error"] + " Check the camera and lock focus again."
        return result

    # A calibration is made on a clear table, so a corner tag the photo misses is a setup mistake
    # and is refused, with no override: it would otherwise be the base of every later table
    # location (Aaron, 2026-11-29, #572).
    if corner_tag_count < CORNER_TAGS_REQUIRED:
        # The photo itself stays in the gallery, as every still does; it is no calibration frame.
        del result["frame_path"]
        result["error"] = " ".join(
            [
                f"{corner_tag_count} of {CORNER_TAGS_REQUIRED} corner tags found.",
                *hidden_corner_tags(expected_corner_tags, corner_detections),
                "Clear the table and run calibration again.",
            ]
        )
        if warning := duplicate_corner_warning(corner_detections):
            result["error"] += " " + warning
        return result

    # Check the full-size photo independently. A duplicated corner invisible on the
    # preview must not replace the good baseline, even with the focus override.
    try:
        corner_baseline = build_corner_baseline(detections)
    except ValueError as exc:
        del result["frame_path"]
        result["error"] = str(exc)
        return result

    try:
        field = build_scale_field(detections, tag_sizes_mm)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    # The tags this run fitted its scale to, kept as the photo's tags: the diagnostic plots then
    # need no second full-size search of the saved photo, and plot the same tags as the fit.
    images.store_tag_detections(f"{photo['date']}/{Path(photo['filename']).stem}", detections)

    try:
        result["report"] = build_calibration_report(detections, tag_sizes_mm, frame_width, frame_height)
    except ValueError as exc:
        result["report"] = [f"Install report unavailable: {exc}"]
    result["residual_std_pct"] = field.residual_std_pct
    try:
        result["px_per_mm_at_centre"] = field.px_per_mm(frame_width / 2, frame_height / 2)
    except ValueError:
        result["px_per_mm_at_centre"] = None

    result["corner_baseline_tags"] = sorted(corner_baseline.corners_by_id)

    result["frame_url"] = calibration_frame_url(stem)

    lens_position = photo["lens_position"]  # the post-capture reading saved with this frame
    result["previous_calibration_comparison"] = previous_comparison(
        previous_artifact,
        residual_std_pct=field.residual_std_pct,
        corner_tag_count=len(corner_baseline.corners_by_id),
        calibration_tag_size_mm=tag_size_mm,
        lens_position=lens_position,
        px_per_mm_at_centre=result["px_per_mm_at_centre"],
        frame_width=frame_width,
        frame_height=frame_height,
    )
    artifact = CalibrationArtifact(
        created_at=datetime.now(timezone.utc).isoformat(),
        scale_field=field,
        corner_baseline=corner_baseline,
        lens_position=lens_position,
        calibration_tag_size_mm=tag_size_mm,
        frame_stem=stem,
    )
    result["artifact_path"] = str(save_calibration(artifact, stem=stem, promote=promote))
    result["promoted_to_current"] = promote
    result["lens_position"] = lens_position
    return result


def rebuild(stem: str) -> str:
    """A twin of saved calibration `stem`, rebuilt from its own stored photo with the scale fitted
    to tag spacing (#286), saved under a new stem and returned. Everything else is the original's:
    its photo, corner baseline, lens position, calliper tag size and slot layout. The original's
    file is not touched and the twin is not made current: photos taken under the original find
    the twin by `calibration_store.twin_of`.
    """
    original = load_saved_calibration(stem)
    tags = photo_tags.calibration_tags(original.frame_stem)
    sizes = {d.tag_id: original.calibration_tag_size_mm for d in tags if d.tag_id in CALIBRATION_ID_RANGE}
    now = datetime.now(timezone.utc)
    twin = replace(
        original, created_at=now.isoformat(), scale_field=build_scale_field(tags, sizes), rebuilt_from=stem
    )
    twin_stem = now.strftime("%Y%m%dT%H%M%S%f")
    save_calibration(twin, stem=twin_stem, promote=False)
    layout = validation_store.load_slot_layout(stem)
    if layout is not None:
        validation_store.save_slot_layout(twin_stem, layout["slots"], layout["calibration_centres"])
    return twin_stem
