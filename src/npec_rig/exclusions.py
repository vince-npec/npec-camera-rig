"""Exclusions (#288, `GLOSSARY.md`): stored reasons a photo's plant areas are left out of averages
and exports. The areas themselves are kept.

The light exclusions follow the camera, not a norm (#382, metrology log 29): a photo is "light
changing" while its auto-exposure is still moving one way (N-pad), and "lights off" when the
camera reports its auto-exposure still searching. The rig does not judge the lamps; no light
program, ramp length or light level is assumed (Aaron, 2026-11-07).
"""

import statistics
import threading
from collections import Counter, deque
from datetime import UTC, datetime

from npec_rig import database

# Only for photos saved before the camera's auto-exposure state was recorded (#382, `capture`
# version 24): one whose E is at least this was taken with the lights off, the camera at its
# auto-exposure ceiling (64 ms at gain 4.0, about 256,000), against under 10,000 lit (experiments
# 16 and 18, metrology log 17.7). A decision (#288); on 18,067 photos with a state it marked the
# same photos dark as the camera, and the 27 it would call lit are left out as light changing
# (metrology log 43, #293). Newer photos use the camera's own state.
LIGHTS_OFF_E = 200_000

# Visits: someone at the table, a whole photo left out (metrology log 17.9). Also every photo with
# two trays placed in one slot (#315, `visits`). A tray's area more
# than VISIT_JUMP_MM2 and VISIT_JUMP_RATIO times away from the median of its VISIT_USUAL photos
# before. Below these, tray 7 near the floor read up to 247 mm2 (more than 2 times) and the
# benchmark on tray 8 moved by up to 1,336 mm2 (under 2 times) with no one there. Decisions
# (Aaron, 2026-10-27), checked again in #296.
VISIT_JUMP_MM2 = 250
VISIT_JUMP_RATIO = 2
VISIT_USUAL = 10
# One visit's marks were up to 4 photos apart (the tray move of 26 October, 17.9): the photos
# between two marks at most this far apart are part of the same visit. A decision (Aaron).
VISIT_GAP = 4


def _e(photo: dict) -> float | None:
    """The photo's E, None when it has none: no exposure or gain recorded, or 0 (a camera fault)."""
    exposure, gain = photo.get("exposure_us"), photo.get("analogue_gain")
    e = None if exposure is None or gain is None else exposure * gain
    return e if e and e > 0 else None


def light_exclusions(photos: list[dict]) -> dict:
    """The light exclusion of each of one experiment's photos (dicts with `taken_at`,
    `exposure_us`, `analogue_gain` and, when recorded, `ae_state`, oldest first): `exclusions`,
    one name or None per photo. Only photos taken as captures count: a calibration, validation or
    tripwire photo (its `purpose`) gets None and is nobody's neighbour."""
    own = [i for i, p in enumerate(photos) if p.get("purpose", "capture") == "capture"]
    result = _light_exclusions([photos[i] for i in own])
    names: list[str | None] = [None] * len(photos)
    for i, name in zip(own, result["exclusions"]):
        names[i] = name
    return {"exclusions": names}


def _light_exclusions(photos: list[dict]) -> dict:
    es = [_e(p) for p in photos]
    off = [_lights_off(p, e) for p, e in zip(photos, es)]
    names: list[str | None] = ["lights off" if o else None for o in off]
    for i in _ramp(es):
        if not off[i]:
            names[i] = "light changing"
    return {"exclusions": names}


def _lights_off(photo: dict, e: float | None) -> bool:
    """Whether the photo was taken with the lights off: the camera's own auto-exposure state
    (`ae_state`, #382) says it was still searching, as every dark photo on the development rig
    did and no steady lit one (metrology log 29.3). A photo saved before the state was recorded
    falls back to E of at least LIGHTS_OFF_E."""
    state = photo.get("ae_state")
    if state is not None:
        return state == "searching"
    return e is not None and e >= LIGHTS_OFF_E


def lights_checked(photo: dict) -> bool:
    """Whether the camera was checking the light when the photo was taken: False when its
    auto-exposure state (`ae_state`) is "idle", auto exposure off, so the rig cannot tell a
    lights-off photo (#507). Not an exclusion: such a photo's areas stay counted and the page
    warns (Aaron, 2026-11-26). True for a photo with no recorded state, which has no warning."""
    return photo.get("ae_state") != "idle"


def _ramp(es: list[float | None]) -> set[int]:
    """N-pad (#382, metrology log 29.2): each photo whose E lies strictly between the E of the
    photo before and the photo after (the auto-exposure still moving one way), and the photo
    before and after it. No limit in minutes or percent: a ramp of any length is found, as long as
    it spans more than one gap between photos."""
    moving = {
        i for i in range(1, len(es) - 1)
        if None not in (es[i - 1], es[i], es[i + 1])
        and (es[i - 1] < es[i] < es[i + 1] or es[i - 1] > es[i] > es[i + 1])
    }
    return {j for i in moving for j in (i - 1, i, i + 1)}


def visits(photos: list[dict]) -> list[bool]:
    """Whether each of one experiment's photos (dicts with `taken_at` and `areas`, each tray's
    plant area by tray ID, oldest first, and optionally `shared_tray`) is a visit: a tray's area
    more than VISIT_JUMP_MM2 and more than VISIT_JUMP_RATIO times away from its usual level, up or
    down, or two trays in one place (`shared_tray`: a tray carried over the table or a loose
    tag on a tray, too abnormal to measure; Aaron, 2026-10-28, #315). The usual level is the
    median of the same tray's areas in the VISIT_USUAL photos before; a tray with fewer is not
    judged. The photos between two visits at most VISIT_GAP photos apart are visits too."""
    history: dict[int, deque[float]] = {}
    marks = []
    for photo in photos:
        mark = bool(photo.get("shared_tray"))
        for tray, area in photo["areas"].items():
            if tray not in history:
                history[tray] = deque(maxlen=VISIT_USUAL)
            before = history[tray]
            if len(before) == VISIT_USUAL:
                usual = statistics.median(before)
                ratio = area / usual if usual > 0 else float("inf")
                mark |= abs(area - usual) > VISIT_JUMP_MM2 and (ratio > VISIT_JUMP_RATIO or ratio < 1 / VISIT_JUMP_RATIO)
            history[tray].append(area)
        marks.append(mark)
    marked = [i for i, mark in enumerate(marks) if mark]
    for i, j in zip(marked, marked[1:]):
        if j - i <= VISIT_GAP:
            marks[i:j] = [True] * (j - i)
    return marks


# The window is a performance choice, not a cut-off in the method. If it does not
# contain the full context needed by the rules above we use the whole experiment.
_WINDOW = 64
_update_lock = threading.Lock()
# The last successful calculation in this process only. Neither restart nor switching
# experiments can inherit a partial calculation. The application is the sole DB writer.
_checkpoint: tuple[str, int, int, int] | None = None  # database, experiment, reading revision, max capture ID


def _tail_start(photos: list[dict], own: list[int], areas: dict[int, dict[int, float]]) -> int | None:
    """Earliest row to rewrite for one chronological append. None requests a full pass.

    A new exposure can only add the final 3-photo ramp. In turn, the eligibility of
    these three for visits can change, so the preceding VISIT_GAP eligible photos may
    need revising. Their own visit marks can depend on VISIT_GAP more predecessors.
    Verify a full median history for each tag used anywhere in those two ranges or
    the final three. Exclude the first two captures in the window from this proof:
    earlier exposures outside the window could change their ramp status.
    """
    captures = [i for i, p in enumerate(photos) if p["purpose"] == "capture"]
    if len(captures) < 5 or captures[-1] != len(photos) - 1:
        return None
    prior = [i for i in own if captures[2] <= i < captures[-3]]
    if len(prior) < 2 * VISIT_GAP:
        return None
    check_from = prior[-2 * VISIT_GAP]
    counts = Counter()
    for i in own:
        if i < captures[2]:
            continue
        tags = areas[photos[i]["id"]].keys()
        if i >= check_from and any(counts[tag] < VISIT_USUAL for tag in tags):
            return None
        counts.update(tags)
    return prior[-VISIT_GAP]


def _decisions(experiment_id: int, photos: list[dict], *, bounded: bool) -> list[dict] | None:
    """The same light, median and gap rules for a full or bounded calculation."""
    names = light_exclusions(photos)["exclusions"]
    # Three consecutive dark captures cannot extend a visit or change a prior light
    # decision. At dawn the ordinary history checks apply again.
    if bounded and names[-3:] == ["lights off"] * 3:
        return [{"capture_id": photos[-1]["id"], "name": "lights off", "norm_e": None, "limit_fraction": None}]
    lit = [i for i, p in enumerate(photos) if p["purpose"] == "capture" and names[i] is None]
    areas, shared = database.visit_inputs(experiment_id, [photos[i]["id"] for i in lit])
    own = [i for i in lit if photos[i]["id"] in areas]
    start = _tail_start(photos, own, areas) if bounded else 0
    if start is None:
        return None
    seen = visits([{"areas": areas[photos[i]["id"]], "shared_tray": photos[i]["id"] in shared} for i in own])
    for i, visit in zip(own, seen):
        if visit:
            names[i] = "visit"
    return [{"capture_id": photos[i]["id"], "name": names[i], "norm_e": None, "limit_fraction": None}
            for i in range(start, len(photos))]


def update(capture: dict) -> None:
    """Save exclusions for the whole experiment or a verified chronological append.

    A failed or interrupted update, an intervening reading, a gap in IDs, an older photo,
    or insufficient history forces a full calculation. Serialize calculations so a slower
    earlier pass never overwrites a later one. Never hold a SQLite transaction between
    queries or while computing medians. A light exclusion wins over a visit (17.9).
    """
    global _checkpoint
    experiment_id = capture.get("experiment_id")
    if not experiment_id:
        name = light_exclusions([capture])["exclusions"][0]
        database.record_exclusions(
            [{"capture_id": capture["id"], "name": name, "norm_e": None, "limit_fraction": None}],
            worked_out_at=datetime.now(UTC).isoformat())
        return
    with _update_lock:
        previous, _checkpoint = _checkpoint, None
        path = str(database.db_path())
        revision, last_read = database.reading_revision()
        current = capture["id"]
        rows = None
        if last_read == current and previous == (path, experiment_id, revision - 1, current - 1):
            photos = database.exclusion_photos(experiment_id, latest_id=current, limit=_WINDOW)
            if photos and photos[-1]["id"] == current:
                rows = _decisions(experiment_id, photos, bounded=len(photos) == _WINDOW)
        if rows is None:
            photos = database.exclusion_photos(experiment_id)
            rows = _decisions(experiment_id, photos, bounded=False)
        database.record_exclusions(rows, worked_out_at=datetime.now(UTC).isoformat(), experiment_id=experiment_id)
        if photos:
            _checkpoint = (path, experiment_id, revision, max(p["id"] for p in photos))
