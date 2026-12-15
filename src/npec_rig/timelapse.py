"""Time lapse videos of a tray or a cell over an experiment (#64).

The plan is in issue #64 (2026-11-20). Nothing is segmented again: each frame is drawn from a
photo and what its reading stored (outline, cells, areas, masks), and its numbers are those of
`tray_readings.capture_readings`, the same the Gallery shows.
"""
from __future__ import annotations

import json
import logging
import math
import multiprocessing
import os
import re
import resource
import secrets
import shutil
import subprocess
import sys
import threading
import zipfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import cv2
import numpy as np
from PIL import Image, ImageDraw

from npec_rig import captures, database, dwell, health, images, segmentation, tray_readings, validation_store
from npec_rig.calibration_store import calibration_for_photos
from npec_rig.tray_placement import nearest_slot
from npec_rig.text_render import text_layer
from npec_rig.tray_placement import TRAY_SIZE_MM

logger = logging.getLogger(__name__)

# Rig times are UTC; the chamber keeps Dutch local time (CLAUDE.md).
CHAMBER_TIME = ZoneInfo("Europe/Amsterdam")
# Frames per hour a request may ask for (Aaron, 2026-11-20).
PER_HOUR = (1, 2, 5)
# A tray with one of these is not where its reading says, or is not one tray (the trial of
# 2026-11-17, #64).
_NOT_USABLE = {"no tag", "tag seen, tray not found in the photo", "two tags in one tray outline"}
# The mask files of each overlay a video may show, by area method key (segmentation.mask_file).
MASK_KINDS = {"fixed": "", "grown": segmentation.GROWN_MASK}
# A request's tray_id for one video per tray, in one zip (Aaron, 2026-11-20).
ALL_TRAYS = "all"
# The cells a video may show: trays are 4 x 5, 2 x 2 or 1 x 1 (reference/trays.md).
_CELL = re.compile(r"^[A-D][1-5]$")
# Whole-tray frames: 2 px/mm, enough to see each plant (the trial: 610 x 732 px).
TRAY_PX_PER_MM = 2.0
# Cell frames: the cell's opening 300 px across, with half a cell around it, since potato leaves
# spread over the neighbours (the trial, #64).
CELL_PX, CELL_MARGIN = 300, 150
# The label under each frame: its lines, their height.
LABEL_LINES, LINE_PX = 4, 26
LABEL_SCALE = 0.55  # text_render's size: about 19 px


def _step(taken_at: str, per_hour: int) -> tuple:
    """The step of the clock a photo falls in: steps of 60 / per_hour minutes from each UTC hour."""
    t = datetime.fromisoformat(taken_at)
    return t.date(), t.hour, t.minute * per_hour // 60


def usable_tray(readings: dict | None, tray_id: int) -> dict | None:
    """Tray `tray_id` of a photo's readings (`capture_readings`) when a frame can be made of it:
    the photo has no exclusion, and the tray is placed by its own tag with an outline and cells.
    None otherwise."""
    if readings is None or readings["status"] != "read" or readings["exclusion"] is not None:
        return None
    trays = [t for t in readings["trays"] if t["tray_id"] == tray_id]
    if len(trays) != 1:
        return None
    tray = trays[0]
    if (tray["placement"] != "placed" or not tray["outline_px"] or not tray["cells"] or tray["not_counted"]
            or _NOT_USABLE & set(tray["warnings"]) or upright(tray) is None):
        return None
    return tray


def upright(tray: dict) -> tuple[np.ndarray, tuple[int, int]] | None:
    """The homography from full-size photo pixels to tray `tray` upright, cell A1 at the bottom
    left, at TRAY_PX_PER_MM, and the frame's size; None when it cannot be worked out. The corners
    of the tray's outline are matched one to one with its corner cells (A1, D1, D5 and A5 on a
    4 x 5 tray), so a turn in a shuffle does not turn the picture. A tray of one column or one row
    has no corner cells to turn it by, and a match that would mirror the picture is refused."""
    cells = {c["cell"]: c["centre_px"] for c in tray["cells"]}
    cols = sorted({name[0] for name in cells})
    rows = sorted({int(name[1:]) for name in cells})
    corner_names = [f"{cols[0]}{rows[0]}", f"{cols[-1]}{rows[0]}", f"{cols[-1]}{rows[-1]}", f"{cols[0]}{rows[-1]}"]
    if len(cols) < 2 or len(rows) < 2 or not set(corner_names) <= cells.keys():
        return None
    outline = np.asarray(tray["outline_px"], dtype=np.float64)
    order = [int(np.argmin(np.hypot(*(outline - cells[name]).T))) for name in corner_names]
    if len(set(order)) != 4:
        return None
    # In photo pixels (y down), A1 to D1 then A1 to A5 must turn the way right then up do.
    a1, d1, _, a5 = (np.asarray(cells[name], dtype=np.float64) for name in corner_names)
    u, v = d1 - a1, a5 - a1
    if u[0] * v[1] - u[1] * v[0] >= 0:
        return None
    w, h = TRAY_SIZE_MM[0] * TRAY_PX_PER_MM, TRAY_SIZE_MM[1] * TRAY_PX_PER_MM
    target = np.float32([[0, h], [w, h], [w, 0], [0, 0]])
    return cv2.getPerspectiveTransform(np.float32(outline[order]), target), (round(w), round(h))


def slot_layout(calibration: str | None) -> list[dict] | None:
    """The slots of the layout photos taken under `calibration` are read with: its newest twin's,
    else its own (as `tray_readings` reads them); None without one."""
    if not calibration:
        return None
    try:
        stem = calibration_for_photos(calibration)
        layout = validation_store.load_slot_layout(stem) or validation_store.load_slot_layout(calibration)
    except Exception:  # noqa: BLE001 -- no layout only leaves the map and the slot name out
        return None
    return layout["slots"] if layout else None


def _slots_over_time(positions: list[dict]) -> dict[int, tuple[str | None, str | None]]:
    """For each photo of one tray (`experiment_tray_positions`, oldest first), its slot (the
    nearest slot centre of its calibration's layout) and the last different slot it was in before,
    from the whole experiment (Aaron, 2026-11-20)."""
    layouts: dict[str | None, list[dict] | None] = {}
    out, now, before = {}, None, None
    for p in positions:
        if p["calibration"] not in layouts:
            layouts[p["calibration"]] = slot_layout(p["calibration"])
        slots = layouts[p["calibration"]]
        slot = nearest_slot(*p["centre_px"], slots)[0] if slots else None
        if slot is not None and now is not None and slot != now:
            before = now
        now = slot if slot is not None else now
        keep = slot is not None and before != slot
        out[p["capture_id"]] = (slot, before if keep else None)
    return out


_PLACE_NAME = re.compile(r"^(North|South) (\d+)$")


def _slot_places(slots: list[dict] | None) -> dict[str, tuple[int, int]] | None:
    """Each slot of a layout named like the table's ("North 1" to "North 6" over "South 1" to
    "South 6", north up the photo) as its (column, row) place on the table's grid; None for any
    other layout, and for none."""
    places = {}
    for slot in slots or []:
        m = _PLACE_NAME.match(slot["name"])
        if m is None:
            return None
        if int(m[2]) < 1:  # the table's slots are numbered from 1
            return None
        places[slot["name"]] = (int(m[2]) - 1, 0 if m[1] == "North" else 1)
    return places or None


def _grid_place(point: tuple[float, float], slots: list[dict], places: dict[str, tuple[int, int]]) -> tuple[float, float]:
    """Where a tray centred at `point` (photo pixels) is on the table's grid, as (column, row):
    snapped to a slot when the point lies inside its box, else between places, as far between as it
    lies between the real slot centres (a position on the grid, not a measurement of the table). A
    layout that is not a full grid has no between: the nearest slot."""
    for slot in slots:
        x0, y0, x1, y1 = slot["box"]
        if x0 <= point[0] <= x1 and y0 <= point[1] <= y1:
            return tuple(float(v) for v in places[slot["name"]])
    centre = {places[s["name"]]: np.asarray(s["centre"], dtype=float) for s in slots}
    columns = max(c for c, _ in centre) + 1
    rows = max(r for _, r in centre) + 1
    if rows != 2 or len(centre) != rows * columns or columns < 2:
        return tuple(float(v) for v in places[nearest_slot(*point, slots)[0]])
    north, south = [centre[(c, 0)] for c in range(columns)], [centre[(c, 1)] for c in range(columns)]
    middle = [(n + so) / 2 for n, so in zip(north, south)]
    if any(np.allclose(a, b) for a, b in zip(middle, middle[1:])) or any(np.allclose(n, so) for n, so in zip(north, south)):
        return tuple(float(v) for v in places[nearest_slot(*point, slots)[0]])  # slots at one centre: no line to place along
    p = np.asarray(point, dtype=float)
    best = None  # (distance, segment, position along it)
    for i in range(columns - 1):
        a, b = middle[i], middle[i + 1]
        t = float(np.dot(p - a, b - a) / np.dot(b - a, b - a))
        clamped = min(max(t, 0.0), 1.0)
        distance = float(np.linalg.norm(p - (a + clamped * (b - a))))
        beyond = (i == 0 and t < 0) or (i == columns - 2 and t > 1)  # past either end: carry on in line
        if best is None or distance < best[0]:
            best = (distance, i, t if beyond else clamped)
    _, i, t = best
    top, bottom = north[i] + t * (north[i + 1] - north[i]), south[i] + t * (south[i + 1] - south[i])
    v = float(np.dot(p - top, bottom - top) / np.dot(bottom - top, bottom - top))
    return i + t, v


def _turn(tray: dict) -> int | None:
    """How far a tray lies turned clockwise from upright, in quarter turns (0, 90, 180 or 270),
    from the corner of the tray, as seen in the photo, that holds its tag: SW upright, NW 90, NE 180,
    SE 270 (Aaron, 2026-12-03: quarter turns only). None for a tray with no tag cell."""
    tag = next((c["centre_px"] for c in tray["cells"] if c["holds"] == "tag"), None)
    if tag is None:
        return None
    west, north = tag[0] < tray["centre_px"][0], tag[1] < tray["centre_px"][1]
    return {(True, False): 0, (True, True): 90, (False, True): 180, (False, False): 270}[(west, north)]


def _smooth(frames: list[dict], tray_id: int) -> None:
    """Give each frame `map_trays`: every tray seen in its photo, in its place on the table's grid
    (`_grid_place`) found from the tray's own centre in that photo, a slot's place or between places
    (the stored `slot` is empty since #331, Aaron, 2026-12-03). The place is not smoothed: a tray
    between places is drawn at its own place in every frame. A tray moves, for the "was" outline, at
    the frame its nearest slot changes, with no distance or time threshold. A frame whose layout
    is not the table's has none. Each tray also has its `turn` (`_turn`). The video's tray also gets
    the place and turn of its stay before (`previous_place`), when that stay was in the video. A tray with `not_counted` reasons (two
    trays carry its tag) is left out of the frame, as `experiment_tray_positions` does."""
    stays: dict[int, list[list]] = {}  # tray ID: its stays, each a list of (frame index, place)
    last: dict[int, str | None] = {}
    for i, frame in enumerate(frames):
        frame["map_trays"] = []
        positions = frame.pop("map_positions")
        places = _slot_places(frame["slots"])
        if places is None:
            continue
        for tid, centre, turn in positions:
            # A stay is the run of frames in one nearest slot, the rule the frame's "Slot:" text uses
            # (`_slots_over_time`), not whether the tray lies inside the slot's box: a tray at the edge of
            # its box, in and out by the noise of the reading, has not moved.
            slot, place = nearest_slot(*centre, frame["slots"])[0], _grid_place(centre, frame["slots"], places)
            if tid not in stays or slot != last[tid]:
                stays.setdefault(tid, []).append([])
            stays[tid][-1].append((i, place, turn))
            last[tid] = slot
    for tid, runs in stays.items():
        for k, run in enumerate(runs):
            for n, (i, place, turn) in enumerate(run):
                frames[i]["map_trays"].append({"tray_id": tid, "place": place, "turn": turn, "video": tid == tray_id})
                if tid == tray_id:
                    # Frames since the move, for the fade; a move before the video started is
                    # not counted in frames, so its earlier place is not drawn.
                    frames[i]["previous_place"] = runs[k - 1][-1][1:] if k else None
                    frames[i]["since_move"] = n if k else None


def choose_frames(experiment_id: int, *, tray_id: int, start: datetime, end: datetime, per_hour: int,
                  mask: str | None = None, cell: str | None = None, compact: bool = False) -> dict:
    """The photos of tray `tray_id` that become frames, from `start` up to `end`: in each step of
    the clock (`per_hour` steps an hour), the first photo with a usable tray (`usable_tray`) and,
    with `mask` (a key of MASK_KINDS), that mask saved: a photo read before grow from leaf cores
    was run has none (#64); with `cell`, a tray that has that cell.
    `frames`: one dict per frame, oldest first, with the photo's `capture` row, its `readings` and
    the `tray`, its calibration's `slots`, the tray's `slot` and `previous_slot` (`_slots_over_time`)
    and `gap_minutes`, the lit time skipped just before it. `skipped`: the steps that had photos but none usable, not counting steps with the
    lights off in every photo. The encoder asks for `compact` frames: keep the chosen tray
    and map positions but drop the full `readings` (up to 240 cells per frame)."""
    if per_hour not in PER_HOUR:
        raise ValueError(f"per_hour must be one of {PER_HOUR}")
    first, last = start.isoformat(), end.isoformat()
    by_step: dict[tuple, list[dict]] = {}
    positions = database.experiment_tray_positions(experiment_id, tray_id=tray_id, end=last)
    slots = _slots_over_time(positions)
    del positions
    for capture in database.captures_in_range(experiment_id, first, last):
        if capture["id"] in slots:
            by_step.setdefault(_step(capture["taken_at"], per_hour), []).append(capture)
    locations = dwell.LocationFinder()
    layouts: dict[str | None, list[dict] | None] = {}
    frames, skipped, gap = [], 0, 0  # gap: lit steps skipped since the last frame
    unreadable = []
    for step in sorted(by_step):
        dark = True
        for capture in by_step[step]:
            try:
                readings = tray_readings.capture_readings(capture, history=False, locations=locations)
            except OSError as exc:
                # The photo's file cannot be read (its size is read for the table location): left
                # out and named, never failing the video (#503).
                unreadable.append(_left_out(capture, exc))
                continue
            tray = usable_tray(readings, tray_id)
            if tray is not None and mask is not None and not segmentation.mask_file(capture["path"], MASK_KINDS[mask]).exists():
                tray = None
            if tray is not None and cell is not None and not any(c["cell"] == cell for c in tray["cells"]):
                tray = None
            if tray is not None:
                slot, previous = slots.get(capture["id"], (None, None))
                if capture["calibration"] not in layouts:
                    layouts[capture["calibration"]] = slot_layout(capture["calibration"])
                positions = [
                    (t["tray_id"], t["centre_px"], _turn(t)) for t in readings["trays"]
                    if t["tray_id"] is not None and t["placement"] == "placed" and not t["not_counted"]
                ]
                frame = {"capture": capture, "tray": tray, "slots": layouts[capture["calibration"]],
                         "slot": slot, "previous_slot": previous, "gap_minutes": gap * 60 // per_hour,
                         "map_positions": positions}
                if not compact:
                    frame["readings"] = readings
                frames.append(frame)
                gap = 0
                break
            dark = dark and readings is not None and readings["exclusion"] == "lights off"
        else:
            skipped += 0 if dark else 1
            gap += 0 if dark else 1
    _smooth(frames, tray_id)
    return {"frames": frames, "skipped": skipped, "unreadable": unreadable}


def _left_out(capture: dict, exc: Exception) -> dict:
    """A photo left out of a video because it could not be read: its path, its time and why."""
    logger.warning("Time lapse frame of %s left out: %s", capture["path"], exc)
    return {"path": capture["path"], "taken_at": capture["taken_at"], "reason": str(exc) or type(exc).__name__}


# A cell's status in the Gallery's words (#364).
CELL_WORDS = {"tag": "Tag", "missing": "Missing", "leaves over other cells": "Leaves over other cells"}


def _cell_area(cell: dict, m: dict) -> str:
    """A cell's area by method `m` as the Gallery words it: the area of a plant, else its status."""
    status, area = cell.get(m["cell_status"]), cell.get(m["cell_area"])
    if status is None:
        return "not worked out"
    if status == "plant":
        return f"{round(area):,} mm²"
    word = CELL_WORDS.get(status, status)
    return f"{word}, {round(area):,} mm²" if status == "leaves over other cells" and area is not None else word


def _duration(minutes: int) -> str:
    """Minutes in hours and minutes: "2 h", "1 h 12 min", "12 min"."""
    hours, rest = divmod(minutes, 60)
    return " ".join([*([f"{hours} h"] if hours else []), *([f"{rest} min"] if rest else [])])


def _slot_words(frame: dict, band_slot: str | None) -> str | None:
    """The one slot a frame names. The band's slot (the validation's) when the frame has a band,
    so "Slot:" and the band agree (#502); else the calibration layout's. "was X" comes from the
    calibration layout, so it is kept only when that layout names the same current slot."""
    layout_slot, previous = frame.get("slot"), frame.get("previous_slot")
    slot = band_slot or layout_slot
    if not slot:
        return None
    return f"{slot} (was {previous})" if previous and slot == layout_slot else slot


def frame_values(experiment: dict, frame: dict, *, method: str, cell: str | None = None) -> dict:
    """What frame `frame` (from `choose_frames`) of `experiment` says, in the Gallery's words: the
    time in UTC and in chamber time, the day of the experiment (day 1 is its first 24 h), the area
    method's name, the tray's plant area by it, and the band of the tray's slot or the reason there
    is none. `method` is the key of one of `tray_readings.AREA_METHODS`. With `cell`, the area or
    status of that cell, and the tray's slot band labelled as the slot's: validation measures
    slots, not cells (Aaron, 2026-11-20)."""
    m = next(m for m in tray_readings.AREA_METHODS if m["key"] == method)
    taken = datetime.fromisoformat(frame["capture"]["taken_at"])
    started = datetime.fromisoformat(experiment["periods"][0]["started_at"])
    tray = frame["tray"]
    area = tray[m["area"]]
    floor = tray[m["floor"]] if m["floor"] else None
    if area is None:
        area_text = "not worked out"
    elif floor is not None and area < floor:
        area_text = f"under {floor} mm²"
    else:
        area_text = f"{round(area):,} mm²"
    if cell is not None:
        area_text = _cell_area(next(c for c in tray["cells"] if c["cell"] == cell), m)
    band = tray["uncertainty"]
    band_text = f"±{band['band_pct']:.1f}%, {band['slot']}" if band["band_pct"] is not None else band["reason"]
    return {
        # An experiment with no name is named by its start, as researchers need not type one.
        "experiment": experiment.get("name") or f"Experiment of {started:%Y-%m-%d %H:%M} UTC",
        "utc": f"{taken:%Y-%m-%d %H:%M} UTC",
        "chamber": f"{taken.astimezone(CHAMBER_TIME):%H:%M} chamber time",
        "day": (taken - started).days + 1,
        "tray_id": tray["tray_id"],
        "cell": cell,
        "method": m["name"],
        "area": area_text,
        "band": band_text,
        "band_label": "Slot band, flat objects at tray-top height" if cell else "Scale error at tray top",
        # The tray's warnings a researcher acts on, in the Gallery's words: names that may be
        # swapped (#385); mats laid over the soil, persistent from the first photo it was read in,
        # by either method, since it changes every method's area at the edge (#424); and, by grow
        # from leaf cores only, the per-photo soil-hidden notice itself (#373). Names first: they
        # bear on every number of the video.
        "warnings": [w for w in tray["warnings"] if w.startswith("names may be swapped since")]
        + [w for w in tray["warnings"] if w.startswith(tray_readings.MATS_SINCE_PREFIX)]
        + [w for w in tray["warnings"] if w in (segmentation.SOIL_HIDDEN, tray_readings.GROWN_NOT_WORKED_OUT) and method == "grown"]
        + ([f"gap: {_duration(frame['gap_minutes'])} without a usable photo"] if frame.get("gap_minutes") else [])
        # The Gallery's image label (PARTLY OUTSIDE) comes from this same warning (tray_placement.py).
        + [w for w in tray["warnings"] if w == "partly outside the photo"],
        # In words as well as on the map: never colour alone.
        "slot": _slot_words(frame, band["slot"]),
    }


# Marks on rig photos are magenta, never cyan, which blends with the blue trays (Aaron, 2026-11-06).
MAGENTA = np.array([255, 0, 255], dtype=np.float32)


def _overlay(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The mask's edge in magenta and a light magenta fill inside it, as in the trial (#64)."""
    out = rgb.astype(np.float32)
    out[mask] = 0.75 * out[mask] + 0.25 * MAGENTA
    m8 = mask.view(np.uint8)
    edge = cv2.dilate(m8 - cv2.erode(m8, np.ones((3, 3), np.uint8)), np.ones((2, 2), np.uint8)) > 0
    out[edge] = MAGENTA
    return out.astype(np.uint8)


def cell_upright(tray: dict, cell: str) -> tuple[np.ndarray, tuple[int, int]]:
    """The homography from full-size photo pixels to cell `cell` of tray `tray` upright, its
    opening CELL_PX across and CELL_MARGIN around it, and the frame's size. The cell's corners are
    ordered through the tray's own turn (`upright`), so the cell is never turned or mirrored."""
    tray_h, _ = upright(tray)
    corners = np.asarray(next(c for c in tray["cells"] if c["cell"] == cell)["corners_px"], dtype=np.float32)
    up = cv2.perspectiveTransform(corners.reshape(-1, 1, 2), tray_h).reshape(-1, 2)
    # Upright (y down): top left has the smallest x + y, bottom right the largest; top right the
    # largest x - y, bottom left the smallest.
    total, diff = up.sum(axis=1), up[:, 0] - up[:, 1]
    order = [np.argmin(total), np.argmax(diff), np.argmax(total), np.argmin(diff)]
    m, n = CELL_MARGIN, CELL_MARGIN + CELL_PX
    target = np.float32([[m, m], [n, m], [n, n], [m, n]])
    size = CELL_PX + 2 * CELL_MARGIN
    return cv2.getPerspectiveTransform(corners[order], target), (size, size)


# The table map under each frame's label (Aaron, 2026-11-20), at most 240 px across (#642). Colours
# with words beside them in the label (the slot names), never colour alone. The label's "Slot:" is the
# tray's nearest slot; a tray lying between places is drawn between them, so the map says more.
MAP_WIDTH_PX, MAP_HEIGHT_PX = 240, 120
# The strip under the label that holds the map, the slot and the warnings: the same height on every
# frame, as a video's frames must all be one size.
STRIP_PX, STRIP_SCALE, STRIP_LINE_PX = MAP_HEIGHT_PX + 12, 0.42, 24
MAP_NOW = (30, 110, 255)
MAP_TABLE, MAP_TABLE_EDGE, MAP_OTHER, MAP_TRAY_EDGE = (245, 245, 245), (120, 120, 120), (205, 205, 205), (140, 140, 140)
# The map is a drawing of the table's grid of places, not the photo: every tray one size, the places
# a tight grid (a gap of 6% of a tray between neighbours, Aaron, 2026-12-03), half a tray of table
# round the grid.
MAP_GAP, MAP_MARGIN = 0.06, 0.4
# After a move, the video's tray's earlier place is outlined in dark grey that fades to the others'
# light grey over this many frames (2 s of playback at FPS 12), then is not drawn until the next
# move. A choice about the look of the video (Aaron, 2026-12-03), not a measurement limit.
MAP_BEFORE = (80, 80, 80)
OLD_SLOT_FADE_FRAMES = 24
TRAY_ASPECT = TRAY_SIZE_MM[1] / TRAY_SIZE_MM[0]


def draw_map(frame: dict) -> Image.Image | None:
    """A small drawing of the table for frame `frame` (from `choose_frames`): its grid of places
    (`_slot_places`), every tray seen in the frame's photo (`_smooth`) as a box of one size in
    its place, the video's tray bright blue and the others light grey, and after a move the video's
    tray's earlier place outlined in dark grey, fading to light grey over OLD_SLOT_FADE_FRAMES.
    None when the frame's slot layout is not the table's."""
    places = _slot_places(frame.get("slots"))
    if places is None:
        return None
    columns, rows = max(c for c, _ in places.values()) + 1, max(r for _, r in places.values()) + 1
    pitch_u, pitch_v = 1 + MAP_GAP, TRAY_ASPECT * (1 + MAP_GAP)  # in tray widths
    width_u = (columns - 1) * pitch_u + 1 + 2 * MAP_MARGIN
    height_v = (rows - 1) * pitch_v + TRAY_ASPECT + 2 * MAP_MARGIN
    k = min(MAP_WIDTH_PX / width_u, MAP_HEIGHT_PX / height_v)
    image = Image.new("RGB", (round(width_u * k), round(height_v * k)), MAP_TABLE)
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, 0, image.width - 1, image.height - 1], outline=MAP_TABLE_EDGE)

    def corners(place, turn, local):
        """The map points of `local` (tray widths from the tray's centre, upright), turned clockwise
        by `turn` degrees about the tray's centre in `place`."""
        cx = (place[0] * pitch_u + 0.5 + MAP_MARGIN) * k
        cy = (place[1] * pitch_v + TRAY_ASPECT / 2 + MAP_MARGIN) * k
        # A tray found further out than the table's margin is drawn at the edge of the map, whole:
        # a box turned a quarter lies across, so its room is the box turned.
        half_x, half_y = ((TRAY_ASPECT, 1) if (turn or 0) % 180 == 90 else (1, TRAY_ASPECT))
        half_x, half_y = half_x * k / 2 + 2, half_y * k / 2 + 2
        cx, cy = min(max(cx, half_x), image.width - half_x), min(max(cy, half_y), image.height - half_y)
        a = math.radians(turn or 0)
        return [(cx + (x * math.cos(a) - y * math.sin(a)) * k, cy + (x * math.sin(a) + y * math.cos(a)) * k) for x, y in local]

    body = [(-0.5, -TRAY_ASPECT / 2), (0.5, -TRAY_ASPECT / 2), (0.5, TRAY_ASPECT / 2), (-0.5, TRAY_ASPECT / 2)]

    def tray(place, turn, fill):
        draw.polygon(corners(place, turn, body), fill=fill, outline=MAP_TRAY_EDGE)
        if turn is None:
            return
        # The dot at the corner where the tag lies: the tray's own lower left (A1), turned with it.
        side = 0.25
        for inset, colour in ((0, (255, 255, 255)), (0.16 * side, (0, 0, 0))):
            x0, x1, y1, y0 = -0.5 + inset, -0.5 + side - inset, TRAY_ASPECT / 2 - inset, TRAY_ASPECT / 2 - side + inset
            draw.polygon(corners(place, turn, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]), fill=colour)

    trays = frame.get("map_trays", [])
    for t in trays:
        if not t["video"]:
            tray(t["place"], t["turn"], MAP_OTHER)
    for t in trays:
        if t["video"]:
            tray(t["place"], t["turn"], MAP_NOW)
    fade = frame.get("since_move")
    if frame.get("previous_place") and fade is not None and fade < OLD_SLOT_FADE_FRAMES:
        # On top, so it shows when another tray has taken the place. From full dark grey at the
        # move to the light grey of the other trays, linearly.
        t = fade / OLD_SLOT_FADE_FRAMES
        colour = tuple(round(b * (1 - t) + c * t) for b, c in zip(MAP_BEFORE, MAP_OTHER))
        place, turn = frame["previous_place"]
        draw.polygon(corners(place, turn, body), outline=colour, width=3)
    return image


def draw_frame(frame: dict, values: dict, *, mask: str | None = None, cell: str | None = None) -> Image.Image:
    """Frame `frame` (from `choose_frames`) as a picture: its tray upright (`upright`) with, when
    `mask` is a key of MASK_KINDS, that mask over it, and under it the label of `values`
    (`frame_values`). With `cell`, that cell alone (`cell_upright`). The photo is decoded at half size, enough for 2 px/mm and a quarter of the
    memory of a full-size decode."""
    homography, (w, h) = upright(frame["tray"]) if cell is None else cell_upright(frame["tray"], cell)
    path = frame["capture"]["path"]
    file = captures.photo_file(path)
    if file is None:
        raise FileNotFoundError(f"the photo {path} is not on disk")
    with Image.open(file) as photo:
        full_w, _ = photo.size
        photo.draft("RGB", (photo.width // 2, photo.height // 2))
        rgb = np.asarray(photo.convert("RGB"))
    scale = rgb.shape[1] / full_w
    tray = cv2.warpPerspective(rgb, homography @ np.diag([1 / scale, 1 / scale, 1.0]), (w, h), flags=cv2.INTER_AREA)
    if mask is not None:
        saved = segmentation.load_mask(path, MASK_KINDS[mask])
        if saved is not None:
            m_scale = saved.shape[1] / full_w
            m = cv2.warpPerspective(saved.view(np.uint8), homography @ np.diag([1 / m_scale, 1 / m_scale, 1.0]),
                                    (w, h), flags=cv2.INTER_NEAREST) > 0
            tray = _overlay(tray, m)
    label_h = LABEL_LINES * LINE_PX + 8
    canvas = np.full((h + label_h + STRIP_PX, w, 3), 255, dtype=np.uint8)
    canvas[:h] = tray
    lines = [
        f"{values['experiment']}   Tray {values['tray_id']}" + (f"   Cell {values['cell']}" if values.get("cell") else "")
        + f"   Day {values['day']}",
        f"{values['utc']}   {values['chamber']}",
        f"{values['method']}: {values['area']}",
        f"{values['band_label']}: {values['band']}",
    ]
    # The strip: the table map on the left, the slot and the warnings in words beside it.
    top, left = h + label_h, 8
    drawn = draw_map(frame)
    if drawn is not None:
        table = np.asarray(drawn)
        canvas[top:top + table.shape[0], 8:8 + table.shape[1]] = table
        left = 8 + table.shape[1] + 12
    side = [f"Slot: {values['slot'] or 'not known'}", *values.get("warnings", [])]
    with text_layer(canvas) as text:
        for i, line in enumerate(lines):
            text.text(line, (8, h + (i + 1) * LINE_PX), LABEL_SCALE, (20, 20, 20))
        for i, line in enumerate(side[:STRIP_PX // STRIP_LINE_PX]):
            text.text(line, (left, top + (i + 1) * STRIP_LINE_PX - 6), STRIP_SCALE, (150, 0, 0) if i else (20, 20, 20))
    return Image.fromarray(canvas)


def experiment_trays(experiment_id: int, *, start: datetime | None = None, end: datetime | None = None) -> list[int]:
    """The tray IDs for the page's list: every tray read in any of the experiment's photos, lowest
    first, so a tray harvested early and the trays of an experiment that ended in the dark are
    listed (#639, #624). The Growth tab's query (#613): it reads every tray reading of the
    experiment. For experiment 18's 47,457 photos on ac-testing (Pi 5, 4 GB, idle, 2026-12-03):
    1.95 s the first time the file is read, 0.18 s after; the newest-200-photos list it replaces
    took 0.47 s. With `start` and
    `end`, every tray found in any photo taken from `start` up to `end`, which is what the all-trays
    zip holds (#502)."""
    if start is not None and end is not None:
        return database.positioned_trays_in_range(experiment_id, start.isoformat(), end.isoformat())
    return database.experiment_tray_ids(experiment_id)


# --- The video job ---------------------------------------------------------------------------------
# Frames per second of every video, as the trial's (#64): 417 hourly frames play in about 35 s.
FPS = 12
# The trial's whole-tray video: 17,924,271 bytes for 417 frames (#64, 2026-11-17). An estimate
# from that one video, not a measurement of this one.
TRIAL_BYTES_PER_FRAME = 42_984
# The child making a video may reserve at most this much memory, so a large request fails alone
# and never stops the camera (#430). 1.5 GiB: the largest video child VmPeak measured on
# development was 1.15 GiB (whole tray, 5 photos an hour, with the mask), plus 25 %, rounded up
# to a multiple of 256 MiB; ffmpeg's own VmPeak was 0.74 GiB. Metrology log 52, issue #503. The
# 25 % is a decision, not a measurement.
MEMORY_LIMIT_BYTES = 1536 * 1024**2
# An id is the time a video was started, to the microsecond so ids sort by it (to the second
# before 2026-11-20 evening, still read), and a random part.
_ID = re.compile(r"^\d{8}T\d{6}(\d{6})?-[0-9a-f]{6}$")


class VideoBusy(RuntimeError):
    """A video is being made: one at a time, so another person's is never cancelled."""


class VideoUnavailable(RuntimeError):
    """Videos cannot be made on this rig: the reason, in words."""


class VideoRefused(RuntimeError):
    """Another job that reads every photo is running: an export or a Reprocess (#503). The reason,
    in words."""


def videos_root() -> Path:
    """Where videos are made and kept until downloaded: beside the derived images, not in their
    store, whose start-up sweep removes every file its index does not know (images.py)."""
    return images.derived_root().parent / "timelapse"


def disk_refusal(estimate_bytes: int, free_bytes: int, now: float) -> str | None:
    """Why a video of about `estimate_bytes` is refused, or None: it would leave the data folder
    the yellow disk warning's days or fewer at the rate photos are written (#307, Aaron, 2026-11-20),
    or the yellow warning's free space or less (#506). The reason names whichever warns."""
    after = health.disk_headroom(health.db_path().parent, free_bytes - estimate_bytes, now)
    if after["level"] == "ok":
        return None
    if after["level_reason"] == "days" and after["days_left"] is not None:
        days = max(after["days_left"], 0.0)
        return (f"This video would leave about {days:.0f} days of disk space, and the rig warns at "
                f"{health.DISK_YELLOW_DAYS:.0f}. Choose fewer frames or a shorter time.")
    gb = max(after["free_bytes"], 0) / 1e9
    return (f"This video would leave about {gb:.1f} GB of disk space, and the rig warns under "
            f"{health.DISK_YELLOW_BYTES / 1e9:.0f} GB. Choose fewer frames or a shorter time.")


def estimate_bytes(request: dict) -> int:
    """An upper estimate of a video's size before its frames are chosen: one frame per step of
    the time asked for, at the trial's size per frame (TRIAL_BYTES_PER_FRAME)."""
    hours = (datetime.fromisoformat(request["end"]) - datetime.fromisoformat(request["start"])).total_seconds() / 3600
    trays = len(experiment_trays(request["experiment_id"], start=datetime.fromisoformat(request["start"]),
                                 end=datetime.fromisoformat(request["end"]))) if request["tray_id"] == ALL_TRAYS else 1
    return int(max(hours, 0) * request["per_hour"]) * TRIAL_BYTES_PER_FRAME * trays


def unavailable() -> str | None:
    """Why no video can be made on this rig, or None when one can."""
    return None if shutil.which("ffmpeg") else "ffmpeg is not installed on this rig, so videos cannot be made."


_lock = threading.Lock()
_running: dict = {}
# For tests only (#503): with this set to a file path, the video's child process waits, its
# progress still "choosing" so being_made() names it, until that file exists or TEST_HOLD_LIMIT_S
# has passed, before it chooses or draws any frame. Unset, as on every rig, it does nothing.
TEST_HOLD_ENV = "NPEC_RIG_TEST_TIMELAPSE_HOLD"
TEST_HOLD_LIMIT_S = 60.0
# ffmpeg is stopped when it takes no frame for this long, or does not finish this long after the
# last one, so a stuck ffmpeg never holds exports and Reprocess back (#503). A choice with room to
# spare, not a measurement: a frame is encoded in well under a second. For tests only, the child
# reads a shorter one from TEST_STALL_ENV, as a spawned child sees no monkeypatch.
FFMPEG_STALL_S = 30.0
TEST_STALL_ENV = "NPEC_RIG_TEST_FFMPEG_STALL_S"


def _test_hold() -> None:
    release = os.environ.get(TEST_HOLD_ENV)
    if not release:
        return
    deadline = time.monotonic() + TEST_HOLD_LIMIT_S
    while not Path(release).exists() and time.monotonic() < deadline:
        time.sleep(0.02)


# Set in the video child's environment only (#503). numpy and OpenCV each bundle an OpenBLAS that,
# as it loads, starts a thread per core and reserves memory for each: on a 16-core machine, 31
# threads and 3.1 GB of address space after importing this module, past MEMORY_LIMIT_BYTES before
# a frame is drawn. With this: 1 thread, 0.4 GB. Both read OPENBLAS_NUM_THREADS (VmSize and
# Threads in /proc/self/status, 2026-11-24, a development check on the controller).
CHILD_ENV = {"OPENBLAS_NUM_THREADS": "1"}


@contextmanager
def _child_environment():
    """CHILD_ENV in this process's environment while a child is spawned, which copies it; the
    server's own environment as it was afterwards."""
    before = {name: os.environ.get(name) for name in CHILD_ENV}
    os.environ.update(CHILD_ENV)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def start(request: dict) -> dict:
    """Start making the video of `request` (experiment_id, tray_id, start, end, per_hour,
    method, and optionally cell and mask, true to show the method's mask) in a child process: its id. The finished video of an earlier request is removed
    first, so the rig holds one at a time. Raises VideoRefused while an export or a Reprocess runs,
    VideoUnavailable, VideoBusy, or ValueError for a request that cannot be made."""
    if request["per_hour"] not in PER_HOUR:
        raise ValueError(f"per_hour must be one of {PER_HOUR}")
    if not any(m["key"] == request["method"] for m in tray_readings.AREA_METHODS):
        raise ValueError(f"unknown area method {request['method']!r}")
    if datetime.fromisoformat(request["start"]) >= datetime.fromisoformat(request["end"]):
        raise ValueError("The time asked for ends before it starts.")
    if request["tray_id"] == ALL_TRAYS and request.get("cell") is not None:
        raise ValueError("A cell video is of one tray: choose a tray, not All trays.")
    if request.get("cell") is not None and not _CELL.match(request["cell"]):
        raise ValueError(f"No tray has a cell {request['cell']!r}.")
    database.get_experiment(request["experiment_id"])  # LookupError when there is none
    # Before the ffmpeg and disk checks: one job that reads every photo at a time (#503).
    if database.unfinished_export() is not None:
        raise VideoRefused("An export is being prepared. Make the video when it is done.")
    if database.running_reprocess_run() is not None:
        raise VideoRefused("A Reprocess is running. Make the video when it is done.")
    reason = unavailable() or disk_refusal(
        estimate_bytes(request), shutil.disk_usage(health.db_path().parent).free, time.time())
    if reason:
        raise VideoUnavailable(reason)
    with _lock:
        if being_made() is not None:
            raise VideoBusy("A video is being made. Try again when it is done.")
        clear(finished=True)
        video_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%f}-{secrets.token_hex(3)}"
        folder = videos_root() / video_id
        folder.mkdir(parents=True)
        _write_progress(folder, {"state": "choosing", "request": request})
        # Spawned, never forked: the server runs threads (camera_process.py).
        process = multiprocessing.get_context("spawn").Process(
            target=_make, args=(request, str(folder)), name=f"timelapse-{video_id}", daemon=True)
        with _child_environment():
            process.start()
        _running.update(id=video_id, process=process)
    return {"id": video_id}


def progress(video_id: str) -> dict:
    """Where video `video_id` is: `state` choosing, drawing, ready, failed, replaced (a newer
    video was started: `newer` is its id), or gone, with the frames chosen, done and skipped,
    the photos that could not be read (`unreadable`, and `unreadable_photos`: path, taken_at,
    reason), and the estimated size."""
    folder = _folder(video_id)
    try:
        state = json.loads((folder / "progress.json").read_text())
    except (OSError, ValueError):
        newest = _newest()
        # Ids sort by the time they were started: a newer one replaced this one.
        if _ID.match(video_id) and newest is not None and newest > video_id:
            return {"state": "replaced", "newer": newest}
        return {"state": "gone"}
    if state["state"] in ("choosing", "drawing"):
        process = _running.get("process") if _running.get("id") == video_id else None
        if process is None or not process.is_alive():
            state = {**state, "state": "failed", "error": "The video was stopped before it was finished."}
    return state


def video_file(video_id: str) -> Path | None:
    """The finished video `video_id` (an mp4, or a zip of one mp4 per tray), or None."""
    if progress(video_id)["state"] != "ready":
        return None
    return next((f for f in (_folder(video_id) / "video.mp4", _folder(video_id) / "video.zip") if f.exists()), None)


def latest() -> dict | None:
    """The rig's latest video, as `progress` gives it with its `id`, or None: a page opened again
    shows it, so leaving the page loses nothing (Aaron, 2026-11-20)."""
    newest = _newest()
    return {"id": newest, **progress(newest)} if newest else None


def _newest() -> str | None:
    root = videos_root()
    ids = sorted(f.name for f in root.iterdir() if f.is_dir() and _ID.match(f.name)) if root.exists() else []
    return ids[-1] if ids else None


def clear(*, finished: bool = False) -> None:
    """Remove every video that can never finish, cut off by a stop (at app start). With `finished`,
    the finished one too (when a new one is started). A video is kept until the next one is
    started, through its downloads and restarts (Aaron, 2026-11-20). One being made stays."""
    root = videos_root()
    if not root.exists():
        return
    making = being_made()
    for folder in root.iterdir():
        if folder.name == making:
            continue
        if folder.is_dir() and not finished and progress(folder.name)["state"] == "ready":
            continue
        shutil.rmtree(folder, ignore_errors=True) if folder.is_dir() else folder.unlink(missing_ok=True)


def being_made() -> str | None:
    """The id of the video being made, or None. Its process may outlive its last frame by a moment:
    a video is being made while its progress says so and its process is alive. Exports and
    Reprocess runs ask this before they start: one job that reads every photo at a time (#503)."""
    process, video_id = _running.get("process"), _running.get("id")
    if process is None or not process.is_alive():
        return None
    try:
        state = json.loads((_folder(video_id) / "progress.json").read_text())["state"]
    except (OSError, ValueError, KeyError):
        return None
    return video_id if state in ("choosing", "drawing") else None


def being_made_for(experiment_id: int) -> bool:
    """Whether the video being made is of `experiment_id`'s photos: Purge waits for it (#490)."""
    video_id = being_made()
    if video_id is None:
        return False
    try:
        request = json.loads((_folder(video_id) / "progress.json").read_text())["request"]
    except (OSError, ValueError, KeyError):
        return True  # being made, but its request cannot be read: wait rather than delete under it
    return request.get("experiment_id") == experiment_id


def _folder(video_id: str) -> Path:
    if not _ID.match(video_id):
        return videos_root() / "not-a-video"
    return videos_root() / video_id


def _write_progress(folder: Path, state: dict) -> None:
    tmp = folder / "progress.json.tmp"
    tmp.write_text(json.dumps(state))
    os.replace(tmp, folder / "progress.json")


def _stall_s() -> float:
    return float(os.environ.get(TEST_STALL_ENV) or FFMPEG_STALL_S)


def _feed(encoder: subprocess.Popen, data: bytes) -> None:
    """Write one frame to ffmpeg. A write blocks while ffmpeg takes nothing (a frame is far larger
    than the pipe), so if it has not ended in _stall_s() ffmpeg is killed, which ends it with
    BrokenPipeError: no write waits for ever."""
    watchdog = threading.Timer(_stall_s(), encoder.kill)
    watchdog.start()
    try:
        encoder.stdin.write(data)
    finally:
        watchdog.cancel()


def _stopped(encoder: subprocess.Popen) -> RuntimeError:
    """ffmpeg stopped taking frames: it exited, closed its input, or took none or did not finish
    for _stall_s(). It is killed and waited for; the failure, in words, with what ffmpeg said."""
    encoder.kill()
    _, err = encoder.communicate()
    said = err.decode(errors="replace").strip()[-300:]
    return RuntimeError(f"ffmpeg stopped taking frames{': ' + said if said else ', and was stopped.'}")


def _encode(experiment: dict, frames: list[dict], request: dict, mask: str | None, target: Path, done) -> tuple[int, list[dict]]:
    """Draw each of `frames` and pipe it to ffmpeg, writing the video `target`. A photo that cannot
    be read or drawn is left out and the video goes on (Aaron, #503). `done(i, unreadable)` is
    called after each frame. The frames drawn, and the photos left out: path and reason. Frames
    never touch the disk."""
    encoder, drawn, unreadable = None, 0, []
    try:
        for i, frame in enumerate(frames):
            try:
                values = frame_values(experiment, frame, method=request["method"], cell=request.get("cell"))
                image = draw_frame(frame, values, mask=mask, cell=request.get("cell"))
            except OSError as exc:
                # The photo is not on disk, or cannot be decoded: PIL raises OSError for a file it
                # cannot identify or one cut short. Any other error (the memory limit, rig.db, the
                # code) is not the photo's and fails the video, in its own words (_failure).
                unreadable.append(_left_out(frame["capture"], exc))
                done(i + 1, unreadable)
                continue
            if encoder is None:
                # Started at the first frame that draws: its size is the video's.
                encoder = subprocess.Popen(
                    ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                     "-s", f"{image.width}x{image.height}", "-r", str(FPS), "-i", "-", "-threads", "2",
                     "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                     "-f", "mp4", str(target)],
                    stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            try:
                _feed(encoder, image.tobytes())
            except OSError as exc:
                raise _stopped(encoder) from exc
            drawn += 1
            done(i + 1, unreadable)
        if encoder is None:
            return 0, unreadable  # no frame drew: no video, and no file written
        try:
            _, err = encoder.communicate(timeout=_stall_s())
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise _stopped(encoder) from exc
    except BaseException:
        # This side failed (a frame, its progress, the memory limit): ffmpeg is stopped and waited
        # for before the failure is reported, never left running (#503), and the failure is this
        # side's, never blamed on ffmpeg.
        if encoder is not None and encoder.returncode is None:
            encoder.kill()
            encoder.communicate()
        raise
    if encoder.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {err.decode(errors='replace')[-300:]}")
    return drawn, unreadable


def _once(left_out: list[dict], more: list[dict]) -> list[dict]:
    """`left_out` and the photos of `more` not in it yet: one photo holds many trays, and with
    All trays each is chosen from it in turn, so a bad photo is counted once, not once per tray."""
    out, seen = list(left_out), {p["path"] for p in left_out}
    for p in more:
        if p["path"] not in seen:
            out.append(p)
            seen.add(p["path"])
    return out


def _set_child_limit() -> None:
    """Keep the Linux address-space cap and any stricter inherited limits."""
    # macOS aliases RLIMIT_AS to RLIMIT_RSS. Setting this unrelated limit can fail
    # before the child reports progress.
    if sys.platform == "darwin" and resource.RLIMIT_AS == resource.RLIMIT_RSS:
        return
    limits = resource.getrlimit(resource.RLIMIT_AS)
    cap = min([MEMORY_LIMIT_BYTES] + [n for n in limits if n != resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_AS, (cap, cap))


def _make(request: dict, folder: str) -> None:
    """In the child process: for each tray asked for (one, or every tray of the experiment, one
    after the other), choose its frames and make its video; all trays are packed into one zip.
    The finished file is renamed into place, so a half-made one is never offered."""
    out = Path(folder)
    try:
        _set_child_limit()
        os.nice(10)
        cv2.setNumThreads(1)
        _test_hold()
        experiment = database.get_experiment(request["experiment_id"])
        mask = request["method"] if request.get("mask") else None
        every = request["tray_id"] == ALL_TRAYS
        trays = (experiment_trays(request["experiment_id"], start=datetime.fromisoformat(request["start"]),
                                  end=datetime.fromisoformat(request["end"])) if every else [request["tray_id"]])
        made, skipped, unreadable = [], 0, []
        estimated_bytes = estimate_bytes(request)
        for n, tray_id in enumerate(trays, start=1):
            state = {"state": "choosing", "request": request, "tray": n, "trays": len(trays), "skipped": skipped,
                     "unreadable": len(unreadable), "unreadable_photos": unreadable}
            _write_progress(out, state)
            chosen = choose_frames(
                request["experiment_id"], tray_id=tray_id, start=datetime.fromisoformat(request["start"]),
                end=datetime.fromisoformat(request["end"]), per_hour=request["per_hour"],
                mask=mask, cell=request.get("cell"), compact=True)
            frames, skipped = chosen["frames"], skipped + chosen["skipped"]
            unreadable = _once(unreadable, chosen["unreadable"])
            if not frames:
                continue
            state = {**state, "state": "drawing", "tray_id": tray_id, "frames": len(frames), "done": 0, "skipped": skipped,
                     "estimated_bytes": estimated_bytes}
            target = out / f"tray-{tray_id}.part"
            drawn, left_out = _encode(experiment, frames, request, mask, target, lambda i, bad: _write_progress(
                out, {**state, "done": i, "unreadable": len(_once(unreadable, bad)), "unreadable_photos": _once(unreadable, bad)}))
            del frames, chosen  # release this tray before choosing the next one
            unreadable = _once(unreadable, left_out)
            if drawn:  # a tray none of whose photos could be read is left out
                made.append((tray_id, target, drawn))
        if not made:
            which = "any tray" if every else "this tray"
            n = len(unreadable)
            error = (f"No frame could be made: {n} {'photo' if n == 1 else 'photos'} of {which} in this time could not be read."
                     if unreadable else f"No usable photo of {which} in this time.")
            _write_progress(out, {"state": "failed", "request": request, "error": error,
                                  "unreadable": len(unreadable), "unreadable_photos": unreadable})
            return
        frames_made = sum(n for _, _, n in made)
        if every:
            # mp4 is compressed already: stored, not compressed again.
            with zipfile.ZipFile(out / "video.zip.part", "w", zipfile.ZIP_STORED) as z:
                for tray_id, part, _ in made:
                    z.write(part, f"tray-{tray_id}.mp4")
                    part.unlink()
            os.replace(out / "video.zip.part", out / "video.zip")
            final = out / "video.zip"
        else:
            os.replace(made[0][1], out / "video.mp4")
            final = out / "video.mp4"
        _write_progress(out, {"state": "ready", "request": request, "frames": frames_made, "done": frames_made,
                              "skipped": skipped, "unreadable": len(unreadable), "unreadable_photos": unreadable,
                              "trays": len(made), "bytes": final.stat().st_size})
    except Exception as exc:  # noqa: BLE001 -- every failure is shown on the page, in words
        logger.exception("Time lapse %s failed", out.name)
        # A half-made video is never left behind (#503); ffmpeg has stopped by now (_encode). Each
        # removal on its own: one that fails neither keeps the others nor hides why the video failed.
        for part in out.glob("*.part"):
            try:
                part.unlink(missing_ok=True)
            except OSError:
                logger.warning("Time lapse part file %s not removed", part, exc_info=True)
        try:
            _write_progress(out, {"state": "failed", "request": request, "error": _failure(exc)})
        except OSError:
            pass


def _failure(exc: BaseException) -> str:
    """Why a video failed, in words: ours as they are, the memory limit as such (a bare MemoryError
    has no words of its own; OpenCV's is a cv2.error), anything else by its kind and message."""
    if isinstance(exc, MemoryError) or (isinstance(exc, cv2.error) and exc.code == cv2.Error.StsNoMem):
        return f"The video ran out of memory: it may use at most {MEMORY_LIMIT_BYTES / 1e9:.1f} GB."
    if type(exc) is RuntimeError:
        return str(exc)
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
