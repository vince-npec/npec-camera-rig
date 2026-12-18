from __future__ import annotations

import json
import os
import sqlite3
from datetime import UTC, datetime
from pathlib import Path


def db_path() -> Path:
    """Path to the SQLite database backing persisted camera settings."""
    return Path(os.environ.get("NPEC_RIG_DB_PATH", "/var/lib/npec-rig/rig.db"))


# How long a connection to rig.db waits for another writer before it fails with "database is
# locked" (#439). A choice, not a measurement: the shortest photo interval
# (scheduler.MIN_INTERVAL_S), so a waiting photo cannot hold up the next one more than one slot.
# Writes that still fail are retried by their callers, not lost.
LOCK_WAIT_S = 10.0

CAMERA_SETTINGS_DDL = "CREATE TABLE IF NOT EXISTS camera_settings (name TEXT PRIMARY KEY, value TEXT NOT NULL)"


def _connect() -> sqlite3.Connection:
    """Open the settings DB, creating the parent directory and table if needed."""
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=LOCK_WAIT_S)
    conn.execute(CAMERA_SETTINGS_DDL)
    return conn


def save_setting(name: str, value: object) -> None:
    """Persist one named control value, overwriting any existing value for `name`."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO camera_settings (name, value) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
            (name, json.dumps(value)),
        )


def load_settings() -> dict:
    """All persisted control values as {name: value}, decoded from JSON. Empty if none saved."""
    with _connect() as conn:
        rows = conn.execute("SELECT name, value FROM camera_settings").fetchall()
    return {name: json.loads(value) for name, value in rows}


# The JPEG setting every full-size photo is saved at (#359). Without a saved one: 85 with full
# colour (Aaron, 2026-11-05), which read plant area 0.4% low against 1.4% at Pillow's own defaults,
# 75 with half colour, that every photo was saved at before #359 (metrology log 26.1).
DEFAULT_PHOTO_QUALITY = {"quality": 85, "chroma": "4:4:4"}


PHOTO_QUALITY_SETTING = "PhotoQuality"  # in camera_settings; not a camera control, so never replayed


PHOTO_QUALITIES = range(1, 96)  # Pillow advises against more than 95: the file grows, little gained
PHOTO_CHROMAS = ("4:2:0", "4:4:4")  # colour at half resolution both ways, or full


def _saved_photo_quality() -> dict | None:
    """The saved setting, or None when none is saved or it is not one photos can be saved at."""
    saved = load_settings().get(PHOTO_QUALITY_SETTING)
    try:
        if saved["quality"] in PHOTO_QUALITIES and saved["chroma"] in PHOTO_CHROMAS:
            return {"quality": saved["quality"], "chroma": saved["chroma"]}
    except (KeyError, TypeError):
        pass
    return None


def photo_quality() -> dict:
    """The JPEG quality and colour resolution full-size photos are saved at: the saved setting,
    else the default."""
    return _saved_photo_quality() or dict(DEFAULT_PHOTO_QUALITY)


def photo_quality_in_use() -> dict:
    """The setting a photo is about to be saved at. With none saved, or one that photos cannot be
    saved at, the default is saved and recorded as a change: on a rig updated to this version the
    first photo is where the photos switch from 75 with half colour (review of #359)."""
    return _saved_photo_quality() or set_photo_quality(**DEFAULT_PHOTO_QUALITY)


def set_photo_quality(quality: int, chroma: str) -> dict:
    """Save the JPEG setting for the photos taken from now on and record the change with its time
    (UTC), in one transaction; the same setting again is not a change. Returns the setting."""
    from npec_rig import database  # imported here: database imports this module (db_path)

    if quality not in PHOTO_QUALITIES or chroma not in PHOTO_CHROMAS:
        raise ValueError(f"photos cannot be saved at quality {quality!r} with colour {chroma!r}")
    if _saved_photo_quality() != {"quality": quality, "chroma": chroma}:
        database.save_photo_quality(datetime.now(UTC).isoformat(), quality, chroma)
    return photo_quality()


# The colour of the leaf in the browser tab, chosen in Setup so rigs open in one browser can be told
# apart (#617). Without a saved one: green, as every rig showed before the setting existed.
DEFAULT_TAB_COLOUR = "Green"

# The choices: name, leaf colour on a light tab, leaf colour on a dark tab. Every leaf meets WCAG
# G207 (3:1 for graphics) on its tab, light #f1f3f4 and dark #35363a, and so does the midrib
# (white on the light leaf, #202124 on the dark one). The closest pair, Red and Maroon, differ
# by CIEDE2000 7.6 in dark mode; every other pair by 9.4 or more. Checked 2026-12-01 (#617), the
# picture is in the issue.
TAB_COLOURS = {
    "Green": ("#1e6b2a", "#81c784"),
    "Red": ("#c62828", "#ef5350"),
    "Blue": ("#1565c0", "#64b5f6"),
    "Orange": ("#d84315", "#ff8a50"),
    "Purple": ("#6a1b9a", "#ba68c8"),
    "Yellow": ("#8d6e00", "#ffd54f"),
    "Pink": ("#c2185b", "#f48fb1"),
    "Grey": ("#546e7a", "#b0bec5"),
    "Teal": ("#00796b", "#4db6ac"),
    "Brown": ("#6d4c41", "#bcaaa4"),
    "Navy": ("#283593", "#9fa8da"),
    "Lime": ("#5d7a00", "#c0ca33"),
    "Magenta": ("#a000b0", "#e040fb"),
    "Cyan": ("#00838f", "#4dd0e1"),
    "Black": ("#212121", "#e0e0e0"),
    "Maroon": ("#7f1d1d", "#e57373"),
}


TAB_COLOUR_SETTING = "TabColour"  # in camera_settings; not a camera control, so never replayed


def tab_colour() -> str:
    """The name of the tab icon colour: the saved one, else the default."""
    saved = load_settings().get(TAB_COLOUR_SETTING)
    return saved if saved in TAB_COLOURS else DEFAULT_TAB_COLOUR


def set_tab_colour(name: str) -> str:
    """Save the tab icon colour for this rig. Returns the colour now in use."""
    if name not in TAB_COLOURS:
        raise ValueError(f"{name!r} is not one of the tab icon colours")
    save_setting(TAB_COLOUR_SETTING, name)
    return tab_colour()


# Which lens model straightens this rig's photos (#599). Nothing in software says which lens is
# fitted, so a rig with a wide-angle lens is given one; without one (the default) its photos are
# used as taken, as before. Not a camera control, so never replayed.
LENS_MODEL_SETTING = "LensModel"


def lens_model_id() -> str | None:
    """The id of the lens model in use, or None for a standard lens with no correction."""
    saved = load_settings().get(LENS_MODEL_SETTING)
    return saved if isinstance(saved, str) and saved else None


def set_lens_model(model_id: str | None) -> str | None:
    """Use lens model `model_id` for this rig's photos, or None for a standard lens. A model that
    is not installed or cannot be read raises ValueError and changes nothing."""
    if model_id is not None:
        from npec_rig import lens

        lens.load_model(lens.model_path(model_id))  # LensModelError is a ValueError
    save_setting(LENS_MODEL_SETTING, model_id)
    from npec_rig import lens

    lens.forget_current_model()
    return lens_model_id()
