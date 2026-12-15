"""The experiment's record in `rig.db`: one table per kind of thing (PLAN.md, *Data model and
export*), created and changed only through the numbered migrations below.

The database file's own `user_version` number says how many migrations it has had. On first use
the missing ones are applied in order, each in one transaction with its new number, so a file is
never left half changed and running them again does nothing. A table is added or changed by
appending a migration, never by editing one that has shipped: rigs already have it applied.

The rig's housekeeping tables (`camera_settings`, `capture_analysis`, `derived_image`,
`camera_events`) live in the same file but are created by their own modules and are not touched
here.
"""

from __future__ import annotations

import bisect
import hashlib
import json
import logging
import sqlite3
import sys
import threading
import time
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from datetime import datetime, timedelta
from itertools import groupby
from pathlib import Path

from npec_rig import settings
from npec_rig.settings import db_path

_log = logging.getLogger(__name__)

# (number, what it does, statements). Append only.
MIGRATIONS: tuple[tuple[int, str, tuple[str, ...]], ...] = (
    (
        1,
        "capture: one row per photo",
        (
            """
            CREATE TABLE capture (
                id INTEGER PRIMARY KEY,
                taken_at TEXT NOT NULL,          -- UTC, ISO 8601
                path TEXT NOT NULL UNIQUE,       -- YYYY-MM-DD/HHMMSS_ffffff, under the photos folder (v2: rig/... or experiments/...)
                purpose TEXT NOT NULL,           -- capture, validation, calibration, tripwire
                experiment_id INTEGER,           -- NULL until experiments exist (#55)
                calibration TEXT,                -- stem of the calibration active when it was taken
                validation TEXT,                 -- current validation (validation.photo_check); bands apply unless flagged
                lens_position REAL,              -- as the camera reported it
                focus_locked_at REAL,            -- the focus lock, NULL when not locked
                exposure_us INTEGER,
                analogue_gain REAL,
                flags TEXT NOT NULL,             -- JSON list of reasons; [] when none
                trust_verdict TEXT               -- NULL until the scheduler's checks exist (M3)
            )
            """,
            "CREATE INDEX capture_taken_at ON capture (taken_at)",
            "CREATE INDEX capture_experiment ON capture (experiment_id, taken_at)",
        ),
    ),
    (
        2,
        "experiment and experiment_period; capture paths relative to the data folder",
        (
            """
            CREATE TABLE experiment (
                id INTEGER PRIMARY KEY AUTOINCREMENT,  -- AUTOINCREMENT: a purged id is never reused
                uuid TEXT NOT NULL UNIQUE,
                name TEXT,                       -- the researcher's own text; may be empty
                researcher TEXT,
                tray_height_mm REAL,
                notes TEXT,
                created_at TEXT NOT NULL,        -- UTC, ISO 8601
                folder TEXT UNIQUE               -- experiments/<start date>_<uuid[:8]>, set at first start
            )
            """,
            """
            CREATE TABLE experiment_period (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                started_at TEXT NOT NULL,        -- UTC, ISO 8601
                ended_at TEXT                    -- NULL while running
            )
            """,
            "CREATE INDEX experiment_period_experiment ON experiment_period (experiment_id)",
            # At most one open period in the whole table: only one experiment runs at a time.
            "CREATE UNIQUE INDEX experiment_period_one_running ON experiment_period"
            " ((ended_at IS NULL)) WHERE ended_at IS NULL",
            # Photos from version 1 are all rig photos.
            "UPDATE capture SET path = 'rig/' || path",
        ),
    ),
    (
        3,
        "export: one row per export of an experiment",
        (
            """
            CREATE TABLE export (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                started_at TEXT NOT NULL,        -- UTC, ISO 8601
                finished_at TEXT,                -- NULL while it is being prepared
                file TEXT,                       -- experiments/<folder>/exports/<name>.zip
                bytes INTEGER,
                files INTEGER,                   -- files listed in the manifest
                manifest_sha256 TEXT,            -- checksum of MANIFEST.sha256 itself
                error TEXT                       -- why it failed; NULL when it did not
            )
            """,
            "CREATE INDEX export_experiment ON export (experiment_id)",
        ),
    ),
    (
        4,
        "purge: an experiment's row stays as the record, its exports are marked removed",
        (
            "ALTER TABLE experiment ADD COLUMN purged_at TEXT",  # UTC; NULL unless purged
            "ALTER TABLE export ADD COLUMN removed_at TEXT",  # UTC; the zip was deleted
        ),
    ),
    (
        5,
        "scheduled capture: a period's photo interval, and every scheduled photo taken or missed",
        (
            # Seconds between scheduled photos, counted from the period's start; NULL for none.
            "ALTER TABLE experiment_period ADD COLUMN interval_s REAL",
            # One row per slot of a schedule, taken or missed. Slot n is due n intervals after the
            # period's start. No reference to capture: a purge deletes the photos, these rows stay
            # as the record of the schedule.
            """
            CREATE TABLE scheduled_photo (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                period_started_at TEXT NOT NULL,  -- UTC, the period this slot belongs to
                slot INTEGER NOT NULL,
                due_at TEXT NOT NULL,             -- UTC, ISO 8601
                capture_id INTEGER,               -- the photo; NULL when missed
                missed_reason TEXT,               -- why it was not taken; NULL when taken
                UNIQUE (experiment_id, period_started_at, slot)
            )
            """,
        ),
    ),
    (
        6,
        "scheduled capture: the interval is part of the experiment and can be changed while it runs",
        (
            "ALTER TABLE experiment ADD COLUMN interval_s REAL",  # seconds; NULL for no schedule
            # UTC. Slot n is due n intervals after this: the latest start, resume or interval change.
            "ALTER TABLE experiment ADD COLUMN schedule_since TEXT",
            "ALTER TABLE scheduled_photo RENAME COLUMN period_started_at TO schedule_since",
            "ALTER TABLE experiment_period DROP COLUMN interval_s",
        ),
    ),
    (
        7,
        "tray readings: every photo read for trays, and one row per tray found in it (#222)",
        (
            # A photo read with no trays found (the dark hours) still has its row here.
            """
            CREATE TABLE tray_read (
                capture_id INTEGER PRIMARY KEY REFERENCES capture (id),
                read_at TEXT NOT NULL,           -- UTC, ISO 8601
                status TEXT NOT NULL             -- read, no trays found (no tags found before #331), no calibration, no slot layout, placement failed, read failed
            )
            """,
            # Only trays whose tag was found. A tray not found is worked out when shown, from the
            # experiment's earlier photos, never stored (Aaron, 2026-10-21).
            """
            CREATE TABLE tray_reading (
                id INTEGER PRIMARY KEY,
                capture_id INTEGER NOT NULL REFERENCES tray_read (capture_id),
                tray_id INTEGER NOT NULL,        -- the tag ID in cell A1
                slot TEXT NOT NULL,              -- nearest slot of the calibration's layout
                a1_corner TEXT NOT NULL,         -- SW, or NE (turned 180)
                placement TEXT NOT NULL,         -- placed, close call, two trays in one slot
                centre_x_px REAL NOT NULL,       -- tray centre, full-size photo pixels
                centre_y_px REAL NOT NULL,
                tilt_deg REAL NOT NULL,
                margin_mm REAL NOT NULL,
                area_mm2 REAL,                   -- NULL until segmentation (#74)
                UNIQUE (capture_id, tray_id)
            )
            """,
        ),
    ),
    (
        8,
        "tray readings: the segmenter that made each tray's area (#75)",
        ("ALTER TABLE tray_reading ADD COLUMN segmenter TEXT",),  # e.g. "green threshold, 0.1"; NULL with no area
    ),
    (
        9,
        "tray readings: the raw measurement under each area, so another calibration can be applied later (#75)",
        (
            "ALTER TABLE tray_reading ADD COLUMN plant_px INTEGER",  # plant pixels inside the tray outline
            "ALTER TABLE tray_reading ADD COLUMN plant_centre_x_px REAL",  # their centre, full-size photo pixels
            "ALTER TABLE tray_reading ADD COLUMN plant_centre_y_px REAL",
            "ALTER TABLE tray_reading ADD COLUMN calibration TEXT",  # the calibration area_mm2 was worked out with
        ),
    ),
    (
        10,
        "exclusions: why a photo's plant areas are left out, worked out again as photos come (#288)",
        (
            """
            CREATE TABLE exclusion (
                capture_id INTEGER PRIMARY KEY REFERENCES capture (id),
                name TEXT,                       -- lights off, light changing, light disturbed, light off norm; NULL: none
                norm_e REAL,                     -- the norm (exposure us x gain) it was worked out with; NULL until there is one
                limit_fraction REAL,             -- how far from the norm counts as off it, e.g. 0.21
                worked_out_at TEXT NOT NULL      -- UTC, ISO 8601
            )
            """,
        ),
    ),
    (
        11,
        "light warning dismissals: when the researcher dismissed it, and the hours it covered (#288)",
        (
            """
            CREATE TABLE light_warning_dismissal (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                dismissed_at TEXT NOT NULL,      -- UTC, ISO 8601
                covers_until TEXT NOT NULL       -- UTC: the end of the last stretch it covered
            )
            """,
        ),
    ),
    (
        12,
        "each tray's outline past the photo edge, mm (#282)",
        (
            "ALTER TABLE tray_reading ADD COLUMN outside_mm REAL",  # 0 when inside; NULL: read before #282
        ),
    ),
    (
        13,
        "tray readings: two trays in one photo may carry the same tag (#302)",
        # SQLite cannot drop a UNIQUE constraint: the table is copied into one without it.
        (
            """
            CREATE TABLE tray_reading_13 (
                id INTEGER PRIMARY KEY,
                capture_id INTEGER NOT NULL REFERENCES tray_read (capture_id),
                tray_id INTEGER NOT NULL,        -- the tag ID in cell A1; twice in a photo when two trays carry it
                slot TEXT NOT NULL,              -- nearest slot of the calibration's layout
                a1_corner TEXT NOT NULL,         -- SW, or NE (turned 180)
                placement TEXT NOT NULL,         -- placed, close call, two trays in one slot
                centre_x_px REAL NOT NULL,       -- tray centre, full-size photo pixels
                centre_y_px REAL NOT NULL,
                tilt_deg REAL NOT NULL,
                margin_mm REAL NOT NULL,
                area_mm2 REAL,                   -- NULL when not worked out
                segmenter TEXT,                  -- e.g. "green threshold, 0.1"; NULL with no area
                plant_px INTEGER,                -- plant pixels inside the tray outline
                plant_centre_x_px REAL,          -- their centre, full-size photo pixels
                plant_centre_y_px REAL,
                calibration TEXT,                -- the calibration area_mm2 was worked out with
                outside_mm REAL                  -- 0 when inside; NULL: read before #282
            )
            """,
            "INSERT INTO tray_reading_13 (id, capture_id, tray_id, slot, a1_corner, placement,"
            " centre_x_px, centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter, plant_px,"
            " plant_centre_x_px, plant_centre_y_px, calibration, outside_mm)"
            " SELECT id, capture_id, tray_id, slot, a1_corner, placement,"
            " centre_x_px, centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter, plant_px,"
            " plant_centre_x_px, plant_centre_y_px, calibration, outside_mm FROM tray_reading",
            "DROP TABLE tray_reading",
            "ALTER TABLE tray_reading_13 RENAME TO tray_reading",
            "CREATE INDEX tray_reading_capture ON tray_reading (capture_id, tray_id)",
        ),
    ),
    (
        14,
        "tray readings: trays found in the photo, with or without a tag (#331)",
        # NOT NULL cannot be dropped either: copied into a table where what a tray found in the
        # photo may not know is nullable.
        (
            """
            CREATE TABLE tray_reading_14 (
                id INTEGER PRIMARY KEY,
                capture_id INTEGER NOT NULL REFERENCES tray_read (capture_id),
                tray_id INTEGER,                 -- the tag ID inside the outline; NULL: no tag
                slot TEXT,                       -- nearest slot of the calibration's layout; NULL: no layout
                a1_corner TEXT,                  -- SW, or NE (turned 180); placed from the tag only, else NULL
                placement TEXT NOT NULL,         -- placed, close call, two trays in one slot, two tags in one outline
                centre_x_px REAL NOT NULL,       -- tray centre (a tag seen with no tray: the tag's), full-size photo pixels
                centre_y_px REAL NOT NULL,
                tilt_deg REAL NOT NULL,
                margin_mm REAL,                  -- placed from the tag only, else NULL
                area_mm2 REAL,                   -- NULL when not worked out
                segmenter TEXT,                  -- e.g. "green threshold, 0.1"; NULL with no area
                plant_px INTEGER,                -- plant pixels inside the tray outline
                plant_centre_x_px REAL,          -- their centre, full-size photo pixels
                plant_centre_y_px REAL,
                calibration TEXT,                -- the calibration area_mm2 was worked out with
                outside_mm REAL,                 -- 0 when inside; NULL: read before #282
                found TEXT,                      -- photo + tag, photo, no tag, tag only; NULL: read before #331
                warnings TEXT,                   -- JSON list of warning words; NULL: read before #331
                outline TEXT                     -- JSON [[x, y]] x 4, full-size photo pixels; NULL: read before #331
            )
            """,
            "INSERT INTO tray_reading_14 (id, capture_id, tray_id, slot, a1_corner, placement, centre_x_px, centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter, plant_px, plant_centre_x_px, plant_centre_y_px, calibration, outside_mm) SELECT id, capture_id, tray_id, slot, a1_corner, placement, centre_x_px, centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter, plant_px, plant_centre_x_px, plant_centre_y_px, calibration, outside_mm FROM tray_reading",
            "DROP TABLE tray_reading",
            "ALTER TABLE tray_reading_14 RENAME TO tray_reading",
            "CREATE INDEX tray_reading_capture ON tray_reading (capture_id, tray_id)",
        ),
    ),
    (
        15,
        "experiment: how long a tray may stay in one table location (#332)",
        (
            # Hours in a row in one table location before the experiment warns; default 4 days, a decision
            # (Aaron, 2026-10-30).
            "ALTER TABLE experiment ADD COLUMN dwell_limit_h REAL NOT NULL DEFAULT 96",
        ),
    ),
    (
        16,
        "experiment_hidden_tray: trays hidden on an experiment's table locations panel (#332)",
        (
            # A tray hidden gives no warning; its readings stay as they are (Aaron, 2026-11-02).
            """
            CREATE TABLE experiment_hidden_tray (
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                tray_id INTEGER NOT NULL,
                hidden_at TEXT NOT NULL,         -- UTC, ISO 8601
                PRIMARY KEY (experiment_id, tray_id)
            )
            """,
        ),
    ),
    (
        17,
        "app starts: when the app came back, to measure downtime (#62)",
        (
            """
            CREATE TABLE app_start (
                id INTEGER PRIMARY KEY,
                started_at TEXT NOT NULL         -- UTC, ISO 8601
            )
            """,
        ),
    ),
    (
        18,
        "capture: whether the clock had the network time when the photo was taken (#62)",
        # 1 had it, 0 had not (the photo's time may be wrong), NULL taken before this version.
        ("ALTER TABLE capture ADD COLUMN clock_synced INTEGER",),
    ),
    (
        19,
        "tray_layout: suggested tray layouts and the checks against them, per experiment (#343)",
        (
            # Saved with the experiment (Aaron, 2026-11-02). A suggestion keeps, per tray, where it
            # lay before (read from `capture_id`) and which rows and columns were then on an
            # outside edge, so every round's edge history is kept. A check keeps its photo.
            """
            CREATE TABLE tray_layout (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                kind TEXT NOT NULL,              -- 'suggestion', 'check' or 'cancel'
                made_at TEXT NOT NULL,           -- UTC, ISO 8601
                capture_id INTEGER,              -- the photo read; no reference: a purge deletes it
                suggestion_id INTEGER REFERENCES tray_layout (id),  -- a check: what it compared with
                details TEXT NOT NULL            -- JSON: the trays, and the seed of a suggestion
            )
            """,
            "CREATE INDEX tray_layout_experiment ON tray_layout (experiment_id, kind, id)",
        ),
    ),
    (
        20,
        "capture: the JPEG quality and colour resolution the photo was saved at; every change of"
        " the setting (#359)",
        # NULL for photos taken before this version: they were all saved at 75 with "4:2:0"
        # (Pillow's defaults, metrology log 26).
        (
            "ALTER TABLE capture ADD COLUMN jpeg_quality INTEGER",
            "ALTER TABLE capture ADD COLUMN jpeg_chroma TEXT",  # "4:2:0" or "4:4:4"
            """
            CREATE TABLE photo_quality_change (
                id INTEGER PRIMARY KEY,
                changed_at TEXT NOT NULL,        -- UTC, ISO 8601
                quality INTEGER NOT NULL,        -- JPEG quality, 1 to 95
                chroma TEXT NOT NULL             -- "4:2:0" or "4:4:4"
            )
            """,
        ),
    ),
    (
        21,
        "cell_reading: the plant of each cell of each tray in a photo; tray_reading: where a 2 x 2"
        " tray's cell A1 lies from its tag (#364)",
        (
            # Degrees clockwise from the tag's top to cell A1, from the tray's first photo in the
            # experiment; NULL for every other tray type (tray_placement.a1_bearing_deg).
            "ALTER TABLE tray_reading ADD COLUMN a1_bearing_deg REAL",
            """
            CREATE TABLE cell_reading (
                id INTEGER PRIMARY KEY,
                capture_id INTEGER NOT NULL REFERENCES capture (id),
                tray_id INTEGER NOT NULL,
                cell TEXT NOT NULL,              -- "B3"
                holds TEXT NOT NULL,             -- "plant", or "tag": the tray tag's cell
                centre_x_px REAL NOT NULL,       -- full-size photo pixels
                centre_y_px REAL NOT NULL,
                corners TEXT NOT NULL,           -- JSON, the four corners of the cell's opening
                plant_px INTEGER,                -- NULL: the photo could not be segmented
                area_mm2 REAL,
                plant_centre_x_px REAL,
                plant_centre_y_px REAL,
                over_other_cells INTEGER,        -- 1: a piece counted here covers another cell, or the reverse
                segmenter TEXT,                  -- what made the mask, as tray_reading.segmenter
                cell_rule TEXT                   -- how plant pieces were given to cells (tray_readings.CELL_RULE)
            )
            """,
            "CREATE INDEX cell_reading_capture ON cell_reading (capture_id, tray_id)",
        ),
    ),
    (
        22,
        "export: what the user ticked to go in it, the data, the photos or both (#65, #368)",
        # Exports before this version held both.
        (
            "ALTER TABLE export ADD COLUMN data INTEGER NOT NULL DEFAULT 1",
            "ALTER TABLE export ADD COLUMN photos INTEGER NOT NULL DEFAULT 1",
        ),
    ),
    (
        23,
        "export: in parts zipped while they download, each part sent in full recorded (#368)",
        # NULL for exports stored on the rig before this version (one zip, `file`).
        (
            "ALTER TABLE export ADD COLUMN photo_parts INTEGER",
            """
            CREATE TABLE export_part_sent (
                id INTEGER PRIMARY KEY,
                export_id INTEGER NOT NULL REFERENCES export (id),
                part INTEGER NOT NULL,           -- 0: README and data; 1 and on: photos
                sent_at TEXT NOT NULL            -- UTC: its last byte was handed to the network
            )
            """,
            "CREATE INDEX export_part_sent_export ON export_part_sent (export_id, part)",
        ),
    ),
    (
        24,
        "capture: whether the camera's auto-exposure had settled when the photo was taken (#382)",
        # "idle", "searching" or "converged" (libcamera's AeState); NULL for photos taken before
        # this version, or by a camera that does not report it.
        ("ALTER TABLE capture ADD COLUMN ae_state TEXT",),
    ),
    (
        25,
        "tray_reading and cell_reading: the plant by grow from leaf cores beside the fixed green cutoff (#363)",
        # NULL for readings saved before this version, or when the method could not run.
        (
            "ALTER TABLE tray_reading ADD COLUMN grown_method TEXT",  # "grow from leaf cores"
            "ALTER TABLE tray_reading ADD COLUMN grown_area_mm2 REAL",
            "ALTER TABLE tray_reading ADD COLUMN grown_plant_px INTEGER",
            "ALTER TABLE tray_reading ADD COLUMN grown_plant_centre_x_px REAL",
            "ALTER TABLE tray_reading ADD COLUMN grown_plant_centre_y_px REAL",
            "ALTER TABLE tray_reading ADD COLUMN grown_soil_level REAL",  # the tray's soil greenness
            "ALTER TABLE tray_reading ADD COLUMN grown_lower_cutoff REAL",  # the cutoff the plant was grown to
            "ALTER TABLE cell_reading ADD COLUMN grown_area_mm2 REAL",
            "ALTER TABLE cell_reading ADD COLUMN grown_plant_px INTEGER",
            "ALTER TABLE cell_reading ADD COLUMN grown_plant_centre_x_px REAL",
            "ALTER TABLE cell_reading ADD COLUMN grown_plant_centre_y_px REAL",
            "ALTER TABLE cell_reading ADD COLUMN grown_over_other_cells INTEGER",
        ),
    ),
    (
        26,
        "reprocess_run and reprocess_failure: each Reprocess of an experiment, its progress and the photos it could not redo (#483)",
        (
            """
            CREATE TABLE reprocess_run (
                id INTEGER PRIMARY KEY,
                experiment_id INTEGER NOT NULL REFERENCES experiment (id),
                started_at TEXT NOT NULL,        -- UTC
                finished_at TEXT,                -- UTC; NULL while running
                state TEXT NOT NULL,             -- running, finished, stopped (by a Stop), interrupted (the app stopped under it)
                total INTEGER NOT NULL,          -- photos to read
                done INTEGER NOT NULL,           -- photos read so far, failed ones included
                failed INTEGER NOT NULL          -- photos left as they were
            )
            """,
            "CREATE INDEX reprocess_run_experiment ON reprocess_run (experiment_id, id)",
            """
            CREATE TABLE reprocess_failure (
                id INTEGER PRIMARY KEY,
                run_id INTEGER NOT NULL REFERENCES reprocess_run (id),
                path TEXT NOT NULL,              -- the gallery path of the photo
                reason TEXT NOT NULL,            -- why it was left as it was
                failed_at TEXT NOT NULL          -- UTC
            )
            """,
            "CREATE INDEX reprocess_failure_run ON reprocess_failure (run_id)",
        ),
    ),
    (
        27,
        "export_part_file: each photo part's files, fixed with their sizes and capture ids when"
        " the export is built, so a download or Purge reads the stored list, never recomputes it (#482)",
        (
            """
            CREATE TABLE export_part_file (
                id INTEGER PRIMARY KEY,
                export_id INTEGER NOT NULL REFERENCES export (id),
                part INTEGER NOT NULL,           -- 1 and up: a photo part (part 0 is one file, export.file)
                capture_id INTEGER NOT NULL REFERENCES capture (id),
                name TEXT NOT NULL,               -- its name in the zip, under the export's top folder
                bytes INTEGER                     -- its size when the export was built; NULL: missing then
            )
            """,
            "CREATE INDEX export_part_file_export ON export_part_file (export_id, part)",
            "CREATE INDEX export_part_file_capture ON export_part_file (export_id, capture_id)",
        ),
    ),
    (
        28,
        "tray_reading: how much of the tray grow from leaf cores found blue, leaf left out (#486)",
        # NULL for readings saved before this version: "hidden" cannot be re-read from them, only
        # from their saved grown_soil_level and grown_lower_cutoff (the pre-#486 way).
        (
            "ALTER TABLE tray_reading ADD COLUMN grown_blue_coverage REAL",
        ),
    ),
    (
        29,
        "capture: whether the photo's row was added after the photo was taken (#488)",
        # 1 for a row added later from the photo's info file, because rig.db was locked when the
        # photo was saved (#439); 0 or NULL for a row written as the photo was taken.
        ("ALTER TABLE capture ADD COLUMN added_later INTEGER",),
    ),
)

SCHEMA_VERSION = MIGRATIONS[-1][0]

# How long after the last read photo that had it a tray missing from a photo is still reported as
# not seen. After that it was taken away on purpose, not lost; it is reported again if it comes
# back and goes missing once more. A decision, not a measurement (Aaron, 2026-10-30).
NOT_SEEN_FOR = timedelta(hours=48)

_migrated: set[Path] = set()
_migrate_guard = threading.Lock()


def migrate(conn: sqlite3.Connection) -> int:
    """Apply every migration above the file's `user_version`, return the new version.

    BEGIN IMMEDIATE takes the write lock before the version is read, so two processes starting
    at once cannot both apply the same migration. A file newer than this code is refused rather
    than written to with an older idea of its tables."""
    conn.isolation_level = None
    conn.execute("BEGIN IMMEDIATE")
    try:
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(
                f"rig.db is at schema version {version}, this app knows up to {SCHEMA_VERSION}"
            )
        for number, _description, statements in MIGRATIONS:
            if number <= version:
                continue
            for statement in statements:
                conn.execute(statement)
            conn.execute(f"PRAGMA user_version = {number}")
            version = number
        conn.execute("COMMIT")
    except BaseException:
        conn.execute("ROLLBACK")
        raise
    finally:
        conn.isolation_level = ""
    return version


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """A short-lived connection, committed and closed on exit. Migrations run once per file."""
    path = db_path()
    with _migrate_guard:
        if path not in _migrated:
            path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(path, timeout=settings.LOCK_WAIT_S)) as conn:
                migrate(conn)
            _migrated.add(path)
    conn = sqlite3.connect(path, timeout=settings.LOCK_WAIT_S)
    conn.row_factory = sqlite3.Row
    # Off by default in SQLite, per connection, and only outside a transaction.
    conn.execute("PRAGMA foreign_keys = ON")
    caller = sys._getframe(2).f_code.co_name  # past contextlib's __enter__
    started = time.monotonic()
    try:
        yield conn
        conn.commit()
    except sqlite3.OperationalError as exc:
        if "locked" in str(exc):
            _log.warning("%s: rig.db was locked, gave up after %.1f s", caller, time.monotonic() - started)
        raise
    finally:
        conn.close()
        # A long hold makes every other writer wait (#439): name it, so the holder can be found.
        held = time.monotonic() - started
        if held > settings.LOCK_WAIT_S / 2:
            _log.warning("%s kept a rig.db connection open for %.1f s", caller, held)


def record_capture(
    *,
    taken_at: str,
    path: str,
    purpose: str,
    experiment_id: int | None = None,
    calibration: str | None,
    validation: str | None,
    lens_position: float | None,
    focus_locked_at: float | None,
    exposure_us: int | None,
    analogue_gain: float | None,
    flags: list[str],
    clock_synced: bool | None = None,
    jpeg_quality: int | None = None,
    jpeg_chroma: str | None = None,
    ae_state: str | None = None,
    added_later: bool = False,
) -> int:
    """Add one photo's row, return its id. `added_later` marks a row added after the photo was
    taken (#488)."""
    with _connect() as conn:
        cursor = conn.execute(
            "INSERT INTO capture (taken_at, path, purpose, experiment_id, calibration,"
            " validation, lens_position, focus_locked_at, exposure_us, analogue_gain, flags,"
            " clock_synced, jpeg_quality, jpeg_chroma, ae_state, added_later)"
            # A recovery scan may still have the old sidecar in hand. Check the
            # experiment in this same write so it cannot resurrect a purged row.
            " SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?"
            " WHERE NOT EXISTS (SELECT 1 FROM experiment WHERE id = ? AND purged_at IS NOT NULL)",
            (
                taken_at,
                path,
                purpose,
                experiment_id,
                calibration,
                validation,
                lens_position,
                focus_locked_at,
                exposure_us,
                analogue_gain,
                json.dumps(flags),
                None if clock_synced is None else int(clock_synced),
                jpeg_quality,
                jpeg_chroma,
                ae_state,
                int(added_later),
                experiment_id,
            ),
        )
        if not cursor.rowcount:
            raise ExperimentError("this experiment was purged")
        return cursor.lastrowid


def known_capture_paths(paths: list[str]) -> set[str]:
    """Which photos already have a row. Adoption needs only the unique path index."""
    known = set()
    with _connect() as conn:
        for i in range(0, len(paths), 500):
            batch = paths[i:i + 500]
            rows = conn.execute(f"SELECT path FROM capture WHERE path IN ({','.join('?' * len(batch))})", batch)
            known.update(row[0] for row in rows)
    return known


def captures_by_path(paths: list[str]) -> dict[str, dict]:
    """The rows for these photo paths, keyed by path; photos with no row are left out."""
    if not paths:
        return {}
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT * FROM capture WHERE path IN ({','.join('?' * len(paths))})", paths
        ).fetchall()
    return {row["path"]: {**dict(row), "flags": json.loads(row["flags"])} for row in rows}



# --- Tray readings (#222) ---


def record_tray_readings(
    capture_id: int, *, read_at: str, status: str, trays: list[dict], unless_read: bool = False,
    expected_path: str | None = None,
) -> bool:
    """Save photo `capture_id`'s tray readings, replacing any saved before: a photo read twice
    keeps one row per tray. With `unless_read`, nothing is saved when the photo already has a
    reading, checked in the same transaction as the write: a reading finished a while ago (the
    background reader's, kept while rig.db was locked, #487) never replaces one saved since.
    A capture ID can be reused after Purge. For a reading computed outside the transaction,
    check its original path before touching any saved readings. Returns whether it saved."""
    with _connect() as conn:
        if unless_read or expected_path is not None:
            conn.execute("BEGIN IMMEDIATE")  # the check and the write are one step
        if expected_path is not None and not conn.execute(
            "SELECT 1 FROM capture WHERE id = ? AND path = ?", (capture_id, expected_path)
        ).fetchone():
            raise LookupError(f"photo {expected_path} no longer has this record in rig.db")
        if unless_read:
            if conn.execute("SELECT 1 FROM tray_read WHERE capture_id = ?", (capture_id,)).fetchone():
                return False
        conn.execute("DELETE FROM tray_reading WHERE capture_id = ?", (capture_id,))
        conn.execute("DELETE FROM cell_reading WHERE capture_id = ?", (capture_id,))
        conn.execute(
            "INSERT OR REPLACE INTO tray_read (capture_id, read_at, status) VALUES (?, ?, ?)",
            (capture_id, read_at, status),
        )
        conn.executemany(
            "INSERT INTO tray_reading (capture_id, tray_id, slot, a1_corner, placement,"
            " centre_x_px, centre_y_px, tilt_deg, margin_mm, area_mm2, segmenter,"
            " plant_px, plant_centre_x_px, plant_centre_y_px, calibration, outside_mm, found, warnings, outline,"
            " a1_bearing_deg, grown_method, grown_area_mm2, grown_plant_px, grown_plant_centre_x_px,"
            " grown_plant_centre_y_px, grown_soil_level, grown_lower_cutoff, grown_blue_coverage)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (capture_id, t["tray_id"], t["slot"], t["a1_corner"], t["placement"],
                 t["centre_px"][0], t["centre_px"][1], t["tilt_deg"], t["margin_mm"],
                 t.get("area_mm2"), t.get("segmenter"), t.get("plant_px"),
                 *(t.get("plant_centre_px") or (None, None)), t.get("calibration"), t.get("outside_mm"),
                 t.get("found"), _json_or_none(t.get("warnings")), _json_or_none(t.get("outline_px")),
                 t.get("a1_bearing_deg"), t.get("grown_method"), t.get("grown_area_mm2"), t.get("grown_plant_px"),
                 *(t.get("grown_plant_centre_px") or (None, None)), t.get("grown_soil_level"), t.get("grown_lower_cutoff"),
                 t.get("grown_blue_coverage"))
                for t in trays
            ],
        )
        conn.executemany(
            "INSERT INTO cell_reading (capture_id, tray_id, cell, holds, centre_x_px, centre_y_px, corners,"
            " plant_px, area_mm2, plant_centre_x_px, plant_centre_y_px, over_other_cells, segmenter, cell_rule,"
            " grown_area_mm2, grown_plant_px, grown_plant_centre_x_px, grown_plant_centre_y_px, grown_over_other_cells)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (capture_id, t["tray_id"], c["cell"], c["holds"], *c["centre_px"], json.dumps(c["corners_px"]),
                 c.get("plant_px"), c.get("area_mm2"), *(c.get("plant_centre_px") or (None, None)),
                 None if c.get("over_other_cells") is None else int(c["over_other_cells"]),
                 c.get("segmenter"), c.get("cell_rule"), c.get("grown_area_mm2"), c.get("grown_plant_px"),
                 *(c.get("grown_plant_centre_px") or (None, None)),
                 None if c.get("grown_over_other_cells") is None else int(c["grown_over_other_cells"]))
                for t in trays for c in t.get("cells", [])
            ],
        )
    _readings_changed(capture_id)
    return True


def record_tray_read_failure(
    capture_id: int, *, read_at: str, status: str, expected_path: str | None = None,
) -> None:
    """Mark photo `capture_id` as read with `status` (for example "read failed", so one bad photo
    is not tried again for ever) only when it has no reading yet. A saved reading is never
    touched: a fault after a good save must not wipe it (#487)."""
    with _connect() as conn:
        conn.execute(
            "INSERT OR IGNORE INTO tray_read (capture_id, read_at, status)"
            " SELECT id, ?, ? FROM capture WHERE id = ? AND (? IS NULL OR path = ?)",
            (read_at, status, capture_id, expected_path, expected_path),
        )
    _readings_changed()


def first_a1_bearing(experiment_id: int | None, tray_id: int) -> float | None:
    """Where a 2 x 2 tray's cell A1 lies from its tag (tray_reading.a1_bearing_deg, #364): from
    the earliest-taken photo of experiment `experiment_id` that has one, whichever photos were read
    first. The tag is glued to the tray, so the bearing is the tray's own; photos read out of order
    (on demand, Reprocess) follow it too (review of #374). None when no photo of the experiment
    has one yet, or the photo is in no experiment: then the photo being read sets it."""
    if experiment_id is None:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT tray_reading.a1_bearing_deg FROM tray_reading JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ? AND tray_reading.tray_id = ? AND tray_reading.a1_bearing_deg IS NOT NULL"
            " ORDER BY capture.taken_at LIMIT 1",
            (experiment_id, tray_id),
        ).fetchone()
    return None if row is None else row[0]


def first_a1_reading(experiment_id: int | None, tray_id: int) -> dict | None:
    """The photo that set a 2 x 2 tray's A1 bearing (`first_a1_bearing`): its `path` and the
    tray's `outline_px` there, so where the tag lay on the tray then can be worked out again
    (#385). None as for `first_a1_bearing`."""
    if experiment_id is None:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT capture.path, tray_reading.outline FROM tray_reading JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ? AND tray_reading.tray_id = ? AND tray_reading.a1_bearing_deg IS NOT NULL"
            " AND tray_reading.outline IS NOT NULL ORDER BY capture.taken_at LIMIT 1",
            (experiment_id, tray_id),
        ).fetchone()
    return None if row is None else {"path": row[0], "outline_px": json.loads(row[1])}


def first_outline_reading(experiment_id: int | None, tray_id: int) -> dict | None:
    """The earliest photo of experiment `experiment_id`, by `taken_at`, whose stored reading of
    tray `tray_id` has its own outline and unique tag: its `path` and `outline_px`,
    so where its tag lay on the tray then can be worked out again (#391). Unlike `first_a1_reading`,
    not only a photo that set a 2 x 2 bearing: a 4 x 5 tray's A1 is never stored as one. None when
    there is no unambiguous reading yet, or the photo is in no experiment. A second sighting
    of this ID anywhere in a photo rules it out even if only one sighting has an outline."""
    if experiment_id is None:
        return None
    with _connect() as conn:
        row = conn.execute(
            "SELECT capture.path, tray_reading.outline FROM tray_reading JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ? AND tray_reading.tray_id = ? AND tray_reading.outline IS NOT NULL"
            " AND tray_reading.placement = 'placed'"
            " AND NOT EXISTS (SELECT 1 FROM tray_reading AS other WHERE other.capture_id = tray_reading.capture_id"
            " AND other.tray_id = tray_reading.tray_id AND other.id != tray_reading.id)"
            " ORDER BY capture.taken_at, capture.id LIMIT 1",
            (experiment_id, tray_id),
        ).fetchone()
    return None if row is None else {"path": row[0], "outline_px": json.loads(row[1])}


def first_warning_at(experiment_id: int | None, tray_id: int, warning: str, until: str) -> str | None:
    """When tray `tray_id` first carried `warning` in experiment `experiment_id`: the `taken_at`
    of its earliest photo taken up to `until` whose reading has it, whichever photos were read
    first. None when none has, or the photo is in no experiment. That is the experiment's earliest
    such photo whenever it was taken on or before `until` (`first_warnings`)."""
    if experiment_id is None:
        return None
    first = first_warnings(experiment_id, warning).get(tray_id)
    return first if first is not None and first <= until else None


# The answers of `first_warnings`, by database file, experiment and warning, dropped whenever tray
# readings are saved (`_readings_changed`). The Gallery asks for every tray of every photo of an
# hour, and one search of a long experiment takes 50 ms or more (#408).
_first_warnings: dict[tuple[Path, int, str], dict[int, str]] = {}
_readings_saved = 0
_last_reading_id: int | None = None
_first_warnings_lock = threading.Lock()


def _readings_changed(capture_id: int | None = None) -> None:
    """Tray readings were saved or deleted: every answer of `first_warnings` and
    `first_blue_covered` is searched again. Called after the change is committed, so a search
    started before it is not kept."""
    global _readings_saved, _last_reading_id
    with _first_warnings_lock:
        _readings_saved += 1
        _last_reading_id = capture_id
        _first_warnings.clear()
        _first_blue_covered.clear()


def reading_revision() -> tuple[int, int | None]:
    """This process's change number and the last photo read. A deletion or failure has no
    photo ID here and never qualifies as a single successful append (exclusions.update)."""
    with _first_warnings_lock:
        return _readings_saved, _last_reading_id


def first_warnings(experiment_id: int, warning: str) -> dict[int, str]:
    """Each tray of experiment `experiment_id` whose reading in some photo has `warning`, with the
    `taken_at` of the earliest such photo. Searched once, then kept until tray readings are next
    saved or deleted by this process. The app is the only writer of rig.db: after a change made
    to it by hand, restart the app for the "names may be swapped" marks to follow it."""
    key = (db_path(), experiment_id, warning)
    with _first_warnings_lock:
        saved, kept = _readings_saved, _first_warnings.get(key)
    if kept is not None:
        return dict(kept)
    with _connect() as conn:
        rows = conn.execute(
            "SELECT tray_reading.tray_id, MIN(capture.taken_at) FROM tray_reading"
            " JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ? AND tray_reading.tray_id IS NOT NULL"
            " AND EXISTS (SELECT 1 FROM json_each(tray_reading.warnings) WHERE json_each.value = ?)"
            " GROUP BY tray_reading.tray_id",
            (experiment_id, warning),
        ).fetchall()
    found = {tray_id: taken_at for tray_id, taken_at in rows}
    with _first_warnings_lock:
        if _readings_saved == saved:
            _first_warnings[key] = found
    return dict(found)


def first_blue_covered_at(experiment_id: int | None, tray_id: int, min_coverage: float, until: str) -> str | None:
    """When tray `tray_id`'s grow-from-leaf-cores reading first measured blue covering at least
    `min_coverage` of it (mats laid, #486) in experiment `experiment_id`: the `taken_at` of its
    earliest such photo taken up to `until`, whichever photos were read first. None when none has,
    the photo is in no experiment, or every reading is in no experiment (`first_blue_covered`).
    Unlike `first_warning_at`, not tied to the wording of a stored warning, so a later rewording of
    it (#653) does not stop this from finding an experiment's existing readings."""
    if experiment_id is None:
        return None
    first = first_blue_covered(experiment_id, min_coverage).get(tray_id)
    return first if first is not None and first <= until else None


# The answers of `first_blue_covered`, cached the same way as `first_warnings` (#408), cleared by
# the same `_readings_changed`.
_first_blue_covered: dict[tuple[Path, int, float], dict[int, str]] = {}


def first_blue_covered(experiment_id: int, min_coverage: float) -> dict[int, str]:
    """Each tray of experiment `experiment_id` whose grow-from-leaf-cores reading in some photo
    measured blue covering at least `min_coverage` of it, with the `taken_at` of the earliest such
    photo. A reading saved before blue coverage was measured (#486) or recounted from its saved
    mask without regrowing (`grown_blue_coverage` then None) never matches. Searched once, then
    kept until tray readings are next saved or deleted by this process."""
    key = (db_path(), experiment_id, min_coverage)
    with _first_warnings_lock:
        saved, kept = _readings_saved, _first_blue_covered.get(key)
    if kept is not None:
        return dict(kept)
    with _connect() as conn:
        rows = conn.execute(
            "SELECT tray_reading.tray_id, MIN(capture.taken_at) FROM tray_reading"
            " JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ? AND tray_reading.tray_id IS NOT NULL"
            " AND tray_reading.grown_blue_coverage >= ?"
            " GROUP BY tray_reading.tray_id",
            (experiment_id, min_coverage),
        ).fetchall()
    found = {tray_id: taken_at for tray_id, taken_at in rows}
    with _first_warnings_lock:
        if _readings_saved == saved:
            _first_blue_covered[key] = found
    return dict(found)


def _point(row: sqlite3.Row, name: str) -> list[float] | None:
    """Columns `<name>_x_px` and `<name>_y_px` of `row` as [x, y], None when not stored."""
    return None if row[f"{name}_x_px"] is None else [row[f"{name}_x_px"], row[f"{name}_y_px"]]


def _json_or_none(value: object) -> str | None:
    return None if value is None else json.dumps(value)


def tray_readings(capture_id: int, *, history: bool = True) -> dict | None:
    """Photo `capture_id`'s tray readings: when it was read, its status, the trays found in tray
    ID order, and `not_found`: each tray found in an earlier photo of the same experiment but not
    in this one, with where it was last found (`seen_in`: that photo's path and calibration and
    the tray's centre, for its table location, `tray_readings.capture_readings`, #332), the
    time of the first read photo it was missing from and how many read photos it has been missing
    from, this one included; and `in_both`: each tray also found in the experiment's previous read
    photo, with its centre in this one and where it was in that one (`before`), for whether it
    left its table location (`moved`, `tray_readings.capture_readings`, #332). None when the photo has not
    been read.

    A removed tray, a swapped tag and a dirty tag all look the same here: the rig cannot tell them
    apart, so each is shown as not found since a time, never guessed at.

    `history` False leaves `not_found` and `in_both` empty: the export uses neither, and their
    search of the photos before took 38% of the time of its data file (#437)."""
    with _connect() as conn:
        read = conn.execute(
            "SELECT tray_read.*, capture.taken_at, capture.experiment_id FROM tray_read"
            " JOIN capture ON capture.id = tray_read.capture_id WHERE capture_id = ?",
            (capture_id,),
        ).fetchone()
        if read is None:
            return None
        rows = conn.execute(
            "SELECT * FROM tray_reading WHERE capture_id = ? ORDER BY tray_id", (capture_id,)
        ).fetchall()
        cells: dict[int, list[dict]] = {}
        for c in conn.execute("SELECT * FROM cell_reading WHERE capture_id = ? ORDER BY id", (capture_id,)):
            cells.setdefault(c["tray_id"], []).append({
                "cell": c["cell"], "holds": c["holds"], "centre_px": [c["centre_x_px"], c["centre_y_px"]],
                "corners_px": json.loads(c["corners"]), "plant_px": c["plant_px"], "area_mm2": c["area_mm2"],
                "plant_centre_px": None if c["plant_centre_x_px"] is None else [c["plant_centre_x_px"], c["plant_centre_y_px"]],
                "over_other_cells": None if c["over_other_cells"] is None else bool(c["over_other_cells"]),
                "segmenter": c["segmenter"], "cell_rule": c["cell_rule"],
                "grown_area_mm2": c["grown_area_mm2"], "grown_plant_px": c["grown_plant_px"],
                "grown_plant_centre_px": _point(c, "grown_plant_centre"),
                "grown_over_other_cells": None if c["grown_over_other_cells"] is None else bool(c["grown_over_other_cells"]),
            })
        not_found, in_both = [], []
        if history and read["experiment_id"] is not None and read["status"] == "read":
            # Photos read with trays placed only: one not read, too dark to find any tag, or with
            # no calibration says nothing about which trays are in it.
            in_experiment = (
                "FROM tray_read JOIN capture ON capture.id = tray_read.capture_id"
                " WHERE tray_read.status = 'read' AND capture.experiment_id = ? AND capture.taken_at <= ?"
            )
            args = (read["experiment_id"], read["taken_at"])
            # SQLite takes the bare columns from the row holding the MAX: where the tray was
            # last found. A tray with no tag (#331) cannot be followed from photo to photo: left
            # out on both sides. Only the last NOT_SEEN_FOR is searched: a tray last found
            # earlier is skipped below anyway, and the whole experiment took about 85 ms a photo
            # on a 2-week experiment (#381). The bound is 1 s early because isoformat() leaves
            # out microseconds that are 0, so the text of a time on the bound sorts before it.
            window_start = (datetime.fromisoformat(read["taken_at"]) - NOT_SEEN_FOR - timedelta(seconds=1)).isoformat()
            last_seen = conn.execute(
                "SELECT tray_id, MAX(capture.taken_at), capture.path, capture.calibration, centre_x_px, centre_y_px"
                " FROM tray_reading"
                " JOIN capture ON capture.id = tray_reading.capture_id"
                " WHERE capture.experiment_id = ? AND capture.taken_at <= ? AND capture.taken_at >= ?"
                " AND tray_id IS NOT NULL AND tray_id NOT IN"
                " (SELECT tray_id FROM tray_reading WHERE capture_id = ? AND tray_id IS NOT NULL)"
                " GROUP BY tray_id ORDER BY tray_id",
                (*args, window_start, capture_id),
            ).fetchall()
            for tray_id, seen, path, calibration, x, y in last_seen:
                if datetime.fromisoformat(read["taken_at"]) - datetime.fromisoformat(seen) > NOT_SEEN_FOR:
                    continue
                since, photos = conn.execute(
                    f"SELECT MIN(capture.taken_at), COUNT(*) {in_experiment} AND capture.taken_at > ?",
                    (*args, seen),
                ).fetchone()
                not_found.append({
                    "tray_id": tray_id, "since": since, "photos": photos, "last_seen": seen,
                    "seen_in": {"path": path, "calibration": calibration, "centre_px": (x, y)},
                })
            previous = conn.execute(
                f"SELECT capture_id, capture.path, capture.calibration {in_experiment} AND capture.taken_at < ?"
                " ORDER BY capture.taken_at DESC LIMIT 1",
                (*args, read["taken_at"]),
            ).fetchone()
            if previous is not None:
                earlier = conn.execute("SELECT * FROM tray_reading WHERE capture_id = ?", (previous[0],)).fetchall()
                # A tag two trays carry, in either photo, says nothing about which tray moved (#302).
                shared = {t for photo in (earlier, rows) for t, n in Counter(r["tray_id"] for r in photo).items() if n > 1}
                before = {
                    r["tray_id"]: (r["centre_x_px"], r["centre_y_px"])
                    for r in earlier if r["tray_id"] is not None and r["tray_id"] not in shared
                }
                in_both = [
                    {"tray_id": r["tray_id"], "centre_px": (r["centre_x_px"], r["centre_y_px"]),
                     "before": {"path": previous[1], "calibration": previous[2], "centre_px": before[r["tray_id"]]}}
                    for r in rows if r["tray_id"] in before
                ]
    trays = [
        {
            "tray_id": r["tray_id"], "slot": r["slot"], "a1_corner": r["a1_corner"],
            "placement": r["placement"], "centre_px": [r["centre_x_px"], r["centre_y_px"]],
            "tilt_deg": r["tilt_deg"], "margin_mm": r["margin_mm"], "area_mm2": r["area_mm2"],
            "segmenter": r["segmenter"], "plant_px": r["plant_px"],
            "plant_centre_px": None if r["plant_centre_x_px"] is None else [r["plant_centre_x_px"], r["plant_centre_y_px"]],
            "calibration": r["calibration"], "outside_mm": r["outside_mm"], "found": r["found"],
            "warnings": [] if r["warnings"] is None else json.loads(r["warnings"]),
            "outline_px": None if r["outline"] is None else json.loads(r["outline"]),
            "a1_bearing_deg": r["a1_bearing_deg"],
            "grown_method": r["grown_method"], "grown_area_mm2": r["grown_area_mm2"], "grown_plant_px": r["grown_plant_px"],
            "grown_plant_centre_px": _point(r, "grown_plant_centre"),
            "grown_soil_level": r["grown_soil_level"], "grown_lower_cutoff": r["grown_lower_cutoff"],
            "grown_blue_coverage": r["grown_blue_coverage"],
            # Cells are saved only for a tray named by one tag (#364).
            "cells": cells.get(r["tray_id"], []) if r["tray_id"] is not None else [],
        }
        for r in rows
    ]
    return {"read_at": read["read_at"], "status": read["status"], "trays": trays, "not_found": not_found, "in_both": in_both}



def record_exclusions(rows: list[dict], *, worked_out_at: str, experiment_id: int | None = None) -> None:
    """Save each photo's exclusion (`capture_id`, `name`, `norm_e`, `limit_fraction`), replacing
    what was saved before."""
    with _connect() as conn:
        if experiment_id is not None:
            # The calculation runs outside this write lock. Purge can retire every
            # capture ID from the old calculation, and SQLite can reuse them.
            conn.execute("BEGIN IMMEDIATE")
            if conn.execute("SELECT 1 FROM experiment WHERE id = ? AND purged_at IS NOT NULL", (experiment_id,)).fetchone():
                raise ExperimentError("this experiment was purged")
        conn.executemany(
            "INSERT OR REPLACE INTO exclusion (capture_id, name, norm_e, limit_fraction, worked_out_at)"
            " VALUES (?, ?, ?, ?, ?)",
            [(r["capture_id"], r["name"], r["norm_e"], r["limit_fraction"], worked_out_at) for r in rows],
        )


def exclusion(capture_id: int) -> dict | None:
    """Photo `capture_id`'s saved exclusion row, None when none has been worked out."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM exclusion WHERE capture_id = ?", (capture_id,)).fetchone()
    return dict(row) if row else None


def experiment_exclusions(experiment_id: int) -> list[dict]:
    """The experiment's photos taken as captures, oldest first: `taken_at`, the saved
    exclusion `name` (None for none, or when none has been worked out) and `worked_out` (False
    while the photo has not been read for its light)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT capture.taken_at, exclusion.name, exclusion.capture_id IS NOT NULL AS worked_out FROM capture"
            " LEFT JOIN exclusion ON exclusion.capture_id = capture.id"
            " WHERE capture.experiment_id = ? AND capture.purpose = 'capture' ORDER BY capture.taken_at",
            (experiment_id,),
        ).fetchall()
    return [{**dict(row), "worked_out": bool(row["worked_out"])} for row in rows]


def exclusion_photos(experiment_id: int, *, latest_id: int | None = None, limit: int = -1) -> list[dict]:
    """Only the columns used by light and visit detection, oldest first. A bounded request
    for an append must still end at the expected newest row ID. Otherwise the caller will
    repeat the full calculation. Capture IDs are assigned by SQLite, never backfilled."""
    with _connect() as conn:
        if latest_id is not None and conn.execute("SELECT MAX(id) FROM capture").fetchone()[0] != latest_id:
            return []
        rows = conn.execute(
            "SELECT id, taken_at, purpose, exposure_us, analogue_gain, ae_state FROM capture"
            " WHERE experiment_id = ? AND (? IS NULL OR id <= ?) ORDER BY taken_at DESC, id DESC LIMIT ?",
            (experiment_id, latest_id, latest_id, limit),
        )
        photos = [dict(row) for row in rows]
    photos.reverse()
    return photos


def experiment_tray_areas(experiment_id: int) -> dict[int, dict[int, float]]:
    """The saved plant areas of each of the experiment's photos whose trays were read (status
    `read`): tray ID to mm2, by capture id; empty for a read photo with no area. Photos not read,
    or read with another status, are not included. A tag two trays carry in one photo is left
    out of that photo: neither area counts (#302)."""
    return visit_inputs(experiment_id, list(capture_ids(experiment_id)))[0]


def visit_inputs(experiment_id: int, ids: list[int]) -> tuple[dict[int, dict[int, float]], set[int]]:
    """Tray areas and shared outlines for visits, only for the requested read photos.
    Bound the raw rows and count duplicates within one photo, including tags with no area."""
    areas: dict[int, dict[int, float]] = {}
    shared = set()
    with _connect() as conn:
        for i in range(0, len(ids), 500):
            batch = ids[i:i + 500]
            # NOT INDEXED still permits the integer primary key. Avoid revisiting every
            # capture through capture_experiment for each batch of 500 IDs.
            rows = conn.execute(
                "SELECT r.capture_id, t.tray_id, t.area_mm2, t.placement FROM tray_read r"
                " JOIN capture c NOT INDEXED ON c.id = r.capture_id"
                " LEFT JOIN tray_reading t ON t.capture_id = r.capture_id"
                f" WHERE r.capture_id IN ({','.join('?' * len(batch))}) AND c.experiment_id = ?"
                " AND r.status = 'read' ORDER BY r.capture_id", (*batch, experiment_id),
            )
            for photo_id, group in groupby(rows, key=lambda row: row[0]):
                photo = areas[photo_id] = {}
                seen = set()
                for _, tray_id, area, placement in group:
                    if placement in ("two trays in one slot", "two tags in one outline"):
                        shared.add(photo_id)
                    if tray_id is None:
                        continue
                    if tray_id in seen:
                        photo.pop(tray_id, None)
                    elif area is not None:
                        photo[tray_id] = area
                    seen.add(tray_id)
    return areas, shared


# The same identity rule for the movie's tray list, its frames and the dwell warnings.
_POSITIONED_TRAYS = (
    " FROM tray_reading"
    " JOIN tray_read ON tray_read.capture_id = tray_reading.capture_id"
    " JOIN capture {access} ON capture.id = tray_reading.capture_id"
    " WHERE capture.experiment_id = ? AND tray_read.status = 'read' AND tray_reading.tray_id IS NOT NULL"
    " AND (SELECT COUNT(*) FROM tray_reading AS other WHERE other.capture_id = tray_reading.capture_id"
    " AND other.tray_id = tray_reading.tray_id) = 1"
)


def positioned_trays_in_range(experiment_id: int, start: str, end: str) -> list[int]:
    """IDs with at least one unambiguous reading in [start, end), even if later harvested."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT tray_reading.tray_id" + _POSITIONED_TRAYS.format(access="")
            + " AND capture.taken_at >= ? AND capture.taken_at < ? ORDER BY tray_reading.tray_id",
            (experiment_id, start, end),
        )
        return [r[0] for r in rows]


def experiment_tray_positions(
    experiment_id: int, capture_ids: Iterable[int] | None = None, *, tray_id: int | None = None, end: str | None = None,
) -> list[dict]:
    """Where each tray was found in each of the experiment's read photos (status `read`), oldest
    first, or in those of `capture_ids` only: capture ID, tray ID, the photo's time, path and
    calibration, and the tray's centre in full-size photo pixels. A tray with no tag cannot be
    followed from photo to photo and is left out; so is a tag two trays carry in one photo, from
    that photo (#302). A movie needs one tray's position history up to (excluding) `end`,
    including moves before the start of the movie."""
    query = (
        "SELECT tray_reading.capture_id, tray_reading.tray_id, capture.taken_at, capture.path, capture.calibration,"
        " tray_reading.centre_x_px, tray_reading.centre_y_px"
        + _POSITIONED_TRAYS.format(access="NOT INDEXED" if capture_ids is not None else "")
    )
    args: list[int | str] = [experiment_id]
    if tray_id is not None:
        query += " AND tray_reading.tray_id = ?"
        args.append(tray_id)
    if end is not None:
        query += " AND capture.taken_at < ?"
        args.append(end)
    order = " ORDER BY capture.taken_at, tray_reading.tray_id"
    with _connect() as conn:
        # A cold dwell calculation reads hundreds of thousands of positions. Unpack
        # the seven projected columns once instead of looking up each name per row.
        conn.row_factory = None
        if capture_ids is None:
            rows = conn.execute(query + order, args).fetchall()
        else:
            ids, rows = sorted(capture_ids), []
            # Seek capture IDs by their integer primary key (as in visit_inputs) and
            # sort once across all batches, not once in SQL and again in Python.
            for i in range(0, len(ids), 500):
                chunk = ids[i:i + 500]
                rows += conn.execute(
                    query + f" AND capture.id IN ({','.join('?' * len(chunk))})", (*args, *chunk)
                ).fetchall()
            rows.sort(key=lambda r: (r[2], r[1]))  # taken_at, tray_id
    return [
        {"capture_id": photo, "tray_id": tag, "taken_at": taken_at, "path": path,
         "calibration": calibration, "centre_px": (x, y)}
        for photo, tag, taken_at, path, calibration, x, y in rows
    ]


def growth_photos(experiment_id: int) -> list[dict]:
    """One lean row for each of the experiment's photos taken as captures, oldest first (the Growth
    tab, #441, #613): `id`, `taken_at`, `exposure_us`, `analogue_gain` and `ae_state` (what
    `exclusions.light_exclusions` needs), the saved exclusion's `exclusion` name (None for none or
    when none has been worked out) and `worked_out` (whether one was saved), and the tray read's
    `status` (None when the photo has not been read). About 200 bytes a photo: a 50,000 photo
    experiment is about 10 MB, where the full `capture` rows are several times that."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT capture.id, capture.taken_at, capture.exposure_us, capture.analogue_gain, capture.ae_state,"
            " exclusion.name AS exclusion, exclusion.capture_id IS NOT NULL AS worked_out, tray_read.status FROM capture"
            " LEFT JOIN exclusion ON exclusion.capture_id = capture.id"
            " LEFT JOIN tray_read ON tray_read.capture_id = capture.id"
            " WHERE capture.experiment_id = ? AND capture.purpose = 'capture' ORDER BY capture.taken_at, capture.id",
            (experiment_id,),
        ).fetchall()
    return [{**dict(row), "worked_out": bool(row["worked_out"])} for row in rows]


def newest_photo(experiment_id: int) -> dict | None:
    """The experiment's latest capture, using the (experiment, time) index. Prefer the
    latest inserted row on a tied timestamp. Read just the fields Randomize and Growth use."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, path, taken_at FROM capture WHERE experiment_id = ? AND purpose = 'capture'"
            " ORDER BY taken_at DESC, id DESC LIMIT 1", (experiment_id,)
        ).fetchone()
    return dict(row) if row is not None else None


def newest_photo_time(experiment_id: int) -> str | None:
    """The `taken_at` of the experiment's latest capture, None when it has none."""
    row = newest_photo(experiment_id)
    return row["taken_at"] if row is not None else None


def experiment_tray_ids(experiment_id: int) -> list[int]:
    """The tray IDs with a reading in any of the experiment's read photos taken as captures, once
    each, in order (the Growth tab, #441, #613). A tray with no tag has no ID and is left out."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT tray_reading.tray_id FROM capture"
            " JOIN tray_read ON tray_read.capture_id = capture.id"
            " JOIN tray_reading ON tray_reading.capture_id = capture.id"
            " WHERE capture.experiment_id = ? AND capture.purpose = 'capture' AND tray_read.status = 'read'"
            " AND tray_reading.tray_id IS NOT NULL ORDER BY tray_reading.tray_id",
            (experiment_id,),
        ).fetchall()
    return [row[0] for row in rows]


def growth_readings(experiment_id: int, tray_id: int | None, start: str | None, end: str | None) -> list[dict]:
    """The readings of tray `tray_id`, or of every tray with a tag when it is None, in the
    experiment's photos taken as captures and read (status `read`), from `start` up to but not
    including `end` (`taken_at` text, None: no bound on that side), oldest first and, in one photo,
    by tray ID, for the Growth tab (#441, #613). Each is one row of the photo's tray reading:
    `capture_id`, `taken_at`, `reading_id`, `tray_id`, `placement`, `warnings`, `outside_mm`, the
    tray's `grown_plant_px` and `grown_area_mm2`, and its `cells`, each with `cell`, `holds`,
    `grown_plant_px`, `grown_area_mm2`, `grown_over_other_cells`, `plant_px` and `area_mm2`, in
    the order stored. Nothing else is read: no corners, outlines or history, which made
    `tray_readings` cost 4 ms a photo. A tag two trays carry in one photo has one row for each of
    them, with the same `capture_id` and cells.

    Short on purpose: ask for a window of photos at a time. One long read holds the file's snapshot
    and every writer waits behind it (#439), and a window's rows are all in memory at once."""
    # The bounds are in the text only when given, so the index on (experiment, taken_at) can seek to them.
    bounds, args = "", [experiment_id]
    for sign, bound in ((">=", start), ("<", end)):
        if bound is not None:
            bounds += f" AND capture.taken_at {sign} ?"
            args.append(bound)
    where = " WHERE capture.experiment_id = ? AND capture.purpose = 'capture' AND tray_read.status = 'read'"
    if tray_id is not None:
        where += " AND {table}.tray_id = ?"
        args = [experiment_id, tray_id, *args[1:]]
    # Without a tray ID, the rows of tray_reading are those with a tag, as `experiment_tray_ids` lists.
    where += " AND {table}.tray_id IS NOT NULL" + bounds
    # Two reads, so the tray's own columns are not repeated on every one of its cells' rows.
    with _connect() as conn:
        trays = conn.execute(
            "SELECT tray_reading.id AS reading_id, tray_reading.capture_id, capture.taken_at, tray_reading.tray_id,"
            " tray_reading.placement, tray_reading.warnings, tray_reading.outside_mm, tray_reading.grown_plant_px,"
            " tray_reading.grown_area_mm2"
            " FROM capture JOIN tray_read ON tray_read.capture_id = capture.id"
            " JOIN tray_reading ON tray_reading.capture_id = capture.id"
            + where.format(table="tray_reading")
            + " ORDER BY capture.taken_at, capture.id, tray_reading.tray_id, tray_reading.id",
            args,
        ).fetchall()
        cell_rows = conn.execute(
            "SELECT cell_reading.capture_id, cell_reading.tray_id, cell_reading.cell, cell_reading.holds,"
            " cell_reading.grown_plant_px, cell_reading.grown_area_mm2, cell_reading.grown_over_other_cells,"
            " cell_reading.plant_px, cell_reading.area_mm2 FROM capture JOIN tray_read ON tray_read.capture_id = capture.id"
            " JOIN cell_reading ON cell_reading.capture_id = capture.id"
            + where.format(table="cell_reading") + " ORDER BY capture.taken_at, cell_reading.id",
            args,
        ).fetchall()
    cells: dict[tuple[int, int], list[dict]] = {}
    for capture_id, cell_tray, cell, holds, px, area, over, fixed_px, fixed_area in cell_rows:
        cells.setdefault((capture_id, cell_tray), []).append({
            "cell": cell, "holds": holds, "grown_plant_px": px, "grown_area_mm2": area,
            "grown_over_other_cells": over, "plant_px": fixed_px, "area_mm2": fixed_area})
    return [
        {"capture_id": r["capture_id"], "taken_at": r["taken_at"], "reading_id": r["reading_id"],
         "tray_id": r["tray_id"], "placement": r["placement"],
         "warnings": [] if r["warnings"] is None else json.loads(r["warnings"]),
         "outside_mm": r["outside_mm"], "grown_plant_px": r["grown_plant_px"], "grown_area_mm2": r["grown_area_mm2"],
         "cells": cells.get((r["capture_id"], r["tray_id"]), [])}
        for r in trays
    ]


def hidden_trays(experiment_id: int) -> set[int]:
    """The tray IDs hidden on the experiment's table locations panel (#332)."""
    with _connect() as conn:
        rows = conn.execute("SELECT tray_id FROM experiment_hidden_tray WHERE experiment_id = ?", (experiment_id,))
        return {r[0] for r in rows.fetchall()}


def hide_tray(experiment_id: int, tray_id: int, *, now: str) -> None:
    """Hide tray `tray_id` on the experiment's panel: it gives no warning until shown again. Its
    readings are unchanged. Hiding a hidden tray keeps its first time."""
    with _connect() as conn:
        _experiment(conn, experiment_id)  # LookupError for no such experiment
        conn.execute(
            "INSERT OR IGNORE INTO experiment_hidden_tray (experiment_id, tray_id, hidden_at) VALUES (?, ?, ?)",
            (experiment_id, tray_id, now),
        )


def show_tray(experiment_id: int, tray_id: int) -> None:
    """Show a hidden tray again."""
    with _connect() as conn:
        _experiment(conn, experiment_id)
        conn.execute("DELETE FROM experiment_hidden_tray WHERE experiment_id = ? AND tray_id = ?", (experiment_id, tray_id))


def record_tray_layout(
    experiment_id: int,
    kind: str,
    *,
    made_at: str,
    details: dict,
    capture_id: int | None = None,
    suggestion_id: int | None = None,
) -> dict:
    """Save a suggested tray layout, a check against one, or the cancelling of one (#343); the
    saved row."""
    if kind not in ("suggestion", "check", "cancel"):
        raise ValueError(f"unknown tray layout kind {kind!r}")
    with _connect() as conn:
        _experiment(conn, experiment_id)  # LookupError for no such experiment
        cursor = conn.execute(
            "INSERT INTO tray_layout (experiment_id, kind, made_at, capture_id, suggestion_id, details)"
            " VALUES (?, ?, ?, ?, ?, ?)",
            (experiment_id, kind, made_at, capture_id, suggestion_id, json.dumps(details)),
        )
        layout_id = cursor.lastrowid
    return tray_layout(layout_id)


def tray_layout(layout_id: int) -> dict | None:
    """One saved tray layout, its details decoded; None when there is no such layout."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM tray_layout WHERE id = ?", (layout_id,)).fetchone()
    return None if row is None else {**dict(row), "details": json.loads(row["details"])}


def latest_tray_layout(experiment_id: int, kind: str) -> dict | None:
    """The experiment's newest saved suggestion or check, or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id FROM tray_layout WHERE experiment_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
            (experiment_id, kind),
        ).fetchone()
    return None if row is None else tray_layout(row[0])


def latest_tray_layout_for(suggestion_id: int, kind: str) -> dict | None:
    """The newest check or cancel of suggestion `suggestion_id`, or None."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id FROM tray_layout WHERE suggestion_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
            (suggestion_id, kind),
        ).fetchone()
    return None if row is None else tray_layout(row[0])


def experiment_calibrations(experiment_id: int) -> list[str | None]:
    """The calibrations the experiment's photos were taken under, each once (None for photos with
    none), for whether a cached reading of them is still current (#332)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT calibration FROM capture WHERE experiment_id = ? ORDER BY calibration", (experiment_id,)
        ).fetchall()
    return [row[0] for row in rows]


def experiment_tray_reads(experiment_id: int) -> dict[int, str]:
    """When each of the experiment's photos the tray reader has handled was last read, by capture
    ID, whatever the result (`read`, `read failed`, no trays found and the rest): a photo read or
    read again changes its time, so a cached reading of the experiment knows which photos to look
    at again (#332, #416)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT tray_read.capture_id, tray_read.read_at FROM tray_read"
            " JOIN capture ON capture.id = tray_read.capture_id WHERE capture.experiment_id = ?"
            " ORDER BY capture.taken_at, capture.id",
            (experiment_id,),
        ).fetchall()
    return {capture_id: read_at for capture_id, read_at in rows}


def experiment_shared_tray_photos(experiment_id: int) -> set[int]:
    """Capture ids of the experiment's photos in which two tags lie in one tray outline found in
    the photo (`two tags in one outline`, #331), or, in readings saved before #331, two trays were
    placed in one slot (`two trays in one slot`): a tray carried over the table, or a loose tag on
    a tray (#315)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT DISTINCT tray_reading.capture_id FROM tray_reading"
            " JOIN capture ON capture.id = tray_reading.capture_id"
            " WHERE capture.experiment_id = ?"
            " AND tray_reading.placement IN ('two trays in one slot', 'two tags in one outline')",
            (experiment_id,),
        ).fetchall()
    return {row[0] for row in rows}


def unread_photos(limit: int, since: str) -> list[str]:
    """Paths of up to `limit` photos taken as captures (not validation, calibration or tripwire
    rounds) that have not been read for trays, newest first: those taken at or after `since` (UTC,
    when the reader started) and every photo of the running experiment. Older photos are read
    only when asked (Aaron, 2026-10-22)."""
    with _connect() as conn:
        # Two disjoint index ranges. An OR here let SQLite walk the entire stopped
        # archive on every idle poll. Search older rows only for the one open period.
        rows = conn.execute(
            "SELECT path, taken_at FROM capture WHERE taken_at >= ? AND purpose = 'capture'"
            " AND id NOT IN (SELECT capture_id FROM tray_read)"
            " UNION ALL SELECT path, taken_at FROM capture INDEXED BY capture_experiment"
            " WHERE experiment_id = (SELECT experiment_id FROM experiment_period WHERE ended_at IS NULL)"
            " AND taken_at < ? AND purpose = 'capture' AND id NOT IN (SELECT capture_id FROM tray_read)"
            " ORDER BY taken_at DESC LIMIT ?",
            (since, since, limit),
        ).fetchall()
    return [row["path"] for row in rows]


# --- Experiments ---
# State comes from the periods, never from a stored status: set up (no period), running (newest
# period has no end), stopped (newest period ended). Stop is not final: Resume adds a period, so
# a misunderstood Stop never splits an experiment (Aaron, 2026-10-09).


class ExperimentError(ValueError):
    """An experiment action not allowed in its current state; the message says why."""


def _experiment(conn: sqlite3.Connection, experiment_id: int) -> dict:
    row = conn.execute("SELECT * FROM experiment WHERE id = ?", (experiment_id,)).fetchone()
    if row is None:
        raise LookupError(f"experiment {experiment_id} not found")
    experiment = dict(row)
    experiment["periods"] = [
        dict(p)
        for p in conn.execute(
            "SELECT started_at, ended_at FROM experiment_period WHERE experiment_id = ? ORDER BY id",
            (experiment_id,),
        )
    ]
    if experiment["purged_at"]:
        experiment["state"] = "purged"
    elif not experiment["periods"]:
        experiment["state"] = "set up"
    elif experiment["periods"][-1]["ended_at"] is None:
        experiment["state"] = "running"
    else:
        experiment["state"] = "stopped"
    return experiment


def create_experiment(
    *,
    uuid: str,
    created_at: str,
    name: str | None = None,
    researcher: str | None = None,
    tray_height_mm: float | None = None,
    notes: str | None = None,
    interval_s: float | None = None,
    dwell_limit_h: float | None = None,
) -> dict:
    """A new experiment, set up. `dwell_limit_h`: hours a tray may stay in one table location
    before the page warns (#332); None keeps the column's default, 4 days."""
    with _connect() as conn:
        cursor = conn.execute(
            "INSERT INTO experiment (uuid, name, researcher, tray_height_mm, notes, interval_s,"
            " created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (uuid, name, researcher, tray_height_mm, notes, interval_s, created_at),
        )
        if dwell_limit_h is not None:
            conn.execute("UPDATE experiment SET dwell_limit_h = ? WHERE id = ?", (dwell_limit_h, cursor.lastrowid))
        return _experiment(conn, cursor.lastrowid)


def get_experiment(experiment_id: int) -> dict:
    with _connect() as conn:
        conn.execute("BEGIN")  # the experiment and its periods must agree
        return _experiment(conn, experiment_id)


def list_experiments() -> list[dict]:
    """Every experiment, newest first."""
    with _connect() as conn:
        conn.execute("BEGIN")
        ids = [r[0] for r in conn.execute("SELECT id FROM experiment ORDER BY id DESC")]
        return [_experiment(conn, i) for i in ids]


def running_experiment() -> dict | None:
    with _connect() as conn:
        # A concurrent Stop or switch cannot mix a period with a different owner.
        conn.execute("BEGIN")
        row = conn.execute(
            "SELECT experiment_id FROM experiment_period WHERE ended_at IS NULL"
        ).fetchone()
        return _experiment(conn, row[0]) if row else None


# Name, researcher and notes can be corrected at any time. Tray height can change only before the
# first start: readings already taken depend on it.
# The photo interval can change at any time; a change while running counts slots from then. So can
# how long a tray may stay in one table location: the warning is worked out from the readings each time.
_EDITABLE = {
    "set up": {"name", "researcher", "tray_height_mm", "notes", "interval_s", "dwell_limit_h"},
    "purged": {"notes"},
}
_EDITABLE_LATER = {"name", "researcher", "notes", "interval_s", "dwell_limit_h"}


def experiment_edit_token(experiment: dict) -> str:
    """Version the fields shown when an editor opened, independent of photo and export progress."""
    keys = ("uuid", "state", "schedule_since", "name", "researcher", "tray_height_mm",
            "notes", "interval_s", "dwell_limit_h")
    return hashlib.sha256(json.dumps([experiment[k] for k in keys]).encode()).hexdigest()


def update_experiment(
    experiment_id: int, *, now: str | None = None, edit_token: str | None = None, **fields: object
) -> dict:
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")  # check editability under the same lock as the update
        current = _experiment(conn, experiment_id)
        if edit_token is not None and edit_token != experiment_edit_token(current):
            raise ExperimentError(
                "This experiment changed since you opened it. Nothing saved. "
                "Copy your changes, reload the page and check the latest settings."
            )
        state = current["state"]
        allowed = _EDITABLE.get(state, _EDITABLE_LATER)
        refused = set(fields) - allowed
        if refused and state == "purged":
            raise ExperimentError("only the notes of a purged experiment can be changed")
        if refused:
            raise ExperimentError(
                f"{', '.join(sorted(refused))} cannot be changed once the experiment has started"
            )
        for column, value in fields.items():
            conn.execute(f"UPDATE experiment SET {column} = ? WHERE id = ?", (value, experiment_id))
        # Older forms submit every field even when only notes changed. A fresh clock
        # would postpone the next shot and hide the current schedule's missed slots.
        if state == "running" and "interval_s" in fields and fields["interval_s"] != current["interval_s"]:
            if now is None:
                raise ExperimentError("changing the interval while running needs the time")
            conn.execute("UPDATE experiment SET schedule_since = ? WHERE id = ?", (now, experiment_id))
        return _experiment(conn, experiment_id)


def discard_experiment(experiment_id: int) -> None:
    """Remove an experiment that never started: nothing was recorded under it."""
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if _experiment(conn, experiment_id)["state"] != "set up":
            raise ExperimentError("only an experiment that has never started can be discarded")
        conn.execute("DELETE FROM experiment_hidden_tray WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM reprocess_failure WHERE run_id IN (SELECT id FROM reprocess_run WHERE experiment_id = ?)", (experiment_id,))
        conn.execute("DELETE FROM reprocess_run WHERE experiment_id = ?", (experiment_id,))
        conn.execute("DELETE FROM experiment WHERE id = ?", (experiment_id,))


def start_experiment(
    experiment_id: int,
    *,
    now: str,
    folder: str | None = None,
    stop_running: bool = False,
) -> dict:
    """Start (first time) or resume. `folder` is required on the first start and is the caller's
    to create. With `stop_running`, the running experiment is stopped in the same transaction,
    so there is never a moment with two running or none recorded."""
    with _connect() as conn:
        # A Purge between the state check and the write would leave a purged
        # experiment occupying the only open period, unable to Stop or capture.
        conn.execute("BEGIN IMMEDIATE")
        experiment = _experiment(conn, experiment_id)
        if experiment["state"] == "running":
            raise ExperimentError("this experiment is already running")
        if experiment["state"] == "purged":
            raise ExperimentError("this experiment was purged: its photos are gone")
        running = conn.execute(
            "SELECT experiment_id FROM experiment_period WHERE ended_at IS NULL"
        ).fetchone()
        if running and not stop_running:
            raise ExperimentError("another experiment is running: stop it first")
        if running:
            conn.execute(
                "UPDATE experiment_period SET ended_at = ? WHERE ended_at IS NULL", (now,)
            )
        if experiment["state"] == "set up":
            if folder is None:
                raise ExperimentError("a first start needs a folder")
            conn.execute("UPDATE experiment SET folder = ? WHERE id = ?", (folder, experiment_id))
        conn.execute(
            "INSERT INTO experiment_period (experiment_id, started_at) VALUES (?, ?)",
            (experiment_id, now),
        )
        conn.execute("UPDATE experiment SET schedule_since = ? WHERE id = ?", (now, experiment_id))
        return _experiment(conn, experiment_id)


def stop_experiment(experiment_id: int, *, now: str) -> dict:
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if _experiment(conn, experiment_id)["state"] != "running":
            raise ExperimentError("this experiment is not running")
        conn.execute(
            "UPDATE experiment_period SET ended_at = ? WHERE experiment_id = ? AND ended_at IS NULL",
            (now, experiment_id),
        )
        return _experiment(conn, experiment_id)


# --- Scheduled photos (scheduler.py) ---


def record_scheduled_photos(
    experiment_id: int, schedule_since: str, slots: list[tuple[int, str, int | None, str | None]]
) -> None:
    """Record slots as (slot, due_at, capture_id, missed_reason)."""
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO scheduled_photo (experiment_id, schedule_since, slot, due_at,"
            " capture_id, missed_reason) VALUES (?, ?, ?, ?, ?, ?)",
            [(experiment_id, schedule_since, *slot) for slot in slots],
        )


def unlinked_slots(experiment_id: int) -> list[dict]:
    """Slots recorded as neither taken nor missed: their photo was saved to disk while rig.db
    could not be written, so it has no row yet (#439). Oldest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, due_at FROM scheduled_photo WHERE experiment_id = ?"
            " AND capture_id IS NULL AND missed_reason IS NULL ORDER BY due_at",
            (experiment_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def link_unlinked_slots(
    experiment_id: int, interval_s: float, *, not_found: str,
    unreadable: Sequence[str] = (), unreadable_reason: str | None = None,
    photo_paths: Mapping[tuple[str, int], str] | None = None,
    manual_paths: Collection[str] = (),
) -> None:
    """Link each of `unlinked_slots` to its photo (#439). `photo_paths` maps `(schedule start,
    slot)` to the path of the photo whose info file names that slot (#488): a slot is linked to
    its own photo, whenever it was saved. A slot no info file names, as for photos saved before
    #488, is linked to the experiment's earliest `capture` photo taken within its interval that
    no slot holds and no info file identifies as manual or assigned to another slot.
    A slot with no photo is missed with the reason
    `unreadable_reason` when a photo whose info file could not be read was taken within its
    interval (`unreadable`, UTC times, #481), otherwise with the reason `not_found`."""
    named = photo_paths or {}
    claimed = set(named.values()).union(manual_paths)
    unreadable_at = [datetime.fromisoformat(t) for t in unreadable]
    with _connect() as conn:
        for slot in conn.execute(
            "SELECT id, schedule_since, slot, due_at FROM scheduled_photo WHERE experiment_id = ?"
            " AND capture_id IS NULL AND missed_reason IS NULL ORDER BY due_at",
            (experiment_id,),
        ).fetchall():
            path = named.get((slot["schedule_since"], slot["slot"]))
            if path is not None:
                photo = conn.execute(
                    "SELECT id FROM capture WHERE path = ? AND experiment_id = ? AND purpose = 'capture'",
                    (path, experiment_id),
                ).fetchone()
            else:
                candidates = conn.execute(
                    "SELECT id, path FROM capture WHERE experiment_id = ? AND purpose = 'capture'"
                    " AND julianday(taken_at) >= julianday(?)"
                    " AND julianday(taken_at) < julianday(?) + ? / 86400.0"
                    " AND id NOT IN (SELECT capture_id FROM scheduled_photo"
                    "  WHERE experiment_id = ? AND capture_id IS NOT NULL)"
                    " ORDER BY taken_at",
                    (experiment_id, slot["due_at"], slot["due_at"], interval_s, experiment_id),
                ).fetchall()
                photo = next((c for c in candidates if c["path"] not in claimed), None)
            if photo is not None:
                conn.execute("UPDATE scheduled_photo SET capture_id = ? WHERE id = ?", (photo["id"], slot["id"]))
                continue
            due = datetime.fromisoformat(slot["due_at"])
            in_slot = any(due <= t < due + timedelta(seconds=interval_s) for t in unreadable_at)
            reason = unreadable_reason if in_slot and unreadable_reason else not_found
            conn.execute("UPDATE scheduled_photo SET missed_reason = ? WHERE id = ?", (reason, slot["id"]))


def save_photo_quality(changed_at: str, quality: int, chroma: str) -> None:
    """Save the photo quality setting (`camera_settings`, settings.PHOTO_QUALITY_SETTING) and
    record the change, in one transaction, so a setting never changes without its row (#359)."""
    from npec_rig.settings import CAMERA_SETTINGS_DDL, PHOTO_QUALITY_SETTING

    with _connect() as conn:
        conn.execute(CAMERA_SETTINGS_DDL)
        conn.execute(
            "INSERT INTO camera_settings (name, value) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET value = excluded.value",
            (PHOTO_QUALITY_SETTING, json.dumps({"quality": quality, "chroma": chroma})),
        )
        conn.execute(
            "INSERT INTO photo_quality_change (changed_at, quality, chroma) VALUES (?, ?, ?)",
            (changed_at, quality, chroma),
        )


def photo_quality_changes() -> list[dict]:
    """Every change of the photo quality setting, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT changed_at, quality, chroma FROM photo_quality_change ORDER BY id DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def record_app_start(started_at: str) -> None:
    with _connect() as conn:
        conn.execute("INSERT INTO app_start (started_at) VALUES (?)", (started_at,))


def app_starts(after: str) -> list[str]:
    """When the app started since `after`, oldest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT started_at FROM app_start WHERE started_at > ? ORDER BY started_at", (after,)
        ).fetchall()
    return [started_at for (started_at,) in rows]


def last_photo_taken_at(experiment_id: int, until: str) -> str | None:
    """When the experiment's newest photo taken up to `until` was taken; None before its first.
    One index lookup, for the schedule's downtime on every page refresh (#416)."""
    with _connect() as conn:
        (taken_at,) = conn.execute(
            "SELECT MAX(taken_at) FROM capture WHERE experiment_id = ? AND taken_at <= ?", (experiment_id, until)
        ).fetchone()
    return taken_at


def scheduled_photos_taken(experiment_id: int, schedule_since: str, *, restarts: list[str] | None = None) -> list[dict]:
    """Scheduled photos taken in slot order. Given restart times, return only photos that
    crossed a restart (due before it and taken at or after it). An uninterrupted schedule
    needs no query. Bound candidates in SQL and check each against the first restart after
    its due time, without retaining every on-time photo in memory."""
    starts = sorted(restarts or ())
    if restarts is not None and not starts:
        return []
    bounds = " AND s.due_at < ? AND c.taken_at >= ?" if starts else ""
    params = (starts[-1], starts[0]) if starts else ()
    photos = []
    with _connect() as conn:
        rows = conn.execute(
            "SELECT s.due_at, c.taken_at FROM scheduled_photo s"
            " JOIN capture c ON c.id = s.capture_id AND c.experiment_id = s.experiment_id"  # ids of a purge are reused (#490)
            f" WHERE s.experiment_id = ? AND s.schedule_since = ?{bounds} ORDER BY s.slot",
            (experiment_id, schedule_since, *params),
        )
        for due_at, taken_at in rows:
            if starts and starts[bisect.bisect_right(starts, due_at)] > taken_at:
                continue
            photos.append({"due_at": due_at, "taken_at": taken_at})
    return photos


def last_scheduled_slot(experiment_id: int, schedule_since: str) -> int:
    """Last slot recorded, taken or missed, or zero. The scheduler needs only one index
    lookup per tick, never all the totals and reasons the operator page shows."""
    with _connect() as conn:
        return conn.execute(
            "SELECT COALESCE(MAX(slot), 0) FROM scheduled_photo WHERE experiment_id = ? AND schedule_since = ?",
            (experiment_id, schedule_since),
        ).fetchone()[0]


def schedule_progress(experiment_id: int, schedule_since: str) -> dict:
    """The last slot recorded (0 before the first), photos taken and missed, the missed ones
    counted by reason, and when the last photo was due."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT COALESCE(MAX(slot), 0), COUNT(capture_id), COUNT(missed_reason),"
            " MAX(CASE WHEN capture_id IS NOT NULL THEN due_at END)"
            " FROM scheduled_photo WHERE experiment_id = ? AND schedule_since = ?",
            (experiment_id, schedule_since),
        ).fetchone()
        reasons = conn.execute(
            "SELECT missed_reason, COUNT(*) FROM scheduled_photo WHERE experiment_id = ?"
            " AND schedule_since = ? AND missed_reason IS NOT NULL GROUP BY missed_reason",
            (experiment_id, schedule_since),
        ).fetchall()
    return {
        "last_slot": row[0],
        "photos_taken": row[1],
        "photos_missed": row[2],
        "missed_reasons": dict(reasons),
        "last_photo_due_at": row[3],
    }


# --- Exports ---


def capture_ids(experiment_id: int) -> set[int]:
    """IDs to compare with the download manifest, without loading every photo's metadata."""
    with _connect() as conn:
        return {r[0] for r in conn.execute("SELECT id FROM capture WHERE experiment_id = ?", (experiment_id,))}


def captures_for_experiment(experiment_id: int, until: str | None = None) -> list[dict]:
    """The experiment's photos, oldest first; with `until`, only those taken up to that time."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM capture WHERE experiment_id = ? AND (? IS NULL OR taken_at <= ?)"
            " ORDER BY taken_at",
            (experiment_id, until, until),
        ).fetchall()
    return [dict(row) for row in rows]


def captures_in_range(experiment_id: int, start: str, end: str) -> list[dict]:
    """The experiment's photos taken in `[start, end)`, oldest first: for a picker that asks for
    one month or one day at a time (routes/data.py's Cell crops calendar, #586) without scanning
    and deserialising the experiment's whole capture history on every click, as
    `captures_for_experiment` would (found in review, 2026-11-30)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM capture WHERE experiment_id = ? AND taken_at >= ? AND taken_at < ?"
            " ORDER BY taken_at",
            (experiment_id, start, end),
        ).fetchall()
    return [dict(row) for row in rows]


def create_export(experiment_id: int, *, now: str, data: bool = True, photos: bool = True) -> dict:
    """A new export, refused for an experiment that has never started, or while an export, of it
    or of another experiment, is still being prepared. A running experiment can be exported: the export holds its photos
    up to `now` (Aaron, 2026-10-09). `data` and `photos`: what the user ticked to go in it."""
    with _connect() as conn:
        # Take the write lock before checking, so two clicks cannot both start one.
        conn.execute("BEGIN IMMEDIATE")
        state = _experiment(conn, experiment_id)["state"]
        if state == "set up":
            raise ExperimentError("an experiment that has not started has nothing to export")
        if state == "purged":
            raise ExperimentError("this experiment was purged: there is nothing left to export")
        # One data file built at a time on the rig (#437): two at once doubled the time of each.
        busy = conn.execute("SELECT experiment_id FROM export WHERE finished_at IS NULL").fetchone()
        if busy and busy[0] == experiment_id:
            raise ExperimentError("an export of this experiment is already being prepared")
        if busy:
            raise ExperimentError("an export of another experiment is being prepared: export again when it is done")
        if data and conn.execute(
            "SELECT 1 FROM reprocess_run WHERE experiment_id = ? AND state = 'running' LIMIT 1", (experiment_id,)
        ).fetchone():
            raise ExperimentError("A Reprocess is running on this experiment. Export its data when the run finishes.")
        cursor = conn.execute(
            "INSERT INTO export (experiment_id, started_at, data, photos) VALUES (?, ?, ?, ?)",
            (experiment_id, now, int(data), int(photos)),
        )
        return dict(conn.execute("SELECT * FROM export WHERE id = ?", (cursor.lastrowid,)).fetchone())


def finish_export(export_id: int, *, now: str, file: str, bytes: int, files: int, manifest_sha256: str) -> None:
    with _connect() as conn:
        conn.execute(
            "UPDATE export SET finished_at = ?, file = ?, bytes = ?, files = ?, manifest_sha256 = ?"
            " WHERE id = ?",
            (now, file, bytes, files, manifest_sha256, export_id),
        )


def ready_export(export_id: int, *, now: str, photo_parts: int, file: str, bytes: int) -> bool:
    """An export in parts (#368) is ready once its data file, part 0, is built (#437): `file`, its
    path from the rig's data folder, and its size. False, and nothing changed, when the export was
    already ended (stopped, or failed by a restart) while it was built."""
    with _connect() as conn:
        return conn.execute(
            "UPDATE export SET finished_at = ?, photo_parts = ?, file = ?, bytes = ?"
            " WHERE id = ? AND finished_at IS NULL",
            (now, photo_parts, file, bytes, export_id),
        ).rowcount == 1


def unfinished_export() -> dict | None:
    """The export being prepared on the rig, if any: at most one at a time (#437)."""
    with _connect() as conn:
        row = conn.execute("SELECT * FROM export WHERE finished_at IS NULL ORDER BY id LIMIT 1").fetchone()
    return dict(row) if row else None


def purge_busy(experiment_id: int) -> str | None:
    """Why Purge must wait, in plain words, or None (#490): an export of the experiment is being
    prepared, or a Reprocess of it runs. The same check runs again inside the delete (`purge_experiment`)."""
    with _connect() as conn:
        return _purge_busy(conn, experiment_id)


def _purge_busy(conn: sqlite3.Connection, experiment_id: int) -> str | None:
    if conn.execute(
        "SELECT 1 FROM export WHERE experiment_id = ? AND finished_at IS NULL LIMIT 1", (experiment_id,)
    ).fetchone():
        return "An export of this experiment is being prepared. Purge when it is done."
    if conn.execute(
        "SELECT 1 FROM reprocess_run WHERE experiment_id = ? AND state = 'running' LIMIT 1", (experiment_id,)
    ).fetchone():
        return "A Reprocess of this experiment is running. Purge when it is done."
    return None


def record_part_sent(export_id: int, part: int, *, now: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO export_part_sent (export_id, part, sent_at) VALUES (?, ?, ?)", (export_id, part, now)
        )


def parts_sent(export_id: int) -> set[int]:
    """The parts of an export sent in full at least once."""
    with _connect() as conn:
        rows = conn.execute("SELECT DISTINCT part FROM export_part_sent WHERE export_id = ?", (export_id,))
        return {row[0] for row in rows}


def fail_export(export_id: int, *, now: str, error: str, wait: bool = True) -> None:
    with _connect() as conn:
        if not wait:
            conn.execute("PRAGMA busy_timeout = 0")  # a status poll must not wait on another writer
        conn.execute(
            "UPDATE export SET finished_at = ?, error = ? WHERE id = ? AND finished_at IS NULL", (now, error, export_id)
        )


def fail_unfinished_exports(*, now: str) -> int:
    """At app start: an export still marked as being prepared was cut off by a restart."""
    with _connect() as conn:
        return conn.execute(
            "UPDATE export SET finished_at = ?, error = 'the app restarted while it was being"
            " prepared' WHERE finished_at IS NULL",
            (now,),
        ).rowcount


def get_export(export_id: int) -> dict:
    with _connect() as conn:
        row = conn.execute("SELECT * FROM export WHERE id = ?", (export_id,)).fetchone()
    if row is None:
        raise LookupError(f"export {export_id} not found")
    return dict(row)


def exports_for(experiment_id: int) -> list[dict]:
    """The experiment's exports, newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT * FROM export WHERE experiment_id = ? ORDER BY id DESC", (experiment_id,)
        ).fetchall()
    return [dict(row) for row in rows]


# --- Purge ---
# PLAN.md, *Purging an experiment*: the one deletion. The experiment's row stays as the record.


def tray_reading_count(experiment_id: int) -> int:
    """How many trays were read in the experiment's photos: the lines of its tray-readings.csv."""
    with _connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM tray_reading r JOIN capture c ON c.id = r.capture_id"
            " WHERE c.experiment_id = ?",
            (experiment_id,),
        ).fetchone()[0]


def cell_reading_count(experiment_id: int) -> int:
    """How many cells were read in the experiment's photos: the lines of its cell-readings.csv."""
    with _connect() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM cell_reading r JOIN capture c ON c.id = r.capture_id"
            " WHERE c.experiment_id = ?",
            (experiment_id,),
        ).fetchone()[0]


def save_export_part_files(export_id: int, parts: list[list[tuple[int, str, int | None]]]) -> None:
    """Record every photo part's files once, when the export's data file is built (#482): `parts`
    holds part 1 first, then part 2, and so on; each file is (the capture's id, its name in the
    zip, its size, or None when it was missing on the rig at that moment). A download or Purge
    reads this stored list from then on, never recomputing it from what is on disk now."""
    rows = [
        (export_id, part, capture_id, name, size)
        for part, files in enumerate(parts, start=1)
        for capture_id, name, size in files
    ]
    if not rows:
        return
    with _connect() as conn:
        conn.executemany(
            "INSERT INTO export_part_file (export_id, part, capture_id, name, bytes) VALUES (?, ?, ?, ?, ?)",
            rows,
        )


def export_part_files(export_id: int, part: int) -> list[dict]:
    """The stored files of one photo part (1 and up) of the export, oldest capture first: each
    file's capture id, its name in the zip and the size recorded when the export was built (None:
    missing on the rig then)."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT capture_id, name, bytes FROM export_part_file WHERE export_id = ? AND part = ? ORDER BY id",
            (export_id, part),
        ).fetchall()
    return [dict(row) for row in rows]


def export_sent_coverage(export_id: int) -> dict:
    """Of the export's stored photo-part files: the capture ids verifiably sent (every one of
    their files' sizes was recorded at build time, in a part sent in full — a capture is two
    files, .jpg and .json, and one being sent does not cover the other, #482 review), and the
    (capture id, name) of files recorded missing on the rig when the export was built, from a
    part that was sent. Whether a missing file has since appeared is for the caller, which can
    read the rig's disk; this module only reads rig.db."""
    sent, missing = set(), []
    with _connect() as conn:
        # A part can be downloaded repeatedly. Membership keeps only one copy of each file.
        rows = conn.execute(
            "SELECT capture_id, name, bytes, part FROM export_part_file"
            " WHERE export_id = ? AND part IN (SELECT part FROM export_part_sent WHERE export_id = ?)"
            " ORDER BY capture_id", (export_id, export_id),
        )
        for capture_id, group in groupby(rows, key=lambda row: row[0]):
            pair = sorted(group, key=lambda row: row[1])
            # A damaged manifest with only one row is not evidence that both files were sent.
            if (len(pair) != 2 or pair[0]["part"] != pair[1]["part"] or not pair[0]["name"].endswith(".jpg")
                    or pair[1]["name"] != pair[0]["name"][:-4] + ".json"):
                continue
            if all(f["bytes"] is not None for f in pair):
                sent.add(capture_id)
            else:
                missing.extend({"capture_id": capture_id, "name": f["name"]} for f in pair if f["bytes"] is None)
    return {"sent_capture_ids": sent, "missing_at_build": missing}


def export_change(experiment_id: int, started_at: str) -> str | None:
    """Why a downloaded export can no longer be trusted to cover the current data."""
    with _connect() as conn:
        return _export_change(conn, experiment_id, started_at)


def _export_change(conn: sqlite3.Connection, experiment_id: int, started_at: str) -> str | None:
    # Include changes made while the ZIP was being built, not just after it finished.
    # The background reader and Show tags can also add data outside a Reprocess.
    if conn.execute(
        "SELECT 1 FROM reprocess_run WHERE experiment_id = ? AND finished_at > ? LIMIT 1",
        (experiment_id, started_at),
    ).fetchone() or conn.execute(
        "SELECT 1 FROM capture c LEFT JOIN tray_read r ON r.capture_id = c.id"
        " LEFT JOIN exclusion e ON e.capture_id = c.id"
        " WHERE c.experiment_id = ? AND (r.read_at > ? OR e.worked_out_at > ?) LIMIT 1",
        (experiment_id, started_at, started_at),
    ).fetchone():
        return "reprocessed"
    if conn.execute(
        "SELECT 1 FROM experiment_period WHERE experiment_id = ? AND (started_at > ? OR ended_at > ?) LIMIT 1",
        (experiment_id, started_at, started_at),
    ).fetchone():
        return "period_changed"
    return None


def newest_export_for_purge(experiment_id: int) -> dict | None:
    """The experiment's newest export that finished without error and was not removed, whatever
    it was ticked to hold: the one candidate Purge checks part 0 and photo coverage against
    (#482), so the two are never a mix of two different exports."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM export WHERE experiment_id = ? AND finished_at IS NOT NULL"
            " AND error IS NULL AND removed_at IS NULL ORDER BY id DESC LIMIT 1",
            (experiment_id,),
        ).fetchone()
    return dict(row) if row else None


def complete_export(experiment_id: int) -> dict | None:
    """The newest export that holds every current photo of the experiment, verifiably: the photos
    and data ticked (#368), finished, no error, its zip not removed, part 0 sent in full, no
    Reprocess finished since, and every capture row covered by a photo part sent in full (#482). A
    photo added, or reappeared, after the export's list was fixed is not covered, however recent
    the export."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT * FROM export WHERE experiment_id = ? AND finished_at IS NOT NULL"
            " AND data = 1 AND photos = 1 AND error IS NULL AND removed_at IS NULL"
            " ORDER BY id DESC LIMIT 1",
            (experiment_id,),
        ).fetchone()
    if row is None:
        return None
    export = dict(row)
    if 0 not in parts_sent(export["id"]):
        return None
    if export_change(experiment_id, export["started_at"]):
        return None
    all_ids = capture_ids(experiment_id)
    if all_ids - export_sent_coverage(export["id"])["sent_capture_ids"]:
        return None
    return export


def purge_experiment(
    experiment_id: int, *, now: str, covered_ids: Collection[int] | None = None, export_started_at: str | None = None,
) -> dict:
    """Mark a stopped experiment purged, delete its photo rows, their tray readings and
    exclusions, and mark its exports removed, in one transaction. The caller deletes the folder afterwards.
    Refused, deleting nothing, while an export or a Reprocess of it runs, and, given `covered_ids`
    (the photos an export was found to cover), when the experiment has a photo outside them (#490):
    both are checked again here, inside the lock, as a photo or a job may have appeared since the
    caller's own check."""
    with _connect() as conn:
        conn.execute("BEGIN IMMEDIATE")
        if _experiment(conn, experiment_id)["state"] != "stopped":
            raise ExperimentError("only a stopped experiment can be purged")
        busy = _purge_busy(conn, experiment_id)  # again, inside the lock: a job may have started (#490)
        if busy is not None:
            raise ExperimentError(busy)
        if export_started_at is not None and _export_change(conn, experiment_id, export_started_at):
            raise ExperimentError("The experiment changed after this export started: export again")
        if covered_ids is not None:
            added = {row[0] for row in conn.execute("SELECT id FROM capture WHERE experiment_id = ?", (experiment_id,))}
            if added - set(covered_ids):
                raise ExperimentError(f"{len(added - set(covered_ids))} photos were added after this export: export again")
        photos = "SELECT id FROM capture WHERE experiment_id = ?"
        conn.execute(f"DELETE FROM tray_reading WHERE capture_id IN ({photos})", (experiment_id,))
        conn.execute(f"DELETE FROM cell_reading WHERE capture_id IN ({photos})", (experiment_id,))
        conn.execute(f"DELETE FROM tray_read WHERE capture_id IN ({photos})", (experiment_id,))
        conn.execute(f"DELETE FROM exclusion WHERE capture_id IN ({photos})", (experiment_id,))
        conn.execute(f"DELETE FROM export_part_file WHERE capture_id IN ({photos})", (experiment_id,))
        # The existing index starts with export_id, then capture_id. Without statistics
        # SQLite can scan every remaining export's file list for EACH deleted photo's
        # foreign-key check. Refresh this index only, enabling seeks by capture_id across
        # export IDs. This is ordinary planner metadata and leaves user_version alone.
        conn.execute("ANALYZE export_part_file_capture")
        conn.execute("DELETE FROM capture WHERE experiment_id = ?", (experiment_id,))
        conn.execute(
            "UPDATE export SET removed_at = ? WHERE experiment_id = ? AND removed_at IS NULL",
            (now, experiment_id),
        )
        conn.execute("UPDATE experiment SET purged_at = ? WHERE id = ?", (now, experiment_id))
        purged = _experiment(conn, experiment_id)
    _readings_changed()
    return purged


# --- Reprocess runs (#483) ------------------------------------------------------------------------


def create_reprocess_run(experiment_id: int, *, total: int, started_at: str) -> int:
    """Record a Reprocess of `experiment_id` that has started, over `total` photos; its id."""
    with _connect() as conn:
        # A data ZIP must not contain a mix of readings from before and after the
        # same Reprocess. Take the write lock just as create_export does.
        conn.execute("BEGIN IMMEDIATE")
        if conn.execute(
            "SELECT 1 FROM export WHERE experiment_id = ? AND data = 1 AND finished_at IS NULL LIMIT 1",
            (experiment_id,),
        ).fetchone():
            raise ExperimentError("A data export is being built for this experiment. Reprocess when it finishes.")
        return conn.execute(
            "INSERT INTO reprocess_run (experiment_id, started_at, state, total, done, failed)"
            " VALUES (?, ?, 'running', ?, 0, 0)",
            (experiment_id, started_at, total),
        ).lastrowid


def update_reprocess_run(run_id: int, *, done: int, failed: int, state: str | None = None, finished_at: str | None = None) -> None:
    """Save how far run `run_id` has got; with `state` and `finished_at`, how it ended."""
    with _connect() as conn:
        conn.execute(
            "UPDATE reprocess_run SET done = ?, failed = ?, state = COALESCE(?, state),"
            " finished_at = COALESCE(?, finished_at) WHERE id = ?",
            (done, failed, state, finished_at, run_id),
        )


def add_reprocess_failure(run_id: int, *, path: str, reason: str, failed_at: str) -> None:
    with _connect() as conn:
        conn.execute(
            "INSERT INTO reprocess_failure (run_id, path, reason, failed_at) VALUES (?, ?, ?, ?)",
            (run_id, path, reason, failed_at),
        )


def _reprocess_run(conn: sqlite3.Connection, row: sqlite3.Row | None, *, failures: bool = True) -> dict | None:
    if row is None:
        return None
    run = dict(row)
    if failures:
        run["failures"] = [
            {"path": f["path"], "reason": f["reason"]}
            for f in conn.execute("SELECT path, reason FROM reprocess_failure WHERE run_id = ? ORDER BY id", (run["id"],))
        ]
    return run


def latest_reprocess_run(experiment_id: int, *, failures: bool = True) -> dict | None:
    """The newest Reprocess of the experiment with its failed photos (`failures`: path and reason;
    left out, and not read, with `failures` False), None when it has had none."""
    with _connect() as conn:
        return _reprocess_run(conn, conn.execute(
            "SELECT * FROM reprocess_run WHERE experiment_id = ? ORDER BY id DESC LIMIT 1", (experiment_id,)).fetchone(),
            failures=failures)


def running_reprocess_run() -> dict | None:
    """The Reprocess marked running, whichever experiment, without its failed photos."""
    with _connect() as conn:
        return _reprocess_run(conn, conn.execute(
            "SELECT * FROM reprocess_run WHERE state = 'running' ORDER BY id DESC LIMIT 1").fetchone(), failures=False)


def last_finished_reprocess_rate() -> dict | None:
    """The newest finished Reprocess that redid photos: its id, the photos it redid (done less the
    ones it failed at) and its seconds, for an estimate of how long the next one takes. A run that
    gave a photo up for a lock is left out: that costs the tries' waits and says nothing of the time
    a photo takes. None when there is none."""
    with _connect() as conn:
        row = conn.execute(
            "SELECT id, done - failed AS redone, started_at, finished_at FROM reprocess_run"
            " WHERE state = 'finished' AND done - failed > 0 AND finished_at IS NOT NULL"
            " AND NOT EXISTS (SELECT 1 FROM reprocess_failure WHERE run_id = reprocess_run.id AND reason LIKE '%rig.db stayed locked%')"
            " ORDER BY id DESC LIMIT 1").fetchone()
    if row is None:
        return None
    seconds = (datetime.fromisoformat(row["finished_at"]) - datetime.fromisoformat(row["started_at"])).total_seconds()
    return {"run": row["id"], "photos": row["redone"], "seconds": seconds}


def interrupt_running_reprocesses(*, finished_at: str) -> int:
    """Mark every Reprocess still 'running' as 'interrupted': at start-up, none is running in this
    process, so one left running was cut off when the app stopped. Returns how many."""
    with _connect() as conn:
        return conn.execute(
            "UPDATE reprocess_run SET state = 'interrupted', finished_at = ? WHERE state = 'running'", (finished_at,)).rowcount
