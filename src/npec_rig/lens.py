"""The lens model of a wide-angle lens, and straightening a photo with it (#599).

An M12 wide-angle lens bends straight lines on the table into curves, so tags at the edge of the
photo are squashed and tray outlines cannot be fitted. Nothing in software says which lens is
fitted, so a rig with such a lens is given a lens model: a file fitted to printed sheets of tags
photographed on that rig, with its residual. Without one the photo is used as taken, as before.

The model is equisolid (r_d = 2 f sin(theta / 2)), fitted on t2-extreme 2026-12-11 against the
other models tried there (metrology log 62). The straightened image is a pinhole view of the same
scene (r_u = f tan(theta)), so the in-plane scale field and homographies work on it unchanged.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


class LensModelError(ValueError):
    """A lens model file that cannot be used: missing, unreadable, or of an unknown kind."""


@dataclass(frozen=True)
class LensModel:
    id: str
    projection: str
    image_size: tuple[int, int]  # (width, height) of the photos it was fitted on
    centre_px: tuple[float, float]  # where the lens axis meets the photo
    focal_px: float
    output_size: tuple[int, int]  # (width, height) of the straightened image
    output_centre_px: tuple[float, float]  # where the lens axis lands in it
    zoom: float  # straightened px per px of a pinhole view of focal length focal_px
    fit_rms_px: float
    held_out_rms_px: float
    measured_at: str
    source: str


def lens_dir() -> Path:
    """The folder of this rig's lens models: one JSON file each, never changed once written."""
    return Path(os.environ.get("NPEC_RIG_LENS_DIR", "/var/lib/npec-rig/lens"))


def model_path(model_id: str) -> Path:
    """The file of lens model `model_id` in this rig's lens folder. An id that is not a plain file
    name (empty, a path, a leading dot) raises LensModelError."""
    if not isinstance(model_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", model_id):
        raise LensModelError(f"{model_id!r} is not a lens model name")
    return lens_dir() / f"{model_id}.json"


MODEL_VERSION = 1  # the model file layout this code reads
PROJECTIONS = ("equisolid",)  # the lens projections this code can straighten


def load_model(path: str | os.PathLike) -> LensModel:
    """The lens model in `path`; its id is the file name without `.json`. A file this code cannot
    use raises LensModelError: a photo straightened by a guess would give wrong numbers."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise LensModelError(f"lens model {path.name} could not be read: {error}") from error
    if not isinstance(data, dict):
        raise LensModelError(f"lens model {path.name} is not a lens model: {type(data).__name__}, not an object")
    if type(data.get("version")) is not int or data["version"] != MODEL_VERSION:
        raise LensModelError(f"lens model {path.name} is version {data.get('version')!r}, this app reads {MODEL_VERSION}")
    if data.get("projection") not in PROJECTIONS:
        raise LensModelError(f"lens model {path.name} has projection {data.get('projection')!r}, not one of {PROJECTIONS}")
    try:
        output = data["output"]
        model = LensModel(
            id=path.stem,
            projection=data["projection"],
            image_size=(int(data["image_size"][0]), int(data["image_size"][1])),
            centre_px=(float(data["centre_px"][0]), float(data["centre_px"][1])),
            focal_px=float(data["focal_px"]),
            output_size=(int(output["size"][0]), int(output["size"][1])),
            output_centre_px=(float(output["centre_px"][0]), float(output["centre_px"][1])),
            zoom=float(output["zoom"]),
            fit_rms_px=float(data["residual_px"]["fit_rms"]),
            held_out_rms_px=float(data["residual_px"]["held_out_rms"]),
            measured_at=str(data["measured_at"]),
            source=str(data["source"]),
        )
    except (KeyError, IndexError, TypeError, ValueError, AttributeError) as error:
        raise LensModelError(f"lens model {path.name} is missing or has a bad field: {error!r}") from error
    numbers = (*model.centre_px, model.focal_px, *model.output_centre_px, model.zoom, model.fit_rms_px, model.held_out_rms_px)
    if not all(math.isfinite(n) for n in numbers):
        raise LensModelError(f"lens model {path.name} has a number that is NaN or infinite")
    if model.focal_px <= 0 or model.zoom <= 0 or min(model.image_size + model.output_size) <= 0:
        raise LensModelError(f"lens model {path.name} has a focal length, zoom or size that is not positive")
    return model


def straighten_points(model: LensModel, points) -> np.ndarray:
    """Points in a photo of the model's own size, as (x, y) rows, moved to where they lie in the
    straightened image. A point at or beyond 90 degrees from the lens axis has no place in a
    pinhole view and comes back as NaN."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    centre = np.array(model.centre_px)
    offset = pts - centre
    r_d = np.hypot(offset[:, 0], offset[:, 1])
    f = model.focal_px
    # Equisolid: r_d = 2 f sin(theta / 2). Beyond theta = 90 deg (r_d = 2 f sin 45 deg) tan is infinite.
    half_sine = r_d / (2 * f)
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = 2 * np.arcsin(np.where(half_sine < np.sin(np.pi / 4), half_sine, np.nan))
        stretch = np.where(r_d > 0, f * np.tan(theta) / r_d, 1.0)
    return np.array(model.output_centre_px) + model.zoom * offset * stretch[:, None]



def installed_models() -> list[LensModel]:
    """Every lens model in this rig's lens folder that this app can use, by id. A file it cannot
    read, or whose name is not a model name, is left out: choosing it would be refused anyway."""
    models = []
    for path in sorted(lens_dir().glob("*.json")):
        try:
            model_path(path.stem)
            models.append(load_model(path))
        except LensModelError:
            continue
    return models

@dataclass(frozen=True)
class LensInUse:
    model_id: str | None  # None: a standard lens, no correction
    model: LensModel | None  # None with an id: the model cannot be read, see error
    error: str | None


def in_use() -> LensInUse:
    """The lens model this rig's setting names, or why it cannot be used."""
    from npec_rig import settings

    model_id = settings.lens_model_id()
    if model_id is None:
        return LensInUse(None, None, None)
    try:
        return LensInUse(model_id, load_model(model_path(model_id)), None)
    except LensModelError as error:
        return LensInUse(model_id, None, str(error))


# The lens model in use, read at most once a second: every live frame asks for it, and reading
# rig.db and the model file for each one competes with photo work on the Pi (review of #599
# part 2). Keyed on the database and lens folder, so a test's own never leaks into another's;
# set_lens_model forgets it, so a change shows at once.
CURRENT_MODEL_TTL_S = 1.0
_current: dict = {}
_current_lock = threading.Lock()


def current_model() -> LensModel | None:
    """The lens model in use, or None for a standard lens or one that cannot be read."""
    from npec_rig import settings

    key = (str(settings.db_path()), str(lens_dir()))
    now = time.monotonic()
    with _current_lock:
        if _current.get("key") == key and now - _current["at"] < CURRENT_MODEL_TTL_S:
            return _current["model"]
    model = in_use().model
    with _current_lock:
        _current.update(key=key, at=now, model=model)
    return model


def forget_current_model() -> None:
    with _current_lock:
        _current.clear()


# Rows of the straightened image worked out at a time while building its remap tables: bounds the
# memory the build needs (about 50 MB at 5000 px wide) on a 4 GB Pi. A choice, not a measurement.
MAP_BAND_ROWS = 256


def straighten(model: LensModel, image: np.ndarray, fit: tuple[int, int] | None = None) -> np.ndarray:
    """The photo straightened: a pinhole view of the same scene, of the model's output size.

    `image` may also be a smaller frame of the same view (the live view), the same shape as the
    photos the model was fitted on; it is straightened at its own scale. With `fit` (width,
    height), the straightened view is scaled to fit that frame instead, centred, with black bands
    where the shapes differ: the live view keeps the frame size its pages are drawn for. Anything
    outside the photo or the straightened view comes out black."""
    with _maps_lock:  # two threads on a cold cache would each build the full tables
        map_xy, map_frac = _maps(model, image.shape[1], image.shape[0], fit)
    return cv2.remap(image, map_xy, map_frac, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


# The tables of the last three sizes asked for (the photo, the live frame and the preview) are kept
# for the life of the app: 6 bytes per straightened pixel, so about 90 MB for t2-extreme's
# 5250 x 2850 output and 11 MB for its 1536 x 1152 live frame. A larger output costs more; check it against the 4 GB Pi before a
# model with one is used. Building them took 0.56 s on media-server (#599).
_maps_lock = threading.Lock()


def view_to_photo(model: LensModel, points, width: int, height: int, fit: tuple[int, int] | None = None) -> np.ndarray:
    """Points of the straightened view of a `width` x `height` image (as `straighten` makes it,
    with the same `fit`) moved back to that image: where a tap on the live view lands in the
    frame the camera gave. A point off the straightened view comes back as NaN."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y, outside = _view_to_image(model, width, height, fit, pts[:, 0], pts[:, 1])
    out = np.column_stack([x, y])
    out[outside] = np.nan
    return out


def _view_frame(model: LensModel, width: int, height: int, fit: tuple[int, int] | None):
    """The straightened view's size, and the scale and offsets placing the model's output in it."""
    fit_w, fit_h = model.image_size
    scale = width / fit_w
    if abs(height / fit_h - scale) > 0.01 * scale:
        raise LensModelError(
            f"a {width} x {height} image is not the shape of the {fit_w} x {fit_h} photos lens model {model.id} was fitted on"
        )
    view_w, view_h = model.output_size[0] * scale, model.output_size[1] * scale  # the view at this scale
    if fit is None:
        out_w, out_h, k, off_x, off_y = round(view_w), round(view_h), 1.0, 0.0, 0.0
    else:
        out_w, out_h = fit
        k = min(out_w / view_w, out_h / view_h)
        off_x, off_y = (out_w - view_w * k) / 2, (out_h - view_h * k) / 2
    return out_w, out_h, scale, k, off_x, off_y


def _view_to_image(model: LensModel, width: int, height: int, fit, u: np.ndarray, v: np.ndarray):
    """Pixels (u, v) of the straightened view, arrays of one shape, to (x, y) in the image, and
    which of them lie off the straightened view."""
    _, _, scale, k, off_x, off_y = _view_frame(model, width, height, fit)
    cx, cy = model.centre_px
    ox, oy = model.output_centre_px
    f = model.focal_px
    # Pixel centres: x_small = (x + 0.5) * scale - 0.5, both ways; q is the model's output pixel.
    qx = (u + 0.5 - off_x) / (scale * k) - 0.5
    qy = (v + 0.5 - off_y) / (scale * k) - 0.5
    outside = (qx < -0.5) | (qx > model.output_size[0] - 0.5) | (qy < -0.5) | (qy > model.output_size[1] - 0.5)
    dx, dy = (qx - ox) / model.zoom, (qy - oy) / model.zoom  # from the lens axis, pinhole view of focal length f
    r_u = np.hypot(dx, dy)
    theta = np.arctan(r_u / f)
    shrink = np.where(r_u > 0, 2 * f * np.sin(theta / 2) / np.where(r_u > 0, r_u, 1), 1.0)
    return ((cx + dx * shrink) + 0.5) * scale - 0.5, ((cy + dy * shrink) + 0.5) * scale - 0.5, outside


@lru_cache(maxsize=3)
def _maps(model: LensModel, width: int, height: int, fit: tuple[int, int] | None) -> tuple[np.ndarray, np.ndarray]:
    """Fixed-point remap tables taking an image of `width` x `height` to the straightened one."""
    out_w, out_h = _view_frame(model, width, height, fit)[:2]
    us = np.arange(out_w, dtype=float)
    map_xy = np.empty((out_h, out_w, 2), np.int16)
    map_frac = np.empty((out_h, out_w), np.uint16)
    for top in range(0, out_h, MAP_BAND_ROWS):
        u, v = np.meshgrid(us, np.arange(top, min(top + MAP_BAND_ROWS, out_h), dtype=float))
        x, y, outside = _view_to_image(model, width, height, fit, u, v)
        x[outside] = y[outside] = -10.0  # off the image: black, as the border is
        band_xy, band_frac = cv2.convertMaps(x.astype(np.float32), y.astype(np.float32), cv2.CV_16SC2)
        map_xy[top:top + u.shape[0]] = band_xy
        map_frac[top:top + u.shape[0]] = band_frac
    return map_xy, map_frac
