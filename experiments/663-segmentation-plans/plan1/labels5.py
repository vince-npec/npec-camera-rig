"""Plan 1 label sources for key exp5 (design 1.2 c to g and the plant class), stage 1.
Geometry from place_exp5.py (trays placed from the photos; the rig's stored readings of
training days are not available here). Run with PYTHONPATH=<worktree>/src."""
import csv, json, os, pickle, time
import cv2
import numpy as np
from common import *
import labels18 as L18
import geometry as G

PH = f"{HOME}/temp.nobackup/segmentation-plans/photos/exp5-train"
GEO = f"{OUT}/exp5_geom"
OPEN, ANCHOR = 30 / 100, 8      # plug if inner square < 30% blue, empty if >= 85% blue
PITCH, OPENING = 69.7, 59.5


def is_soil_photo(day, hour):
    """Soil plugs uncovered: 2, 6, 7 Dec, and 8 Dec before the afternoon (the 12:59 and 15:59 photos of
    8 Dec already show mats in three trays: label check, design 0.3; events: mats laid 8 to 9 Dec)."""
    return day in ("2026-12-02", "2026-12-06", "2026-12-07") or (day == "2026-12-08" and hour == "10")


class Tray5:
    def __init__(self, d):
        self.tray_id = d["tray_id"]; self.outline = np.array(d["outline"], float)
        self.cells = {c["name"]: c for c in d["cells"]}
        for c in self.cells.values():
            c["corners"] = np.array(c["corners"], float)
        self.H = None
        if len(self.cells) == 20:
            mm, px = [], []
            for name, c in self.cells.items():
                i, j = "ABCD".index(name[0]), int(name[1:]) - 1
                for (a, b), p in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), c["corners"]):
                    mm.append([(i - 1.5) * PITCH + a * OPENING / 2, (j - 2) * PITCH + b * OPENING / 2]); px.append(p)
            self.H, _ = cv2.findHomography(np.array(mm, np.float32), np.array(px, np.float32))


def load(stem):
    g = json.load(open(f"{GEO}/{stem}.json"))
    trays = [Tray5(t) for t in g["trays"] if t["outline"] is not None and t["tray_id"] is not None]
    return g, trays


def inner(c, frac=0.8):
    ctr = c["corners"].mean(0)
    return ctr + frac * (c["corners"] - ctr)


def blue_frac(rgb, c, margin=20):
    h, w = rgb.shape[:2]
    m = poly_mask((h, w), [inner(c)])
    ys, xs = np.nonzero(m)
    if len(ys) == 0:
        return np.nan
    v = rgb[ys, xs].astype(np.int16)
    return float(((v[:, 2] - np.maximum(v[:, 0], v[:, 1])) > margin).mean())


def plug_cells(rgb, trays):
    """{(tray, cell): 'plug' | 'empty' | None} by the blue share of the inner 80% square."""
    out = {}
    for t in trays:
        for name, c in t.cells.items():
            if c["holds"] == "tag":
                continue
            f = blue_frac(rgb, c)
            out[(t.tray_id, name)] = "plug" if f < 0.30 else ("empty" if f >= 0.85 else None)
    return out


def photos():
    rows = [r for r in csv.DictReader(open(f"{PH}/manifest.csv")) if r["rigdb_exclusion"] != "lights off"]
    return rows


def bool_to_poly_in_box(mask_fn):
    pass


def run():
    rows = photos()
    coll = Collector("exp5")
    stems = {r["file"][:-4]: r for r in rows}
    # plug sets from the 8 Dec 10:04 photo (carried by tray tag and cell name)
    p8 = next(s for s in stems if s.startswith("2026-12-08_100423"))
    p9 = next(s for s in stems if s.startswith("2026-12-09_100423"))
    rgb8 = G.decode(f"{PH}/{p8}.jpg")
    g8, tr8 = load(p8)
    plugs8 = plug_cells(rgb8, tr8)
    del rgb8
    plug_keys = {k for k, v in plugs8.items() if v == "plug"}
    print("plug cells on 8 Dec:", len(plug_keys), "empty:", sum(v == "empty" for v in plugs8.values()), "unknown:", sum(v is None for v in plugs8.values()), flush=True)
    # mat on 9 Dec 10:04 per tray, kept for the soil source
    rgb9 = G.decode(f"{PH}/{p9}.jpg"); g9, tr9 = load(p9)
    h, w = rgb9.shape[:2]
    mat9 = {}
    for t in tr9:
        polys = [c["corners"] for n, c in t.cells.items() if (t.tray_id, n) in plug_keys]
        if polys:
            mm2 = 1.0 / g9["ppm"] ** 2
            mat9[t.tray_id] = (mat_mask_cells(rgb9, polys, mm2), t.H)
    del rgb9
    meta = {}
    for stem, r in stems.items():
        t0 = time.time()
        day, hour = r["day"], r["hour_slot"]
        path = f"{PH}/{stem}.jpg"
        rgb = G.decode(path); h, w = rgb.shape[:2]
        g, trays = load(stem)
        tag_corners = [t["corners"] for t in g["tags"]]
        ex = exclusion(rgb, tag_corners)
        soilday = is_soil_photo(day, hour)
        labels = {}
        # cells that hold a plant: plug on soil days (own photo), plug cells carried from 8 Dec on mat days
        own = plug_cells(rgb, trays)
        plug = {k for k, v in own.items() if v == "plug"} if soilday else plug_keys
        plugpolys = [c["corners"] for t in trays for n, c in t.cells.items() if (t.tray_id, n) in plug]
        plugm = poly_mask((h, w), plugpolys)
        core = erode(core_mask(rgb), 1) & plugm & ~ex
        if soilday and day != "2026-12-02":
            # (c) soil: mat positions of 9 Dec mapped through each tray's homography
            soil = np.zeros((h, w), bool)
            for t in trays:
                if t.tray_id in mat9 and t.H is not None and mat9[t.tray_id][1] is not None:
                    m9, H9 = mat9[t.tray_id]
                    M = H9 @ np.linalg.inv(t.H)
                    warped = cv2.warpPerspective(m9.astype(np.uint8), M.astype(np.float64), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
                    soil |= warped & poly_mask((h, w), [t.outline])
            soil = erode(soil, 10) & plugm & ~dilate(core_mask(rgb), 15) & ~ex
            coll.add("soil", stem, rgb, soil); labels["soil"] = soil
            # (f) plastic: inside the outline, >= 100 px from every plug cell, 15 px from cores
            outl = poly_mask((h, w), [t.outline for t in trays])
            allcells = poly_mask((h, w), [c["corners"] for t in trays for c in t.cells.values()])
            plast = outl & ~dilate(plugm, 100) & ~dilate(core_mask(rgb), 15) & ~ex
            coll.add("plastic", stem, rgb, plast); labels["plastic"] = plast
        if day in ("2026-12-09", "2026-12-13"):
            # (d) mat: inside cells that held a plug on 8 Dec
            mat = np.zeros((h, w), bool)
            for t in trays:
                polys = [c["corners"] for n, c in t.cells.items() if (t.tray_id, n) in plug_keys]
                if polys:
                    mat |= mat_mask_cells(rgb, polys, 1.0 / g["ppm"] ** 2)
            mat &= ~ex
            coll.add("mat", stem, rgb, mat); labels["mat"] = mat
        # (g) tag-cell ring: A1 shrunk 8% minus the tag x1.15, joins plastic when it reads blue (>= 85%)
        ring = np.zeros((h, w), bool)
        for t in trays:
            a1 = [c for c in t.cells.values() if c["holds"] == "tag"]
            tg = [x for x in g["tags"] if x["tag_id"] == t.tray_id]
            if a1 and tg:
                cc = a1[0]["corners"]; ctr = cc.mean(0)
                sq = ctr + 0.92 * (cc - ctr)
                tc = np.array(tg[0]["corners"]); tctr = tc.mean(0)
                m = poly_mask((h, w), [sq]) & ~poly_mask((h, w), [tctr + 1.15 * (tc - tctr)])
                ys, xs = np.nonzero(m)
                if len(ys):
                    v = rgb[ys, xs].astype(np.int16)
                    if ((v[:, 2] - np.maximum(v[:, 0], v[:, 1])) > 20).mean() >= 0.85:
                        ring |= m
        if ring.any():
            coll.add("plastic", stem + "_ring", rgb, ring); labels["plastic"] = labels.get("plastic", np.zeros((h, w), bool)) | ring
        # (e) table
        treg, why = L18.table_region(rgb, [t.outline for t in trays], _tags(g), 1.0 / g["ppm"] ** 2)
        # blue regions of untagged trays are handled in table_region (hull rule)
        treg &= ~exclusion(rgb, tag_corners, white=False)   # outside outlines white is not excluded (table is pale)
        coll.add("table", stem, rgb, treg); labels["table"] = treg
        coll.add("plant", stem, rgb, core); labels["plant"] = core
        meta[stem] = dict(day=day, hour=hour, trays=len(trays), plug_cells=len(plug), table=why)
        overlay(rgb, labels, f"{PICS}/exp5/{stem}.jpg", 0.16, f"exp5 {stem} stage 1 ({'soil' if soilday else 'mat'} day)")
        print("exp5", stem, "%.0fs" % (time.time() - t0), {k: int(v.sum()) for k, v in labels.items()}, flush=True)
        del rgb
    return coll, meta, plug_keys


def mat_mask_cells(rgb, polys, mm2):
    return L18.mat_in_cells(rgb, polys, mm2, np.zeros(rgb.shape[:2], bool))


class _T:
    def __init__(self, d):
        self.tag_id = d["tag_id"]; self.corners = [tuple(c) for c in d["corners"]]


def _tags(g):
    return [_T(d) for d in g["tags"]]


if __name__ == "__main__":
    coll, meta, plug_keys = run()
    pickle.dump({"coll": (coll.px, coll.n), "meta": meta, "plug_keys": sorted(plug_keys)}, open(f"{OUT}/stage1_labels5.pkl", "wb"))
    print({c: sum(d.values()) for c, d in coll.counts().items()})
