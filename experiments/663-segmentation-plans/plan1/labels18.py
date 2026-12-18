"""Plan 1 label sources for keys exp18 and devother (design 1.2 a, b, c and the plant class).
Stage 1 here: background classes, outlines, cores. Stage 2 (far-from-background plant pixels) in
fit_keys.py after the background mixtures exist. Run with PYTHONPATH=<worktree>/src."""
import csv, json, os, sys, time
import cv2
import numpy as np
from PIL import Image
from common import *
import geometry as G
import loaders as L
from npec_rig.tray_placement import CELL_GRIDS, _outline_axes
from npec_rig.randomization import tray_type

DATA = os.path.join(EXP, "..", "round3-classifier", "data")
DEV_PX_PITCH = None


def box_mask(shape, x0, y0, w, h):
    m = np.zeros(shape, bool); m[max(y0, 0):y0 + h, max(x0, 0):x0 + w] = True
    return m


def log33_train():
    """Training rows of log 33: (prod, dev) lists of dicts with truth path and truth source."""
    truth = {r["id"]: r for r in csv.DictReader(open(f"{DATA}/truth/truth_index.csv"))}
    rows = [r for r in csv.DictReader(open(f"{DATA}/manifest.csv")) if r["split"] == "train"]
    for r in rows:
        r["truth_source"] = truth[r["id"]]["truth_source"]
        r["stem"] = r["file"].replace(".tif", "")
    return [r for r in rows if r["rig"] == "prod"], [r for r in rows if r["rig"] == "dev"]


def truth_gap(r):
    return 6 if r["truth_source"] == "draft accepted" else 3


def paste_truth(shape, r):
    """Full-photo bool of a log 33 truth, and the (x0,y0,w,h) box."""
    t = np.array(Image.open(f"{DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127
    x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
    m = np.zeros(shape, bool); m[y0:y0 + t.shape[0], x0:x0 + t.shape[1]] = t
    return m, (x0, y0, t.shape[1], t.shape[0])


def tray_geometry_masks(shape, trays):
    """outline mask, cell-square mask (plant cells), tag-cell mask, tag corners, per cell dict."""
    outl = poly_mask(shape, [t.outline for t in trays])
    cells = poly_mask(shape, [c.corners for t in trays for c in t.cells if c.holds != "tag"])
    tagc = poly_mask(shape, [c.corners for t in trays for c in t.cells if c.holds == "tag"])
    return outl, cells, tagc


def geometry_classes(outl, cells, tagc):
    """cell = inside a cell square, plastic = inside an outline outside cells, table = outside."""
    return {"cell": cells, "plastic": outl & ~cells & ~tagc, "table": ~outl}


def table_region(rgb, trays_all, tags, mm2):
    """1.2e: inside the corner-tag quadrilateral shrunk 100 px, >= 150 px outside every tray
    outline, outside the hull of every blue region larger than half a tray (widened 150 px),
    outside tags and white paper. Computed at 1/4 scale, returned at full size."""
    h, w = rgb.shape[:2]; q = 4
    small = cv2.resize(rgb, (w // q, h // q), interpolation=cv2.INTER_AREA)
    sh = small.shape[:2]
    corner = [np.asarray(d.corners, float) for d in tags if 450 <= d.tag_id <= 499]
    if len(corner) < 3:
        return np.zeros((h, w), bool), "no corner tags"
    pts = np.concatenate(corner)
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    quad = poly_mask(sh, [hull], 1 / q)
    quad = erode(quad, 100 // q)
    out = np.zeros(sh, bool)
    for o in trays_all:
        out |= poly_mask(sh, [o], 1 / q)
    # blue regions larger than half a tray
    r, g, b = [small[..., i].astype(int) for i in range(3)]
    blue = ((b - np.maximum(r, g)) > 40).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blue, connectivity=8)
    tray_px = 305 * 366 / (mm2 * q * q)
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] > 0.1 * tray_px:
            cnt, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hh = cv2.convexHull(max(cnt, key=cv2.contourArea))
            if cv2.contourArea(hh) > 0.5 * tray_px:      # hull larger than half a tray (an open tray's blue is a thin rim)
                m = np.zeros(sh, np.uint8); cv2.fillPoly(m, [hh], 1)
                out |= m > 0
    out = dilate(out, 150 // q)
    ex = exclusion(small, [d.corners for d in tags], white=False)
    ex = dilate(ex, 2) | dilate(core_mask(small, 0.03), 4)   # nothing green within 15 px (grass blades over the table)
    reg = quad & ~out & ~ex
    full = cv2.resize(reg.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
    return full, "ok"


def grid_cells(outline, tray_id, ppm):
    """Cell squares of a tray from its outline alone (the set of squares does not depend on the
    tag's side): as tray_placement.place_cells without the A1 orientation."""
    grid = CELL_GRIDS.get(tray_type(tray_id).name)
    if grid is None:
        return []
    centre = np.asarray(outline, float).mean(0)
    across, along = _outline_axes(tuple(map(tuple, outline)))
    across, along = across / np.linalg.norm(across), along / np.linalg.norm(along)
    half = grid.opening_mm / 2 * ppm
    out = []
    for i in range(grid.columns):
        for j in range(grid.rows):
            c = centre + across * (i - (grid.columns - 1) / 2) * grid.pitch_mm[0] * ppm + along * (j - (grid.rows - 1) / 2) * grid.pitch_mm[1] * ppm
            out.append([c + a * half * across + b * half * along for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    return out


def mat_in_cells(rgb, cell_polys, mm2, plant_dil):
    """1.2d on one set of cells: B - max(R,G) > 40, holes <= 2 mm2 filled, eroded 5 px, all pixels."""
    h, w = rgb.shape[:2]
    cm = poly_mask((h, w), cell_polys)
    r, g, b = [rgb[..., i].astype(np.int16) for i in range(3)]
    blue = ((b - np.maximum(r, g)) > 40) & cm
    inv = (~blue & cm).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    small_hole = np.zeros(n, bool); small_hole[1:] = st[1:, cv2.CC_STAT_AREA] <= 2.0 / mm2
    blue |= small_hole[lab] & cm
    blue = erode(blue, 5) & ~plant_dil
    return blue


def run(only=None):
    os.makedirs(OUT, exist_ok=True)
    prod, dev = log33_train()
    l61 = L.log61()
    coll = {"exp18": Collector("exp18"), "devother": Collector("devother")}
    meta = {"exp18": {}, "devother": {}}
    # ----------------------------------------------------- exp18, production photos (full)
    caps = {}
    for r in prod:
        caps.setdefault(int(r["capture_id"]), {"log33": [], "log61": []})["log33"].append(r)
    for it in l61:
        caps.setdefault(it.capture_id, {"log33": [], "log61": []})["log61"].append(it)
    c18 = coll["exp18"]
    for cap in sorted(caps):
        t0 = time.time()
        path = G.photo_path("R444", cap)
        rgb = G.decode(path)
        h, w = rgb.shape[:2]
        trays = G.load_trays("R444", cap, rgb)
        tags = G.stored_tags("R444", cap) or G.detected_tags(rgb, f"R444_{cap}")
        tag_corners = [t.corners for t in tags]
        outl, cells, tagc = tray_geometry_masks((h, w), trays)
        cls = geometry_classes(outl, cells, tagc)
        # exclusion per tray box is as the app; here for the whole photo (white paper, tag x1.6)
        ex = exclusion(rgb, tag_corners)
        photo = f"cap{cap}"
        labels = {}
        # (a) log 33: outside the truth, gap 3 px (6 for accepted drafts)
        keep_bg = np.zeros((h, w), bool)
        plant = np.zeros((h, w), bool)
        for r in caps[cap]["log33"]:
            tm, (x0, y0, bw, bh) = paste_truth((h, w), r)
            win = box_mask((h, w), x0, y0, bw, bh)
            keep_bg |= win & ~dilate(tm, truth_gap(r))
            plant |= erode(tm, 2)
        ex_t = exclusion(rgb, tag_corners, white=False)    # outside the outline the app leaves white paper alone
        for cname in ("cell", "plastic", "table"):
            m = cls[cname] & keep_bg & ~(ex_t if cname == "table" else ex)
            c18.add(cname, photo, rgb, m)
            labels[cname] = m
        # (c) mat from log 61 cells of planted pots, plant from log 61 outlines (eroded 2 px)
        l61plant = np.zeros((h, w), bool)
        cellkeys = set()
        for it in caps[cap]["log61"]:
            x0, y0, x1, y1 = it.window
            l61plant[y0:y1, x0:x1] |= it.outline
            cellkeys.add((it.tray_id, it.cell))
        if cellkeys:
            polys, mm2s = [], []
            for t in trays:
                for c in t.cells:
                    if (t.tray_id, c.name) in cellkeys:
                        polys.append(c.corners); mm2s.append(t.mm2_per_px)
            mat = mat_in_cells(rgb, polys, float(np.mean(mm2s)), dilate(l61plant, 3)) & ~ex
            c18.add("mat", photo, rgb, mat)
            labels["mat"] = mat
            plant |= erode(l61plant, 2)
        # (b) table from geometry on the full photo
        treg, why = table_region(rgb, [t.outline for t in trays], tags, float(np.mean([t.mm2_per_px for t in trays])) if trays else 0.0408)
        # tray outlines of untagged trays are in tray_reading with tray_id NULL: read them too
        extra = [np.asarray(json.loads(x[0]), float) for x in G.conn("R444").execute(
            "select outline from tray_reading where capture_id=? and outline is not null and tray_id is null", (cap,))]
        if extra:
            treg &= ~dilate(poly_mask((h, w), extra), 150)
        treg &= ~ex_t
        c18.add("table", photo + "_geom", rgb, treg)
        labels["table"] = labels["table"] | treg if "table" in labels else treg
        # cores (eroded 1 px) inside plant cells
        pcells = poly_mask((h, w), [c.corners for t in trays if 1 <= t.tray_id <= 7 for c in t.cells if c.holds != 'tag'])
        cm0 = core_mask(rgb) & pcells
        core = erode(cm0 & ~drop_squares(cm0), 1) & ~ex   # exp 18 plants are in trays 1 to 7; 8 to 12 hold printed squares and sheets
        plant |= core
        c18.add("plant", photo, rgb, plant)
        labels["plant"] = plant
        meta["exp18"][photo] = dict(path=str(path), log33=[r["id"] for r in caps[cap]["log33"]], log61=len(caps[cap]["log61"]), table_region=why)
        overlay(rgb, labels, f"{PICS}/exp18/{photo}.jpg", 0.16, f"exp18 {photo} stage 1 (a, b, c, outlines, cores)")
        print("exp18", photo, "%.0fs" % (time.time() - t0), {k: int(v.sum()) for k, v in labels.items()}, flush=True)
        del rgb
    # ----------------------------------------------------- devother, 25 crops
    cd = coll["devother"]
    for r in dev:
        cap = int(r["capture_id"]); mm2 = float(r["mm2_per_px"])
        x0, y0, bw, bh = (int(r[k]) for k in ("crop_x0", "crop_y0", "crop_w", "crop_h"))
        crop = np.array(Image.open(f"{DATA}/crops/{r['stem']}.png").convert("RGB"))
        assert crop.shape[:2] == (bh, bw), (r["stem"], crop.shape)
        ppm = 1 / np.sqrt(mm2)
        rows = G.conn("DEV").execute("select tray_id,outline from tray_reading where capture_id=? and outline is not null order by id", (cap,)).fetchall()
        outs = [(x["tray_id"], np.asarray(json.loads(x["outline"]), float)) for x in rows]
        tags = G.stored_tags("DEV", cap) or []
        off = np.array([x0, y0], float)
        outl = poly_mask(crop.shape[:2], [o for _, o in outs], offset=off)
        cellpolys = [c for tid, o in outs if tid is not None for c in grid_cells(o, tid, ppm)]
        cells = poly_mask(crop.shape[:2], cellpolys, offset=off)
        ex = exclusion(crop, [t.corners for t in tags], offset=off, min_white_px=500)
        ex_t = exclusion(crop, [t.corners for t in tags], offset=off, white=False)
        t = np.array(Image.open(f"{DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127
        keep = ~dilate(t, truth_gap(r))
        photo = r["stem"]
        labels = {}
        for cname, m in {"cell": cells, "plastic": outl & ~cells, "table": ~outl}.items():
            mm = m & keep & ~(ex_t if cname == 'table' else ex)
            cd.add(cname, photo, crop, mm); labels[cname] = mm
        cm0 = core_mask(crop) & cells
        plant = erode(t, 2) | (erode(cm0 & ~drop_squares(cm0), 1) & ~ex)
        cd.add("plant", photo, crop, plant); labels["plant"] = plant
        meta["devother"][photo] = dict(capture=cap, source=r["truth_source"])
        overlay(crop, labels, f"{PICS}/devother/{photo}.jpg", 1.0, f"devother {photo} stage 1")
    return coll, meta


if __name__ == "__main__":
    import pickle
    coll, meta = run()
    pickle.dump({"coll": {k: (v.px, v.n) for k, v in coll.items()}, "meta": meta}, open(f"{OUT}/stage1_labels18.pkl", "wb"))
    for k, v in coll.items():
        print(k, {c: sum(d.values()) for c, d in v.counts().items()})
