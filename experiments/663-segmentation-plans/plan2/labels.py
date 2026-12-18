"""Plan 2 label sources (#663): human labels only for the plant class; geometry and event background
labels (plan 1's, each argued certain in runs/plans13/design.md) for exp 5. Every source becomes a
half-resolution label image `lab` (codes below), a bool `edge` band, and metadata. No machine-made
plant label of any kind: no cores, no far-from-background pixels, no drafts.

Codes: 0 ignore, 1 plant (human outline), 2 bg_cell (outside the human outline, inside a cell square),
3 bg_other (outside the human outline, plastic or table), 4 table (geometry), 5 soil (event: the
footprint of the later mat), 6 mat (event), 7 plastic (geometry).
Run with PYTHONPATH=<worktree>/src and plan1/, harness/ on sys.path (done here)."""
import csv, json, os, pickle, sys
import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.abspath(os.path.join(HERE, ".."))
sys.path[:0] = [os.path.join(EXP, "plan1"), os.path.join(EXP, "harness")]
from common import exclusion, core_mask, dilate, erode, poly_mask, lab_of   # noqa: E402  plan 1 helpers
import labels18 as L18      # noqa: E402  log33_train, paste_truth, table_region, grid_cells, geometry
import labels5 as L5        # noqa: E402  plug cells, soil footprint, exp 5 geometry
import geometry as G        # noqa: E402
import loaders as LD        # noqa: E402

HOME = os.path.expanduser("~")
RUN = f"{HOME}/temp.nobackup/segmentation-plans/runs/plan2"
CODES = {"plant": 1, "bg_cell": 2, "bg_other": 3, "table": 4, "soil": 5, "mat": 6, "plastic": 7}
GAP = 1          # half-res px ignored each side of a human outline (human edge error, about 2 px of the photo)
EDGE_BAND = 4    # half-res px each side of a human outline that count as the edge band


def hd(mask):
    """Half-resolution bool of a full-resolution bool: 2x2 mean >= 0.5."""
    h, w = mask.shape
    return cv2.resize(mask.astype(np.uint8) * 255, (w // 2, h // 2), interpolation=cv2.INTER_AREA) >= 128


def signed_distance(t):
    """Half-res px: negative inside the mask `t`, positive outside (distance to the nearest other side)."""
    t8 = t.astype(np.uint8)
    d_out = cv2.distanceTransform(1 - t8, cv2.DIST_L2, 3)
    d_in = cv2.distanceTransform(t8, cv2.DIST_L2, 3)
    return np.where(t, -d_in, d_out)


def paint_outline(lab, edge, truth_h, box_h, bgmask_h, bg_cell_h, own=None):
    """Write one human outline into `lab` / `edge`. truth_h bool (full half-res frame); box_h
    (x0, y0, x1, y1) half-res window; bgmask_h bool = pixels allowed as background."""
    x0, y0, x1, y1 = box_h
    t = truth_h[y0:y1, x0:x1]
    sd = signed_distance(t)
    sub = lab[y0:y1, x0:x1]
    e = edge[y0:y1, x0:x1]
    plant = sd < -GAP
    bg = (sd > GAP) & bgmask_h[y0:y1, x0:x1]
    sub[plant] = CODES["plant"]
    sub[bg & bg_cell_h[y0:y1, x0:x1]] = CODES["bg_cell"]
    sub[bg & ~bg_cell_h[y0:y1, x0:x1]] = CODES["bg_other"]
    e |= (np.abs(sd) <= EDGE_BAND) & (plant | bg)


def human_items18():
    """Items of the exp 18 production photos with a human outline, from logs 33 and 61.
    Returns {capture: {'log33': [rows], 'log61': [Items]}}. Accepted grow drafts are left out
    (machine-made): only truth_source 'corrected by Aaron' counts as a human outline."""
    prod, dev = L18.log33_train()
    caps = {}
    for r in prod:
        if r["truth_source"] != "corrected by Aaron":
            continue
        caps.setdefault(int(r["capture_id"]), {"log33": [], "log61": []})["log33"].append(r)
    for it in LD.log61():
        caps.setdefault(it.capture_id, {"log33": [], "log61": []})["log61"].append(it)
    devrows = [r for r in dev if r["truth_source"] == "corrected by Aaron"]
    return caps, devrows


def build_photo18(cap, spec):
    """(lab half-res, edge, meta, rgb full) for one production photo. Only pixels in the windows of
    the human outlines, plus the table geometry region, are labelled."""
    path = G.photo_path("R444", cap)
    rgb = G.decode(path)
    h, w = rgb.shape[:2]
    H, W = h // 2, w // 2
    trays = G.load_trays("R444", cap, rgb)
    tags = G.stored_tags("R444", cap) or G.detected_tags(rgb, f"R444_{cap}")
    tag_corners = [t.corners for t in tags]
    ex = exclusion(rgb, tag_corners)
    exh = hd(ex)
    outl, cells, tagc = L18.tray_geometry_masks((h, w), trays)
    cellh = hd(cells)
    lab = np.zeros((H, W), np.uint8)
    edge = np.zeros((H, W), bool)
    plants, days = [], set()
    for r in spec["log33"]:
        tm, (x0, y0, bw, bh) = L18.paste_truth((h, w), r)
        th = hd(tm)
        box = (x0 // 2, y0 // 2, min((x0 + bw) // 2, W), min((y0 + bh) // 2, H))
        paint_outline(lab, edge, th, box, ~exh, cellh)
        plants.append(f"prod:{r['tray']}:{r['cell']}"); days.add(r["day"])
    green = hd(core_mask(rgb))
    for it in spec["log61"]:
        x0, y0, x1, y1 = it.window
        full = np.zeros((h, w), bool); full[y0:y1, x0:x1] = it.outline
        th = hd(full)
        box = (x0 // 2, y0 // 2, min(x1 // 2, W), min(y1 // 2, H))
        near_own = dilate(th, 8)
        neigh = dilate(green & ~near_own, 6)         # a neighbour's leaf: not background, not ours
        paint_outline(lab, edge, th, box, ~exh & ~neigh, cellh)
        plants.append(f"prod:{it.tray_id}:{it.cell}"); days.add("2026-11-12")
    # table: geometry, certain (nothing grows there); never over human windows
    treg, why = L18.table_region(rgb, [t.outline for t in trays], tags, float(np.mean([t.mm2_per_px for t in trays])) if trays else 0.0408)
    extra = [np.asarray(json.loads(x[0]), float) for x in G.conn("R444").execute(
        "select outline from tray_reading where capture_id=? and outline is not null and tray_id is null", (cap,))]
    if extra:
        treg &= ~dilate(poly_mask((h, w), extra), 150)
    treg &= ~exclusion(rgb, tag_corners, white=False)
    trh = hd(treg)
    lab[(lab == 0) & trh] = CODES["table"]
    return lab, edge, dict(source=f"p18_{cap}", kind="photo18", capture=cap, days=sorted(days), plants=plants,
                           table_region=why, n_log33=len(spec["log33"]), n_log61=len(spec["log61"])), rgb


def build_devcrop(r):
    """A log 33 development crop (a PNG of the plant's window) with its human truth."""
    crop = np.array(Image.open(f"{L18.DATA}/crops/{r['stem']}.png").convert("RGB"))
    h, w = crop.shape[:2]
    h2, w2 = h - h % 2, w - w % 2
    crop = np.ascontiguousarray(crop[:h2, :w2])
    t = (np.array(Image.open(f"{L18.DATA}/truth/{r['stem']}_truth.png").convert("L")) > 127)[:h2, :w2]
    cap = int(r["capture_id"]); mm2 = float(r["mm2_per_px"]); ppm = 1 / np.sqrt(mm2)
    x0, y0 = int(r["crop_x0"]), int(r["crop_y0"])
    rows = G.conn("DEV").execute("select tray_id,outline from tray_reading where capture_id=? and outline is not null order by id", (cap,)).fetchall()
    outs = [(x["tray_id"], np.asarray(json.loads(x["outline"]), float)) for x in rows]
    tags = G.stored_tags("DEV", cap) or []
    off = np.array([x0, y0], float)
    cellpolys = [c for tid, o in outs if tid is not None for c in L18.grid_cells(o, tid, ppm)]
    cells = poly_mask(crop.shape[:2], cellpolys, offset=off)
    ex = exclusion(crop, [t_.corners for t_ in tags], offset=off, min_white_px=500)
    H, W = h2 // 2, w2 // 2
    lab = np.zeros((H, W), np.uint8); edge = np.zeros((H, W), bool)
    paint_outline(lab, edge, hd(t), (0, 0, W, H), ~hd(ex), hd(cells))
    return lab, edge, dict(source=f"dev_{r['stem']}", kind="devcrop", capture=cap, days=[r["day"]],
                           plants=[f"dev:{r['tray']}:{r['cell']}"]), crop


# ---------------------------------------------------------------- exp 5 geometry and event labels

def exp5_context():
    """plug_keys (cells that held a plug on 8 Dec) and the 9 Dec mat masks per tray, as plan 1."""
    cache = f"{RUN}/exp5_context.pkl"
    rows = L5.photos()
    stems = {r["file"][:-4]: r for r in rows}
    p8 = next(s for s in stems if s.startswith("2026-12-08_100423"))
    p9 = next(s for s in stems if s.startswith("2026-12-09_100423"))
    rgb8 = G.decode(f"{L5.PH}/{p8}.jpg"); g8, tr8 = L5.load(p8)
    plug_keys = {k for k, v in L5.plug_cells(rgb8, tr8).items() if v == "plug"}
    del rgb8
    rgb9 = G.decode(f"{L5.PH}/{p9}.jpg"); g9, tr9 = L5.load(p9)
    mat9 = {}
    for t in tr9:
        polys = [c["corners"] for n, c in t.cells.items() if (t.tray_id, n) in plug_keys]
        if polys:
            mat9[t.tray_id] = (L5.mat_mask_cells(rgb9, polys, 1.0 / g9["ppm"] ** 2), t.H)
    del rgb9
    return stems, plug_keys, mat9


def build_exp5(stem, row, plug_keys, mat9):
    """Background labels of one exp 5 training photo (plan 1's sources c to g; design 1.2)."""
    rgb = G.decode(f"{L5.PH}/{stem}.jpg"); h, w = rgb.shape[:2]
    g, trays = L5.load(stem)
    tag_corners = [t["corners"] for t in g["tags"]]
    ex = exclusion(rgb, tag_corners)
    day, hour = row["day"], row["hour_slot"]
    soilday = L5.is_soil_photo(day, hour)
    own = L5.plug_cells(rgb, trays)
    plug = {k for k, v in own.items() if v == "plug"} if soilday else plug_keys
    plugm = poly_mask((h, w), [c["corners"] for t in trays for n, c in t.cells.items() if (t.tray_id, n) in plug])
    parts = {}
    if soilday and day != "2026-12-02":
        soil = np.zeros((h, w), bool)
        for t in trays:
            if t.tray_id in mat9 and t.H is not None and mat9[t.tray_id][1] is not None:
                m9, H9 = mat9[t.tray_id]
                M = H9 @ np.linalg.inv(t.H)
                warped = cv2.warpPerspective(m9.astype(np.uint8), M.astype(np.float64), (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
                soil |= warped & poly_mask((h, w), [t.outline])
        soil = erode(soil, 10) & plugm & ~dilate(core_mask(rgb), 15) & ~ex
        parts["soil"] = soil
        outl = poly_mask((h, w), [t.outline for t in trays])
        parts["plastic"] = outl & ~dilate(plugm, 100) & ~dilate(core_mask(rgb), 15) & ~ex
    if day in ("2026-12-09", "2026-12-13"):
        mat = np.zeros((h, w), bool)
        for t in trays:
            polys = [c["corners"] for n, c in t.cells.items() if (t.tray_id, n) in plug_keys]
            if polys:
                mat |= L5.mat_mask_cells(rgb, polys, 1.0 / g["ppm"] ** 2)
        parts["mat"] = mat & ~ex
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
        parts["plastic"] = parts.get("plastic", np.zeros((h, w), bool)) | ring
    treg, why = L18.table_region(rgb, [t.outline for t in trays], L5._tags(g), 1.0 / g["ppm"] ** 2)
    treg &= ~exclusion(rgb, tag_corners, white=False)
    parts["table"] = treg
    H, W = h // 2, w // 2
    lab = np.zeros((H, W), np.uint8)
    for name in ("plastic", "table", "soil", "mat"):          # later wins; they do not overlap in practice
        if name in parts:
            lab[hd(parts[name])] = CODES[name]
    return lab, np.zeros((H, W), bool), dict(source=f"e5_{stem}", kind="exp5photo", stem=stem, days=[day], hour=hour,
                                             plants=[], soilday=bool(soilday), table_region=why), rgb
