"""Build the blind outlining package of the exp 18 group-bias test (#663): 70 items (60 plants with a SAM 3 draft each, 10 of them also as
blank twins placed among the first 20), private key, check picture, zip. Reads runs/exp18test/selection.csv and sam3/*.npy.
Package: ~/temp.nobackup/scratch/663-segmentation-plans/exp18-test/npec-663-exp18{,.zip}; key runs/exp18test/key.csv; check runs/exp18test/check.jpg.
    python build_package.py                 (env.sh)"""
import csv, os, shutil, sys, zipfile, json
import cv2, numpy as np
from common18 import *
sys.path.insert(0, os.path.join(EXP, "..", "round3-classifier", "code"))
sys.path.insert(0, os.path.join(EXP, "plan2"))
import mask_rois as M                                         # noqa: E402
from package_corrections import mask_to_roi_bytes             # noqa: E402
import geometry as G                                          # noqa: E402
RULES = f"{HOME}/temp.nobackup/scratch/663-segmentation-plans/plan2-corrections/npec-663-corrections/RULES.txt"
RETURN = f"{HOME}/temp.nobackup/segmentation-plans/runs/exp18test/returned/"


def main():
    sel = list(csv.DictReader(open(f"{RUN}/selection.csv")))
    rng = np.random.default_rng(SEED + 1)
    # twins: one per group, then 4 more by seeded draw
    twins = []
    for g in GROUPS:
        gi = [i for i, r in enumerate(sel) if r["group"] == g]; twins.append(int(rng.choice(gi)))
    rest = [i for i in range(len(sel)) if i not in twins]
    twins += [int(i) for i in rng.choice(rest, N_TWIN - len(twins), replace=False)]
    non = [i for i in range(len(sel)) if i not in twins]
    early_draft = [int(i) for i in rng.choice(non, 10, replace=False)]
    late = [("draft", i) for i in non if i not in early_draft] + [("draft", i) for i in twins]
    first = [("blank_twin", i) for i in twins] + [("draft", i) for i in early_draft]
    first = [first[k] for k in rng.permutation(len(first))]
    late = [late[k] for k in rng.permutation(len(late))]
    order = first + late
    assert len(order) == 70 and [k for k, _ in order[:20]].count("blank_twin") == 10
    pk = f"{PKGROOT}/npec-663-exp18"
    shutil.rmtree(pk, ignore_errors=True)
    for d in ("images", "drafts", "where"):
        os.makedirs(f"{pk}/{d}", exist_ok=True)
    img = cv2.imread(str(G.photo_path("R444", CAPTURE)), cv2.IMREAD_COLOR)
    where = cv2.resize(img, (img.shape[1] // 6, img.shape[0] // 6), interpolation=cv2.INTER_AREA)
    keyrows, tiles, drafts, nodraft = [], [], [], []
    name_of_draft = {}
    for n, (kind, i) in enumerate(order, 1):
        r = sel[i]; item = f"item{n:02d}"
        x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
        crop = img[y0:y1, x0:x1]
        cv2.imwrite(f"{pk}/images/{item}.png", crop)
        w = where.copy()
        cv2.rectangle(w, (x0 // 6, y0 // 6), (x1 // 6, y1 // 6), (0, 255, 255), 3)
        cv2.putText(w, f"{item}: outline what grows from the cell in the middle of the yellow box", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 4)
        cv2.putText(w, f"{item}: outline what grows from the cell in the middle of the yellow box", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)
        cv2.imwrite(f"{pk}/where/{item}_where.png", w)
        h, wd = crop.shape[:2]
        src = "blank (twin: drawn from scratch)"
        m = np.load(f"{RUN}/sam3/{r['tray']}_{r['cell']}.npy")
        assert m.shape == (h, wd), (item, m.shape, (h, wd))
        if kind == "draft":
            if m.any():
                data = mask_to_roi_bytes(m, item)
                open(f"{pk}/drafts/{item}.roi", "wb").write(data)
                _, _, outl = M.read_roi(data)
                back = M.fill(outl, wd, h)
                drafts.append((item, int(m.sum()), abs(int(back.sum()) - int(m.sum())) / int(m.sum()), int((back ^ m).sum())))
                src = "SAM 3 plant (plan 4 frozen A)"
            else:
                src = "blank (SAM 3 found nothing in the cell)"; nodraft.append(item)
        else:
            name_of_draft[i] = None
        keyrows.append(dict(item=item, kind=kind, draft_source=src, group=r["group"], tray=r["tray"], cell=r["cell"], capture_id=CAPTURE,
                            x0=x0, y0=y0, x1=x1, y1=y1, plant_index=i, in_training=r["in_training"], seed=SEED))
        t = crop.copy()
        if kind == "draft" and m.any():
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(t, cnts, -1, (255, 0, 255), 2)
        t = cv2.resize(t, (240, 240), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (240, 18), (255, 255, 255), -1)
        cv2.putText(t, f"{item} {r['group']} {'BLANK' if kind != 'draft' or not m.any() else ''}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        tiles.append(t)
    # twin pairing in the key
    by_plant = {}
    for k in keyrows:
        by_plant.setdefault(k["plant_index"], []).append(k["item"])
    for k in keyrows:
        pair = [x for x in by_plant[k["plant_index"]] if x != k["item"]]
        k["twin_item"] = pair[0] if pair else ""
    with open(f"{RUN}/key.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(keyrows[0])); wr.writeheader(); wr.writerows(keyrows)
    cols = 10
    while len(tiles) % cols: tiles.append(np.full((240, 240, 3), 255, np.uint8))
    cv2.imwrite(f"{RUN}/check.jpg", np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    with_d = [k["item"] for k in keyrows if k["draft_source"].startswith("SAM")]
    blank = [k["item"] for k in keyrows if not k["draft_source"].startswith("SAM")]
    shutil.copy(RULES, f"{pk}/RULES.txt")
    open(f"{pk}/README.txt", "w").write(f"""Outline {len(keyrows)} plants. Pictures only: nothing here says which plant or which treatment it is.
Each picture in images/ is one square cell's plant (or plants) from one photo of the growth trays, same size and scale as
the log 61 crops. This is a test set: your outlines are scored against machine methods, so outline each plant once, by RULES.txt.

Files
- images/itemNN.png       the crop to work on.
- where/itemNN_where.png  the whole photo, small, with the crop in a yellow box: look at it before each plant.
- drafts/itemNN.roi       a machine draft, only for items that have one ({len(with_d)} of {len(keyrows)}).
- No file in drafts/ for the blank items ({len(blank)}). Draw those from scratch. Some of the blank items are early in the list on
  purpose: do not look for a draft for them, and do not try to match them with other items.

How
1. Unzip. Open images/itemNN.png in ImageJ. Zoom 800% (RULES.txt, R3).
2. Items with a draft: open drafts/itemNN.roi (File > Open, or drop it on the image). It should sit on the crop. It is the machine's
   guess (SAM 3, text prompt "plant") and has a ring about 1 pixel too wide at the edge. Correct it by RULES.txt: take that ring off,
   and fix anything else (missed leaves, pieces of neighbours, yellow or brown parts). Shift adds a piece, Alt cuts one out.
3. Blank items: outline from scratch by RULES.txt, one pass.
4. Save each ROI as output/rois/itemNN.roi, same number as the picture. A picture with nothing living in the cell: save no ROI and
   write the number in notes.txt.
5. Work in file order (item01, item02, ...). Do not skip one and do not go back to change an earlier one after seeing a later one.
6. Send back the folder output/ (rois/ and notes.txt):
   scp -r output txoof@media-server:{RETURN}
""")
    with zipfile.ZipFile(f"{pk}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(pk):
            for f in sorted(fs):
                p = os.path.join(root, f); z.write(p, os.path.relpath(p, PKGROOT))
    os.makedirs(RETURN, exist_ok=True)
    first20 = order[:20]
    print("items", len(keyrows), "drafts", len(with_d), "blank", len(blank), "of which twins", sum(k["kind"] == "blank_twin" for k in keyrows), "empty SAM 3:", nodraft)
    print("twins by group:", {g: sum(1 for i in twins if sel[i]["group"] == g) for g in GROUPS})
    print("roi round trip: worst area change %.5f, worst differing px %d" % (max(d[2] for d in drafts), max(d[3] for d in drafts)))


if __name__ == "__main__":
    main()
