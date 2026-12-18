"""Package plan 2's first correction round for Aaron (#663): images, one SAM 3 draft .roi per large cell, where pictures,
README and RULES. Reads the propose.py output (key.csv, images/, where/) and the sam3_drafts.py masks. Cells are renamed
cellNN in the order of the key (already blind: the days are mixed). The private key goes to --key, never into the package.

    python package_corrections.py CORR1_DIR PACKAGE_PARENT RULES.txt KEY_OUT.csv AREA_MM2 [START PKGNAME ROUND_WORD]

Round 2 (#663): START 31, PKGNAME npec-663-corrections2, ROUND_WORD second; cells are numbered from START so names never clash with round 1."""
import csv, os, shutil, sys, zipfile
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "round3-classifier", "code"))
import mask_rois as M                      # noqa: E402


def mask_to_roi_bytes(mask, name):
    """The whole mask as ONE ImageJ ROI (traced when one piece with no hole, else composite)."""
    lab, n = M._pieces(mask)
    loops = []
    for k in range(1, n + 1):
        lp = M._loops(lab == k)
        outer = [x for x in lp if M._signed_area2(x) > 0]
        holes = [x for x in lp if M._signed_area2(x) < 0]
        loops += outer + holes
    if n == 1 and len(loops) == 1:
        return M._encode_traced(loops[0], name)
    return M._encode_composite(loops, name)


def main(corr, parent, rules, key_out, cutoff, start=1, pkg="npec-663-corrections", word="first"):
    pk = os.path.join(parent, pkg)
    meth = "plan 2 v0" if start == 1 else "plan 2 v1-interim, the forest retrained on your first 30 corrections"
    ret = "returned_corr1" if start == 1 else "returned_corr2"
    for d in ("images", "drafts", "where"):
        os.makedirs(os.path.join(pk, d), exist_ok=True)
    src = os.path.join(corr, "npec-663-proposals")
    rows = list(csv.DictReader(open(os.path.join(corr, "key.csv"))))
    keyrows, drafts = [], []
    for i, r in enumerate(rows, start):
        cell = f"cell{i:02d}"
        shutil.copy(f"{src}/images/{r['name']}.png", f"{pk}/images/{cell}.png")
        img = cv2.imread(f"{src}/images/{r['name']}.png")
        h, w = img.shape[:2]
        wh = cv2.imread(f"{src}/where/{r['name']}_where.png")
        cv2.imwrite(f"{pk}/where/{cell}_where.png", wh)
        large = float(r["v0_area_mm2"]) >= cutoff
        why = "SAM 3 plant (plan 4 frozen A)"
        if large:
            m = np.load(f"{corr}/sam3/{r['name']}_sam3.npy")
            if not m.any():                    # SAM 3 found no piece touching the square: nothing to correct, draw from scratch
                large, why = False, "blank (SAM 3 found nothing in the square)"
        if large:
            assert m.shape == (h, w), (cell, m.shape, (h, w))
            data = mask_to_roi_bytes(m, cell)
            open(f"{pk}/drafts/{cell}.roi", "wb").write(data)
            kind, _, outl = M.read_roi(data)
            back = M.fill(outl, w, h)
            d = abs(int(back.sum()) - int(m.sum())) / max(int(m.sum()), 1)
            drafts.append((cell, int(m.sum()), d, int((back ^ m).sum())))
        keyrows.append(dict(cell=cell, proposal=r["name"], stem=r["stem"], day=r["day"], tray=r["tray"], cell_name=r["cell"],
                            x0=r["x0"], y0=r["y0"], x1=r["x1"], y1=r["y1"], v0_area_mm2=r["v0_area_mm2"],
                            draft_source=why if large else (why if why.startswith("blank") else "blank (below cutoff)")))
    with open(key_out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(keyrows[0])); wr.writeheader(); wr.writerows(keyrows)
    with_d = [k["cell"] for k in keyrows if not k["draft_source"].startswith("blank")]
    blank = [k["cell"] for k in keyrows if k["draft_source"].startswith("blank")]
    shutil.copy(rules, f"{pk}/RULES.txt")
    open(f"{pk}/README.txt", "w").write(f"""Correct {len(rows)} plants ({word} round). Pictures only: nothing here says which plant it is.
Each picture in images/ is one square cell's plant (or plants) from a photo of the growth trays, same size and scale as
the test package.

Files
- images/cellNN.png       the crop to work on.
- where/cellNN_where.png  the whole photo, small, with the crop marked: look at it before each plant.
- drafts/cellNN.roi       a machine draft, only for cells that have one ({len(with_d)} of {len(keyrows)}: {', '.join(with_d) if with_d else 'none'}).
- No file in drafts/ for the blank cells ({len(blank)}: {', '.join(blank) if blank else 'none'}): draw those from scratch.

How
1. Unzip. Open images/cellNN.png in ImageJ. Zoom 800% (RULES.txt, R3).
2. Cells with a draft: open drafts/cellNN.roi (File > Open, or drop it on the image). It should sit on the crop. The draft is
   the machine's guess (SAM 3, text prompt "plant"). It has a ring about 1 pixel too wide at the edge: take that ring off, as you
   planned, and fix anything else (missed leaves, pieces of neighbours, yellow or brown parts) by RULES.txt. Shift adds a
   piece, Alt cuts one out.
3. Blank cells: outline from scratch by RULES.txt, one pass.
4. Save the ROI (Edit > Selection > Add to Manager, then Save, or the Save in ROI Manager) as output/rois/cellNN.roi, one
   file per cell, same number as the picture. A square with nothing living: save no ROI and note the number in notes.txt.
5. Work in file order (cell01, cell02, ...). Stop when your time is used; the first ones count. Do not skip one.
6. Send back the folder output/ (rois/ and notes.txt):
   scp -r output txoof@media-server:~/temp.nobackup/segmentation-plans/runs/plan2/{ret}/

Cutoff (a placeholder, set by the coordinator, not a measurement): a cell has a SAM 3 draft when the earlier machine
method ({meth}) reads at least {cutoff:g} mm2 of plant in the square, and is blank below that. A cell above the cutoff where SAM 3 found nothing in the square is blank too. It can be changed.
RULES.txt is the same as for the test package; R10 and R13 to R15 are as changed there. A corrected draft is a training label,
not a test label, so these outlines are never scored against anything.
""")
    with zipfile.ZipFile(f"{pk}.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for root, _, fs in os.walk(pk):
            for f in sorted(fs):
                p = os.path.join(root, f); z.write(p, os.path.relpath(p, parent))
    print(len(keyrows), "cells,", len(with_d), "drafts,", len(blank), "blank")
    print("worst round trip, area change", max(d[2] for d in drafts) if drafts else None, "pixels differing", max(d[3] for d in drafts) if drafts else None)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]), *( [int(sys.argv[6]), sys.argv[7], sys.argv[8]] if len(sys.argv) > 6 else []))
