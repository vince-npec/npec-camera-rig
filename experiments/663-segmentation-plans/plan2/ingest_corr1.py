"""Plan 2 correction round 1: ingest Aaron's 30 corrected outlines (#663). Rasterises runs/plan2/returned_corr1/output/rois/cellNN.roi
on its crop (harness roi.py via score.roi_bytes_to_mask; cross-checked against round3-classifier mask_rois.fill), writes
runs/plan2/corr1/corrected/cellNN.npy (bool crop), the draft-to-corrected change table runs/plan2/corr1/ingest.csv and the check
picture. Run with PYTHONPATH=<wt>/src (env.sh)."""
import csv, glob, os, sys
import cv2
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1"), os.path.join(HERE, "..", "..", "round3-classifier", "code")] if False else [os.path.join(HERE, "..", "harness"), os.path.join(HERE, "..", "plan1")]
import score as S                      # noqa: E402
import geometry as G                   # noqa: E402
import labels5 as L5                   # noqa: E402
RUN = os.path.expanduser("~/temp.nobackup/segmentation-plans/runs/plan2")
PIC = os.path.expanduser("~/temp.nobackup/scratch/663-segmentation-plans/plan2-corrections/corr1-outlines.jpg")


def main():
    key = list(csv.DictReader(open(f"{RUN}/corrections_key.csv")))
    os.makedirs(f"{RUN}/corr1/corrected", exist_ok=True)
    rows, tiles = [], []
    for r in key:
        c = r["cell"]; w, h = int(r["x1"]) - int(r["x0"]), int(r["y1"]) - int(r["y0"])
        data = open(f"{RUN}/returned_corr1/output/rois/{c}.roi", "rb").read()
        m, kind = S.roi_bytes_to_mask(data, w, h)
        np.save(f"{RUN}/corr1/corrected/{c}.npy", m)
        d = None
        if not r["draft_source"].startswith("blank"):
            d = np.load(f"{RUN}/corr1/sam3/{r['proposal']}_sam3.npy")
            assert d.shape == m.shape, (c, d.shape, m.shape)
        row = dict(cell=c, day=r["day"], tray=r["tray"], cell_name=r["cell_name"], draft=("sam3" if d is not None else "blank"), kind=kind,
                   corrected_px=int(m.sum()), n_pieces=cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1)
        if d is not None:
            row.update(draft_px=int(d.sum()), added_px=int((m & ~d).sum()), removed_px=int((d & ~m).sum()),
                       iou=round(float((m & d).sum() / max((m | d).sum(), 1)), 4), area_change=round(float(m.sum() / max(d.sum(), 1)), 3))
        rows.append(row)
        img = cv2.imread(f"{os.path.expanduser('~/temp.nobackup/scratch/663-segmentation-plans/plan2-corrections/npec-663-corrections/images')}/{c}.png")
        assert img.shape[:2] == (h, w), (c, img.shape, (h, w))
        cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(img, cnts, -1, (255, 0, 255), max(2, w // 300))
        s = 400 / max(h, w); img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        cv2.rectangle(img, (0, 0), (150, 30), (255, 255, 255), -1)
        cv2.putText(img, f"cell {c[4:]}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        t = np.full((400, 400, 3), 255, np.uint8); t[:img.shape[0], :img.shape[1]] = img; tiles.append(t)
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(f"{RUN}/corr1/ingest.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys, restval=""); wr.writeheader(); wr.writerows(rows)
    grid = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, 30, 6)])
    os.makedirs(os.path.dirname(PIC), exist_ok=True)
    cv2.imwrite(PIC, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    dr = [r for r in rows if r["draft"] == "sam3"]
    ious = np.array([r["iou"] for r in dr])
    print("n", len(rows), "with draft", len(dr), "median IoU", np.median(ious), "min", ious.min(), "max", ious.max(), "IoU>0.95:", int((ious > .95).sum()), "<0.8:", int((ious < .8).sum()))
    print("median added share %.3f removed share %.3f" % (np.median([r["added_px"] / r["draft_px"] for r in dr]), np.median([r["removed_px"] / r["draft_px"] for r in dr])))
    print("pooled area change %.3f" % (sum(r["corrected_px"] for r in dr) / sum(r["draft_px"] for r in dr)))
    print([ (r["cell"], r["corrected_px"]) for r in rows if r["draft"] == "blank"])
    print("empty:", [r["cell"] for r in rows if r["corrected_px"] == 0], "kinds", {r["kind"] for r in rows})


if __name__ == "__main__":
    main()
