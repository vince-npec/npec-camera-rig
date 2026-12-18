"""Refocus: per method and tray, after/before plant pixels, and the area change per boundary pixel (implied inward edge move).
RF_MINUTES=1 for the 14 Dec minutes-apart pair. Boundary = mask pixels with a 4-neighbour outside the mask, inside the tray outline;
move = (mean before px - mean after px) / mean of the boundary pixel counts of both sets. Writes runs/refocus[/minutes]/edgemove.md"""
from rf_common import *
import cv2
cpu = np.load(OUT / "masks_cpu.npz"); sam = np.load(OUT / "masks_sam3.npz"); shape = tuple(cpu["shape"])
um = lambda z, k: np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)
K = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
res = {}
for s, stem, key in photos():
    rgb = G.decode(path(s, stem)); trays = trays_for(s, stem, key, rgb)
    for m, z in (("grow", cpu), ("p1", cpu), ("p2", cpu), ("sam3", sam)):
        mask = um(z, f"{m}|{s}|{stem}")
        for t in trays:
            x0, y0 = np.floor(t.outline.min(0)).astype(int); x1, y1 = np.ceil(t.outline.max(0)).astype(int) + 1
            ins = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(ins, [np.round(t.outline - [x0, y0]).astype(np.int32).reshape(-1, 1, 2)], 1)
            mm = mask[y0:y1, x0:x1] & (ins > 0)
            b = mm & ~(cv2.erode(mm.astype(np.uint8), K) > 0)
            res.setdefault((m, t.tray_id), {"before": [], "after": []})[s].append((int(mm.sum()), int(b.sum())))
L = ["| method | tray | before px | after px | after/before | change % | boundary px (mean) | px lost per boundary px |", "|---|---|---|---|---|---|---|---|"]
for (m, t), d in sorted(res.items(), key=lambda kv: (["grow", "p1", "p2", "sam3"].index(kv[0][0]), kv[0][1])):
    b = np.array(d["before"], float); a = np.array(d["after"], float)
    if b[:, 0].mean() == 0 or a[:, 0].mean() == 0:
        L.append(f"| {m} | {t} | 0 | 0 | none | | | |"); continue
    bd = (b[:, 1].mean() + a[:, 1].mean()) / 2
    L.append(f"| {m} | {t} | {b[:,0].mean():.0f} | {a[:,0].mean():.0f} | {a[:,0].mean()/b[:,0].mean():.3f} | {(a[:,0].mean()/b[:,0].mean()-1)*100:+.1f} | {bd:.0f} | {(b[:,0].mean()-a[:,0].mean())/bd:+.2f} |")
open(OUT / "edgemove.md", "w").write("\n".join(L) + "\n"); print("\n".join(L))
