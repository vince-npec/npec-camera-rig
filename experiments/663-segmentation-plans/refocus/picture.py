"""Refocus picture: tray 12 cells A3-A5 (A3 gray-green), 10:24 UTC, before left / after right, plan 2 v0 + SAM 3 outlines."""
from rf_common import *
import cv2, sys
cpu = np.load(OUT / "masks_cpu.npz"); sam = np.load(OUT / "masks_sam3.npz"); shape = tuple(cpu["shape"])
um = lambda z, k: np.unpackbits(z[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)
panels = []
for s, stem, key in [p for p in photos() if p[1].startswith("1024")]:
    g = GEO[key]; cs = [c for c in g["cells"] if c["tray_id"] == 12 and c["cell"] in ("A3", "A4", "A5")]
    pts = np.concatenate([np.array(json.loads(c["corners"])) for c in cs])
    x0, y0 = (pts.min(0) - 120).astype(int); x1, y1 = (pts.max(0) + 120).astype(int)
    rgb = G.decode(path(s, stem))[y0:y1, x0:x1].copy()
    for z, k, col in ((cpu, f"p2|{s}|{stem}", (255, 220, 0)), (sam, f"sam3|{s}|{stem}", (255, 0, 255))):
        m = um(z, k)[y0:y1, x0:x1].astype(np.uint8)
        cn, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(rgb, cn, -1, col, 2)
    panels.append((s, rgb))
h = min(p[1].shape[0] for p in panels); w = min(p[1].shape[1] for p in panels)
out = []
for s, im in panels:
    im = im[:h, :w]; sc = 900 / w; im = cv2.resize(im, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    bar = np.full((70, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, f"{s} refocus (lens {5.75 if s=='before' else 6.0}), {'13' if s=='before' else '14'} Dec 10:24 UTC", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
    out.append(np.vstack([bar, im]))
img = np.hstack([out[0], np.full((out[0].shape[0], 20, 3), 255, np.uint8), out[1]])
foot = np.full((60, img.shape[1], 3), 255, np.uint8)
cv2.putText(foot, "tray 12, cells A3 (gray-green) to A5.  yellow = plan 2 v0 outline, magenta = SAM 3 'plant' outline", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
img = np.vstack([img, foot])
d = Path.home() / "temp.nobackup/scratch/663-segmentation-plans"; d.mkdir(parents=True, exist_ok=True)
cv2.imwrite(str(d / "refocus.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 90])
print(img.shape)
