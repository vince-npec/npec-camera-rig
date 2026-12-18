"""Plan 2 variant (#663): the tiles one photo needs (768 px core, 1024 px canvas, scales 1.0 and 0.5) over its tray outline boxes,
for timing the GPU stage. Training photos only: exp 18 capture 32285 and exp 5 2026-12-07 10:04. Writes runs/plan2v/timing/<name>.npz.
Run with PYTHONPATH=<wt>/src (env.sh)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "plan2"), HERE]
import numpy as np
import v_common as C
import labels as L
import geometry as G
from register import exp5_trays

os.makedirs(f"{C.RUN}/timing", exist_ok=True)
jobs = [("exp18_32285", lambda: (lambda rgb: (rgb, G.load_trays("R444", 32285, rgb)))(G.decode(G.photo_path("R444", 32285)))),
        ("exp5_2026-12-07_100423", lambda: (lambda rgb: (rgb, exp5_trays("2026-12-07_100423_732037")))(G.decode(f"{L.L5.PH}/2026-12-07_100423_732037.jpg")))]
for name, fn in jobs:
    rgb, trays = fn()
    H, W = rgb.shape[:2]
    tiles = set()
    for t in trays:
        o = np.asarray(t.outline, float)
        x0, y0 = np.floor(o.min(0)).astype(int); x1, y1 = np.ceil(o.max(0)).astype(int)
        for ty in range(max(y0, 0) // C.CORE, min(y1, H - 1) // C.CORE + 1):
            for tx in range(max(x0, 0) // C.CORE, min(x1, W - 1) // C.CORE + 1):
                tiles.add((tx, ty))
    tiles = sorted(tiles)
    c10 = np.stack([C.region(rgb, tx * C.CORE + C.CORE // 2, ty * C.CORE + C.CORE // 2, 1024) for tx, ty in tiles])
    c05 = np.stack([C.region(rgb, tx * C.CORE + C.CORE // 2, ty * C.CORE + C.CORE // 2, 2048) for tx, ty in tiles])
    np.savez(f"{C.RUN}/timing/{name}.npz", c10=c10, c05=c05, n_trays=len(trays), n_tiles=len(tiles), photo_hw=np.array([H, W]))
    print(name, "trays", len(trays), "tiles", len(tiles), flush=True)
    del rgb
