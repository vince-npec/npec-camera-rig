"""Contact sheet of the chosen (or candidate) plants for a look before the package is built: runs/exp18test/preview.jpg (private: labels carry group, tray, cell)."""
import csv, sys, json, sqlite3
import cv2, numpy as np
from common18 import *
import geometry as G
src = sys.argv[1] if len(sys.argv) > 1 else "selection.csv"
rows = list(csv.DictReader(open(f"{RUN}/{src}")))
img = cv2.imread(str(G.photo_path("R444", CAPTURE)))
db = sqlite3.connect(f"file:{HOME}/temp.nobackup/444-reprocess-app/rig.db?mode=ro", uri=True)
T = 300; cols = 8; tiles = []
for r in rows:
    x0, y0, x1, y1 = (int(r[k]) for k in ("x0", "y0", "x1", "y1"))
    c = img[y0:y1, x0:x1].copy()
    cor = np.array(json.loads(db.execute("select corners from cell_reading where capture_id=? and tray_id=? and cell=?", (CAPTURE, r["tray"], r["cell"])).fetchone()[0]))
    cv2.polylines(c, [np.round(cor - [x0, y0]).astype(np.int32)], True, (255, 255, 255), 2)
    c = cv2.resize(c, (T, T), interpolation=cv2.INTER_AREA)
    cv2.rectangle(c, (0, 0), (T, 20), (255, 255, 255), -1)
    cv2.putText(c, f"{r['group']} t{r['tray']} {r['cell']} g{r['green_mm2']}", (3, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    tiles.append(c)
while len(tiles) % cols: tiles.append(np.full((T, T, 3), 255, np.uint8))
sheet = np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])
cv2.imwrite(f"{RUN}/preview.jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 80]); print(sheet.shape)
