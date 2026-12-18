"""Plan 3 (#663): contact sheets of the exp 18 label tiles (red: plant sample; magenta: reverse flips,
orange: yellowing), to the scratch viewer folder."""
import json
from pathlib import Path

import cv2
import numpy as np

import frames as F

SCR = Path.home() / "temp.nobackup/scratch/663-segmentation-plans/plan3"
res = json.loads((F.RUN / "events18_all.json").read_text())
used = [r for r in res if r["status"] == "used"]
used.sort(key=lambda r: (r["kind"], r.get("hour", 0), r["key"]))
per = 15
SCR.mkdir(parents=True, exist_ok=True)
sheets = []
for s in range(0, len(used), per):
    chunk = used[s:s + per]
    tiles = []
    for r in chunk:
        t = cv2.imread(str(F.RUN / "cache" / "tiles18" / f"{r['key']}.png"))
        cv2.putText(t, r["key"][2:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(t, r["key"][2:], (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        n = r.get("plant_px", r.get("forward_px"))
        cv2.putText(t, f"{n} px", (4, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(t, f"{n} px", (4, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    while len(tiles) % 5:
        tiles.append(np.full_like(tiles[0], 255))
    rows = [np.hstack(tiles[i:i + 5]) for i in range(0, len(tiles), 5)]
    sheet = np.vstack(rows)
    head = np.full((50, sheet.shape[1], 3), 255, np.uint8)
    cv2.putText(head, "red: PLANT sample (growth: t1 colours shown; movement: peak 16h). magenta: reverse flips (movement). orange: yellowing",
                (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(head, f"sheet {len(sheets) + 1}: exp 18 events {s + 1} to {s + len(chunk)} of {len(used)} (sorted: growth by hour, then movement)",
                (6, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    p = SCR / f"exp18_sheet{len(sheets) + 1:02d}.jpg"
    cv2.imwrite(str(p), np.vstack([head, sheet]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    sheets.append(str(p))
print("\n".join(sheets))
