"""Prepare (do not outline) a blind crop package of Helios pictures for hand outlining, issue #658.

The 60 CC plants of 12 Nov 2026, from Helios's FishEyeCorrected picture of each tray (the picture the
export's PlantMask matches). 4 of them already have Helios outlines from #589 (35.2: tray 5 C3,
tray 1 C3, tray 3 B2, tray 4 C3), so 56 crops are cut. Crops are cut as round3-helios/make_crops.py
cut #589's Helios crops: centred on the cell from the tray tag (helios_grid.grid), 0.70 of the cell
pitch either side, unscaled, nothing drawn. Shuffled with a fixed seed and given blind names
hg01..hg56. The key (with each crop's px/mm from the tray tag) is written beside the package, not
in it, and is not sent.

    python code/make_helios_pkg.py
Package: ~/temp.nobackup/scratch/658-analysis-followups/helios-outlines/  (images/, README.txt)
Key:     ~/temp.nobackup/tmp-658/helios_outline_key.csv
"""
import csv
import os
import random
import sys

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(EXP, 'round3-helios'))
sys.path.insert(0, HERE)
from helios_grid import grid, TAG_MM, PITCH_SIDES  # noqa: E402
from map_helios import EXPORT, HELIOS_FILE  # noqa: E402

HOME = os.path.expanduser('~')
PKG = f'{HOME}/temp.nobackup/scratch/658-analysis-followups/helios-outlines'
KEY = f'{HOME}/temp.nobackup/tmp-658/helios_outline_key.csv'
SEED = 658
DATE = '2026-11-12'
DONE = {(5, 'C3'), (1, 'C3'), (3, 'B2'), (4, 'C3')}

treat = list(csv.DictReader(open(os.path.join(EXP, '645-exp18-group-bias', 'data', 'treatment.csv'))))
cc = [(int(r['Tray_number']), r['Position'], r['Soil']) for r in treat if r['Nutrients'] == 'C' and r['Bacteria'] == 'C']
todo = [p for p in cc if (p[0], p[1]) not in DONE]
assert len(todo) == 56
random.Random(SEED).shuffle(todo)
os.makedirs(f'{PKG}/images', exist_ok=True)
cache, key = {}, []
for i, (tray, cell, soil) in enumerate(todo, 1):
    stem = HELIOS_FILE[(tray, DATE)]
    if stem not in cache:
        cache = {stem: grid(f'{EXPORT}/Measurement/{stem}_RGB2_FishEyeCorrected.png')}
    img, tag, cells, side, _a, _b = cache[stem]
    assert tag == tray
    cx, cy = cells[cell]
    half = 0.70 * PITCH_SIDES * side
    x0, y0, x1, y1 = int(cx - half), int(cy - half), int(cx + half), int(cy + half)
    crop = img[max(0, y0):min(img.shape[0], y1), max(0, x0):min(img.shape[1], x1)]
    short = crop.shape[0] < y1 - y0 or crop.shape[1] < x1 - x0
    name = f'hg{i:02d}.png'
    cv2.imwrite(f'{PKG}/images/{name}', crop)
    key.append(dict(blind_file=name, group=soil, tray=tray, cell=cell, date=DATE,
                    helios_source=f'{stem}_RGB2_FishEyeCorrected.png', crop_origin_x=max(0, x0), crop_origin_y=max(0, y0),
                    crop_size=f'{crop.shape[1]}x{crop.shape[0]}', helios_px_per_mm=round(float(side / TAG_MM), 4),
                    runs_off_frame=int(short), seed=SEED))
with open(KEY, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(key[0])); w.writeheader(); w.writerows(key)
open(f'{PKG}/README.txt', 'w').write(
    '56 Helios crops (hg01 to hg56), 12 Nov 2026, blind names, unscaled, nothing drawn.\n'
    'Outline every plant with the rulebook of metrology log 24 (yellow is not plant, 33; rules of 35.1),\n'
    'as for #589 and log 61, without looking at any mask or area. Return the ROI zip and the ImageJ results CSV.\n')
print(f'{len(key)} crops to {PKG}/images, key {KEY}; off frame: {[k["blind_file"] for k in key if k["runs_off_frame"]]}')
