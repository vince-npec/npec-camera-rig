"""Why the export's tray 2694 (rig tray 7) sums ~2.5x the others: what each Position holds.

Prints the export AREA_MM per Position for both dates beside the known area of the flat target in
that cell (round3-helios/flat_targets.csv, 35.14) and the layout (treatment.csv), and draws the
Helios picture of 6 Nov with the export's plant mask outlined and each Position's AREA_MM.
The picture is turned a quarter turn clockwise so the tray stands upright with its tag top right.
Writes results/tray2694.txt and the figure.
"""
import csv
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.dirname(ROOT)
HOME = os.path.expanduser('~')
EXPORT = f'{HOME}/temp.nobackup/helios-658/export/ME_2026_000_Wout/RGB2'
FIG_OUT = [f'{HOME}/temp.nobackup/scratch/658-analysis-followups/tray2694_helios_mask.jpg',
           os.path.join(os.path.dirname(EXP), 'docs', 'figures', '63.2', 'rig_helios_tray2694.jpg')]

m = [r for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'helios_map.csv'))) if r['tray'] == '7']
known = {}
for r in csv.DictReader(open(os.path.join(EXP, 'round3-helios', 'flat_targets.csv'))):
    known[(r['date'], r['cell'])] = (r['size_class_mm'], float(r['known_mm2']))
lay = {r['Position']: r for r in csv.DictReader(open(os.path.join(EXP, '645-exp18-group-bias', 'data', 'treatment.csv')))
       if r['Tray_number'] == '7'}
lines = ['Tray 2694 = rig tray 7. Export AREA_MM per Position (= rig cell, checked by map_helios.py).',
         'cell  holds                         6 Nov mm2   12 Nov mm2   known target mm2   export/known 6 Nov, 12 Nov']
by = {(r['date'], r['cell']): float(r['helios_area_mm2']) for r in m}
tot = {d: sum(v for (dd, _), v in by.items() if dd == d) for d in ('2026-11-06', '2026-11-12')}
for cell in sorted({r['cell'] for r in m}, key=lambda c: (c[0], c[1])):
    a6, a12 = by[('2026-11-06', cell)], by[('2026-11-12', cell)]
    if cell == 'A1':
        what = 'tray tag (no plant)'
    elif cell in lay:
        r = lay[cell]; what = f"plant {r['Soil']} N{r['Nutrients']} B{r['Bacteria']}" + (' (CC)' if r['Nutrients'] == r['Bacteria'] == 'C' else '')
    elif ('2026-11-06', cell) in known:
        what = f"flat target {known[('2026-11-06', cell)][0]} mm"
    else:
        what = 'empty pot'
    k = known.get(('2026-11-06', cell))
    ks = f'{k[1]:9.1f}' if k else '        -'
    rat = f'{a6 / k[1]:.3f}, {a12 / known[("2026-11-12", cell)][1]:.3f}' if k else ''
    lines.append(f'{cell:4s}  {what:28s}  {a6:9.1f}  {a12:10.1f}   {ks}          {rat}')
plant = {d: sum(by[(d, c)] for c in lay if c != 'A1') for d in tot}
lines.append(f'Sum: 6 Nov {tot["2026-11-06"]:.0f}, 12 Nov {tot["2026-11-12"]:.0f} mm2; of which the 6 plant cells '
             f'{plant["2026-11-06"]:.0f} and {plant["2026-11-12"]:.0f}, the tag cell A1 {by[("2026-11-06", "A1")]:.0f} and {by[("2026-11-12", "A1")]:.0f}.')
print('\n'.join(lines))
open(os.path.join(ROOT, 'results', 'tray2694.txt'), 'w').write('\n'.join(lines) + '\n')

stem = '138_1_2026-11-06_11-11-26_PS_Tray_2694'
img = cv2.cvtColor(cv2.imread(f'{EXPORT}/Measurement/{stem}_RGB2_FishEyeCorrected.png'), cv2.COLOR_BGR2RGB)
pm = (np.array(Image.open(f'{EXPORT}/Analysis/PlantMask/{stem}_RGB2_PlantMask.png'))[..., 0] > 127).astype(np.uint8)
cs, _ = cv2.findContours(pm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(img, cs, -1, (255, 230, 0), 6)
tm = np.array(Image.open(f'{EXPORT}/Analysis/TrayMask/{stem}_RGB2_140_TrayMask.png'))[..., 0] > 127
n, lab, st, cen = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=4)
comps = sorted([i for i in range(1, n) if st[i, 4] > 10000], key=lambda i: cen[i][1])
order = [i for k in range(4) for i in sorted(comps[k * 5:(k + 1) * 5], key=lambda i: cen[i][0])]
pos = [r + c for r in 'ABCD' for c in '12345']
im = Image.fromarray(img).rotate(-90, expand=True)          # quarter turn clockwise: tag top right
W0, H0 = img.shape[1], img.shape[0]
d = ImageDraw.Draw(im)
font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 60)
for i, p in zip(order, pos):
    x, y, w, h = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
    # rotate box corner (x, y+h) -> after a clockwise quarter turn, (H0 - 1 - y', x')
    nx, ny = H0 - (y + h), x
    a = by[('2026-11-06', p)]
    txt = f'{p}  {a:.0f} mm²'
    d.rectangle([nx + 6, ny + 6, nx + 12 + d.textlength(txt, font=font), ny + 80], fill='white')
    d.text((nx + 10, ny + 8), txt, fill='black', font=font)
im = im.resize((im.width // 3, im.height // 3), Image.LANCZOS)
for f in FIG_OUT:
    os.makedirs(os.path.dirname(f), exist_ok=True)
    im.save(f, quality=85)
print('saved', FIG_OUT)
