"""Helios export Position -> rig cell, per Helios picture (method.md, *Helios position to rig cell*).

Writes results/helios_map.csv (one row per picture and rig cell) and prints the checks.

    python code/map_helios.py
"""
import csv
import os
import sys

import cv2
import numpy as np
import openpyxl
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(EXP, 'round3-helios'))
from helios_grid import grid  # noqa: E402

HOME = os.path.expanduser('~')
EXPORT = f'{HOME}/temp.nobackup/helios-658/export/ME_2026_000_Wout/RGB2'
XLSX = f'{EXPORT}/Analysis/Rgb_Morpho_Plant.xlsx'
HELIOS_FILE = {
    (1, '2026-11-06'): '138_1_2026-11-06_10-49-49_PS_Tray_2688', (1, '2026-11-12'): '138_2_2026-11-12_11-34-14_PS_Tray_2688',
    (2, '2026-11-06'): '138_1_2026-11-06_10-50-27_PS_Tray_2689', (2, '2026-11-12'): '138_2_2026-11-12_11-31-38_PS_Tray_2689',
    (3, '2026-11-06'): '138_1_2026-11-06_10-52-15_PS_Tray_2690', (3, '2026-11-12'): '138_2_2026-11-12_11-36-34_PS_Tray_2690',
    (4, '2026-11-06'): '138_1_2026-11-06_11-10-14_PS_Tray_2691', (4, '2026-11-12'): '138_2_2026-11-12_11-35-26_PS_Tray_2691',
    (5, '2026-11-06'): '138_1_2026-11-06_10-54-48_PS_Tray_2692', (5, '2026-11-12'): '138_2_2026-11-12_11-29-50_PS_Tray_2692',
    (6, '2026-11-06'): '138_1_2026-11-06_10-56-05_PS_Tray_2693', (6, '2026-11-12'): '138_2_2026-11-12_11-29-11_PS_Tray_2693',
    (7, '2026-11-06'): '138_1_2026-11-06_11-11-26_PS_Tray_2694', (7, '2026-11-12'): '138_2_2026-11-12_11-40-10_PS_Tray_2694',
}
POS = [r + c for r in 'ABCD' for c in '12345']


def read_export():
    ws = openpyxl.load_workbook(XLSX, read_only=True, data_only=True)['Content']
    rows = list(ws.iter_rows(values_only=True))
    h = rows[0]
    out = {}
    for r in rows[1:]:
        d = dict(zip(h, r))
        key = (int(d['Tray ID'].split('_')[-1]), d['Measuring Date'].strftime('%Y-%m-%d'), d['Position'])
        assert key not in out
        out[key] = (int(d['AREA_PX']), float(d['AREA_MM']), d['Measuring Date'].strftime('%H-%M-%S'))
    return out


def squares(stem):
    t = np.array(Image.open(f'{EXPORT}/Analysis/TrayMask/{stem}_RGB2_140_TrayMask.png'))[..., 0] > 127
    n, lab, st, cen = cv2.connectedComponentsWithStats(t.astype(np.uint8), connectivity=4)
    comps = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 10000]
    if len(comps) != 20:
        raise SystemExit(f'{stem}: {len(comps)} tray squares')
    ys = sorted(comps, key=lambda i: cen[i][1])
    rows = [sorted(ys[k * 5:(k + 1) * 5], key=lambda i: cen[i][0]) for k in range(4)]
    order = [i for row in rows for i in row]          # A1..A5, B1..D5 in reading order
    return lab, order, cen


def main():
    exp = read_export()
    pt = {}
    for r in csv.DictReader(open(os.path.join(EXP, 'round3-helios', 'per_tray_scale.csv'))):
        pt[(int(r['tray']), r['date'], r['cell'])] = float(r['helios_mm2'])
    out = []
    for (tray, date), stem in sorted(HELIOS_FILE.items()):
        htray = 2687 + tray
        lab, order, cen = squares(stem)
        pm = np.array(Image.open(f'{EXPORT}/Analysis/PlantMask/{stem}_RGB2_PlantMask.png'))[..., 0] > 127
        counts = np.bincount(lab[pm].ravel(), minlength=lab.max() + 1)
        sq_px = [int(counts[i]) for i in order]          # plant-mask pixels per square, reading order
        apx = [exp[(htray, date, p)][0] for p in POS]
        assert exp[(htray, date, 'A1')][2] == stem.split('_')[3], (stem, exp[(htray, date, 'A1')][2])
        a = np.array(sq_px, float).reshape(4, 5)
        cands = {'reading order': a, '180 turn': a[::-1, ::-1], 'mirror rows': a[::-1, :], 'mirror cols': a[:, ::-1]}
        err = {k: float(np.median(np.abs(v.ravel() - apx) / np.maximum(apx, 1))) for k, v in cands.items()}
        best = min(err, key=err.get)
        maxerr = float(np.max(np.abs(a.ravel() - apx) / np.maximum(apx, 1)))
        print(f'{stem}: median |mask px - AREA_PX|/AREA_PX by labelling', {k: round(v, 4) for k, v in err.items()},
              f'best {best}; reading order max {maxerr:.4f}')
        if best != 'reading order':
            raise SystemExit('labelling check failed')
        _img, tag, cells, side, _a, _b = grid(f'{EXPORT}/Measurement/{stem}_RGB2_FishEyeCorrected.png')
        if tag != tray:
            raise SystemExit(f'{stem}: tag {tag} != tray {tray}')
        seen = {}
        for cell, p in cells.items():
            x, y = int(round(p[0])), int(round(p[1]))
            comp = lab[y, x]
            if comp == 0 or comp not in order:
                raise SystemExit(f'{stem}: rig cell {cell} centre in no square')
            pos = POS[order.index(comp)]
            if pos in seen:
                raise SystemExit(f'{stem}: {cell} and {seen[pos]} in square {pos}')
            seen[pos] = cell
            px, mm, _ = exp[(htray, date, pos)]
            out.append(dict(tray=tray, date=date, helios_tray=htray, helios_photo=stem, cell=cell, position=pos,
                            helios_area_px=px, helios_area_mm2=round(mm, 3),
                            helios_mask_px_in_square=sq_px[POS.index(pos)],
                            ruleA_helios_mm2=pt.get((tray, date, cell), '')))
        same = sum(r['cell'] == r['position'] for r in out if r['helios_photo'] == stem)
        rows = [r for r in out if r['helios_photo'] == stem and r['ruleA_helios_mm2'] != '']
        e = np.array([r['helios_area_mm2'] for r in rows]); q = np.array([r['ruleA_helios_mm2'] for r in rows])
        print(f'   tag {tag}, rig cell = Position for {same}/20 cells; rule A vs export over {len(rows)} cells: '
              f'r = {np.corrcoef(e, q)[0, 1]:.3f}, median export/ruleA = {np.median(e / q):.3f}')
    with open(os.path.join(ROOT, 'results', 'helios_map.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)


if __name__ == '__main__':
    main()
