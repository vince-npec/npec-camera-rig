"""NOT part of the method written before the run (added 2026-12-11 after the primary results were seen).

Helios export area against log 61's hand outlines of the same 60 plants on the rig's 12 Nov before
photo. Per plant z = ln(Helios AREA_MM / hand mm2); hand mm2 = hand_px x the app's own mm2 per px for
that cell (grown_area_mm2 / grown_plant_px on the same capture). Identity used as a check:
ln(rig/hand) - ln(rig/Helios) = ln(Helios/hand), plant by plant, so the group effects subtract exactly.
Same per-group statistics as method.md. Writes results/helios_vs_hand.txt and .csv.
"""
import csv
import math
import os
import sqlite3

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.dirname(ROOT)
DB = f'file:{os.path.expanduser("~")}/temp.nobackup/444-reprocess-app/rig.db?mode=ro'
G = ['+C', '-C', 'Fl43', 'Fl55', 'Gld12', 'Ze96']
ALPHA = 0.05 / 6
out = []


def P(s):
    print(s); out.append(s)


hmap = {(int(r['tray']), r['cell']): float(r['helios_area_mm2'])
        for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'helios_map.csv'))) if r['date'] == '2026-11-12'}
db = sqlite3.connect(DB, uri=True)
rows = []
for r in csv.DictReader(open(os.path.join(EXP, '645-exp18-group-bias', 'results', 'results_60.csv'))):
    t, c, cid = int(r['tray']), r['cell'], int(r['capture_id'])
    mm2, px = db.execute('select grown_area_mm2, grown_plant_px from cell_reading where capture_id=? and tray_id=? and cell=?',
                         (cid, t, c)).fetchone()
    assert px == int(r['grown_px'])
    hand = float(r['hand_px']) * mm2 / px
    H = hmap[(t, c)]
    rows.append(dict(group=r['group'], tray=t, cell=c, capture_id=cid, hand_mm2=round(hand, 3), helios_mm2=H,
                     rig_before_mm2=mm2, z_helios_hand=math.log(H / hand), y_rig_hand=math.log(mm2 / hand),
                     y_rig_helios=math.log(mm2 / H)))
with open(os.path.join(ROOT, 'results', 'helios_vs_hand.csv'), 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
P('NOT part of the method written before the run. Helios export / hand outline (log 61), 12 Nov, 60 CC plants.')
for k, lab in (('z_helios_hand', 'Helios export / hand'), ('y_rig_hand', 'rig before / hand (log 61, mm2)'),
               ('y_rig_helios', 'rig before / Helios export')):
    y = np.array([r[k] for r in rows]); grp = np.array([r['group'] for r in rows])
    P(f'\n--- {lab}: all plants mean ratio {math.exp(y.mean()):.3f} ---')
    for g in G:
        a, b = y[grp == g], y[grp != g]
        d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1)); tc = stats.t.ppf(1 - ALPHA / 2, df)
        lo, hi = d - tc * se, d + tc * se
        v = 'disagree' if lo > 0 or hi < 0 else ('ruled out above 10%' if lo > math.log(.9) and hi < math.log(1.1) else 'undecided')
        sd = a.std(ddof=1)
        P(f'{g:6s} mean {math.exp(a.mean()):.3f} (sd {100 * sd:.1f} log-pts)  vs other 5 {100 * (math.exp(d) - 1):+6.1f}% '
          f'({100 * (math.exp(lo) - 1):+6.1f}% to {100 * (math.exp(hi) - 1):+6.1f}%)  p {stats.ttest_ind(a, b, equal_var=False).pvalue:.4f}  {v}')
    F = stats.f_oneway(*[y[grp == g] for g in G]); K = stats.kruskal(*[y[grp == g] for g in G])
    P(f'ANOVA F = {F.statistic:.2f}, p = {F.pvalue:.4f}; Kruskal-Wallis H = {K.statistic:.2f}, p = {K.pvalue:.4f}')
open(os.path.join(ROOT, 'results', 'helios_vs_hand.txt'), 'w').write('\n'.join(out) + '\n')
