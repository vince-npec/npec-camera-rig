"""Rig / Helios area by treatment group, experiment 18 (method.md, written before this ran).

Reads results/helios_map.csv (code/map_helios.py), the rig's grown_area_mm2 (444-reprocess-app
rig.db, read only), round3-helios bracket.json and per_tray_scale.csv. Writes
results/per_plant.csv and results/stats.txt.

    python code/analysis.py
"""
import csv
import io
import json
import math
import os
import sqlite3

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EXP = os.path.dirname(ROOT)
HOME = os.path.expanduser('~')
DB = f'file:{HOME}/temp.nobackup/444-reprocess-app/rig.db?mode=ro'
G = ['+C', '-C', 'Fl43', 'Fl55', 'Gld12', 'Ze96']
DATES = ['2026-11-06', '2026-11-12']
ALPHA = 0.05 / 6
LO10, HI10 = math.log(0.9), math.log(1.1)

buf = io.StringIO()


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    buf.write(s + '\n')


def pct(x):
    return 100 * (math.exp(x) - 1)


def load():
    treat = list(csv.DictReader(open(os.path.join(EXP, '645-exp18-group-bias', 'data', 'treatment.csv'))))
    cc = [(int(r['Tray_number']), r['Position'], r['Soil']) for r in treat
          if r['Nutrients'] == 'C' and r['Bacteria'] == 'C']
    assert len(cc) == 60 and all(sum(s == g for *_, s in cc) == 10 for g in G)
    hmap = {(int(r['tray']), r['date'], r['cell']): r for r in csv.DictReader(open(os.path.join(ROOT, 'results', 'helios_map.csv')))}
    br = {(b['tray_tag'], b['date']): b for b in json.load(open(os.path.join(EXP, 'round3-helios', 'bracket.json')))}
    pts = {(int(r['tray']), r['date'], r['cell']): r for r in csv.DictReader(open(os.path.join(EXP, 'round3-helios', 'per_tray_scale.csv')))}
    db = sqlite3.connect(DB, uri=True)
    rows, excl = [], []
    for tray, cell, grp in cc:
        for date in DATES:
            b = br[(tray, date)]
            rig = {}
            for role in ('before', 'after'):
                q = db.execute('select grown_area_mm2, grown_plant_px, holds, grown_over_other_cells from cell_reading '
                               'where capture_id=? and tray_id=? and cell=?', (b[f'{role}_id'], tray, cell)).fetchall()
                rig[role] = q[0] if len(q) == 1 else None
            h = hmap.get((tray, date, cell))
            why = []
            for role in ('before', 'after'):
                if rig[role] is None or rig[role][0] is None or rig[role][0] == 0:
                    why.append(f'rig {role}: no grown area')
                elif rig[role][2] != 'plant':
                    why.append(f'rig {role}: holds {rig[role][2]}')
            if h is None or float(h['helios_area_mm2']) <= 0:
                why.append('Helios: no area')
            if why:
                excl.append((grp, tray, cell, date, '; '.join(why)))
                continue
            B, A, H = rig['before'][0], rig['after'][0], float(h['helios_area_mm2'])
            p = pts[(tray, date, cell)]
            rows.append(dict(
                group=grp, tray=tray, cell=cell, date=date, helios_position=h['position'], helios_photo=h['helios_photo'],
                rig_before_capture=b['before_id'], rig_after_capture=b['after_id'],
                rig_before_mm2=B, rig_after_mm2=A, helios_mm2=H,
                rig_before_over_other_cells=rig['before'][3], rig_after_over_other_cells=rig['after'][3],
                y_before=math.log(B / H), y_after=math.log(A / H), y=(math.log(B / H) + math.log(A / H)) / 2,
                m=math.log(A / B),
                ruleA_rig_before_mm2=float(p['before_own_mm2']), ruleA_rig_after_mm2=float(p['after_own_mm2']),
                ruleA_helios_mm2=float(p['helios_mm2'])))
    for r in rows:
        ra = math.sqrt(r['ruleA_rig_before_mm2'] * r['ruleA_rig_after_mm2'])
        rg = math.sqrt(r['rig_before_mm2'] * r['rig_after_mm2'])
        r['sec_camera'] = math.log(ra / r['ruleA_helios_mm2'])
        r['sec_rig_seg'] = math.log(rg / ra)
        r['sec_helios_seg'] = math.log(r['ruleA_helios_mm2'] / r['helios_mm2'])
    return rows, excl


def verdict(lo, hi):
    if lo > 0 or hi < 0:
        return 'disagree'
    if lo > LO10 and hi < HI10:
        return 'ruled out above 10%'
    return 'undecided'


def welch(a, b):
    d = a.mean() - b.mean()
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    tc = stats.t.ppf(1 - ALPHA / 2, df)
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    return d, d - tc * se, d + tc * se, p, df


def by_group(y, grp, name, out=None):
    P(f'\n--- {name} ---')
    P('group  n  mean_ratio  vs_other5   99.17% range        Welch p  verdict')
    res = {}
    for g in G:
        a, b = y[grp == g], y[grp != g]
        d, lo, hi, p, df = welch(a, b)
        v = verdict(lo, hi)
        res[g] = dict(n=len(a), mean=pct(a.mean()), d=pct(d), lo=pct(lo), hi=pct(hi), p=p, verdict=v)
        P(f'{g:6s} {len(a):2d}  {math.exp(a.mean()):.3f}      {pct(d):+6.1f}%   {pct(lo):+6.1f}% to {pct(hi):+6.1f}%   {p:.4f}  {v}')
    ys = [y[grp == g] for g in G]
    F = stats.f_oneway(*ys); K = stats.kruskal(*ys)
    P(f'ANOVA F = {F.statistic:.2f}, p = {F.pvalue:.4f}; Kruskal-Wallis H = {K.statistic:.2f}, p = {K.pvalue:.4f}; '
      f'all plants mean ratio {math.exp(y.mean()):.3f}')
    res['_anova'] = (F.statistic, F.pvalue, K.statistic, K.pvalue)
    if out is not None:
        out[name] = res
    return res


def tray_model(y, grp, tray, name):
    trays = sorted(set(tray))
    Xt = np.column_stack([np.ones(len(y))] + [(tray == t).astype(float) for t in trays[1:]])
    Xg = np.column_stack([Xt] + [(grp == g).astype(float) for g in G[1:]])
    r0 = y - Xt @ np.linalg.lstsq(Xt, y, rcond=None)[0]
    r1 = y - Xg @ np.linalg.lstsq(Xg, y, rcond=None)[0]
    dfr = len(y) - np.linalg.matrix_rank(Xg)
    F = ((r0 @ r0 - r1 @ r1) / 5) / (r1 @ r1 / dfr)
    P(f'  {name}: group given tray F(5,{dfr}) = {F:.2f}, p = {stats.f.sf(F, 5, dfr):.4f}')


def main():
    rows, excl = load()
    P('Rig / Helios by treatment group, experiment 18 (issue #658). Method: method.md (written before this ran).')
    P(f'Plant-dates used: {len(rows)} of 120. Excluded: {len(excl)}')
    for e in excl:
        P('  excluded', e)
    keys = list(rows[0])
    with open(os.path.join(ROOT, 'results', 'per_plant.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()})
    P('over_other_cells flags on the rig (before/after) among used plant-dates:',
      sum(1 for r in rows if r['rig_before_over_other_cells'] or r['rig_after_over_other_cells']))
    summary = {}

    def arr(rs, k):
        return np.array([r[k] for r in rs], float)

    # ---------- primary, per date ----------
    P('\n================ PRIMARY: y = ln(sqrt(before*after) / Helios export), per date ================')
    for date in DATES:
        rs = [r for r in rows if r['date'] == date]
        by_group(arr(rs, 'y'), np.array([r['group'] for r in rs]), f'{date} primary', summary)
    # ---------- pooled ----------
    P('\n================ PRIMARY: both dates, y centred within date, mean per plant ================')

    def pooled(k, name):
        mean_d = {d: np.mean([r[k] for r in rows if r['date'] == d]) for d in DATES}
        per = {}
        for r in rows:
            per.setdefault((r['tray'], r['cell'], r['group']), {})[r['date']] = r[k] - mean_d[r['date']]
        full = {p: v for p, v in per.items() if len(v) == 2}
        left = [p for p in per if p not in full]
        if left:
            P('  left out of pooled (one date only):', left)
        y = np.array([np.mean(list(v.values())) for v in full.values()])
        grp = np.array([p[2] for p in full])
        by_group(y, grp, name, summary)
        return full

    full = pooled('y', 'pooled primary')
    P('\nGroup x date: per plant delta = y(12 Nov) - y(6 Nov)')
    raw = {}
    for r in rows:
        raw.setdefault((r['tray'], r['cell'], r['group']), {})[r['date']] = r['y']
    dl = {p: v[DATES[1]] - v[DATES[0]] for p, v in raw.items() if len(v) == 2}
    grp = np.array([p[2] for p in dl]); dv = np.array(list(dl.values()))
    for g in G:
        P(f'  {g:6s} mean delta {100 * dv[grp == g].mean():+.1f} log-points (sd {100 * dv[grp == g].std(ddof=1):.1f})')
    F = stats.f_oneway(*[dv[grp == g] for g in G]); K = stats.kruskal(*[dv[grp == g] for g in G])
    P(f'  ANOVA on delta F = {F.statistic:.2f}, p = {F.pvalue:.4f}; Kruskal-Wallis H = {K.statistic:.2f}, p = {K.pvalue:.4f}')
    summary['interaction'] = (F.statistic, F.pvalue, K.statistic, K.pvalue)

    # ---------- movement ----------
    P('\n================ MOVEMENT: m = ln(rig after / rig before), + = bigger after ================')
    mv = {}
    for date in DATES + ['pooled']:
        rs = rows if date == 'pooled' else [r for r in rows if r['date'] == date]
        if date == 'pooled':
            per = {}
            for r in rs:
                per.setdefault((r['tray'], r['cell'], r['group']), []).append(r['m'])
            items = [(p, v) for p, v in per.items() if len(v) == 2]
            m = np.array([np.mean(v) for _, v in items]); grp = np.array([p[2] for p, _ in items])
        else:
            m = arr(rs, 'm'); grp = np.array([r['group'] for r in rs])
        P(f'\n--- movement {date}: all plants mean m {pct(m.mean()):+.1f}% (sd {100 * m.std(ddof=1):.1f} log-points), '
          f'bigger after on {(m > 0).sum()} of {len(m)} ---')
        P('group  n  mean m (99.17% range of the mean)     vs other 5 (99.17% range)      Welch p')
        mv[date] = {}
        for g in G:
            a = m[grp == g]
            se = a.std(ddof=1) / math.sqrt(len(a)); tc = stats.t.ppf(1 - ALPHA / 2, len(a) - 1)
            d, lo, hi, p, _ = welch(a, m[grp != g])
            mv[date][g] = dict(mean=pct(a.mean()), lo=pct(a.mean() - tc * se), hi=pct(a.mean() + tc * se),
                               d=pct(d), dlo=pct(lo), dhi=pct(hi), p=p, up=int((a > 0).sum()), n=len(a))
            P(f'{g:6s} {len(a):2d}  {pct(a.mean()):+6.1f}% ({pct(a.mean() - tc * se):+6.1f}% to {pct(a.mean() + tc * se):+6.1f}%)'
              f'   {pct(d):+6.1f}% ({pct(lo):+6.1f}% to {pct(hi):+6.1f}%)  {p:.4f}  bigger after {(a > 0).sum()}/{len(a)}')
        F = stats.f_oneway(*[m[grp == g] for g in G]); K = stats.kruskal(*[m[grp == g] for g in G])
        P(f'ANOVA F = {F.statistic:.2f}, p = {F.pvalue:.4f}; Kruskal-Wallis H = {K.statistic:.2f}, p = {K.pvalue:.4f}')
        mv[date]['_anova'] = (F.statistic, F.pvalue, K.statistic, K.pvalue)
    summary['movement'] = mv

    # ---------- checks ----------
    P('\n================ CHECKS (do not change the primary verdict) ================')
    for k, lab in (('y_before', 'before photo only'), ('y_after', 'after photo only')):
        for date in DATES:
            rs = [r for r in rows if r['date'] == date]
            by_group(arr(rs, k), np.array([r['group'] for r in rs]), f'{date} {lab}', summary)
        pooled(k, f'pooled {lab}')
    P('\nTray as a covariate (y ~ tray + group):')
    for date in DATES:
        rs = [r for r in rows if r['date'] == date]
        tray_model(arr(rs, 'y'), np.array([r['group'] for r in rs]), np.array([r['tray'] for r in rs]), date)

    # ---------- secondary ----------
    P('\n================ SECONDARY: same rule on both cameras (rule A, 35.21), and the two segmentations ================')
    P('camera = ln(rig ruleA / Helios ruleA); rig_seg = ln(rig grown / rig ruleA); helios_seg = ln(Helios ruleA / Helios export)')
    for k in ('sec_camera', 'sec_rig_seg', 'sec_helios_seg'):
        for date in DATES:
            rs = [r for r in rows if r['date'] == date]
            by_group(arr(rs, k), np.array([r['group'] for r in rs]), f'{date} {k}', summary)
    chk = max(abs(r['sec_camera'] + r['sec_rig_seg'] + r['sec_helios_seg'] - r['y']) for r in rows)
    P(f'\ncheck: max |camera + rig_seg + helios_seg - y| = {chk:.2e}')

    P('\n================ SECONDARY: pairwise gap, (rig ratio of group means) / (Helios ratio of group means) ================')
    rng = np.random.default_rng(658)
    for date in DATES:
        rs = [r for r in rows if r['date'] == date]
        grp = np.array([r['group'] for r in rs])
        rig = np.array([math.sqrt(r['rig_before_mm2'] * r['rig_after_mm2']) for r in rs]); hel = arr(rs, 'helios_mm2')
        idx = {g: np.where(grp == g)[0] for g in G}
        P(f'\n{date}:')
        nx = 0
        for i in range(6):
            for j in range(i + 1, 6):
                gi, gj = G[i], G[j]

                def f(a, b):
                    return (rig[a].mean() / rig[b].mean()) / (hel[a].mean() / hel[b].mean())
                est = f(idx[gi], idx[gj])
                bs = [f(rng.choice(idx[gi], len(idx[gi])), rng.choice(idx[gj], len(idx[gj]))) for _ in range(10000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                ex = not (lo <= 1 <= hi); nx += ex
                P(f'  {gi:5s}/{gj:5s}: Helios {hel[idx[gi]].mean() / hel[idx[gj]].mean():.2f}  rig {rig[idx[gi]].mean() / rig[idx[gj]].mean():.2f}'
                  f'  rig/Helios {est:.3f} ({lo:.3f} to {hi:.3f}){"  range excludes 1" if ex else ""}')
        P(f'  pairs whose range excludes 1: {nx} of 15')
        P('  group mean area, mm2 (Helios / rig geometric mean of before and after):')
        for g in G:
            P(f'    {g:6s} {hel[idx[g]].mean():7.1f} / {rig[idx[g]].mean():7.1f}')
    open(os.path.join(ROOT, 'results', 'stats.txt'), 'w').write(buf.getvalue())
    json.dump(summary, open(os.path.join(ROOT, 'results', 'summary.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main()
