"""Figures for the rig / Helios group comparison, from results/per_plant.csv and results/summary.json.

    python code/figures.py
Writes rig_helios_by_group.png and rig_helios_movement.png to docs/figures/63.2/ and the scratch folder.
"""
import csv
import json
import math
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
WT = os.path.dirname(os.path.dirname(ROOT))
OUTS = [os.path.join(WT, 'docs', 'figures', '63.2'), os.path.expanduser('~/temp.nobackup/scratch/658-analysis-followups')]
G = ['+C', '-C', 'Fl43', 'Fl55', 'Gld12', 'Ze96']
DATES = [('2026-11-06', '6 Nov', '#257de0', 'o'), ('2026-11-12', '12 Nov', '#f47230', '^')]
INK, INK2 = '#1a1a1a', '#5c5c5c'
ALPHA = 0.05 / 6
rows = list(csv.DictReader(open(os.path.join(ROOT, 'results', 'per_plant.csv'))))
S = json.load(open(os.path.join(ROOT, 'results', 'summary.json')))
rng = np.random.default_rng(1)


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.spines['left'].set_color(INK2); ax.spines['bottom'].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(axis='y', color='#e4e4e4', lw=0.8); ax.set_axisbelow(True)


def panel(ax, key, transform, ylabel, ref, reflabel, notes):
    for gi, g in enumerate(G):
        for di, (date, lab, col, mk) in enumerate(DATES):
            x0 = gi + (-0.21 if di == 0 else 0.21)
            y = np.array([float(r[key]) for r in rows if r['group'] == g and r['date'] == date])
            jit = rng.uniform(-0.07, 0.07, len(y))
            ax.scatter(x0 + jit, transform(y), s=34, marker=mk, facecolor=col, edgecolor='white', lw=0.8, alpha=0.85, zorder=3,
                       label=f'{lab}, one plant' if gi == 0 else None)
            m = y.mean(); se = y.std(ddof=1) / math.sqrt(len(y)); tc = stats.t.ppf(1 - ALPHA / 2, len(y) - 1)
            ax.errorbar([x0 + 0.13], [transform(m)], yerr=[[transform(m) - transform(m - tc * se)], [transform(m + tc * se) - transform(m)]],
                        fmt=mk, color=INK, mfc='white', mec=INK, ms=7, capsize=3, lw=1.4, zorder=4,
                        label=('group mean, 99.17% range' if gi == 0 and di == 0 else None))
            if notes:
                ax.text(x0 + 0.05, notes[1], notes[0](g, date), ha='center', va='top', fontsize=7.2, color=INK, linespacing=1.15)
    for r_, l_ in ref:
        ax.axhline(r_, color=INK2, lw=0.9, ls='--', zorder=1)
        ax.text(-0.55, r_, l_, fontsize=8, color=INK2, va='bottom', ha='left')
    ax.set_xticks(range(len(G))); ax.set_xticklabels(G, fontsize=11)
    ax.set_xlim(-0.6, len(G) - 0.4); ax.set_ylabel(ylabel, color=INK); style(ax)


# ---- figure 1: rig / Helios by group ----
fig, ax = plt.subplots(figsize=(12, 6.4))
allm = {d: np.mean([float(r['y']) for r in rows if r['date'] == d]) for d, *_ in DATES}


def note(g, date):
    s = S[f'{date} primary'][g]
    v = {'disagree': 'DISAGREES', 'ruled out above 10%': 'ruled out\nabove 10%', 'undecided': 'undecided'}[s['verdict']]
    return f"{int(date[8:])} Nov\n{s['d']:+.1f}%\n{v}"


panel(ax, 'y', np.exp, 'Rig area ÷ Helios area (rig: mean of the photos before and after the scan)',
      [], '', (note, 0.385))
for d, lab, col, mk in DATES:
    ax.axhline(math.exp(allm[d]), color=col, lw=1.0, ls=':', zorder=1, label=f'all 60 plants, {lab}: {math.exp(allm[d]):.3f}')
ax.set_ylim(0.26, 1.04)
ax.set_title('Experiment 18, 60 CC plants: rig (grow from leaf cores) ÷ Helios export (AREA_MM), by treatment group\n'
             'Text under each group: that group against the other five on that date, and the verdict', fontsize=10.5, color=INK, loc='left')
ax.legend(loc='upper left', fontsize=8.5, frameon=False, ncol=3)
fig.tight_layout()
for o in OUTS:
    fig.savefig(os.path.join(o, 'rig_helios_by_group.png'), dpi=150)
plt.close(fig)

# ---- figure 2: movement ----
fig, ax = plt.subplots(figsize=(12, 6.4))


def pct(v):
    return 100 * (np.exp(v) - 1)


def mnote(g, date):
    s = S['movement'][date][g]
    return f"{int(date[8:])} Nov\nbigger\nafter\n{s['up']} of {s['n']}"


panel(ax, 'm', pct, 'Rig area after the scan ÷ before, − 1 (%)   (+ = leaves look bigger after)',
      [(0, 'no change')], '', (mnote, -52))
ax.set_ylim(-75, 75)
ax.set_title('Leaf movement around the Helios scan: rig photo after ÷ rig photo before, per plant, by treatment group\n'
             'Groups do not differ (ANOVA p = %.2f on 6 Nov, %.2f on 12 Nov)' % (S['movement']['2026-11-06']['_anova'][1], S['movement']['2026-11-12']['_anova'][1]),
             fontsize=10.5, color=INK, loc='left')
ax.legend(loc='upper left', fontsize=8.5, frameon=False, ncol=3)
fig.tight_layout()
for o in OUTS:
    fig.savefig(os.path.join(o, 'rig_helios_movement.png'), dpi=150)
plt.close(fig)
print('saved to', OUTS)
