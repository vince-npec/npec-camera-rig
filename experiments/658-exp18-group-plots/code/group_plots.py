"""Experiment 18, six CC soil groups: area over time from grown_area_mm2 (#658, task 2).

Reads rig.db READ ONLY. Writes the CSV of plotted series and three PNGs.
Run: python group_plots.py OUT_DIR
"""
import csv, os, sqlite3, sys
from datetime import datetime, timedelta, timezone
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DB = os.environ.get("RIG_DB", "/home/txoof/temp.nobackup/444-reprocess-app/rig.db")  # media-server copy
TREAT = os.path.join(HERE, "../../645-exp18-group-bias/data/treatment.csv")
RESULTS = os.path.join(HERE, "../results")
OUT = sys.argv[1]
GROUPS = ["+C", "-C", "Fl43", "Fl55", "Gld12", "Ze96"]
COL = dict(zip(GROUPS, ["#2a7bde", "#e8702a", "#00a884", "#e6a800", "#e377a8", "#0a8a0a"]))
LS = dict(zip(GROUPS, ["-", "--", ":", "-.", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]))
MK = dict(zip(GROUPS, ["o", "s", "^", "D", "v", "P"]))
D0 = datetime(2026, 10, 30, tzinfo=timezone.utc)
LAST = datetime(2026, 11, 23, 0, 0, 53, tzinfo=timezone.utc)  # capture 47526, last before handling
T1 = datetime(2026, 11, 16, 14, 29, tzinfo=timezone.utc)      # trays 1-3 removed 14:29-14:37


def day(iso):
    return (datetime.fromisoformat(iso) - D0).total_seconds() / 86400


# cell -> group (Nutrients=C, Bacteria=C, six soils)
cells = {}
for r in csv.DictReader(open(TREAT)):
    if r["Soil"] in GROUPS and r["Nutrients"] == "C" and r["Bacteria"] == "C":
        cells[(int(r["Tray_number"]), r["Position"])] = r["Soil"]

db = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
caps = {}
for cid, t, ex in db.execute(
        "select c.id, c.taken_at, e.name from capture c left join exclusion e on e.capture_id=c.id "
        "where c.experiment_id=18 and c.purpose='capture' and c.taken_at>=? and c.taken_at<?",
        # taken_at has microseconds: compare against the next whole second so capture 47526 is kept
        (D0.isoformat(), (LAST + timedelta(seconds=1)).isoformat())):
    if ex is None:  # same as the old plot: any named exclusion (lights off, light changing, visit) is left out
        caps[cid] = day(t)
print("photos kept", len(caps))

# (column, hour bin) -> per cell list
data = {"grown": {}, "fixed": {}}
for cid, tray, cell, g, f in db.execute(
        "select capture_id, tray_id, cell, grown_area_mm2, area_mm2 from cell_reading "
        "where holds='plant' and tray_id<=7 and capture_id in (select id from capture where experiment_id=18)"):
    if cid not in caps or (tray, cell) not in cells:
        continue
    d = caps[cid]
    if tray <= 3 and d >= day(T1.isoformat()):
        continue  # trays 1-3 are gone
    h = int(d * 24)
    for k, v in (("grown", g), ("fixed", f)):
        if v is not None:
            data[k].setdefault(((tray, cell), h), []).append(v)


def series(kind, trays=None):
    by = {}
    for ((tc, h), v) in data[kind].items():
        if trays and tc[0] not in trays:
            continue
        by.setdefault((cells[tc], h), []).append(float(np.mean(v)))
    out = {}
    for g in GROUPS:
        hs = sorted(h for (gg, h) in by if gg == g)
        out[g] = (np.array([(h + 0.5) / 24 for h in hs]),
                  np.array([np.mean(by[(g, h)]) for h in hs]),
                  np.array([np.std(by[(g, h)], ddof=1) if len(by[(g, h)]) > 1 else np.nan for h in hs]),
                  np.array([len(by[(g, h)]) for h in hs]))
    return out


S = {"grown_all": series("grown"), "fixed_all": series("fixed"), "grown_t47": series("grown", {4, 5, 6, 7}),
     "fixed_t47": series("fixed", {4, 5, 6, 7})}

os.makedirs(RESULTS, exist_ok=True)
with open(f"{RESULTS}/group_series.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["series", "group", "day_since_30Oct_utc", "time_utc", "mean_mm2", "std_mm2", "n_cells"])
    for name, s in S.items():
        for g in GROUPS:
            for d, m, sd, n in zip(*s[g]):
                t = datetime.fromtimestamp(D0.timestamp() + d * 86400, timezone.utc).strftime("%Y-%m-%d %H:%M")
                w.writerow([name, g, round(d, 4), t, round(m, 1), "" if np.isnan(sd) else round(sd, 1), int(n)])


def dd(s):
    return day(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).isoformat())


def marks(ax, label=True):
    ax.axvspan(dd("2026-11-06T08:10"), dd("2026-11-06T09:19"), color="#555", alpha=0.35, lw=0)
    ax.axvline(dd("2026-11-06T08:10"), color="#333", ls="--", lw=0.8)
    ax.axvspan(dd("2026-11-16T14:29"), dd("2026-11-16T14:37"), color="#555", alpha=0.35, lw=0)
    ax.axvline(dd("2026-11-16T14:29"), color="#333", ls="--", lw=0.8)
    ax.axvspan(dd("2026-11-23T00:00:53"), dd("2026-11-23T13:40"), color="#999", alpha=0.25, lw=0, hatch="//")
    if label:
        kw = dict(rotation=90, va="bottom", ha="right", fontsize=8, transform=ax.get_xaxis_transform())
        ax.text(dd("2026-11-06T08:10") - .05, .02, "Blue mats laid 6 Nov 08:10-09:19 UTC", **kw)
        ax.text(dd("2026-11-16T14:29") - .05, .02, "Trays 1-3 removed 16 Nov 14:29-14:37 UTC", **kw)
        ax.text(dd("2026-11-23T00:00:53") + .05, .02, "Trays 4-7 handled and harvested 23 Nov (lights off 00:40-08:00,\n"
                "handling from ~10:11, out by ~13:40 UTC). Readings after 00:00:53 not plotted", **{**kw, "ha": "left", "fontsize": 7.5})


def draw(ax, s, title, ylabel, mark=True, band=True, ymax=None, legend=True):
    for g in GROUPS:
        d, m, sd, n = s[g]
        if band:
            ok = ~np.isnan(sd)
            ax.fill_between(d[ok], np.clip(m - sd, 0, None)[ok], (m + sd)[ok], color=COL[g], alpha=0.07, lw=0)
        ax.plot(d, m, color=COL[g], ls=LS[g], lw=1.6, marker=MK[g], markevery=(MK_OFF[g], 48), ms=6,
                mfc="white", label=g)
    ax.set_yscale("function", functions=(lambda x: np.sqrt(np.clip(x, 0, None)), lambda x: x ** 2))
    ax.set_xlim(0, 24.7)
    ax.set_ylim(0, ymax)
    ax.set_yticks([0, 50, 100, 200, 400, 600, 800, 1000, 1200, 1400])
    ax.grid(axis="y", color="#ddd", lw=0.7)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel(ylabel)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if mark:
        marks(ax)
    if legend:
        ax.legend(title="Soil treatment (marker + line style + colour)", loc="upper left", ncol=2, fontsize=8,
                  title_fontsize=8, frameon=False, bbox_to_anchor=(0.0, 0.93))


MK_OFF = {g: i * 8 for i, g in enumerate(GROUPS)}
YL = "Cell plant area (mm$^2$, square-root scale)"
XL = "Day of experiment (day 0 = 30 Oct 2026 00:00 UTC; all times UTC)"

# figure 1: the two panels, grown
fig, (a, b) = plt.subplots(2, 1, figsize=(13, 12), sharex=True)
draw(a, S["grown_all"], "A. All 60 cells (n = 10 per group until 16 Nov, 5-6 after), grown_area_mm2. The step at 16 Nov is trays 1-3\n"
     "(28 of 60 cells) leaving, not growth. Mean of the cells still present.", YL, ymax=1500)
draw(b, S["grown_t47"], "B. Trays 4-7 only (32 cells, 5-6 per group), present throughout: no step at 16 Nov.\nThis is the panel to read for growth.", YL, mark=True, ymax=1500, legend=False)
b.set_xlabel(XL)
fig.suptitle("Experiment 18 'Potato Plants v001', six soil groups (Nutrients=C, Bacteria=C): grown_area_mm2, hourly cell means, "
             "mean $\\pm$ 1 std across cells.\nPhotos with an app exclusion (lights off, light changing, visit) left out, as in "
             "the old plot. The daily saw-tooth is leaf movement and is not smoothed.", fontsize=10, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/group_area_grown_two_panels.png", dpi=110)
plt.close(fig)

# figure 2: before / after, all cells, like the old plot
fig, (a, b) = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
draw(a, S["fixed_all"], "before: fixed green cutoff (cell_reading.area_mm2), all cells present\n(step at 16 Nov = trays 1-3 leaving)", YL, ymax=1500)
draw(b, S["grown_all"], "after: grown from leaf cores (cell_reading.grown_area_mm2), all cells present\n(step at 16 Nov = trays 1-3 leaving)", YL, ymax=1500, legend=False)
for ax in (a, b):
    ax.set_xlabel(XL)
fig.suptitle("Experiment 18, same cells, same photos, same exclusions; only the area column differs. "
             "Both steps at 16 Nov are the trays 1-3 leaving.", fontsize=11, x=0.01, ha="left")
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(f"{OUT}/group_area_before_after.png", dpi=100)
plt.close(fig)

# numbers for the report
def at(s, g, d0):
    d, m, sd, n = s[g]
    i = np.argmin(abs(d - d0))
    return m[i], n[i]
d_end = dd("2026-11-22T23:30")
print("mean of last hour before 23 Nov 00:00 UTC (day %.2f), all cells / trays 4-7" % d_end)
for k in S:
    print(k, {g: round(float(np.mean([at(S[k], g, d_end - x)[0] for x in (0, 1/24, 2/24)])))
              for g in GROUPS})
    print("  order", sorted(GROUPS, key=lambda g: -np.mean([at(S[k], g, d_end - x)[0] for x in (0, 1/24, 2/24)])))
for k in ("grown_all", "fixed_all"):
    print(k, "n cells per group before/after 16 Nov", {g: (at(S[k], g, dd("2026-11-16T12:00"))[1], at(S[k], g, dd("2026-11-17T12:00"))[1]) for g in GROUPS})
    print(k, "means 16 Nov 12:00 / 17 Nov 12:00", {g: (round(float(at(S[k], g, dd("2026-11-16T12:00"))[0])), round(float(at(S[k], g, dd("2026-11-17T12:00"))[0]))) for g in GROUPS})
for g in GROUPS:
    for k in ("grown_t47", "fixed_t47"):
        print(g, k, "t47 means 16 Nov 12:00 / 17 Nov 12:00", round(float(at(S[k], g, dd("2026-11-16T12:00"))[0])), round(float(at(S[k], g, dd("2026-11-17T12:00"))[0])), "n", at(S[k], g, dd("2026-11-17T12:00"))[1])
