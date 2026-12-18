"""Plan 3 (#663): diagnostics NOT in the design and NOT frozen, at sample level only (no outline is
scored): why the specified fit calls the ground plant. (a) movement pairs and table only, no growth
labels; (b) growth cells with fewer than 100 samples (per photo) dropped from the plant class.
Writes runs/plans13/plan3/diag_alt.json. Run with PYTHONPATH=<worktree>/src."""
import json

import numpy as np

import assemble as A
import fit_p3 as P
import frames as F


def frac(d, w, c):
    f = d["rgb"].astype(np.float64) + 1e-6
    s = f / f.sum(1, keepdims=True)
    p = s @ w > c
    return {str(x): round(float(p[d["src"] == x].mean()), 3) for x in np.unique(d["src"])}


def fit_on(d, ntimes, rng):
    cls, rgb, photo, cell = P.cap(rng, d["cls"], d["rgb"], d["photo"], d["cell"])
    r = P.fit(rgb, cls, photo, cell, ntimes)
    return r["weights"], r["cutoff"]


def main():
    rng = np.random.default_rng(663)
    d, n, _ = A.exp18()
    out = {}
    sel = np.isin(d["src"], ["move_peak", "move_low", "table"])
    dm = {k: v[sel] for k, v in d.items()}
    w, c = fit_on(dm, n, rng)
    out["(a) exp18 movement + table, no growth"] = dict(weights=w.round(2).tolist(), cutoff=round(float(c), 3), plant_fraction_by_source=frac(d, w, c))
    # (b) cells with < 100 samples per photo dropped from plant
    key = np.array([f"{p}|{c}" for p, c in zip(d["photo"], d["cell"])])
    uk, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    small = (d["cls"] == 1) & (d["cell"] >= 0) & (cnt[inv] < 100)
    db = {k: v[~small] for k, v in d.items()}
    w, c = fit_on(db, n, rng)
    out["(b) exp18 growth/movement cells < 100 samples dropped"] = dict(weights=w.round(2).tolist(), cutoff=round(float(c), 3),
                                                                         dropped=int(small.sum()), plant_fraction_by_source=frac(d, w, c))
    (F.RUN / "diag_alt.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
