"""Plan 3 (#663): fit p3, p3_rgb and p3_table for the keys exp5 and exp18 (and the variants
exp18 without movement pairs, exp18 weeks A and B), write models and the weights/label-count tables
to runs/plans13/plan3/. Run with PYTHONPATH=<worktree>/src."""
import json

import numpy as np

import assemble as A
import fit_p3 as P
import frames as F

REF = {"Helios (log 35.4: 4G - 3B - R > 0.1)": ([-1.0, 4.0, -3.0], 0.1),
       "log 35.11 rig fit (-0.76 R + 4.00 G - 3.24 B > -0.255)": ([-0.76, 4.0, -3.24], -0.255)}


def run(name, data, ntimes, rng):
    cls, rgb, photo, cell, src = P.cap(rng, data["cls"], data["rgb"], data["photo"], data["cell"], data["src"])
    res = P.fit(rgb, cls, photo, cell, ntimes)
    res["n"] = {int(c): int((cls == c).sum()) for c in (0, 1)}
    res["n_by_src"] = {str(s): int((src == s).sum()) for s in np.unique(src)}
    res["name"] = name
    res["sens"] = P.fit(rgb, cls, photo, cell, ntimes, l2=1e-1)["weights"]
    return res


def main():
    rng = np.random.default_rng(P.SEED)
    out = {}
    d18, n18, i18 = A.exp18()
    d5, n5, i5 = A.exp5()
    jobs = {"exp18": (d18, n18), "exp5": (d5, n5)}
    d, n, _ = A.exp18(movement=False); jobs["exp18_nomove"] = (d, n)
    d, n, _ = A.exp18(weeks=("A",)); jobs["exp18_weekA"] = (d, n)
    d, n, _ = A.exp18(weeks=("B",)); jobs["exp18_weekB"] = (d, n)
    table = {}
    for k, (d, n) in jobs.items():
        r = run(k, d, n, rng)
        meta = dict(commit=P.commit(), key=k, n=r["n"], n_by_src=r["n_by_src"], seed=P.SEED, l2=P.L2,
                    dropped=(i18 if k.startswith("exp18") else i5))
        P.save_model(k, r, meta)
        table[k] = dict(weights=[round(float(x), 3) for x in r["weights"]], cutoff=round(float(r["cutoff"]), 4),
                        n=r["n"], n_by_src=r["n_by_src"], b_rgb=[round(float(x), 3) for x in r["b_rgb"]],
                        weights_l2_0p1=[round(float(x), 3) for x in r["sens"]], counts=A.counts(d))
        print(k, table[k]["weights"], table[k]["cutoff"], r["n"], flush=True)
    table["angle_weekA_weekB_deg"] = P.angle_deg(np.array(table["exp18_weekA"]["weights"]), np.array(table["exp18_weekB"]["weights"]))
    table["angle_exp5_exp18_deg"] = P.angle_deg(np.array(table["exp5"]["weights"]), np.array(table["exp18"]["weights"]))
    table["refs"] = {k: dict(weights=[round(x * 8 / sum(abs(v) for v in w), 3) for x in w], cutoff=round(c * 8 / sum(abs(v) for v in w), 4))
                     for k, (w, c) in REF.items()}
    (F.RUN / "fit_weights.json").write_text(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
