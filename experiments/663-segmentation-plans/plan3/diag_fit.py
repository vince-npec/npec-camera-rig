"""Plan 3 (#663): how each fitted rule classifies its own training samples, per source (the fraction
called plant). A training-sample check, not a score. Writes runs/plans13/plan3/fit_sample_check.json."""
import json

import numpy as np

import assemble as A
import frames as F


def classify(rgb, m, variant):
    if variant == "p3":
        f = rgb.astype(np.float64) + 1e-6
        s = f / f.sum(1, keepdims=True)
        return s @ m["weights"] > float(m["cutoff"])
    if variant == "p3_rgb":
        x = rgb.astype(np.float64) / 255.0
        return m["b_rgb"][0] + x @ m["b_rgb"][1:] > 0
    q = (rgb >> 3).astype(np.int32)
    return m["table"][q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]] > 0


def main():
    out = {}
    for key in ("exp5", "exp18", "exp18_nomove"):
        d = (A.exp5()[0] if key == "exp5" else A.exp18(movement=(key == "exp18"))[0])
        m = np.load(F.RUN / "models" / f"p3_{key}.npz")
        rng = np.random.default_rng(663)
        idx = rng.choice(len(d["cls"]), size=min(len(d["cls"]), 1_000_000), replace=False)
        rgb, src = d["rgb"][idx], d["src"][idx]
        out[key] = {}
        for v in ("p3", "p3_rgb", "p3_table"):
            p = classify(rgb, m, v)
            out[key][v] = {str(s): round(float(p[src == s].mean()), 3) for s in np.unique(src)}
    (F.RUN / "fit_sample_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
