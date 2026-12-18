"""The D6 study's scorer, rewritten from a reading of its `evaluate.py` (metrology log 65, #665).

The study's downloaded code is never run. This module reads only its data files:
`primary.npz` (209 pots: window corner `xy0`, per-pixel weights `area_mm2`, `mask_bits`),
`0935/comparison.csv` (the phone colour proxy `reference`, `primary`, `trace_group`, `tray`)
and `0935/native.csv` (the blind-trace pixel counts, used as a roster check).

A mask is scored by cutting each pot's 384 x 384 window at `xy0` and summing the weights of its
plant pixels: areas in the study's mm2.

    from score import Study
    s = Study()
    s.score(s.chips_from_full(full_mask))      # or s.score(chips), or s.score_areas(areas)
"""
import csv
import os
from pathlib import Path

import numpy as np

EVIDENCE = Path(os.environ.get("D6_EVIDENCE", "/home/txoof/temp.nobackup/d6-hybrid-repro/report/Evidence"))
WIN = 384
BITS = {"fixed": 1, "aaron": 2, "sam21": 4, "sam3": 8, "hybrid": 16, "trace": 32}

# The study's published figures (index.html, evidence.html; metrology log 65).
STUDY = {
    "aaron": dict(colour_mae=53.76, trace_mae=26.69, trace_iou=0.849),
    "sam3": dict(colour_mae=30.00, trace_mae=16.24, trace_iou=0.898),
    "hybrid": dict(colour_mae=32.32, trace_mae=9.26, trace_iou=0.900),
}


def _rows(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Study:
    def __init__(self, evidence=EVIDENCE):
        self.evidence = Path(evidence)
        with np.load(self.evidence / "primary.npz", allow_pickle=False) as d:
            self.names = [str(n) for n in d["name"]]
            self.xy = d["xy0"].astype(int)
            self.bits = d["mask_bits"]
            self.area = d["area_mm2"].astype(np.float64)
        rows = {r["name"]: r for r in _rows(self.evidence / "0935" / "comparison.csv")}
        sq = [rows[n] for n in self.names]
        self.rows = sq
        self.valid = self.area > 0
        self.primary = np.array([r["primary"] == "True" for r in sq])
        self.fixed = self.primary & np.array([r["trace_group"] in ("pair", "outer") for r in sq])
        self.challenge = self.primary & np.array([r["trace_group"] == "challenge" for r in sq])
        self.tray = np.array([int(r["tray"]) for r in sq])
        self.colour = np.array([float(r["reference"]) for r in sq])
        self.trace = (self.bits & BITS["trace"]) > 0
        self.trace_area = self.areas(self.trace)
        native = {r["name"]: r for r in _rows(self.evidence / "0935" / "native.csv") if r["delta"] == "0"}
        assert len(self.names) == len(set(self.names)) == 209 and self.primary.sum() == 193
        assert self.fixed.sum() == 41 and self.challenge.sum() == 12 and len(native) == 53
        assert self.area.shape == self.bits.shape == (209, WIN, WIN)
        for i, n in enumerate(self.names):
            assert (self.fixed[i] or self.challenge[i]) == (n in native)
            if n in native:
                assert int((self.trace[i] & self.valid[i]).sum()) == int(native[n]["expected_px"]), n
        assert np.all(np.abs(self.area[self.primary].sum((1, 2)) - 3600) < 8)

    def study_mask(self, label):
        return (self.bits & BITS[label]) > 0

    def chips_from_full(self, full):
        """The 209 windows of a whole-frame (6944 x 9152) boolean mask."""
        assert full.shape == (6944, 9152)
        return np.stack([full[y:y + WIN, x:x + WIN] for x, y in self.xy]).astype(bool)

    def areas(self, chips):
        return np.sum(self.area * chips, axis=(1, 2), dtype=np.float64)

    def _err(self, pred, ref, sel):
        e = pred[sel] - ref[sel]
        return dict(n=int(sel.sum()), mae=float(np.abs(e).mean()), bias=float(e.mean()),
                    medae=float(np.median(np.abs(e))), p90=float(np.percentile(np.abs(e), 90)))

    def score_areas(self, pred):
        """Area-only scores (no IoU): colour proxy over 193, traces over 41 and 12."""
        return dict(colour=self._err(pred, self.colour, self.primary),
                    trace41=self._err(pred, self.trace_area, self.fixed),
                    trace12=self._err(pred, self.trace_area, self.challenge))

    def iou(self, chips, sel):
        a = chips[sel] & self.valid[sel]
        t = self.trace[sel] & self.valid[sel]
        inter = (a & t).sum((1, 2))
        union = (a | t).sum((1, 2))
        return dict(pooled_iou=float(inter.sum() / union.sum()),
                    mean_nonempty_iou=float(np.mean(inter[union > 0] / union[union > 0])),
                    per_pot=[(int(i), int(u)) for i, u in zip(inter, union)])

    def score(self, chips):
        pred = self.areas(chips)
        out = self.score_areas(pred)
        for key, sel in (("trace41", self.fixed), ("trace12", self.challenge)):
            out[key].update({k: v for k, v in self.iou(chips, sel).items() if k != "per_pot"})
        out["areas"] = pred
        return out


def agreement(ours, theirs, valid=None):
    """Per-window agreement of two chip stacks (209 x 384 x 384): IoU, pixels only in ours, only in
    theirs; restricted to `valid` (the study's square) when given."""
    if valid is not None:
        ours, theirs = ours & valid, theirs & valid
    inter = (ours & theirs).sum((1, 2))
    union = (ours | theirs).sum((1, 2))
    iou = np.where(union > 0, inter / np.maximum(union, 1), 1.0)
    return dict(iou=iou, only_ours=(ours & ~theirs).sum((1, 2)), only_theirs=(theirs & ~ours).sum((1, 2)),
                ours=ours.sum((1, 2)), theirs=theirs.sum((1, 2)))
