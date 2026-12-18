"""Metrology log 65.12 (copy of 65.8's compare_masks.py; output and 65.6.4 paths changed only): the same-work check. The Pi's masks (results/<method>_j4.json and _j2.json) against
media-server's (reference/<method>_j16.json, time_pi.py run there in 65.6's environment): mask sha256 and
cell-rule pixels per tray for each photo, and each total mask_px against 65.6.4's compare/timing/<method>.json.
Where a hash differs and both packed masks were saved (4-job runs), the differing pixels are counted.

    python -B compare_masks.py PI_OUT REFERENCE      writes results/masks_check.json and prints a summary
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIMING65 = Path("/home/txoof/temp.nobackup/wt/npec-665-d6-hybrid-repro/experiments/d6-hybrid-repro/compare/timing")   # 65.6.4's saved mask_px (read only)


def main(pi_out, ref):
    pi_out, ref = Path(pi_out), Path(ref)
    out = {}
    for m in ("grow", "forest"):
        r = json.loads((ref / f"{m}_j16.json").read_text())
        old = {row["capture_id"]: row for row in json.loads((TIMING65 / f"{m}.json").read_text())["rows"]}
        refrows = {row["capture_id"]: row for row in r["rows"]}
        for j in (4, 2):
            p = json.loads((pi_out / f"{m}_j{j}.json").read_text())
            rows = []
            for row in p["rows"]:
                cid = row["capture_id"]
                rr = refrows[cid]
                d = dict(capture_id=cid, hash_equal=row["mask_sha256"] == rr["mask_sha256"],
                         tray_px_equal=row["tray_cell_px"] == rr["tray_cell_px"],
                         mask_px_pi=row["mask_px"], mask_px_ref=rr["mask_px"], mask_px_65_6=old[cid]["mask_px"],
                         mask_px_equal_65_6=row["mask_px"] == old[cid]["mask_px"])
                if not d["hash_equal"]:
                    a, b = pi_out / "masks" / f"{m}_{cid}.npy", ref / "masks" / f"{m}_{cid}.npy"
                    if a.exists() and b.exists():
                        d["differing_px"] = int(np.unpackbits(np.load(a) ^ np.load(b)).sum())
                    d["tray_px_diff"] = {t: row["tray_cell_px"][t] - rr["tray_cell_px"].get(t, 0)
                                         for t in row["tray_cell_px"] if row["tray_cell_px"][t] != rr["tray_cell_px"].get(t)}
                rows.append(d)
            out[f"{m}_j{j}"] = dict(all_identical=all(x["hash_equal"] and x["tray_px_equal"] and x["mask_px_equal_65_6"]
                                                      for x in rows), rows=rows)
            print(m, j, "identical" if out[f"{m}_j{j}"]["all_identical"] else "DIFFERENT",
                  [(x["capture_id"], x["hash_equal"], x["tray_px_equal"], x["mask_px_equal_65_6"]) for x in rows])
    pass
    (HERE / "masks_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])
