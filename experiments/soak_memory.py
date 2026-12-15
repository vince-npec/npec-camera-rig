"""Summarize process RSS at comparable positions within each rehearsal minute.

Example: python experiments/soak_memory.py ../replay.json. This reads JSON only.
The samples are from ps, not heap snapshots. They cannot rule out memory leaks.
"""
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys


def describe(samples):
    if not samples:
        return None
    return {"n": len(samples), "min": min(samples), "median": round(statistics.median(samples), 2),
            "max": max(samples)}


def analyze(path):
    report = json.loads(path.read_text())
    if report["phase"] != "complete" or report["slots"] != report["minutes"]:
        raise ValueError(f"{path.name} needs a complete one-minute schedule.")
    start = datetime.fromisoformat(report["schedule_since"])
    rows = [((datetime.fromisoformat(r["utc"]) - start).total_seconds(), r["rss_mib"])
            for r in report["samples"]]
    result = []
    for minute in range(0, report["minutes"], 5):
        end = min(minute + 5, report["minutes"])
        bucket = [(t, rss) for t, rss in rows if 60 * minute <= t < 60 * end]
        # 40 to <55 s after a minute boundary, before the next note edit and
        # exposure. The first minute includes practice startup. Background work
        # can still be active. Exclude the partial minute following the last shot.
        result.append({"start_min": minute, "end_min": end, "all": describe([rss for _, rss in bucket]),
                       "late_cycle": describe([rss for t, rss in bucket if 40 <= t % 60 < 55])})
    return {"report": path.name, "source_sha256": report["source_sha256"],
            "unit": "MiB", "late_cycle_seconds": "[40, 55)", "windows": result}


if __name__ == "__main__":
    if not sys.argv[1:]:
        raise SystemExit("Pass at least one completed tools/soak.py JSON file.")
    print(json.dumps([analyze(Path(path)) for path in sys.argv[1:]], indent=2))
