"""Check all published timing archives and reject inconsistent reports."""

import json
import sys
from copy import deepcopy
from pathlib import Path

bench = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(bench))
from report import PROFILE, audit


def check_rejection(record, **changes):
    modified = deepcopy(record)
    modified.update(changes)
    try:
        audit(modified)
    except ValueError:
        return
    raise AssertionError(f"accepted invalid {list(changes)}")


seen = set()
for path in sorted((bench / "results").glob("*.json")):
    data = json.loads(path.read_text())
    if not any(path.name.startswith(k + "-") for k in PROFILE["targets"]):
        continue
    seen.add(data["target"])
    for run in audit(data):
        record = {k: v for k, v in data.items() if k != "series"} | run
        audit(record)
        check_rejection(record, samples_ms=run["samples_ms"][1:])
        check_rejection(record, p95_ms=run["p95_ms"] + 0.01)
        check_rejection(record, median_ms=float("nan"))
        check_rejection(record, met_latency_target=not run["met_latency_target"])
        check_rejection(record, trace=["jepa: executor=unknown"])
        check_rejection(record, best=8)
        check_rejection(record, model_sha256="0" * 64)
    print("checked", path.name)
if seen != set(PROFILE["targets"]):
    raise AssertionError("missing device measurements")
