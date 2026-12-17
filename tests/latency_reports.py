"""Check all published timing archives and reject inconsistent reports."""

import json
import sys
from copy import deepcopy
from pathlib import Path

bench = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(bench))
from compare_v1 import compare
from compute_gap import limits
from report import PROFILE, audit, check_challenge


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
        trace = ["jepa: executor=persistent batch=64 history=3 graph_steps=8"]
        if record["target"] == "m3-max-metal":
            audit(record | {"mode": "persistent", "trace": trace})
            check_rejection(record, mode="specialized", trace=trace)
        else:
            check_rejection(record, mode="persistent", trace=trace)
        check_rejection(record, best=8)
        check_rejection(record, model_sha256="0" * 64)
    print("checked", path.name)
if seen != set(PROFILE["targets"]):
    raise AssertionError("missing device measurements")

for path in sorted((bench / "results").glob("*-products-*.json")):
    product = json.loads(path.read_text())
    prefix, revision = path.name.split("-products-")
    targets = {
        "apple": ["m3-max-cpu", "m3-max-metal"],
        "cuda": ["4090-laptop"],
        "hip": ["z1-extreme"],
    }
    for kind in targets[prefix]:
        score_path = path.with_name(f"{kind}-{revision}")
        score = json.loads(score_path.read_text())
        limits(product, score)
        bad = deepcopy(product)
        bad["series"][0]["observed_gflops"] *= 2
        try:
            limits(bad, score)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid product rate accepted")
    print("checked", path.name)

paired = set()
for path in sorted((bench / "results").glob("*-4904593.json")):
    baseline = json.loads(path.read_text())
    candidate = json.loads(
        path.with_name(f"{baseline['target']}-fb1604b.json").read_text()
    )
    compare(baseline, candidate)
    paired.add(baseline["target"])
    for change in (
        {"harness_sha256": "0" * 64},
        {"series": candidate["series"][1:]},
        {"build": candidate["build"] | {"GGML_NATIVE": "mismatch"}},
        {"build": candidate["build"] | {"GGML_CUDA_GRAPHS": "mismatch"}},
        {"build": candidate["build"] | {"CMAKE_CUDA_ARCHITECTURES": "mismatch"}},
        {"build": candidate["build"] | {"CMAKE_HIP_FLAGS_RELEASE": "-ffast-math"}},
    ):
        try:
            compare(baseline, candidate | change)
        except ValueError:
            continue
        raise AssertionError(f"unmatched v1 pair accepted for {path.name}")
    print("compared", path.name)
if paired != set(PROFILE["targets"]):
    raise AssertionError("missing paired v1 comparison")

challenge = [
    json.loads((bench / "results" / f"{target}-08890c9.json").read_text())
    for target in PROFILE["targets"]
]
check_challenge(challenge)
if not all(run["met_latency_target"] for data in challenge for run in data["series"]):
    raise AssertionError("archived challenge missed a median")
first, *others = challenge
for bad in (
    others,
    [first, *others, first],
    [first | {"revision": "other"}, *others],
    [first | {"libjepa_sha256": ""}, *others],
    [first | {"series": first["series"][:3]}, *others],
    [first | {"series": first["series"][:1] * 4}, *others],
):
    try:
        check_challenge(bad)
    except ValueError:
        continue
    raise AssertionError("invalid challenge accepted")
