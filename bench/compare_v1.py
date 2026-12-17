"""Compare paired 120-call processes using the median of run medians."""

import argparse
import json
import statistics
from pathlib import Path

from report import audit


def compare(base, candidate):
    old, new = audit(base), audit(candidate)
    if base["revision"] != "4904593" or base["instrumentation"] != "bench/stage_v1.py":
        raise ValueError("expected the instrumented v1.0.0 baseline")
    for field in (
        "target",
        "compiler",
        "platform",
        "harness_sha256",
        "harness_revision",
    ):
        if base[field] != candidate[field]:
            raise ValueError(f"mismatched {field}")
    for field in ("driver", "affinity"):
        if base.get(field) != candidate.get(field):
            raise ValueError(f"mismatched {field}")

    def flags(record):
        return {
            key: value
            for key, value in record["build"].items()
            if key.startswith(
                (
                    "GGML_",
                    "CMAKE_C_FLAGS",
                    "CMAKE_CXX_FLAGS",
                    "CMAKE_CUDA_FLAGS",
                    "CMAKE_HIP_FLAGS",
                )
            )
            or key.endswith("_ARCHITECTURES")
            or key in {"CMAKE_BUILD_TYPE", "JEPA_AVX512"}
        }

    if flags(base) != flags(candidate):
        raise ValueError("different platform build flags")
    rows = sorted(
        [(r["order"], "v1") for r in old] + [(r["order"], r["mode"]) for r in new]
    )
    sequence = ["v1", "auto", "specialized", "specialized", "auto", "v1"]
    reverse = ["specialized", "auto", "v1", "v1", "auto", "specialized"]
    if (
        len(old) != 4
        or any(r["mode"] != "auto" for r in old)
        or len({i for i, _ in rows}) != 12
        or [mode for _, mode in rows] != sequence + reverse
    ):
        raise ValueError("expected two complete counterbalanced sessions")
    return tuple(
        statistics.median(r["median_ms"] for r in records if r["mode"] == mode)
        for records, mode in ((old, "auto"), (new, "auto"), (new, "specialized"))
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    base = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    old, default, specialized = compare(base, candidate)
    print(
        base["target"],
        f"v1_ms={old:.6f} auto_ms={default:.6f} specialized_ms={specialized:.6f}",
        f"auto_speedup={old / default:.3f} specialized_speedup={old / specialized:.3f}",
    )


if __name__ == "__main__":
    main()
