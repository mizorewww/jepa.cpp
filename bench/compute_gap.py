"""Reject impossible dense FP32 bounds using independent product throughput."""

import argparse
import json
import math
import statistics
from pathlib import Path

from report import audit


def products(record):
    if record["device"] != "Apple M3 Max":
        raise ValueError("expected M3 Max product evidence")
    rates = {"cpu-4": [], "metal": []}
    for run in record["series"]:
        samples = run["samples_ms"]
        if len(samples) != 120 or not all(math.isfinite(x) and x > 0 for x in samples):
            raise ValueError("invalid product timing samples")
        n = run["n"]
        if n != 1024 or not math.isfinite(run["max_abs"]) or run["max_abs"] < 0:
            raise ValueError("invalid product summary")
        median = statistics.median(samples)
        rate = n * n * (2 * n - 1) / (median * 1e6)
        if not math.isclose(median, run["median_ms"], abs_tol=1e-8) or not math.isclose(
            rate, run["observed_gflops"], rel_tol=1e-7
        ):
            raise ValueError("product rate disagrees with samples")
        rates[run["target"]].append(rate)
    if not all(rates.values()):
        raise ValueError("missing CPU or Metal product measurements")
    return {target: max(values) for target, values in rates.items()}


def limits(product_record, score_record):
    rates = products(product_record)

    # Python versions differ in whether platform.platform() includes Mach-O.
    def configuration(record):
        return (
            record["revision"],
            record["compiler"],
            record["platform"].removesuffix("-Mach-O"),
        )

    if configuration(product_record) != configuration(score_record):
        raise ValueError("product and score configurations differ")
    target = score_record["target"]
    kind, pairs = {"m3-max-cpu": ("cpu-4", 10), "m3-max-metal": ("metal", 12)}[target]
    # Independent count for the frozen 64-candidate full-history predictor.
    actions = 10 * (2 * 64 + 64 * 64 + 2 * 64 * 384)
    blocks = 6 * 64 * 768 + 4 * 256 * 64 + 5 * 2 * 64 * 2048
    work = 2 * 64 * (actions + 8 * (blocks + 2 * pairs * 256))
    runs = audit(score_record)
    if any(r["mode"] not in {"specialized", "persistent"} for r in runs):
        raise ValueError("expected only native fixed-shape scores")
    upper_ms = work / (1e6 * rates[kind])
    return 1.5 * upper_ms, [r["median_ms"] / upper_ms for r in runs]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", type=Path)
    parser.add_argument("scores", type=Path, nargs="+")
    args = parser.parse_args()
    evidence = json.loads(args.products.read_text())
    for path in args.scores:
        record = json.loads(path.read_text())
        threshold, ratios = limits(evidence, record)
        print(record["target"], f"necessary_ms<={threshold:.6f}")
        for i, ratio in enumerate(ratios, 1):
            verdict = "excluded" if ratio > 1.5 else "inconclusive"
            print(f"series={i} minimum_ratio={ratio:.6f} within_1.5x={verdict}")


if __name__ == "__main__":
    main()
