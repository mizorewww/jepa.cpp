"""Reject impossible dense FP32 bounds using independent product throughput."""

import argparse
import json
import math
import re
import statistics
from pathlib import Path

from report import audit


def products(record):
    kinds = {
        "Apple M3 Max": ("cpu-4", "metal"),
        "NVIDIA GeForce RTX 4090 Laptop GPU": ("cuda",),
        "AMD Ryzen Z1 Extreme": ("hip",),
    }.get(record["device"])
    if not kinds:
        raise ValueError("unrecognized product device")
    rates = {k: [] for k in kinds}
    seen = set()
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
        name = run["target"]
        kind = name.removesuffix("-packed").removesuffix("-tiled").removesuffix("-wide")
        if kind not in rates:
            raise ValueError("wrong product backend")
        rates[kind].append(rate)
        seen.add(name)
    required = set(kinds)
    for k in ("cuda", "hip"):
        if k in rates:
            required.update((k + "-packed", k + "-tiled"))
            # Retain the three original probes in every archive. A later
            # throughput probe may tighten the ceiling on the compute floor.
            if k + "-wide" in seen:
                required.add(k + "-wide")
    if seen != required:
        raise ValueError("missing or unexpected product measurements")
    return {target: max(values) for target, values in rates.items()}


def limits(product_record, score_record, *, additional=()):
    rates = products(product_record)
    # Keep the primary probe matched to the score revision. An unchanged
    # product executable can supply a stronger throughput witness across runs.
    for extra in additional:
        fields = ("device", "compiler", "platform", "driver", "executable_sha256")
        digest = product_record.get("executable_sha256")
        if (
            not isinstance(digest, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest)
            or any(extra.get(field) != product_record.get(field) for field in fields)
        ):
            raise ValueError("additional product requires identical probe and hardware")
        for backend, rate in products(extra).items():
            rates[backend] = max(rates[backend], rate)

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
    kind = {
        "m3-max-cpu": "cpu-4",
        "m3-max-metal": "metal",
        "4090-laptop": "cuda",
        "z1-extreme": "hip",
    }[target]
    if kind not in rates or product_record.get("driver") != score_record.get("driver"):
        raise ValueError("product and score hardware differ")
    work, runs = score_work(score_record)
    upper_ms = work / (1e6 * rates[kind])
    return 1.5 * upper_ms, [r["median_ms"] / upper_ms for r in runs]


def zen4_work(action_macs):
    # Each worker projects 64 plan actions and two history actions. Per
    # candidate and step, both layers together use 3 Q, 12 K/V, 4 output
    # and 5 MLP rows. There are five causal pairs then three.
    output = 256 * 64
    mlp = 2 * 64 * 2048
    step = 15 * 64 * 256 + 4 * output + 5 * mlp + 2 * 8 * 256
    # Share three prefix outputs and MLPs, twelve K/V projections,
    # one middle query and its two pairs within each worker.
    saved = 3 * (output + mlp) + 13 * 64 * 256 + 2 * 2 * 256
    return 2 * (8 * 66 * action_macs + 64 * 8 * step - (64 - 8) * saved)


def score_work(score_record):
    # Independent count for the frozen 64-candidate full-history predictor.
    action_macs = 2 * 64 + 64 * 64 + 2 * 64 * 384
    runs = audit(score_record)
    if any(r["mode"] not in {"specialized", "persistent"} for r in runs):
        raise ValueError("expected only native fixed-shape scores")
    target = score_record["target"]
    if target == "zen4-cpu":
        if any(
            run.get("avx512_kv_rows") != [10, 17]
            or run.get("avx512_first_queries") != [9, 16]
            or run.get("avx512_prefix_rows") != [[10, 10, 10], [17, 17, 17]]
            for run in runs
        ):
            raise ValueError("expected compact Zen 4 attention")
        return zen4_work(action_macs), runs
    # Earlier Accelerate builds evaluated five causal pairs in both blocks.
    pairs = 10 if target == "m3-max-cpu" else 12
    counts = {r.get("apple_attention_pairs", pairs) for r in runs}
    if len(counts) != 1:
        raise ValueError("mixed attention schedules require separate bounds")
    pairs = counts.pop()
    # Older specialized and persistent Metal scores project all six Q rows.
    field = {"4090-laptop": "cuda_qkv_queries", "z1-extreme": "hip_qkv_queries"}.get(
        target, "metal_qkv_queries"
    )
    queries = {r.get(field, 6) for r in runs}
    if len(queries) != 1:
        raise ValueError("mixed projection schedules require separate bounds")
    projected = queries.pop()
    if projected in (3, 4):
        # Older three-query paths copied V0 but included a masked third key.
        # Older split Metal evaluated all three keys even for the first query.
        pair_field = "metal_attention_pairs" if target == "m3-max-metal" else "gpu_attention_pairs"
        counts = {r.get(pair_field, 9 if projected == 3 else 12) for r in runs}
        if len(counts) != 1:
            raise ValueError("mixed GPU attention schedules require separate bounds")
        pairs = counts.pop()
    qkv = (projected + 2 * 6) * 64 * 256
    blocks = qkv + 4 * 256 * 64 + 5 * 2 * 64 * 2048
    # Four Apple workers each encode two past actions and 16 full plans.
    # CUDA, HIP and Metal share one tile across all candidates. Ignore padded lanes.
    action_rows = {
        (r.get("metal_action_rows") or r.get("gpu_action_rows") or [4 * r.get("apple_action_rows", 160)])[0]
        for r in runs
    }
    if len(action_rows) != 1:
        raise ValueError("mixed action schedules require separate bounds")
    work = 2 * (action_rows.pop() * action_macs + 64 * 8 * (blocks + 2 * pairs * 256))
    prefix = {"apple_prefix_rows" in r for r in runs}
    if len(prefix) != 1:
        raise ValueError("mixed prefix schedules require separate bounds")
    if prefix.pop():
        # Each worker saves 15 copies of two rows, then 15 copies of one.
        # Exclude SIMD padding from useful projection and MLP work.
        work -= 4 * 15 * (2 + 1) * 2 * (256 * 64 + 2 * 64 * 2048)
    qkv_rows = {tuple(r.get("apple_qkv_rows", (48, 48))) for r in runs}
    if len(qkv_rows) != 1:
        raise ValueError("mixed Apple QKV schedules require separate bounds")
    first, second = qkv_rows.pop()
    if (first, second) != (48, 48):
        # Two projections and two causal pairs for each duplicate middle query.
        work -= 4 * (96 - first - second) * 2 * 2 * 64 * 768
        work -= 4 * 15 * 2 * 4 * 256
    queries = {tuple(r.get("apple_last_queries", ())) for r in runs}
    if len(queries) != 1:
        raise ValueError("mixed Apple final query schedules require separate bounds")
    last = queries.pop()
    if last:
        # The final block still projects K/V on every compact input row.
        work -= 4 * (first + second + 6 * 48 - sum(last)) * 2 * 64 * 256
    compact = {"metal_mlp_rows" in r or "gpu_mlp_rows" in r for r in runs}
    if len(compact) != 1:
        raise ValueError("mixed GPU MLP schedules require separate bounds")
    if compact.pop():
        # One shared row per history action, excluding all tile padding.
        work -= 3 * 63 * 2 * (2 * 64 * 2048)
    return work, runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("products", type=Path)
    parser.add_argument("scores", type=Path, nargs="+")
    parser.add_argument(
        "--also-product", action="append", type=Path, default=[],
        help="Include another run of the identical probe on the same hardware (repeatable)",
    )
    args = parser.parse_args()
    evidence = json.loads(args.products.read_text())
    additional = [json.loads(path.read_text()) for path in args.also_product]
    for path in args.scores:
        record = json.loads(path.read_text())
        threshold, ratios = limits(evidence, record, additional=additional)
        print(record["target"], f"necessary_ms<={threshold:.6f}")
        for i, ratio in enumerate(ratios, 1):
            verdict = "excluded" if ratio > 1.5 else "inconclusive"
            print(f"series={i} minimum_ratio={ratio:.6f} within_1.5x={verdict}")


if __name__ == "__main__":
    main()
