"""Collect one backend or check all five devices at one scoring revision."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from compute_gap import limits, score_work
from gpu_pair import check_cuda_clients, cuda_client_option, nvidia
from latency import digest
from report import (
    PROFILE,
    audit,
    check_challenge,
    continuous_windows,
    instrumented,
    schedule,
)

TARGETS = {
    "cpu": ("zen4-cpu",),
    "cuda": ("4090-laptop",),
    "hip": ("z1-extreme",),
    "apple": ("m3-max-cpu", "m3-max-metal"),
}
FIELDS = (
    "profile",
    "revision",
    "target",
    "platform",
    "build",
    "executable_sha256",
    "libjepa_sha256",
    "model_sha256",
    "reference_sha256",
    "target_ms",
)


def collect(args):
    backend = args.backend
    clients = args.cuda_clients if backend == "cuda" else None
    check_cuda_clients(clients)
    build = args.build.resolve()
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0")
    if backend != "apple":
        env["LD_LIBRARY_PATH"] = os.pathsep.join(
            filter(None, [str(build), env.get("LD_LIBRARY_PATH")])
        )
    extra = {"compiler": args.compiler}
    if backend == "cpu" and sorted(os.sched_getaffinity(0)) != list(range(8)):
        raise ValueError("run the Zen 4 challenge on logical CPUs 0-7")
    if backend == "cuda":
        device, extra["driver"] = nvidia("name,driver_version")
    else:
        device = None
    if backend != "cpu":
        probe = build / (
            "jepa-apple-product" if backend == "apple" else "jepa-gpu-product"
        )
        probe_hash = digest(probe)
    products = []

    def product(*options):
        nonlocal device
        run = subprocess.run(
            [probe, *options], check=False, capture_output=True, text=True, env=env
        )
        if run.returncode:
            raise RuntimeError(run.stderr)
        check_cuda_clients(clients)
        (name,) = re.findall(r"^GPU (.+)$", run.stderr, re.MULTILINE)
        if device is not None and device != name:
            raise ValueError("product device changed")
        device = name
        products.extend(json.loads(line) for line in run.stdout.splitlines())

    records = {}

    def collect_target(target):
        command = [
            sys.executable,
            Path(__file__).with_name("latency.py"),
            target,
            build,
            args.model,
            args.reference,
            "--mode",
            "specialized",
            "--revision",
            args.revision,
        ]
        metadata = {}

        def score(continuous=False):
            cmd = command + (["--continuous"] if continuous else [])
            row = json.loads(subprocess.check_output(cmd, text=True, env=env))
            check_cuda_clients(clients)
            for key in FIELDS:
                if metadata.setdefault(key, row[key]) != row[key]:
                    raise ValueError(f"{target} changed {key}")
            print(
                target,
                row.get("calls_per_process", PROFILE["iterations"]),
                row["median_ms"],
                row["p95_ms"],
                flush=True,
            )
            if continuous:
                return row | extra
            return {k: v for k, v in row.items() if k not in metadata}

        first = score()
        header = metadata | extra
        records[target + "-initial"] = header | {"series": [first]}
        if backend == "cpu":
            records[target + "-warmup"] = header | {
                "series": [score() for _ in range(3)]
            }
        else:
            product()
        records[target] = header | {"series": [score() for _ in range(4)]}
        records[target + "-continuous"] = score(True)

    for target in TARGETS[backend]:
        collect_target(target)
    if backend != "cpu":
        if backend != "apple":
            for option in (
                "--packed",
                "--tiled",
                "--wide",
                "",
                "--packed",
                "--tiled",
                "--wide",
            ):
                product(*([option] if option else []))
        if digest(probe) != probe_hash:
            raise ValueError("product executable changed")
        records["products"] = dict(
            extra,
            platform=records[TARGETS[backend][0]]["platform"],
            revision=args.revision,
            device=device,
            executable_sha256=probe_hash,
            series=products,
        )
    check_backend(backend, records, args.revision)
    return records


def compute_screen(warm, long, product):
    """Check necessary inequalities only. Probe throughput cannot certify a pass."""
    target = warm["target"]
    # audit() accepts legacy schedules too. Require positive evidence for
    # the compact work counts before applying this challenge's thresholds.
    required = {
        "zen4-cpu": ("avx512_kv_rows", "avx512_first_queries"),
        "m3-max-cpu": ("apple_last_queries",),
        "m3-max-metal": ("metal_action_rows", "metal_mlp_rows", "metal_qkv_queries"),
        "4090-laptop": ("gpu_action_rows", "gpu_mlp_rows", "cuda_qkv_queries"),
        "z1-extreme": ("gpu_action_rows", "gpu_mlp_rows", "hip_qkv_queries"),
    }[target]
    if not all(key in long for key in required):
        raise ValueError(f"missing compute schedule for {target}")
    if target == "zen4-cpu":
        # Conditional eight-core peak from docs/results.md. No product probe.
        peak_gflops = 8 * 5.135 * 2 * 8 * 2
        ceiling = 1.5 * score_work(warm)[0] / (1e6 * peak_gflops)
        evidence = "conditional"
    else:
        ceiling, _ = limits(product, warm)
        evidence = "probe lower bound on ratio"
    return screen_medians(target, ceiling, evidence, warm["series"], long["median_ms"])


def screen_medians(target, ceiling, evidence, rows, continuous):
    misses = sum(row["median_ms"] > ceiling for row in rows)
    ratio = continuous / (ceiling / 1.5)
    failed = bool(misses or continuous > ceiling)
    print(
        target,
        f"1.5x screen {ceiling:.6f} ms, warm misses {misses}/4,",
        f"continuous {ratio:.6f}x ({evidence}),",
        "screen missed" if failed else "unconfirmed",
    )
    return failed


def check_backend(backend, records, revision, *, compute_misses=None):
    shared = {}
    seen = set()
    missed = []
    for target in TARGETS[backend]:
        warm = records[target]
        header = {k: v for k, v in warm.items() if k != "series"}
        if header["target"] != target or header["revision"] != revision:
            raise ValueError("incorrect challenge target or revision")
        for key in (
            "compiler",
            "platform",
            "build",
            "executable_sha256",
            "libjepa_sha256",
        ):
            if not header[key] or shared.setdefault(key, header[key]) != header[key]:
                raise ValueError(f"missing or changed {key}")
        if backend == "cuda" and not header.get("driver"):
            raise ValueError("missing CUDA driver")
        long = records[target + "-continuous"]
        windows = continuous_windows(long)
        expected = schedule(long)
        if any(long.get(k) != v for k, v in header.items()):
            raise ValueError("continuous build differs from short runs")
        phases = [("-initial", 1), ("", 4)]
        if backend == "cpu":
            phases.append(("-warmup", 3))
            if long["logical_cpus"] != list(range(8)):
                raise ValueError("unexpected Zen 4 affinity")
        if tuple(long["samples_ms"]) in seen:
            raise ValueError("duplicate continuous samples")
        seen.add(tuple(long["samples_ms"]))
        for suffix, count in phases:
            record = records[target + suffix]
            if {k: v for k, v in record.items() if k != "series"} != header:
                raise ValueError("inconsistent short-run configuration")
            rows = audit(record)
            if len(rows) != count:
                raise ValueError("unexpected number of processes")
            for row in rows:
                samples = tuple(row["samples_ms"])
                if (
                    row["max_abs"] > 1e-4
                    or instrumented(row)
                    or header.keys() & row.keys()
                ):
                    raise ValueError(
                        "invalid score, instrumentation or shadowed metadata"
                    )
                if (
                    samples in seen
                    or schedule(row) != expected
                    or row["mode"] != "specialized"
                ):
                    raise ValueError("reused samples or changed dispatch")
                seen.add(samples)
        if backend != "cpu":
            product = records["products"]
            kinds = [r["target"] for r in product["series"]]
            order = (
                ["cpu-4", "metal"]
                if backend == "apple"
                else [backend + suffix for suffix in ("", "-packed", "-tiled", "-wide")]
            )
            if not re.fullmatch("[0-9a-f]{64}", product["executable_sha256"]):
                raise ValueError("invalid product digest")
            if len({tuple(row["samples_ms"]) for row in product["series"]}) != len(
                kinds
            ):
                raise ValueError("repeated product samples")
            if kinds != order * 2:
                raise ValueError("unexpected product order")
        failed = compute_screen(warm, long, records.get("products"))
        if failed and compute_misses is not None:
            compute_misses.append(target)
        passes = sum(row["met_latency_target"] for row in warm["series"])
        if passes != 4 or not long["met_latency_target"]:
            missed.append(target)
        count = sum(t <= header["target_ms"] for t in windows)
        print(
            target,
            f"warm {passes}/4, continuous {long['median_ms']:.6f} ms, windows {count}/{len(windows)}",
        )
    return missed


def check_all(root, revision, *, compute_misses=None):
    warm, initial, missed = [], [], []
    for backend, targets in TARGETS.items():
        records = {
            p.stem: json.loads(p.read_text()) for p in (root / backend).glob("*.json")
        }
        missed.extend(
            check_backend(backend, records, revision, compute_misses=compute_misses)
        )
        for target in targets:
            warm.append(records[target])
            initial.append(records[target + "-initial"])
    check_challenge(warm, initial)
    return missed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("revision")
    commands = parser.add_subparsers(dest="backend", required=True)
    check = commands.add_parser("check", help="audit all backend directories")
    check.add_argument(
        "--require-latency",
        action="store_true",
        help="require all four warm medians and the continuous median per target",
    )
    check.add_argument(
        "--require-compute-screen",
        action="store_true",
        help="reject medians above 1.5x screening limits (cannot certify attainment)",
    )
    for backend in TARGETS:
        sub = commands.add_parser(backend)
        if backend == "cuda":
            cuda_client_option(sub)
        for arg in ("build", "model", "reference"):
            sub.add_argument(arg, type=Path)
        sub.add_argument("--compiler", required=True)
    args = parser.parse_args()
    if not re.fullmatch("[a-f0-9]{7,40}", args.revision):
        parser.error("expected a scoring commit hash")
    if args.backend == "check":
        compute_misses = []
        missed = check_all(args.root, args.revision, compute_misses=compute_misses)
        failures = []
        if missed and args.require_latency:
            failures.append("latency target missed on " + ", ".join(missed))
        if compute_misses and args.require_compute_screen:
            failures.append("1.5x screen missed on " + ", ".join(compute_misses))
        if failures:
            raise SystemExit("\n".join(failures))
        return
    output = args.root / args.backend
    if output.exists():
        parser.error(f"existing archive {output}")
    records = collect(args)
    output.mkdir(parents=True)
    for key, record in records.items():
        (output / (key + ".json")).write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
