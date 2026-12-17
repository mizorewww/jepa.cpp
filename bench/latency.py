"""Run a checked, synchronous LeWM latency profile. Writes one JSON record to stdout."""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    profile = json.loads(
        (Path(__file__).parent / "profiles/lewm-latency.json").read_text()
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=profile["targets"])
    parser.add_argument("build", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "--revision", required=True, help="commit used to build the executable"
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "step", "resident", "specialized", "persistent"],
        default="auto",
    )
    parser.add_argument("--require-target", action="store_true")
    args = parser.parse_args()
    if args.mode == "persistent" and args.target != "m3-max-metal":
        parser.error("persistent scoring requires FP32 Metal")
    for key in ("model", "reference"):
        if digest(getattr(args, key)) != profile[key + "_sha256"]:
            parser.error(f"{key} SHA-256 does not match the frozen profile")

    target = profile["targets"][args.target]
    exe = args.build.resolve() / "jepa-bench"
    cache = (exe.parent / "CMakeCache.txt").read_text()
    flags = dict(
        re.findall(
            r"^((?:GGML|JEPA)_\w+|CMAKE_(?:BUILD_TYPE|\w+_FLAGS\w*|"
            r"\w+_ARCHITECTURES)):(?:BOOL|STRING|UNINITIALIZED)=(.*)$",
            cache,
            re.MULTILINE,
        )
    )
    cmd = [
        exe,
        args.model,
        target["device"],
        str(target["threads"]),
        str(profile["batch"]),
        str(profile["horizon"]),
        str(profile["iterations"]),
        args.reference,
    ]
    env = dict(
        os.environ,
        JEPA_SCORE_MODE=args.mode,
        JEPA_TRACE_DISPATCH="1",
        JEPA_BENCH_SAMPLES="1",
        NVIDIA_TF32_OVERRIDE="0",
    )
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    if result.returncode:
        raise SystemExit(result.stderr)
    traces = [s for s in result.stderr.splitlines() if s.startswith("jepa: executor=")]
    samples = [
        float(t)
        for t in re.findall(
            r"^sample=\d+ elapsed_ms=([0-9.]+)$", result.stdout, re.MULTILINE
        )
    ]
    fields = dict(re.findall(r"(\w+)=([^\s]+)", result.stdout))
    if (
        len(samples) != profile["iterations"]
        or not traces
        or int(fields["verified_costs"]) != profile["batch"]
        or int(fields["H"]) != profile["history"]
        or int(fields["best"]) != 26
    ):
        raise SystemExit("incomplete or inconsistent benchmark output")
    median = statistics.median(samples)
    if abs(median - float(fields["median_ms"])) > 1e-6:
        raise SystemExit("reported median differs from raw samples")
    passed = median <= target["median_ms"]
    print(
        json.dumps(
            {
                "profile": profile["name"],
                "revision": args.revision,
                "target": args.target,
                "mode": args.mode,
                "platform": platform.platform(),
                "build": flags,
                "executable_sha256": digest(exe),
                "model_sha256": profile["model_sha256"],
                "reference_sha256": profile["reference_sha256"],
                "trace": traces,
                "median_ms": median,
                "p95_ms": float(fields["p95_ms"]),
                "first_ms": float(fields["first_ms"]),
                "load_ms": float(fields["load_ms"]),
                "max_abs": float(fields["max_abs"]),
                "best": int(fields["best"]),
                "target_ms": target["median_ms"],
                "met_latency_target": passed,
                "samples_ms": samples,
            },
            allow_nan=False,
        )
    )
    if args.require_target and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
