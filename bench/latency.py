"""Run a checked, synchronous LeWM latency profile. Writes one JSON record to stdout."""

import argparse
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
from pathlib import Path

if __package__:
    from .report import CONTINUOUS_CALLS, PROFILE, SUSTAINED_CALLS, audit
else:
    from report import CONTINUOUS_CALLS, PROFILE, SUSTAINED_CALLS, audit


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build_flags(cache):
    return dict(
        re.findall(
            r"^((?:GGML|JEPA)_\w+|CMAKE_(?:BUILD_TYPE|\w+_FLAGS\w*|"
            r"\w+_ARCHITECTURES)):(?:BOOL|STRING|UNINITIALIZED)=(.*)$",
            cache,
            re.MULTILINE,
        )
    )


def metal_timings(stderr, iterations):
    # jepa-bench scores the original input, a permutation and three warmups.
    count = iterations + 5
    totals = re.findall(r"^jepa: metal_timing_calls=(.*)$", stderr, re.MULTILINE)
    lines = re.findall(r"^jepa: metal_timing_ms=(.*)$", stderr, re.MULTILINE)
    if totals != [str(count)] or len(lines) != count:
        raise ValueError("incomplete Metal timing trace")
    values = []
    for i, line in enumerate(lines):
        index, *parts = line.split()
        if index != str(i):
            raise ValueError("out-of-order Metal timing trace")
        if len(parts) not in (3, 5) or (i and len(parts) != len(values[0])):
            raise ValueError("inconsistent Metal timing columns")
        values.append(list(map(float, parts)))
    return values


def team_counts(stdout, iterations, threads, *, runtime=False):
    prefix, field = ("team_runtime", "running_ns") if runtime else ("team_sample", "user_cycles")
    lines = [line for line in stdout.splitlines() if line.startswith(prefix + "=")]
    if len(lines) != iterations:
        raise ValueError("incomplete CPU cycle trace")
    counts = []
    for i, line in enumerate(lines):
        match = re.fullmatch(rf"{prefix}={i} {field}=([0-9]+(?:,[0-9]+)*)", line)
        if not match:
            raise ValueError("invalid CPU cycle sample")
        row = list(map(int, match[1].split(",")))
        if len(row) != threads or min(row) < 1:
            raise ValueError("incomplete CPU worker counts")
        counts.append(row)
    return counts


def main():
    if "JEPA_BENCH_TEAM_CYCLES" in os.environ or "JEPA_BENCH_CYCLES" in os.environ:
        raise SystemExit("disable cycle diagnostics for the latency profile")
    profile = PROFILE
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
    parser.add_argument(
        "--team-cycles", action="store_true", help="Record per-worker Linux CPU cycles outside the challenge"
    )
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--sustained", action="store_true", help="Collect a paired 1920-call diagnostic")
    diagnostic.add_argument("--continuous", action="store_true", help="Collect 7680 calls in one process")
    diagnostic.add_argument("--cycle-windows", action="store_true",
                            help="Collect 7680 instrumented Zen 4 scores outside latency gates")
    parser.add_argument("--timeline", action="store_true", help="Include Linux steady-clock score starts")
    args = parser.parse_args()
    if args.timeline and (sys.platform != "linux" or not args.sustained):
        parser.error("timeline requires a Linux sustained diagnostic")
    if args.sustained or args.continuous:
        if args.mode != "specialized" or args.require_target or args.team_cycles:
            parser.error("long diagnostics require uninstrumented specialized mode without --require-target")
        profile = PROFILE | {"iterations": CONTINUOUS_CALLS if args.continuous else SUSTAINED_CALLS}
    if args.cycle_windows:
        args.team_cycles = True
        profile = PROFILE | {"iterations": CONTINUOUS_CALLS}
        if not hasattr(os, "sched_getaffinity") or os.sched_getaffinity(0) != set(range(8)):
            parser.error("cycle windows require affinity to CPUs 0-7")
    if args.team_cycles and (
        sys.platform != "linux" or args.target != "zen4-cpu"
        or args.mode != "specialized" or args.require_target
    ):
        parser.error("team cycle diagnostics require Linux specialized Zen 4 without --require-target")
    if args.mode == "persistent" and args.target != "m3-max-metal":
        parser.error("persistent scoring requires FP32 Metal")
    for key in ("model", "reference"):
        if digest(getattr(args, key)) != profile[key + "_sha256"]:
            parser.error(f"{key} SHA-256 does not match the frozen profile")

    target = profile["targets"][args.target]
    exe = args.build.resolve() / "jepa-bench"
    cache = (exe.parent / "CMakeCache.txt").read_text()
    flags = build_flags(cache)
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
    env.pop("JEPA_BENCH_TIMELINE", None)
    if args.timeline:
        env["JEPA_BENCH_TIMELINE"] = "1"
    if args.team_cycles:
        env["JEPA_BENCH_TEAM_CYCLES"] = "1"
    shared = re.search(
        r"^BUILD_SHARED_LIBS:BOOL=(?:ON|YES|TRUE|1)$", cache, re.MULTILINE | re.IGNORECASE
    )
    library = None
    if sys.platform in {"darwin", "linux"} and shared:
        suffix = "dylib" if sys.platform == "darwin" else "so"
        library = exe.with_name(f"libjepa.{suffix}")
        env["JEPA_BENCH_EXPECT_LIBRARY"] = str(library)
    inputs = {"executable_sha256": exe}
    if library:
        inputs["libjepa_sha256"] = library
    digests = {key: digest(path) for key, path in inputs.items()}
    result = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    if result.returncode:
        raise SystemExit(result.stderr)
    traces = [s for s in result.stderr.splitlines() if s.startswith("jepa: executor=")]
    matches = re.findall(
        r"^sample=(\d+) elapsed_ms=([0-9.]+)$", result.stdout, re.MULTILINE
    )
    fields = dict(re.findall(r"(\w+)=([^\s]+)", result.stdout))
    expected = {
        "device": target["device"],
        "threads": target["threads"],
        "S": profile["batch"],
        "K": profile["horizon"],
        "H": profile["history"],
        "runs": profile["iterations"],
        "verified_costs": profile["batch"],
        "best": 26,
    }
    if library:
        expected["verified_library"] = 1
    if (
        [int(i) for i, _ in matches] != list(range(profile["iterations"]))
        or any(fields.get(k) != str(v) for k, v in expected.items())
        or any(digest(path) != digests[key] for key, path in inputs.items())
    ):
        raise SystemExit("incomplete or inconsistent benchmark output")
    samples = [float(t) for _, t in matches]
    median = statistics.median(samples)
    if abs(median - float(fields["median_ms"])) > 1e-6:
        raise SystemExit("reported median differs from raw samples")
    passed = median <= target["median_ms"]
    record = {
        "profile": profile["name"],
        "revision": args.revision,
        "target": args.target,
        "mode": args.mode,
        "platform": platform.platform(),
        "build": flags,
        **digests,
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
    }
    avx = [s for s in result.stderr.splitlines() if s.startswith("jepa: avx512 prefix_rows=")]
    if avx:
        record["avx512_action_rows"] = [66, 72]
        if avx == ["jepa: avx512 prefix_rows=10,17 projection=16,24 mlp=12,18 actions=66,72"]:
            record["avx512_prefix_rows"] = [[10, 16, 12], [17, 24, 18]]
        elif avx == ["jepa: avx512 prefix_rows=10,17 projection=16,24 mlp=10,17 actions=66,72"]:
            record["avx512_prefix_rows"] = [[10, 16, 10], [17, 24, 17]]
        elif avx == ["jepa: avx512 prefix_rows=10,17 projection=10,17 mlp=10,17 actions=66,66"]:
            record["avx512_prefix_rows"] = [[10, 10, 10], [17, 17, 17]]
            record["avx512_action_rows"] = [66, 66]
        else:
            raise SystemExit("unexpected AVX-512 schedule")
    dot = [s for s in result.stderr.splitlines() if s.startswith("jepa: avx512 dot64_lanes=")]
    if dot:
        if dot != ["jepa: avx512 dot64_lanes=16"] or not avx:
            raise SystemExit("unexpected AVX-512 attention reduction")
        record["avx512_dot64_lanes"] = 16
    conditioning = [s for s in result.stderr.splitlines() if s.startswith("jepa: avx512 condition_rows=")]
    if conditioning:
        if conditioning != ["jepa: avx512 condition_rows=4"] or not avx:
            raise SystemExit("unexpected AVX-512 conditioning schedule")
        record["avx512_condition_rows"] = 4
    kv = [s for s in result.stderr.splitlines() if s.startswith("jepa: avx512 kv_rows=")]
    if kv:
        if kv != ["jepa: avx512 kv_rows=10,17 first_queries=9,16"]:
            raise SystemExit("unexpected AVX-512 shared attention schedule")
        record["avx512_kv_rows"] = [10, 17]
        record["avx512_first_queries"] = [9, 16]
    pairs = re.findall(r"^jepa: apple attention_pairs=(\d+)$", result.stderr, re.MULTILINE)
    if pairs:
        if len(pairs) != 1:
            raise SystemExit("expected one Apple CPU attention schedule")
        record["apple_attention_pairs"] = int(pairs[0])
    prefix = [line for line in result.stderr.splitlines() if line.startswith("jepa: apple prefix_rows=")]
    if prefix:
        if prefix != ["jepa: apple prefix_rows=18,33 padded=20,36"]:
            raise SystemExit("unexpected Apple prefix schedule")
        record["apple_prefix_rows"] = [[18, 20], [33, 36]]
    actions = [line for line in result.stderr.splitlines() if line.startswith("jepa: apple action_rows=")]
    if actions:
        if actions != ["jepa: apple action_rows=130"]:
            raise SystemExit("unexpected Apple action schedule")
        record["apple_action_rows"] = 130
    groups = [line for line in result.stderr.splitlines() if line.startswith("jepa: apple condition_rows=")]
    if groups:
        if groups != ["jepa: apple condition_rows=4"]:
            raise SystemExit("unexpected Apple conditioning schedule")
        record["apple_condition_rows"] = 4
    qkv = [line for line in result.stderr.splitlines() if line.startswith("jepa: apple qkv_rows=")]
    if qkv:
        if qkv != ["jepa: apple qkv_rows=18,33"]:
            raise SystemExit("unexpected Apple QKV schedule")
        record["apple_qkv_rows"] = [18, 33]
    last = [line for line in result.stderr.splitlines() if line.startswith("jepa: apple last_queries=")]
    if last:
        if last != ["jepa: apple last_queries=18,33,16x6"]:
            raise SystemExit("unexpected Apple final query schedule")
        record["apple_last_queries"] = [18, 33] + [16] * 6
    for backend in ("cuda", "hip"):
        prefix = f"jepa: {backend} qkv_queries="
        queries = [line for line in result.stderr.splitlines() if line.startswith(prefix)]
        if queries:
            if queries != [prefix + "3"]:
                raise SystemExit(f"unexpected {backend} query schedule")
            record[f"{backend}_qkv_queries"] = 3
    for backend in ("gpu", "metal"):
        prefix = f"jepa: {backend} attention_pairs="
        causal = [s for s in result.stderr.splitlines() if s.startswith(prefix)]
        if causal:
            if causal != [prefix + "8"]:
                raise SystemExit(f"unexpected {backend} attention schedule")
            record[f"{backend}_attention_pairs"] = 8
    projected = [s for s in result.stderr.splitlines() if s.startswith("jepa: cuda projected_attention=")]
    if projected:
        if projected != ["jepa: cuda projected_attention=16"]:
            raise SystemExit("unexpected CUDA attention projection count")
        record["cuda_projected_attention"] = 16
    output = [s for s in result.stderr.splitlines() if s.startswith("jepa: hip output_depth=")]
    if output:
        if output != ["jepa: hip output_depth=16 unroll=4"]:
            raise SystemExit("unexpected HIP output projection schedule")
        record["hip_output_tile"] = [16, 4]
    direct = [s for s in result.stderr.splitlines() if s.startswith("jepa: hip mlp_direct_depth=")]
    if direct:
        if direct != ["jepa: hip mlp_direct_depth=32"]:
            raise SystemExit("unexpected HIP direct MLP depth")
        record["hip_mlp_direct_depth"] = 32
    group = [s for s in result.stderr.splitlines() if s.startswith("jepa: hip mlp_split_group=")]
    if group:
        if group != ["jepa: hip mlp_split_group=8"] or not direct:
            raise SystemExit("unexpected HIP MLP split group")
        record["hip_mlp_split_group"] = 8
    if "jepa: gpu panels=" in result.stderr:
        for kind in ("weights", "panels"):
            prefix = f"jepa: gpu {kind}="
            lines = [s for s in result.stderr.splitlines() if s.startswith(prefix)]
            if len(lines) != 1 or not re.fullmatch(prefix + "created bytes=[1-9][0-9]*", lines[0]):
                raise SystemExit(f"expected one fresh GPU {kind} allocation")
            record[f"gpu_{kind}_bytes"] = int(lines[0].split("=")[-1])
    for kind in ("cpu", "gpu", "metal"):
        prefix = f"jepa: {kind} workspace_bytes="
        workspace = [s for s in result.stderr.splitlines() if s.startswith(prefix)]
        if workspace:
            if len(workspace) != 1 or not re.fullmatch(prefix + "[1-9][0-9]*", workspace[0]):
                raise SystemExit(f"unexpected {kind.upper()} workspace trace")
            record[f"{kind}_workspace_bytes"] = int(workspace[0][len(prefix):])
    grids = [s for s in result.stderr.splitlines() if s.startswith("jepa: gpu action_grids=")]
    if grids:
        if grids != ["jepa: gpu action_grids=1"]:
            raise SystemExit("unexpected GPU action schedule")
        record["gpu_action_grids"] = 1
    grids = [s for s in result.stderr.splitlines() if s.startswith("jepa: gpu modulation_grids=")]
    if grids:
        if grids != ["jepa: gpu modulation_grids=1"]:
            raise SystemExit("unexpected GPU modulation schedule")
        record["gpu_modulation_grids"] = 1
    actions = [line for line in result.stderr.splitlines() if line.startswith("jepa: gpu action_rows=")]
    if actions:
        if actions != ["jepa: gpu action_rows=514 padded=544"]:
            raise SystemExit("unexpected GPU action schedule")
        record["gpu_action_rows"] = [514, 544]
    gpu = [line for line in result.stderr.splitlines() if line.startswith("jepa: gpu mlp_rows=")]
    if gpu:
        if gpu == ["jepa: gpu mlp_rows=66,129 padded=96,160"]:
            record["gpu_mlp_rows"] = [[66, 96], [129, 160]]
        elif args.target == "z1-extreme" and gpu == ["jepa: gpu mlp_rows=66,129 padded=80,144"]:
            record["gpu_mlp_rows"] = [[66, 80], [129, 144]]
        else:
            raise SystemExit("unexpected GPU MLP schedule")
    actions = [s for s in result.stderr.splitlines() if s.startswith("jepa: metal action_rows=")]
    if actions:
        if actions != ["jepa: metal action_rows=514 padded=528"]:
            raise SystemExit("unexpected Metal action schedule")
        record["metal_action_rows"] = [514, 528]
    mlp = [line for line in result.stderr.splitlines() if line.startswith("jepa: metal mlp_rows=")]
    if mlp:
        if mlp != ["jepa: metal mlp_rows=66,129 padded=80,136"]:
            raise SystemExit("unexpected Metal MLP schedule")
        record["metal_mlp_rows"] = [[66, 80], [129, 136]]
    fused = [line for line in result.stderr.splitlines()
             if line.startswith("jepa: metal fused_attention=")]
    if fused:
        if fused != ["jepa: metal fused_attention=16"]:
            raise SystemExit("unexpected Metal attention schedule")
        record["metal_fused_attention"] = 16
    products = [line for line in result.stderr.splitlines()
                if line.startswith("jepa: metal fixed_products=")]
    if products:
        expected = 19 if fused else 35
        if products != [f"jepa: metal fixed_products={expected}"]:
            raise SystemExit("unexpected Metal fixed projection count")
        record["metal_fixed_products"] = expected
    conditions = [line for line in result.stderr.splitlines()
                  if line.startswith("jepa: metal condition_pipelines=")]
    if conditions:
        if conditions != ["jepa: metal condition_pipelines=5"]:
            raise SystemExit("unexpected Metal condition schedule")
        record["metal_condition_pipelines"] = 5
    queries = re.findall(r"^jepa: metal qkv_queries=(\d+)$", result.stderr, re.MULTILINE)
    if queries:
        if len(queries) != 1:
            raise SystemExit("expected one Metal QKV schedule")
        record["metal_qkv_queries"] = int(queries[0])
    residency = [line.removeprefix("jepa: metal residency=") for line in result.stderr.splitlines()
                 if line.startswith("jepa: metal residency=")]
    if residency:
        if len(residency) != 1:
            raise SystemExit("expected one Metal residency policy")
        record["metal_residency"] = residency[0]
    recorded = re.findall(r"^jepa: metal indirect_commands=(\d+)$", result.stderr, re.MULTILINE)
    if recorded:
        if len(recorded) != 1:
            raise SystemExit("expected one Metal score context")
        record["metal_indirect_commands"] = int(recorded[0])
    if "jepa: metal_timing_" in result.stderr:
        record["metal_timing_ms"] = metal_timings(result.stderr, profile["iterations"])
    if args.team_cycles:
        record["team_user_cycles"] = team_counts(result.stdout, profile["iterations"], target["threads"])
        if "team_runtime=" in result.stdout:
            record["team_running_ns"] = team_counts(
                result.stdout, profile["iterations"], target["threads"], runtime=True
            )
    elif any(key in result.stdout for key in ("team_sample=", "team_runtime=", "median_user_cycles=")):
        raise SystemExit("unexpected CPU cycle diagnostics")
    if args.sustained or args.continuous or args.cycle_windows:
        record["calls_per_process"] = profile["iterations"]
    if (args.continuous or args.cycle_windows) and args.target == "zen4-cpu" and hasattr(os, "sched_getaffinity"):
        record["logical_cpus"] = sorted(os.sched_getaffinity(0))
    if args.timeline:
        matches = re.findall(r"^timeline=(\d+) start_ns=(\d+)$", result.stdout, re.MULTILINE)
        if [int(i) for i, _ in matches] != list(range(profile["iterations"])):
            raise SystemExit("missing or unordered score timestamps")
        record["start_ns"] = [int(ns) for _, ns in matches]
    audit(record, sustained=args.sustained, continuous=args.continuous, cycle_trace=args.cycle_windows)
    print(json.dumps(record, allow_nan=False))
    if args.require_target and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
