"""Measure two Linux GPU scorers with the same harness in AB BA BA AB order."""

import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

from compute_gap import limits
from latency import digest
from report import PAIR_ORDER as ORDER, SUSTAINED_CALLS, SUSTAINED_ORDER, audit, schedule, sustained_pair

BACKENDS = {"4090-laptop": "cuda", "z1-extreme": "hip"}


def check_projection_error(error):
    # Match kTol in tests/gpu_projection.cu, independently of the score tolerance.
    if type(error) not in (int, float) or not 0 <= error <= 2e-5:
        raise ValueError("invalid GPU projection error")


def check_event_samples(row):
    values = row["samples_us"]
    if (
        row["launches"] != 32
        or len(values) != 120
        or not all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in values)
        or not math.isclose(statistics.median(values), row["median_us"], abs_tol=1e-8)
        or sorted(values)[113] != row["p95_us"]
    ):
        raise ValueError("invalid GPU event timing")


def projection_shapes(
    backend, *, wide=True, prefix=True, prefix_tile=32, compact=True, action_rows=640, paired=False,
    projected=False,
):
    names = {"qkv", "output", "contract", "expand_gelu", "fused_ffn"}
    if backend == "cuda":
        names.add("projected_attention" if projected else "fused_attention")
    expected = {(name, rows) for name in names for rows in (64, 192)}
    expected.update({("action", action_rows), ("modulation", action_rows)})
    if paired:
        expected.add(("paired_modulation", action_rows))
    if wide:
        expected.add(("wide_product", 256))
    if prefix:
        if prefix_tile != 32 and (backend != "hip" or prefix_tile != 16):
            raise ValueError("invalid GPU prefix tile")
        expected.update(("fused_ffn", rows + prefix_tile) for rows in (64, 128))
    if compact and backend == "hip":
        expected.update({("qkv_skip_one", 192), ("qkv_skip_two", 192)})
    return expected


def check_event_series(rows, expected):
    shapes = {(row["kernel"], row["rows"]) for row in rows}
    if len(shapes) != len(rows) or shapes != expected:
        raise ValueError(f"duplicate or unexpected GPU events, shape difference {shapes ^ expected}")
    for row in rows:
        check_event_samples(row)


def projection_profile(result, backend, score):
    (error,) = re.findall(r"^max_abs=(\S+)$", result.stderr, re.MULTILINE)
    error = float(error)
    check_projection_error(error)
    rows = [json.loads(line) for line in result.stdout.splitlines()]
    expected = projection_shapes(
        backend, prefix="gpu_mlp_rows" in score,
        prefix_tile=score.get("gpu_mlp_rows", [[66, 96]])[0][1] - 64, compact=score.get("hip_qkv_queries") == 3,
        action_rows=score.get("gpu_action_rows", [640, 640])[1],
        paired=score.get("gpu_modulation_grids") == 1,
        projected="cuda_projected_attention" in score,
    )
    check_event_series(rows, expected)
    return dict(max_abs=error, series=rows)


def check_action_events(comparison):
    check_projection_error(comparison["max_abs"])
    order = ["split_actions", "fused_actions"]
    if [r["kernel"] for r in comparison["series"]] != order + order[::-1]:
        raise ValueError("missing reverse action comparison")
    for row in comparison["series"]:
        if row["rows"] != 544:
            raise ValueError("unexpected action row count")
        check_event_samples(row)


def action_profile(result):
    (error,) = re.findall(r"^max_abs=(\S+)$", result.stderr, re.MULTILINE)
    comparison = dict(
        max_abs=float(error), series=[json.loads(line) for line in result.stdout.splitlines()]
    )
    check_action_events(comparison)
    return comparison


def identities(builds):
    files = ("jepa-bench", "libjepa.so", "test-gpu-projection", "CMakeCache.txt")
    values = [{f: digest(b / f) for f in files} for b in builds]
    a, b = values
    if a["libjepa.so"] == b["libjepa.so"]:
        raise ValueError("identical runtime libraries, check for a stale build")
    if a["jepa-bench"] != b["jepa-bench"]:
        raise ValueError("benchmark executable changed")
    values[1]["jepa-gpu-product"] = digest(builds[1] / "jepa-gpu-product")
    return values


def run(build, *command):
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0")
    env["LD_LIBRARY_PATH"] = os.pathsep.join(
        filter(None, [str(build), env.get("LD_LIBRARY_PATH")])
    )
    result = subprocess.run(
        command, check=False, env=env, capture_output=True, text=True
    )
    if result.returncode:
        raise RuntimeError(f"{command[0]} failed: {result.stderr}")
    return result


def nvidia(fields):
    cmd = ["nvidia-smi", "--query-gpu=" + fields, "--format=csv,noheader,nounits"]
    output = subprocess.check_output(cmd, text=True).splitlines()
    if len(output) != 1:
        raise ValueError("expected a single NVIDIA GPU for clock attribution")
    return output[0].split(", ")


def cuda_client_option(parser):
    parser.add_argument(
        "--cuda-clients", nargs="*", metavar="NAME",
        help="Check for competing NVIDIA compute clients, allowing only listed names",
    )


def check_cuda_clients(allowed):
    if allowed is None:
        return
    cmd = ["nvidia-smi", "--query-compute-apps=process_name", "--format=csv,noheader,nounits"]
    clients = subprocess.check_output(cmd, text=True).splitlines()
    # One allowance per instance. Keep process names out of archives and logs.
    if Counter(clients) - Counter(allowed):
        raise RuntimeError("unexpected NVIDIA compute client, discard this run")


def collect(args):
    backend = BACKENDS[args.target]
    if backend != "cuda" and args.cuda_clients is not None:
        raise ValueError("--cuda-clients requires a CUDA target")
    check_cuda_clients(args.cuda_clients)
    revisions, paths = zip(args.before, args.after)
    builds = [Path(p).resolve() for p in paths]
    ids = identities(builds)
    common = {"platform": platform.platform(), "compiler": args.compiler}
    if backend == "cuda":
        common["device"], common["driver"] = nvidia("name,driver_version")
    products = []
    scores = [[], []]

    def product(*option):
        result = run(builds[1], builds[1] / "jepa-gpu-product", *option)
        check_cuda_clients(args.cuda_clients)
        (device,) = re.findall(r"^GPU (.+)$", result.stderr, re.MULTILINE)
        if common.setdefault("device", device) != device:
            raise ValueError("device changed")
        row = json.loads(result.stdout)
        suffix = option[0].removeprefix("-") if option else ""
        if row["target"] != backend + suffix:
            raise ValueError("unexpected product mode")
        products.append(row)

    def score(index, i, *, sustained=False):
        result = run(
            builds[i],
            sys.executable,
            Path(__file__).with_name("latency.py"),
            args.target,
            builds[i],
            args.model,
            args.reference,
            "--revision",
            revisions[i],
            "--mode",
            "specialized",
            *(["--sustained"] if sustained else []),
        )
        row = json.loads(result.stdout)
        if (
            row["libjepa_sha256"] != ids[i]["libjepa.so"]
            or row["executable_sha256"] != ids[i]["jepa-bench"]
        ):
            raise ValueError("unexpected runtime or benchmark digest")
        row["order"] = index
        if backend == "cuda":
            clock, temp = nvidia("clocks.sm,temperature.gpu")
            check_cuda_clients(args.cuda_clients)
            row.update(post_sm_mhz=int(clock), post_temp_c=float(temp))
        print(index, revisions[i], row["median_ms"], row["p95_ms"], flush=True)
        return row

    # Run every isolated pair before any product, event or sustained probe.
    isolated = [[], []]
    if args.isolated:
        for index, i in enumerate(ORDER, 1):
            check_cuda_clients(args.cuda_clients)
            isolated[i].append(score(index, i))

    for index, i in enumerate(ORDER, 1):
        if index % 2:
            product()
            product("--packed")
            product("--tiled")
        scores[i].append(score(index, i))

    product("--wide")
    product("--wide")
    probes = dict(
        common,
        revision=revisions[1],
        executable_sha256=ids[1]["jepa-gpu-product"],
        series=products,
    )
    archives = {f"{backend}-products-{args.name}-{revisions[1]}": probes}
    fields = (
        "profile",
        "target",
        "platform",
        "revision",
        "build",
        "executable_sha256",
        "libjepa_sha256",
        "model_sha256",
        "reference_sha256",
        "target_ms",
    )
    config = scores[0][0]["build"]
    for i, rev in enumerate(revisions):
        label = f"{args.name}-{rev}"
        metadata = {k: scores[i][0][k] for k in fields}
        if metadata["build"] != config or metadata["revision"] != rev:
            raise ValueError("build options or revision mismatch")
        for row in scores[i] + isolated[i]:
            if any(row.pop(k) != v for k, v in metadata.items()):
                raise ValueError("configuration changed between processes")
        record = common | metadata | {"series": scores[i]}
        if metadata["platform"] != common["platform"]:
            raise ValueError("score and product platforms differ")
        audit(record)
        if i:
            limits(probes, record)
        archives[f"{args.target}-{label}"] = record
        if args.isolated:
            if any(schedule(row) != schedule(scores[i][0]) for row in isolated[i]):
                raise ValueError("isolated dispatch changed")
            separate = dict(record, series=isolated[i], product_interleaved=False)
            audit(separate)
            archives[f"{args.target}-{args.name}-isolated-{rev}"] = separate
        events = run(builds[i], builds[i] / "test-gpu-projection", "--profile")
        check_cuda_clients(args.cuda_clients)
        archives[f"{backend}-kernels-{label}"] = dict(
            common,
            revision=rev,
            executable_sha256=ids[i]["test-gpu-projection"],
            **projection_profile(events, backend, scores[i][0]),
        )
        if scores[i][0].get("gpu_action_grids") == 1:
            comparison = run(builds[i], builds[i] / "test-gpu-projection", "--profile-actions")
            check_cuda_clients(args.cuda_clients)
            archives[f"{backend}-kernels-{label}"]["action_comparison"] = action_profile(comparison)
    if args.sustained:
        # Keep the 120-call archive and its one-based order unchanged.
        # The sustained archive is zero-based and repeats with A/B swapped.
        baseline = archives[f"{args.target}-{args.name}-{revisions[0]}"]
        common_fields = set(fields) - {"revision", "libjepa_sha256", "target_ms"}
        header = common | {key: baseline[key] for key in common_fields}
        series = []
        for index, i in enumerate(SUSTAINED_ORDER):
            row = score(index, i, sustained=True)
            if schedule(row) != schedule(scores[i][0]):
                raise ValueError("sustained dispatch changed")
            for key in common_fields:
                if row.pop(key) != header[key]:
                    raise ValueError(f"sustained configuration changed: {key}")
            if row["revision"] != revisions[i]:
                raise ValueError("sustained revision changed")
            row.pop("calls_per_process")
            row.pop("target_ms")
            series.append(row)
        comparison = dict(
            header, calls_per_process=SUSTAINED_CALLS, series=series
        )
        sustained_pair(comparison)
        archives[f"sustained/{args.target}-{args.name}"] = comparison
    if identities(builds) != ids:
        raise ValueError("build artifacts changed while measuring")
    return archives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=BACKENDS)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument(
        "output", type=Path, help="new directory for the JSON reports"
    )
    parser.add_argument(
        "--compiler", required=True, help="host and GPU compiler versions"
    )
    parser.add_argument(
        "--name", required=True, help="experiment label for report filenames"
    )
    for flag in ("--before", "--after"):
        parser.add_argument(flag, nargs=2, required=True, metavar=("REVISION", "BUILD"))
    parser.add_argument(
        "--sustained", action="store_true", help="Also measure 16 processes of 1920 calls in both orders"
    )
    parser.add_argument(
        "--isolated", action="store_true", help="First run eight short processes without product probes"
    )
    cuda_client_option(parser)
    args = parser.parse_args()
    if not re.fullmatch("[a-z0-9-]+", args.name):
        parser.error(
            "use lowercase letters, digits and hyphens for the experiment name"
        )
    a, b = args.before[0], args.after[0]
    if a == b or not all(re.fullmatch("[0-9a-f]{7,40}", rev) for rev in (a, b)):
        parser.error("expected two distinct git revisions")
    if args.output.exists():
        parser.error("output directory already exists")
    reports = collect(args)
    args.output.mkdir()
    if args.sustained:
        (args.output / "sustained").mkdir()
    for name, record in reports.items():
        (args.output / f"{name}.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
