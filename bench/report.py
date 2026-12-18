"""Audit and compare checked LeWM timings. Accept individual runs or grouped series."""

import argparse
import json
import math
import re
import statistics
from collections import defaultdict
from pathlib import Path

PROFILE = json.loads((Path(__file__).parent / "profiles/lewm-latency.json").read_text())


SUSTAINED_CALLS = 1920
CONTINUOUS_CALLS = 7680
WINDOW_CALLS = 960


def audit(record, *, sustained=False, continuous=False, cycle_trace=False):
    if sum((sustained, continuous, cycle_trace)) > 1:
        raise ValueError("choose one diagnostic length")
    iterations = SUSTAINED_CALLS if sustained else PROFILE["iterations"]
    if cycle_trace and (record["target"] != "zen4-cpu" or "team_running_ns" not in record
                        or "team_user_cycles" not in record or record.get("logical_cpus") != list(range(8))):
        raise ValueError("expected Zen 4 cycle and runtime counters on CPUs 0-7")
    if continuous or cycle_trace:
        iterations = CONTINUOUS_CALLS
        if ("series" in record or record["mode"] != "specialized" or instrumented(record) != cycle_trace
                or record["max_abs"] > 1e-4 or type(record.get("calls_per_process")) is not int
                or any(not math.isfinite(record[k]) or record[k] <= 0 for k in ("first_ms", "load_ms"))):
            raise ValueError("expected one specialized process with matching instrumentation")
    if record.get("calls_per_process", PROFILE["iterations"]) != iterations:
        raise ValueError("wrong timing campaign length")
    target = PROFILE["targets"][record["target"]]
    if (
        record["profile"] != PROFILE["name"]
        or record["target_ms"] != target["median_ms"]
        or any(
            record[key] != PROFILE[key] for key in ("model_sha256", "reference_sha256")
        )
    ):
        raise ValueError("mismatched target or workload digest")
    series = record.get("series", [record])
    if not series:
        raise ValueError("empty report")
    for run in series:
        samples = run["samples_ms"]
        if len(samples) != iterations or not all(
            math.isfinite(x) and x > 0 for x in samples
        ):
            raise ValueError("invalid warm samples")
        if "start_ns" in run:
            starts = run["start_ns"]
            if (not sustained or not isinstance(starts, list) or len(starts) != iterations
                    or any(type(t) is not int or t <= 0 for t in starts)
                    or any(b - a < round(ms * 1e6)
                           for a, b, ms in zip(starts, starts[1:], samples))):
                raise ValueError("invalid score timeline")
        median = statistics.median(samples)
        p95 = sorted(samples)[math.ceil(len(samples) * 0.95) - 1]
        for field, computed in (("median_ms", median), ("p95_ms", p95)):
            if not math.isclose(run[field], computed, abs_tol=1e-6, rel_tol=0):
                raise ValueError(f"{field} disagrees with raw samples")
        if run["met_latency_target"] is not (median <= target["median_ms"]):
            raise ValueError("invalid latency verdict")
        if run["best"] != 26 or not math.isfinite(run["max_abs"]) or run["max_abs"] < 0:
            raise ValueError("invalid score summary")
        if "team_running_ns" in run and "team_user_cycles" not in run:
            raise ValueError("CPU running times require matching cycle counts")
        for field in ("team_user_cycles", "team_running_ns"):
            if field not in run:
                continue
            counts = run[field]
            if (
                record["target"] != "zen4-cpu" or "avx512_kv_rows" not in run
                or not isinstance(counts, list) or len(counts) != len(samples)
                or any(
                    not isinstance(row, list) or len(row) != target["threads"]
                    or any(type(x) is not int or not 0 < x < 2**64 for x in row)
                    for row in counts
                )
            ):
                raise ValueError("invalid CPU team cycle trace")
        mode = run["mode"]
        timed = (
            record.get("build", {}).get("JEPA_METAL_TIMING", "").upper() in {"ON", "YES", "TRUE", "1"}
            and record["target"] == "m3-max-metal"
            and mode in {"specialized", "persistent"}
        )
        if timed != ("metal_timing_ms" in run):
            raise ValueError("Metal timing trace disagrees with build or executor")
        if timed:
            rows = run["metal_timing_ms"]
            if len(rows) != len(samples) + 5:
                raise ValueError("wrong Metal timing count")
            width = len(rows[0])
            if width not in (3, 5) or any(len(row) != width for row in rows):
                raise ValueError("inconsistent Metal timing columns")
            for i, (encode, wait, gpu, *edges) in enumerate(rows):
                if not all(math.isfinite(x) and x > 0 for x in (encode, wait, gpu)):
                    raise ValueError("invalid Metal duration")
                if gpu > wait + 1e-5:
                    raise ValueError("GPU time exceeds commit and wait")
                if edges:
                    if not all(math.isfinite(x) and x >= 0 for x in edges):
                        raise ValueError("Metal timestamps outside host interval")
                    if not math.isclose(sum(edges) + gpu, wait, abs_tol=3e-9, rel_tol=0):
                        raise ValueError("Metal durations do not add up to commit and wait")
                wall = run["first_ms"] if i == 0 else samples[i - 5] if i >= 5 else None
                if wall is not None and encode + wait > wall + 1e-5:
                    raise ValueError("Metal intervals exceed synchronous score")
        if "apple_attention_pairs" in run:
            pairs = run["apple_attention_pairs"]
            if (
                record["target"] != "m3-max-cpu"
                or mode != "specialized"
                or type(pairs) is not int
                or pairs != 8
            ):
                raise ValueError("unexpected Apple CPU attention schedule")
        if "apple_prefix_rows" in run:
            rows = run["apple_prefix_rows"]
            if (
                run.get("apple_attention_pairs") != 8
                or rows != [[18, 20], [33, 36]]
                or any(type(n) is not int for step in rows for n in step)
            ):
                raise ValueError("unexpected Apple prefix schedule")
        if "avx512_prefix_rows" in run or "avx512_action_rows" in run:
            rows = run.get("avx512_prefix_rows")
            actions = run.get("avx512_action_rows")
            if (
                record["target"] != "zen4-cpu" or mode != "specialized"
                or (rows, actions) not in (
                    ([[10, 16, 12], [17, 24, 18]], [66, 72]),
                    ([[10, 16, 10], [17, 24, 17]], [66, 72]),
                    ([[10, 10, 10], [17, 17, 17]], [66, 66]),
                )
                or any(type(n) is not int for group in [*rows, actions] for n in group)
            ):
                raise ValueError("unexpected AVX-512 prefix schedule")
        if "avx512_dot64_lanes" in run:
            lanes = run["avx512_dot64_lanes"]
            if "avx512_kv_rows" not in run or type(lanes) is not int or lanes != 16:
                raise ValueError("unexpected AVX-512 attention reduction")
        if "avx512_condition_rows" in run:
            rows = run["avx512_condition_rows"]
            if "avx512_prefix_rows" not in run or type(rows) is not int or rows != 4:
                raise ValueError("unexpected AVX-512 conditioning schedule")
        if "avx512_kv_rows" in run or "avx512_first_queries" in run:
            kv = run.get("avx512_kv_rows")
            queries = run.get("avx512_first_queries")
            if (
                "avx512_condition_rows" not in run or run.get("avx512_action_rows") != [66, 66]
                or kv != [10, 17] or queries != [9, 16]
                or any(type(n) is not int for n in kv + queries)
            ):
                raise ValueError("unexpected AVX-512 shared attention schedule")
        if "apple_action_rows" in run:
            rows = run["apple_action_rows"]
            if "apple_prefix_rows" not in run or type(rows) is not int or rows != 130:
                raise ValueError("unexpected Apple action schedule")
        if "apple_condition_rows" in run:
            rows = run["apple_condition_rows"]
            if "apple_action_rows" not in run or type(rows) is not int or rows != 4:
                raise ValueError("unexpected Apple conditioning schedule")
        if "apple_qkv_rows" in run:
            rows = run["apple_qkv_rows"]
            if "apple_condition_rows" not in run or rows != [18, 33] or any(type(x) is not int for x in rows):
                raise ValueError("unexpected Apple QKV schedule")
        if "apple_last_queries" in run:
            queries = run["apple_last_queries"]
            if (
                "apple_qkv_rows" not in run
                or queries != [18, 33] + [16] * 6
                or any(type(x) is not int for x in queries)
            ):
                raise ValueError("unexpected Apple final query schedule")
        for backend, name in (("cuda", "4090-laptop"), ("hip", "z1-extreme")):
            key = f"{backend}_qkv_queries"
            if key in run and (
                record["target"] != name
                or "gpu_mlp_rows" not in run
                or type(run[key]) is not int
                or run[key] != 3
            ):
                raise ValueError(f"unexpected {backend} query schedule")
        if "gpu_attention_pairs" in run:
            pairs = run["gpu_attention_pairs"]
            if (type(pairs) is not int or pairs != 8 or "gpu_action_rows" not in run
                    or not ("cuda_qkv_queries" in run or "hip_qkv_queries" in run)):
                raise ValueError("unexpected GPU attention schedule")
        if "cuda_projected_attention" in run:
            count = run["cuda_projected_attention"]
            if (type(count) is not int or count != 16 or "cuda_qkv_queries" not in run
                    or run.get("gpu_attention_pairs") != 8 or mode != "specialized"):
                raise ValueError("unexpected CUDA attention projection schedule")
        if "hip_output_tile" in run:
            tile = run["hip_output_tile"]
            if "hip_qkv_queries" not in run or tile != [16, 4] or any(type(v) is not int for v in tile):
                raise ValueError("unexpected HIP output projection schedule")
        if "hip_mlp_direct_depth" in run:
            depth = run["hip_mlp_direct_depth"]
            if type(depth) is not int or depth != 32 or "hip_output_tile" not in run:
                raise ValueError("invalid HIP direct MLP schedule")
        if "hip_mlp_split_group" in run:
            group = run["hip_mlp_split_group"]
            if "hip_mlp_direct_depth" not in run or type(group) is not int or group != 8:
                raise ValueError("unexpected HIP MLP split group")
        if "cpu_workspace_bytes" in run:
            size = run["cpu_workspace_bytes"]
            if (target["device"] != "CPU" or mode != "specialized"
                    or type(size) is not int or size <= 0 or size % 4):
                raise ValueError("invalid CPU workspace size")
        if "gpu_workspace_bytes" in run:
            size = run["gpu_workspace_bytes"]
            if "gpu_action_rows" not in run or type(size) is not int or size <= 0 or size % 16:
                raise ValueError("invalid GPU workspace size")
        if "gpu_weights_bytes" in run or "gpu_panels_bytes" in run:
            sizes = [run.get(f"gpu_{k}_bytes") for k in ("weights", "panels", "workspace")]
            if any(type(n) is not int or n <= 0 or n % 16 for n in sizes):
                raise ValueError("incomplete GPU allocation sizes")
            cuda = target["device"] == "CUDA0"
            panels = 4 * (3 * 2 * 64 * 2048 + (2 * 64 * 768 if cuda else 0))
            if sizes[1] != panels:
                raise ValueError("unexpected GPU packed matrix size")
        if "gpu_action_grids" in run:
            grids = run["gpu_action_grids"]
            if type(grids) is not int or grids != 1 or "gpu_action_rows" not in run:
                raise ValueError("unexpected GPU action schedule")
        if "gpu_modulation_grids" in run:
            grids = run["gpu_modulation_grids"]
            if type(grids) is not int or grids != 1 or "gpu_action_rows" not in run:
                raise ValueError("unexpected GPU modulation schedule")
        if "gpu_action_rows" in run:
            rows = run["gpu_action_rows"]
            if (
                rows != [514, 544] or any(type(n) is not int for n in rows)
                or not ("hip_qkv_queries" in run or "cuda_qkv_queries" in run)
            ):
                raise ValueError("unexpected GPU action schedule")
        if "gpu_mlp_rows" in run:
            rows = run["gpu_mlp_rows"]
            small = "hip_mlp_split_group" in run and rows == [[66, 80], [129, 144]]
            if (
                record["target"] not in ("4090-laptop", "z1-extreme")
                or mode != "specialized"
                or (not small and rows != [[66, 96], [129, 160]])
                or any(type(n) is not int for step in rows for n in step)
            ):
                raise ValueError("unexpected CUDA or HIP MLP schedule")
        if "metal_attention_pairs" in run:
            pairs = run["metal_attention_pairs"]
            if type(pairs) is not int or pairs != 8 or "metal_action_rows" not in run:
                raise ValueError("unexpected Metal attention schedule")
        if "metal_workspace_bytes" in run:
            size = run["metal_workspace_bytes"]
            if "metal_action_rows" not in run or type(size) is not int or size <= 0 or size % 4:
                raise ValueError("invalid Metal workspace size")
        if "metal_action_rows" in run:
            rows = run["metal_action_rows"]
            if (record["target"] != "m3-max-metal" or mode not in ("specialized", "persistent")
                    or "metal_qkv_queries" not in run or rows != [514, 528]
                    or any(type(n) is not int for n in rows)):
                raise ValueError("unexpected Metal action schedule")
        fused = "metal_fused_attention" in run
        commands = 102 if fused else 118
        queries_per_step = 3 if fused else 4
        if fused:
            count = run["metal_fused_attention"]
            if (type(count) is not int or count != 16 or mode != "specialized"
                    or run.get("metal_condition_pipelines") != 5
                    or "metal_mlp_rows" not in run
                    or (run.get("metal_indirect_commands") == commands
                        and "metal_fixed_products" not in run)):
                raise ValueError("unexpected Metal fused attention schedule")
        if "metal_fixed_products" in run:
            count = run["metal_fixed_products"]
            if (run.get("metal_condition_pipelines") != 5
                    or run.get("metal_indirect_commands") != commands
                    or type(count) is not int or count != (19 if fused else 35)):
                raise ValueError("unexpected Metal fixed projection count")
        if "metal_condition_pipelines" in run:
            count = run["metal_condition_pipelines"]
            if (mode != "specialized" or run.get("metal_qkv_queries") != queries_per_step
                    or type(count) is not int or count != 5):
                raise ValueError("unexpected Metal condition schedule")
        if "metal_mlp_rows" in run:
            rows = run["metal_mlp_rows"]
            if (
                mode != "specialized"
                or run.get("metal_qkv_queries") != queries_per_step
                or rows != [[66, 80], [129, 136]]
                or any(type(n) is not int for step in rows for n in step)
            ):
                raise ValueError("unexpected Metal MLP schedule")
        if "metal_qkv_queries" in run:
            queries = run["metal_qkv_queries"]
            if (
                record["target"] != "m3-max-metal"
                or mode not in {"specialized", "persistent"}
                or type(queries) is not int
                or queries not in ((3, 4) if mode == "persistent" else (queries_per_step,))
                or (
                    mode == "specialized"
                    and run.get("metal_indirect_commands") not in (0, commands)
                )
            ):
                raise ValueError("unexpected compact Metal QKV schedule")
        if "metal_residency" in run:
            if (
                run["metal_residency"] not in ("encoder", "queue")
                or run.get("metal_indirect_commands") != commands
                or "metal_mlp_rows" not in run
            ):
                raise ValueError("unexpected Metal resource residency policy")
        if "metal_indirect_commands" in run:
            count = run["metal_indirect_commands"]
            if (
                record["target"] != "m3-max-metal"
                or mode != "specialized"
                or type(count) is not int
                or count not in (0, commands, 125)
            ):
                raise ValueError("unexpected FP32 Metal command schedule")
        if mode not in {"auto", "step", "resident", "specialized", "persistent"}:
            raise ValueError("invalid score mode")
        if mode == "persistent" and record["target"] != "m3-max-metal":
            raise ValueError("persistent scoring requires FP32 Metal")
        executor = mode if mode in {"specialized", "persistent"} else "ggml"
        steps = {
            "step": [1],
            "auto": [1, 8],
            "resident": [8],
            "specialized": [8],
            "persistent": [8],
        }[mode]
        expected = {
            f"jepa: executor={executor} batch=64 history=3 graph_steps={n}"
            for n in steps
        }
        if not run["trace"] or not set(run["trace"]).issubset(expected):
            raise ValueError("dispatch trace disagrees with score mode")
    return series


def schedule(run):
    prefixes = ("cpu_", "apple_", "avx512_", "metal_", "cuda_", "hip_", "gpu_")
    return {key: value for key, value in run.items() if key.startswith(prefixes)}


PAIRED_TARGETS = tuple(PROFILE["targets"])
PAIR_ORDER = (0, 1, 1, 0, 1, 0, 0, 1)
SUSTAINED_ORDER = PAIR_ORDER + tuple(1 - i for i in PAIR_ORDER)


def sustained_pair(record):
    """Check the alternating campaign and keep each build's samples separate."""
    if record["target"] not in PAIRED_TARGETS:
        raise ValueError("unsupported paired target")
    target = PROFILE["targets"][record["target"]]
    runs = audit(dict(record, target_ms=target["median_ms"]), sustained=True)
    if len(runs) != len(SUSTAINED_ORDER):
        raise ValueError("incomplete sustained comparison")
    for key in ("revision", "libjepa_sha256"):
        if runs[0][key] == runs[1][key]:
            raise ValueError(f"identical sustained {key}")
    if len({tuple(r["samples_ms"]) for r in runs}) != len(runs):
        raise ValueError("duplicate sustained samples")
    for index, (run, i) in enumerate(zip(runs, SUSTAINED_ORDER)):
        if (run["order"] != index or run["mode"] != "specialized" or instrumented(run)
                or run["revision"] != runs[i]["revision"]
                or run["libjepa_sha256"] != runs[i]["libjepa_sha256"]
                or schedule(run) != schedule(runs[i]) or run["max_abs"] > 1e-4):
            raise ValueError("mismatched sustained process")
    return runs


def instrumented(run):
    return "metal_timing_ms" in run or "team_user_cycles" in run or "start_ns" in run


def check_challenge(records, initial=None):
    """Require one four-process specialized archive per device from one revision."""
    targets = PROFILE["targets"]
    if len(records) != len(targets) or {r["target"] for r in records} != set(targets):
        raise ValueError("expected one archive per challenge target")
    if len({r["revision"] for r in records}) != 1 or not records[0]["revision"]:
        raise ValueError("challenge revisions differ or are missing")
    if initial is not None:
        if len(initial) != len(targets) or {r["target"] for r in initial} != set(targets):
            raise ValueError("expected one initial archive per challenge target")
        by_target = {r["target"]: r for r in initial}
    seen = set()
    for record in records:
        for field in ("executable_sha256", "libjepa_sha256"):
            if not re.fullmatch("[0-9a-f]{64}", record.get(field, "")):
                raise ValueError(f"missing or invalid {field}")
        runs = audit(record)
        if any(instrumented(r) for r in runs):
            raise ValueError("instrumented runs cannot count toward the challenge")
        if len(runs) != 4 or any(r["mode"] != "specialized" for r in runs):
            raise ValueError("expected four specialized processes per target")
        if initial is not None:
            first = by_target[record["target"]]
            if {k: v for k, v in first.items() if k != "series"} != {
                k: v for k, v in record.items() if k != "series"
            }:
                raise ValueError("initial and warm build metadata differ")
            before = audit(first)
            if len(before) != 1 or before[0]["mode"] != "specialized" or instrumented(before[0]):
                raise ValueError("expected one uninstrumented specialized initial process")
            runs = before + runs
            # Compare dispatch fields without comparing timings or process order.
            if any(schedule(r) != schedule(runs[0]) for r in runs[1:]):
                raise ValueError("initial and warm kernel schedules differ")
        for run in runs:
            samples = tuple(run["samples_ms"])
            if samples in seen:
                raise ValueError("duplicate challenge sample series")
            seen.add(samples)


def continuous_windows(record):
    """Summarize one process without dropping its slower windows."""
    audit(record, continuous=True)
    samples = record["samples_ms"]
    return [statistics.median(samples[i:i + WINDOW_CALLS])
            for i in range(0, CONTINUOUS_CALLS, WINDOW_CALLS)]


def cycle_windows(record):
    """Return window medians of per-call statistics. Preserve paired counter readings."""
    audit(record, cycle_trace=True)
    windows = []
    for start in range(0, CONTINUOUS_CALLS, WINDOW_CALLS):
        window = slice(start, start + WINDOW_CALLS)
        cycles = record["team_user_cycles"][window]
        times = record["team_running_ns"][window]
        windows.append((
            statistics.median(record["samples_ms"][window]),
            statistics.median(sum(row) / len(row) for row in cycles),
            statistics.median(map(max, cycles)),
            statistics.median(sum(row) / len(row) for row in times) / 1e6,
            statistics.median(sum(c) / sum(t) for c, t in zip(cycles, times, strict=True)),
        ))
    return windows


def worker_budget(rows, target_ms, ghz):
    """Optimistic budget for one fully scheduled worker at constant frequency."""
    if not math.isfinite(ghz) or ghz <= 0:
        raise ValueError("expected a positive finite clock in GHz")
    busiest = statistics.median(max(row) for row in rows)
    budget = target_ms * 1e6 * ghz
    return busiest / (target_ms * 1e6), budget, max(0., busiest - budget)


def metal_medians(run):
    rows = run["metal_timing_ms"][5:]
    encode, wait, gpu, *edges = zip(*rows)
    outside = [a - b for a, b in zip(run["samples_ms"], gpu, strict=True)]
    return tuple(statistics.median(col) for col in (encode, wait, gpu, outside, *edges))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument(
        "--challenge",
        action="store_true",
        help="Require a complete single-revision challenge and enforce every median",
    )
    parser.add_argument(
        "--require-target",
        action="store_true",
        help="Fail if any included run misses its median budget",
    )
    parser.add_argument(
        "--initial", type=Path, nargs=len(PROFILE["targets"]), metavar="FILE",
        help="With --challenge, audit matching initial processes separately from the warm gate",
    )
    parser.add_argument(
        "--worker-ghz", type=float,
        help="Estimate the busiest worker's cycle budget at a fixed GHz using team counters",
    )
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument("--sustained", action="store_true", help="Summarize paired CPU or GPU diagnostics")
    diagnostic.add_argument("--continuous", action="store_true", help="Show 960-call windows of one long process")
    diagnostic.add_argument("--cycle-windows", action="store_true", help="Show Zen 4 worker counters by window")
    args = parser.parse_args()
    if (args.sustained or args.continuous or args.cycle_windows) and (args.challenge or args.require_target or args.initial):
        parser.error("diagnostics are separate from latency gates")
    if args.initial and not args.challenge:
        parser.error("--initial requires --challenge")
    groups = defaultdict(list)
    records = []
    for path in args.files:
        try:
            report = json.loads(path.read_text())
            if args.cycle_windows:
                records.append((report, cycle_windows(report)))
                continue
            if args.continuous:
                records.append((report, continuous_windows(report)))
                continue
            if args.sustained:
                for run in sustained_pair(report):
                    groups[report["target"], run["revision"], "sustained"].append(run)
                continue
            records.append(report)
            for run in audit(report):
                mode = run["mode"] + (" (timed)" if instrumented(run) else "")
                groups[report["target"], report["revision"], mode].append(run)
        except (OSError, KeyError, ValueError, TypeError) as e:
            parser.error(f"{path} {e}")
    if args.worker_ghz is not None:
        if not any("team_user_cycles" in run for runs in groups.values() for run in runs):
            parser.error("--worker-ghz requires a CPU team cycle trace")
        if args.challenge or args.require_target or args.initial:
            parser.error("clock scenarios are separate from latency gates")
    if args.cycle_windows:
        print("| Revision | Calls | Score ms | Mean cycles | Max cycles | Mean running ms | Cycles/running ns |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for record, windows in records:
            for i, (ms, mean, peak, running, rate) in enumerate(windows):
                print(f"| {record['revision']} | {i*WINDOW_CALLS+1}-{(i+1)*WINDOW_CALLS} | "
                      f"{ms:.6f} | {mean:.1f} | {peak:.1f} | {running:.6f} | {rate:.5f} |")
        return
    if args.continuous:
        print("| Device | Revision | Median ms | p95 ms | Consecutive 960-call medians (ms) |")
        print("| --- | --- | ---: | ---: | --- |")
        for record, windows in records:
            cells = " / ".join(f"{ms:.3f}" for ms in windows)
            print(f"| {record['target']} | {record['revision']} | {record['median_ms']:.6f} | "
                  f"{record['p95_ms']:.6f} | {cells} |")
        return
    if args.challenge:
        try:
            initial = [json.loads(path.read_text()) for path in args.initial] if args.initial else None
            check_challenge(records, initial)
            if initial:
                print("Initial process medians (ms), excluded from warm gate")
                for record in initial:
                    run = record["series"][0]
                    result = "pass" if run["met_latency_target"] else "miss"
                    print(f'{record["target"]} {run["median_ms"]:.6f} {result}')
                print()
        except (OSError, KeyError, ValueError, TypeError) as e:
            parser.error(str(e))
    print("| Device | Revision | Mode | Median ms | p95 ms | Passed |")
    print("| --- | --- | --- | ---: | ---: | ---: |")
    passed = True
    for (device, revision, mode), runs in groups.items():
        count = sum(r["met_latency_target"] for r in runs)
        passed &= count == len(runs)
        medians = " / ".join(f"{r['median_ms']:.3f}" for r in runs)
        tails = " / ".join(f"{r['p95_ms']:.3f}" for r in runs)
        print(
            f"| {device} | {revision} | {mode} | {medians} | {tails} | {count}/{len(runs)} |"
        )
    for (device, revision, _), runs in groups.items():
        if "team_user_cycles" not in runs[0]:
            continue
        print(f"\n{device} {revision} user cycles per score, median over calls")
        if args.worker_ghz is not None:
            target_ms = PROFILE["targets"][device]["median_ms"]
            cycles = [row for run in runs for row in run["team_user_cycles"]]
            try:
                required, budget, excess = worker_budget(cycles, target_ms, args.worker_ghz)
            except ValueError as error:
                parser.error(str(error))
            print(f"pooled target_ms={target_ms:g} assumed_ghz={args.worker_ghz:g} "
                  f"minimum_ghz={required:.6f} budget_cycles={budget:.1f} "
                  f"cycles_to_remove={excess:.1f}")
        for index, run in enumerate(runs, 1):
            rows = run["team_user_cycles"]
            total = statistics.median(sum(row) for row in rows)
            busiest = statistics.median(max(row) for row in rows)
            summary = f"process={index} sum={total:.1f} busiest={busiest:.1f}"
            if "team_running_ns" in run:
                times = run["team_running_ns"]
                rate = statistics.median(sum(c) / sum(t) for c, t in zip(rows, times))
                summary += f" user_cycles_per_running_ns={rate:.5f}"
            print(summary)
    timed = [(key, runs) for key, runs in groups.items() if "metal_timing_ms" in runs[0]]
    if timed:
        print("\nMetal diagnostics in ms, median of process medians")
        print("\n| Revision | Mode | Encode | Commit and wait | GPU | Wall minus GPU | Before GPU | After GPU |")
        print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for (_, revision, mode), runs in timed:
            columns = list(zip(*(metal_medians(run) for run in runs), strict=True))
            values = " | ".join(f"{statistics.median(c):.6f}" for c in columns)
            if len(columns) == 4:
                values += " | — | —"
            print(f"| {revision} | {mode} | {values} |")
    if (args.require_target or args.challenge) and not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
