"""Check all published timing archives and reject inconsistent reports."""

import json
import math
import statistics
import sys
import tempfile
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import patch

bench = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(bench))
from challenge import TARGETS, check_all, check_backend, collect as collect_challenge, screen_medians
from compare_v1 import compare
from compute_gap import limits, score_work
from cuda_clocks import windows as cuda_windows
from gpu_pair import (
    ORDER,
    action_profile,
    check_action_events,
    check_cuda_clients,
    check_event_samples,
    check_event_series,
    check_projection_error,
    identities,
    projection_profile,
    projection_shapes,
)
from latency import metal_timings, team_counts
from zen_power import validate_trace
from report import (
    CONTINUOUS_CALLS, PROFILE, WINDOW_CALLS, audit, check_challenge, continuous_windows, cycle_windows,
    metal_medians, schedule, sustained_pair, worker_budget,
)


with patch("gpu_pair.subprocess.check_output") as query:
    check_cuda_clients(None)
    query.assert_not_called()
    query.return_value = ""
    check_cuda_clients([])
    query.return_value = "/usr/bin/compositor\n"
    check_cuda_clients(["/usr/bin/compositor"])
    for clients in ("python", "/usr/bin/compositor-helper", "/usr/bin/compositor", "[Unknown]"):
        query.return_value = "/usr/bin/compositor\n" + clients + "\n"
        try:
            check_cuda_clients(["/usr/bin/compositor"])
        except RuntimeError as error:
            if "unexpected NVIDIA compute client" not in str(error):
                raise
        else:
            raise AssertionError("competing compute client accepted")


# A client that appears during the initial score must invalidate collection
# even when the initial snapshot was empty.
with patch("challenge.digest", return_value="probe"), patch(
    "challenge.subprocess.check_output",
    side_effect=["", "GPU, driver", "{}", "worker"],
) as query:
    try:
        collect_challenge(SimpleNamespace(
            backend="cuda", cuda_clients=[], build=bench, model="model",
            reference="reference", revision="1234567", compiler="test",
        ))
    except RuntimeError as error:
        if "unexpected NVIDIA compute client" not in str(error):
            raise
    else:
        raise AssertionError("concurrent client accepted during challenge")
    if query.call_args_list[0] != query.call_args_list[-1]:
        raise AssertionError("client query changed after first score")


def check_rejection(record, **changes):
    modified = deepcopy(record)
    modified.update(changes)
    try:
        audit(modified)
    except ValueError:
        return
    raise AssertionError(f"accepted invalid {list(changes)}")


def check_worker_budget():
    # The busiest worker changes between calls. Pool individual maxima.
    rows = [[6_000_000, 1], [1, 8_000_000]]
    if worker_budget(rows, 2.5, 2.) != (2.8, 5_000_000, 2_000_000):
        raise AssertionError("wrong pooled worker budget")
    if worker_budget(rows, 2.5, 3.)[-1] != 0:
        raise AssertionError("negative savings required")
    for ghz in (0., -1., math.inf, math.nan):
        try:
            worker_budget(rows, 2.5, ghz)
        except ValueError:
            continue
        raise AssertionError("accepted invalid clock")


check_worker_budget()


def check_cuda_timeline():
    data = json.loads((bench / "results/continuous/4090-laptop-20609f2.json").read_text())
    starts = [1_000_000 * (i + 1) for i in range(1920)]
    score = dict(data, calls_per_process=1920, start_ns=starts, samples_ms=[0.5] * 1920,
                 median_ms=0.5, p95_ms=0.5, met_latency_target=False)
    readings = []
    for i in range(8):
        t = starts[240 * i]
        # A read beginning before the window must not affect the median.
        readings.append([t - 1, t + 1, 9999, 9999])
        readings.extend([t + j * 100, t + j * 100 + 1, 1000 + i + j, 9001] for j in (1, 2, 3))
    if cuda_windows(dict(score=score, readings=readings)) != [
            (0.5, 1002 + i, 9001, 3) for i in range(8)]:
        raise AssertionError("clock windows lost alignment")
    for ticks, queries in ((starts[:-1], readings), ([1] * 1920, readings),
                           (starts, readings[:-1]), (starts, readings[::-1])):
        try:
            cuda_windows(dict(score=dict(score, start_ns=ticks), readings=queries))
        except ValueError:
            continue
        raise AssertionError("accepted invalid clock timeline")


check_cuda_timeline()


def check_cuda_clock_archive():
    records = json.loads((bench / "results/cuda-clocks-5791053.json").read_text())
    if len(records) != 5:
        raise AssertionError("incomplete CUDA clock series")
    first = records[0]["score"]
    for record in records:
        score = record["score"]
        if (record["device"] != "NVIDIA GeForce RTX 4090 Laptop GPU"
                or record["driver"] != "620.85.02" or record["compiler"] != "GCC 16.2.1 + NVCC 13.5.79"
                or score["revision"] != "5791053" or score["gpu_attention_pairs"] != 8
                or any(score[k] != first[k] for k in ("build", "executable_sha256", "libjepa_sha256"))
                or schedule(score) != schedule(first) or len(cuda_windows(record)) != 8):
            raise AssertionError("inconsistent CUDA clock series")
    if len({r["score"]["start_ns"][0] for r in records}) != len(records):
        raise AssertionError("repeated CUDA timeline")


check_cuda_clock_archive()


def check_torch_comparison():
    versions = set()
    for device, threads, speedup in (("cpu", 4, 8.80), ("mps", 1, 14.04)):
        data = json.loads((bench / "results/torch" / f"{device}.json").read_text())
        if (data["device"] != device or data["threads"] != threads
                or data["hardware"] != "Apple M3 Max" or data["torch_version"] != "2.15.0"
                or any(data[k] != PROFILE[k] for k in ("model_sha256", "reference_sha256"))):
            raise AssertionError("changed PyTorch comparison setup")
        versions.add(tuple(data[k] for k in ("python", "platform", "weights_sha256",
                                               "config_sha256", "library_sha256")))
        pooled = {"torch": [], "jepa": []}
        order = ("torch", "jepa", "jepa", "torch") * 2
        for engine, row in zip(order, data["series"], strict=True):
            samples = row["samples_ms"]
            if (row["engine"] != engine or row["best"] != 26 or not 0 <= row["max_abs"] < .000084
                    or len(samples) != 120 or any(not math.isfinite(t) or t <= 0
                                                  for t in [row["first_ms"], *samples])
                    or statistics.median(samples) != row["median_ms"]
                    or sorted(samples)[113] != row["p95_ms"]):
                raise AssertionError("invalid PyTorch comparison block")
            pooled[engine].extend(samples)
        ratio = statistics.median(pooled["torch"]) / statistics.median(pooled["jepa"])
        if round(ratio, 2) != speedup:
            raise AssertionError("published PyTorch comparison disagrees with samples")
    if len(versions) != 1:
        raise AssertionError("PyTorch comparison mixed software or weights")


check_torch_comparison()


def check_continuous_windows():
    base = json.loads((bench / "results/m3-max-metal-6e4afa2.json").read_text())
    row = base.pop("series")[0]
    # Eight distinct windows make it possible to catch sorting the samples
    # before splitting them or silently dropping the slower final windows.
    medians = [1., 3., 2., 4., 6., 5., 8., 7.]
    samples = [x for x in medians for _ in range(WINDOW_CALLS)]
    record = dict(base | row, samples_ms=samples, median_ms=4.5, p95_ms=8.,
                  met_latency_target=False, calls_per_process=CONTINUOUS_CALLS)
    if continuous_windows(record) != medians:
        raise AssertionError("continuous windows lost temporal order")
    check_rejection(record)
    for change in ({"series": [row]}, {"samples_ms": samples[:-1]}, {"calls_per_process": 1920},
                   {"mode": "auto"}, {"team_user_cycles": []}, {"max_abs": 0.01},
                   {"first_ms": 0}, {"median_ms": 1.}, {"p95_ms": 6.}, {"met_latency_target": True}):
        try:
            continuous_windows(record | change)
        except ValueError:
            continue
        raise AssertionError(f"accepted invalid continuous diagnostic {list(change)}")



def check_cycle_windows():
    path = bench / "results/challenge/b612f3c/cpu/zen4-cpu-continuous.json"
    base = json.loads(path.read_text())
    rows = [[i * 1000000] * 7 + [i * 3000000] for i in range(1, 9)]
    record = dict(base, team_user_cycles=[row for row in rows for _ in range(WINDOW_CALLS)],
                  team_running_ns=[[1000000] * 8] * CONTINUOUS_CALLS)
    expected = [(ms, sum(row) / 8, max(row), 1., sum(row) / 8e6)
                for ms, row in zip(continuous_windows(base), rows, strict=True)]
    if cycle_windows(record) != expected:
        raise AssertionError("lost worker counts or window order")
    check_rejection(record)
    for fn, bad in [(continuous_windows, record), (cycle_windows, base),
                    (cycle_windows, record | {"team_running_ns": None}),
                    (cycle_windows, record | {"team_user_cycles": rows}),
                    (cycle_windows, record | {"logical_cpus": list(range(1, 9))})]:
        try:
            fn(bad)
        except ValueError:
            continue
        raise AssertionError("mixed instrumented and ordinary continuous scores")



def check_cycle_archives():
    root = bench / "results"
    control = json.loads((root / "challenge/b612f3c/cpu/zen4-cpu-continuous.json").read_text())
    binaries = []
    for tag, median, p95 in [
        ("d20ed88", 2.667151, 2.780096),
        ("bdc2f07-a", 2.688306, 2.772070),
        ("bdc2f07-b", 2.752375, 2.851488),
    ]:
        data = json.loads((root / f"cycles/zen4-cpu-{tag}.json").read_text())
        windows = cycle_windows(data)
        if (len(windows) != 8 or data["revision"] != tag.split("-")[0]
                or abs(data["median_ms"] - median) > 1e-6 or abs(data["p95_ms"] - p95) > 1e-6
                or any(data[k] != control[k] for k in ("libjepa_sha256", "platform", "build", "max_abs"))
                or schedule(data) != schedule(control)):
            raise AssertionError(f"changed Zen 4 cycle diagnostic {tag}")
        binaries.append(data["executable_sha256"])
    if binaries[0] != control["executable_sha256"] or binaries[1] != binaries[2]:
        raise AssertionError("changed cycle benchmark executable")


check_cycle_archives()

check_cycle_windows()

check_continuous_windows()


def check_continuous_archive(revision):
    root = bench / "results"
    seen = set()
    for target in PROFILE["targets"]:
        path = root / "continuous" / f"{target}-{revision}.json"
        data = json.loads(path.read_text())
        if data["target"] != target or data["revision"] != revision:
            raise AssertionError("mislabeled continuous process")
        source = "bias4-0d2256f" if target == "z1-extreme" else "6e4afa2"
        reference = json.loads((root / f"{target}-{source}.json").read_text())
        for key in ("compiler", "platform", "build", "executable_sha256", "driver"):
            if data.get(key) != reference.get(key):
                raise AssertionError(f"continuous {target} changed {key}")
        # CUDA also rebuilt the common translation unit for the HIP change.
        if target != "4090-laptop" and data["libjepa_sha256"] != reference["libjepa_sha256"]:
            raise AssertionError("unexpected continuous runtime")
        if schedule(data) != schedule(reference["series"][0]):
            raise AssertionError("continuous dispatch or workspace changed")
        if target == "zen4-cpu" and data["logical_cpus"] != list(range(8)):
            raise AssertionError("incorrect continuous Zen 4 placement")
        windows = continuous_windows(data)
        over = {i for i, ms in enumerate(windows) if ms > data["target_ms"]}
        expected = {"zen4-cpu": set(range(3, 8)), "4090-laptop": {0}}.get(target, set())
        if over != expected or data["met_latency_target"] != (target != "zen4-cpu"):
            raise AssertionError("continuous window or full-process verdict changed")
        samples = tuple(data["samples_ms"])
        if samples in seen:
            raise AssertionError("duplicate continuous samples")
        seen.add(samples)
        print("checked", path.relative_to(root))


check_continuous_archive("20609f2")


def check_screen_boundary():
    ceiling = 1.5
    above = math.nextafter(ceiling, math.inf)
    for short, long, failed in ((ceiling, ceiling, False), (above, ceiling, True), (ceiling, above, True)):
        rows = [{"median_ms": ceiling}] * 3 + [{"median_ms": short}]
        if screen_medians("fixture", ceiling, "test", rows, long) != failed:
            raise AssertionError("incorrect boundary comparison")


def check_five_devices(revision):
    projected = revision == "b612f3c"
    root = bench / "results/challenge" / revision
    compute_misses = []
    if check_all(root, revision, compute_misses=compute_misses) != ["zen4-cpu"]:
        raise AssertionError("unexpected warm or continuous target verdict")
    if compute_misses != [target for targets in TARGETS.values() for target in targets]:
        raise AssertionError("incorrect compute screen verdict")
    sources = {
        "4090-laptop": "actfusion-8479b72",
        "z1-extreme": "actfusion-8479b72",
        "m3-max-cpu": "finalshift-f4a7906",
        "m3-max-metal": "6e4afa2",
        "zen4-cpu": "dot64-fc2e48f",
    }
    if revision == "a5e7eed" or projected:
        sources.update({
            "4090-laptop": "mlpscratch-a5e7eed",
            "z1-extreme": "mixedspace-f08fbdc",
            "m3-max-cpu": "arena-da8a10b",
            "zen4-cpu": "arena-da8a10b",
        })
    if projected:
        sources.update({"4090-laptop": "headout-b612f3c", "m3-max-metal": "fusedcontrol-6a25d4a"})
    for backend, targets in TARGETS.items():
        records = {p.stem: json.loads(p.read_text()) for p in (root / backend).glob("*.json")}
        for target in targets:
            warm = records[target]
            # Independent GGUF counts from bound.py on the frozen model.
            expected_work = {
                "zen4-cpu": 1_603_948_544,
                "m3-max-cpu": 1_610_033_152,
            }.get(target, 1_620_918_784 if projected else 1_621_443_072)
            if score_work(warm)[0] != expected_work:
                raise AssertionError("challenge work differs from model count")
            if backend in ("cuda", "hip"):
                causal = deepcopy(warm)
                for row in causal["series"]:
                    row["gpu_attention_pairs"] = 8
                if score_work(causal)[0] != 1_620_918_784:
                    raise AssertionError("incorrect visible GPU pair count")
                causal["series"][0].pop("cuda_projected_attention", None)
                del causal["series"][0]["gpu_attention_pairs"]
                try:
                    score_work(causal)
                except ValueError as error:
                    if "mixed GPU attention schedules" not in str(error):
                        raise
                else:
                    raise AssertionError("combined masked and causal GPU bounds")
            first = records[target + "-initial"]["series"][0]
            long = records[target + "-continuous"]
            source = bench / "results" / f"{target}-{sources[target]}.json"
            previous = json.loads(source.read_text())
            if revision == "a5e7eed" and target in ("4090-laptop", "m3-max-cpu", "zen4-cpu"):
                for field in ("libjepa_sha256", "executable_sha256"):
                    if warm[field] != previous[field]:
                        raise AssertionError("challenge differs from paired binaries")
            reference = schedule(previous["series"][0])
            if projected and backend == "hip":
                reference["gpu_attention_pairs"] = 8
            if projected and backend == "cuda":
                for field in ("libjepa_sha256", "executable_sha256"):
                    if warm[field] != previous[field]:
                        raise AssertionError("CUDA challenge differs from projection comparison")
            if schedule(long) != reference:
                raise AssertionError("incorrect challenge kernel or workspace")
            if first["met_latency_target"] != (projected or target != "4090-laptop"):
                raise AssertionError("unexpected initial latency verdict")
            if not all(row["met_latency_target"] for row in warm["series"]):
                raise AssertionError("unexpected warm latency miss")
            windows = continuous_windows(long)
            misses = {i for i, ms in enumerate(windows) if ms > long["target_ms"]}
            expected = {"zen4-cpu": set(range(2, 8)), "4090-laptop": set() if projected else {0}}
            if misses != expected.get(target, set()):
                raise AssertionError("unexpected continuous latency misses")

        def reject(changed, backend=backend):
            try:
                check_backend(backend, changed, revision)
            except ValueError:
                return
            raise AssertionError("accepted a mismatched challenge archive")

        # A consistently stripped trace must not select a legacy work count.
        for target in targets:
            stripped = deepcopy(records)
            for name, record in stripped.items():
                if name.startswith(target):
                    for row in record.get("series", [record]):
                        for field in schedule(row):
                            del row[field]
            reject(stripped)
        target = targets[0]
        key = target + "-continuous"
        reject(records | {key: records[key] | {"libjepa_sha256": "0" * 64}})
        initial = records[target + "-initial"]
        reject(records | {target + "-initial": initial | {"series": records[target]["series"][:1]}})
        if backend == "cpu":
            reject(records | {key: records[key] | {"logical_cpus": list(range(1, 9))}})
            reject(records | {target + "-warmup": initial})
        else:
            products = records["products"]
            reject(records | {"products": products | {"series": products["series"][:-1]}})
            duplicate = products["series"][:]
            duplicate[-1] = duplicate[len(duplicate) // 2 - 1]
            reject(records | {"products": products | {"series": duplicate}})


check_screen_boundary()
check_five_devices("0d417fb")
check_five_devices("a5e7eed")
check_five_devices("b612f3c")


def check_team_counts():
    raw = "team_runtime=0 running_ns=31,64"
    if team_counts(raw, 1, 2, runtime=True) != [[31, 64]]:
        raise AssertionError("incorrect team event times")
    first = "team_sample=0 user_cycles=100,200"
    second = "team_sample=1 user_cycles=300,400"
    text = first + "\n" + second
    if team_counts(text, 2, 2) != [[100, 200], [300, 400]]:
        raise AssertionError("CPU counter order changed")
    for bad in (
        first, text + "\n" + first, text.replace("=1 ", "=0 "),
        text.replace("100,200", "100"), text.replace("400", "0"),
        text.replace("400", "4.0"), text.replace("400", "-400"),
    ):
        try:
            team_counts(bad, 2, 2)
        except ValueError:
            continue
        raise AssertionError("invalid CPU counter samples accepted")


check_team_counts()


def check_metal_timings():
    archive = json.loads((bench / "results/m3-max-metal-channels-61fb40e.json").read_text())
    run = archive.pop("series")[0]
    record = archive | run
    count = PROFILE["iterations"] + 5
    lines = [f"jepa: metal_timing_calls={count}"]
    lines += [f"jepa: metal_timing_ms={i} .01 .5 .4" for i in range(count)]
    rows = metal_timings("\n".join(lines), PROFILE["iterations"])
    check_rejection(record, metal_timing_ms=rows)
    record["build"]["JEPA_METAL_TIMING"] = "ON"
    check_rejection(record)
    audit(record | {"metal_timing_ms": rows})
    extended = [lines[0]] + [line + " .06 .04" for line in lines[1:]]
    edges = metal_timings("\n".join(extended), PROFILE["iterations"])
    current = record | {"metal_timing_ms": edges}
    audit(current)
    if metal_medians(current)[-2:] != (.06, .04):
        raise AssertionError("incorrect Metal host intervals")
    for invalid in ([-.01, .11], [.06, .05], [.1], [float("nan"), .04]):
        check_rejection(record, metal_timing_ms=edges[:-1] + [rows[-1] + invalid])
    check_rejection(record, metal_timing_ms=rows[:-1])
    for invalid in ([0, .5, .4], [.01, .5, float("nan")], [.01, .5, .6], [1, 10, .4]):
        check_rejection(record, metal_timing_ms=rows[:-1] + [invalid])
    for bad in (lines[:-1], lines + lines, lines[:-1] + [lines[-2]], extended[:-1] + [lines[-1]]):
        try:
            metal_timings("\n".join(bad), PROFILE["iterations"])
        except ValueError:
            continue
        raise AssertionError("accepted corrupt Metal trace")


check_metal_timings()


def check_context_samples(run, *, create=False):
    fields = [("first", 16), ("warm", PROFILE["iterations"])]
    if create:
        fields.append(("create", 16))
    for key, n in fields:
        samples = sorted(run[f"{key}_ms"])
        if len(samples) != n or not all(math.isfinite(x) and x > 0 for x in samples):
            raise AssertionError("invalid context samples")
        if (statistics.median(samples) != run[f"{key}_median_ms"]
                or samples[math.ceil(.95 * n) - 1] != run[f"{key}_p95_ms"]):
            raise AssertionError("incorrect context summary")


def check_metal_contexts():
    results = bench / "results"
    data = json.loads((results / "apple-contexts-09710a3.json").read_text())
    base = json.loads((results / "m3-max-metal-sums-fb58013.json").read_text())
    if data["build"]["JEPA_METAL_TIMING"] != "OFF":
        raise AssertionError("instrumented first score")
    old, new = "0d6daa2", "09710a3"
    order = [old, new, new, old, new, old, old, new]
    identities = {old: base["libjepa_sha256"]}
    if len(data["series"]) != 16:
        raise AssertionError("incomplete context comparison")
    for mode in ("specialized", "persistent"):
        runs = [r for r in data["series"] if r["mode"] == mode]
        for i, (run, rev) in enumerate(zip(runs, order, strict=True), 1):
            if run["revision"] != rev or run["order"] != i:
                raise AssertionError("wrong Metal context comparison order")
            if any(run[k] != base[k] for k in ("profile", "model_sha256", "reference_sha256")):
                raise AssertionError("unexpected context workload")
            digest = run["libjepa_sha256"]
            if identities.setdefault(rev, digest) != digest or not 0 <= run["max_abs"] <= 1e-4:
                raise AssertionError("inconsistent context binary or costs")
            expected = ["created"] + ["shared"] * 17 if rev == new else []
            if run["pipeline_trace"] != expected:
                raise AssertionError("missing pipeline reuse")
            check_context_samples(run)
    if identities[old] == identities[new]:
        raise AssertionError("identical context binaries")



def check_model_contexts(label, target, source, candidate=None):
    results = bench / "results"
    base = json.loads((results / source).read_text())
    revisions = ("9354ef1", "0b1afd0") if candidate else ("56abf1e", "fad7768")
    libraries = {0: base["libjepa_sha256"]}
    seen = set()
    for suffix in ("", "-repeat"):
        path = results / f"{label}-contexts{suffix}-{revisions[1]}.json"
        data = json.loads(path.read_text())
        if data["compiler"] != base["compiler"] or data["build"] != base["build"]:
            raise AssertionError("changed context build")
        if data["affinity"] != ("0-7" if target == "zen4-cpu" else None):
            raise AssertionError("wrong context affinity")
        for i, (run, index) in enumerate(zip(data["series"], ORDER, strict=True), 1):
            if run["order"] != i or run["revision"] != revisions[index]:
                raise AssertionError("wrong context process order")
            if any(run[k] != base[k] for k in ("profile", "model_sha256", "reference_sha256", "platform")):
                raise AssertionError("changed context workload")
            if (run["target"] != target or run["threads"] != PROFILE["targets"][target]["threads"]
                    or run["mode"] != "specialized" or run["same_model"] is not True):
                raise AssertionError("unexpected context configuration")
            sha = run["libjepa_sha256"]
            if libraries.setdefault(index, sha) != sha or not 0 <= run["max_abs"] <= 1e-4:
                raise AssertionError("inconsistent context binary or scores")
            events = ["created"] + ["shared"] * 17 if index else []
            if candidate:
                score = candidate if index else base
                if sha != score["libjepa_sha256"]:
                    raise AssertionError("context and native libraries differ")
                for kind in ("weights", "panels", "workspace"):
                    key = f"gpu_{kind}_bytes"
                    if run.get(key) != score["series"][0].get(key):
                        raise AssertionError(f"context and native {kind} sizes differ")
                if run["weights_trace"] != events or run["panels_trace"] != events:
                    raise AssertionError("unexpected GPU allocation lifetime")
            elif run["panel_trace"] != events:
                raise AssertionError("unexpected context sharing")
            for key in ("anchor_first_ms", "warm_context_first_ms"):
                if not math.isfinite(run[key]) or run[key] <= 0:
                    raise AssertionError("invalid first score")
            check_context_samples(run, create=candidate is not None)
            seen.add(tuple(run["first_ms"]))
    if len(seen) != 2 * len(ORDER) or libraries[0] == libraries[1]:
        raise AssertionError("duplicate context samples or binaries")


check_metal_contexts()
check_model_contexts("apple-cpu", "m3-max-cpu", "continuous/m3-max-cpu-20609f2.json")
check_model_contexts("x86", "zen4-cpu", "zen4-cpu-coordinate-4fee84b.json")


def check_metal_comparisons():
    a, b = "specialized", "persistent"
    order = [a, b, b, a, b, a, a, b]
    for rev, width in (("58c4b92", 3), ("90771d8", 5)):
        path = bench / "results" / f"m3-max-metal-timing-{rev}.json"
        data = json.loads(path.read_text())
        runs = audit(data)
        if data["revision"] != rev or [r["mode"] for r in runs] != order:
            raise AssertionError("incorrect Metal timing comparison")
        for run in runs:
            if len(run["metal_timing_ms"][0]) != width:
                raise AssertionError("missing Metal timing columns")
            if run["mode"] == "specialized" and run["metal_indirect_commands"] != 118:
                raise AssertionError("expected recorded score")
        if len({tuple(run["samples_ms"]) for run in runs}) != 8:
            raise AssertionError("duplicate Metal timing series")


check_metal_comparisons()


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
        if "gpu_action_rows" in run:
            audit(record | {"gpu_modulation_grids": 1})
            for size in (True, 0, -16, 8, 16.0, None):
                check_rejection(record, gpu_workspace_bytes=size)
            for bad in (True, 1.0, 0, 2, None):
                check_rejection(record, gpu_modulation_grids=bad)
        else:
            check_rejection(record, gpu_modulation_grids=1)
            check_rejection(record, gpu_workspace_bytes=1024)
        if record["target"] in ("m3-max-cpu", "zen4-cpu") and record["mode"] == "specialized":
            audit(record | {"cpu_workspace_bytes": 1024})
            for bad in (True, 0, -4, 7, 4.0, None):
                check_rejection(record, cpu_workspace_bytes=bad)
        else:
            check_rejection(record, cpu_workspace_bytes=1024)
        if "metal_action_rows" in record:
            audit(record | {"metal_workspace_bytes": 1024})
            for bad in (True, 0, -4, 7, 4.0, None):
                check_rejection(record, metal_workspace_bytes=bad)
        else:
            check_rejection(record, metal_workspace_bytes=1024)
        if "hip_mlp_direct_depth" in record:
            audit(record | {"hip_mlp_split_group": 8})
            for bad in (True, 4, 8.0, None):
                check_rejection(record, hip_mlp_split_group=bad)
        else:
            check_rejection(record, hip_mlp_split_group=8)
        if "hip_output_tile" in record:
            audit(record | {"hip_mlp_direct_depth": 32})
            for bad in (True, 16, 32.0, None):
                check_rejection(record, hip_mlp_direct_depth=bad)
        else:
            check_rejection(record, hip_mlp_direct_depth=32)
        if "hip_qkv_queries" in record:
            audit(record | {"hip_output_tile": [16, 4]})
            for bad in ([8, 4], [16.0, 4], [16, 16], None):
                check_rejection(record, hip_output_tile=bad)
        else:
            check_rejection(record, hip_output_tile=[16, 4])
        if record["target"] == "zen4-cpu" and record["mode"] == "specialized":
            # Schema controls only. Do not write synthetic timings to the archive.
            prefix = {
                k: v for k, v in record.items()
                if not k.startswith("avx512_") and k not in ("team_user_cycles", "team_running_ns")
            } | {
                "avx512_action_rows": [66, 72],
                "avx512_prefix_rows": [[10, 16, 12], [17, 24, 18]],
            }
            audit(prefix)
            audit(prefix | {"avx512_prefix_rows": [[10, 16, 10], [17, 24, 17]]})
            unpadded = [[10, 10, 10], [17, 17, 17]]
            audit(prefix | {"avx512_prefix_rows": unpadded, "avx512_action_rows": [66, 66]})
            shared = prefix | {
                "avx512_prefix_rows": unpadded, "avx512_action_rows": [66, 66],
                "avx512_condition_rows": 4, "avx512_kv_rows": [10, 17],
                "avx512_first_queries": [9, 16],
            }
            audit(shared)
            for field in ("avx512_condition_rows", "avx512_kv_rows", "avx512_first_queries"):
                check_rejection({k: v for k, v in shared.items() if k != field})
            for bad in ([10, 17.0], [24, 24], None):
                check_rejection(shared, avx512_kv_rows=bad)
            for bad in ([9.0, 16], [16, 16], None):
                check_rejection(shared, avx512_first_queries=bad)
            check_rejection(prefix, avx512_prefix_rows=unpadded)
            check_rejection(prefix, avx512_prefix_rows=[[10, 16, 10], [17, 24, 18]])
            for bad in (66, [66, 66], [66.0, 72], [72, 72], None):
                check_rejection(prefix, avx512_action_rows=bad)
            for bad in ([[10, 12, 16], [17, 18, 24]], [[10, 16, 12], [17, 24, 18.0]], None):
                check_rejection(prefix, avx512_prefix_rows=bad)
        else:
            check_rejection(record, avx512_action_rows=[66, 72],
                            avx512_prefix_rows=[[10, 16, 12], [17, 24, 18]])
        for backend, name in (("cuda", "4090-laptop"), ("hip", "z1-extreme")):
            key = f"{backend}_qkv_queries"
            check_rejection(record, **{key: 4})
            check_rejection(record, **{key: 3.0})
            if record["target"] != name or "gpu_mlp_rows" not in record:
                check_rejection(record, **{key: 3})
        gpu_rows = [[66, 96], [129, 160]]
        if record["target"] in ("4090-laptop", "z1-extreme") and run["mode"] == "specialized":
            audit(record | {"gpu_mlp_rows": gpu_rows})
            for invalid in (9, 8.0, True, None):
                check_rejection(record, gpu_attention_pairs=invalid)
            check_rejection(record, gpu_mlp_rows=[[66, 80], [129, 136]])
            check_rejection(record, gpu_mlp_rows=[[66, 96.0], [129, 160]])
        else:
            check_rejection(record, gpu_mlp_rows=gpu_rows)
        trace = ["jepa: executor=persistent batch=64 history=3 graph_steps=8"]
        if record["target"] == "m3-max-metal":
            direct = record.copy()
            direct.pop("metal_indirect_commands", None)
            direct.pop("metal_action_rows", None)
            direct.pop("metal_attention_pairs", None)
            for invalid in (True, 8.0, 9, None):
                check_rejection(record, metal_attention_pairs=invalid)
            direct.pop("metal_workspace_bytes", None)
            direct.pop("metal_qkv_queries", None)
            direct.pop("metal_mlp_rows", None)
            direct.pop("metal_residency", None)
            direct.pop("metal_condition_pipelines", None)
            direct.pop("metal_fixed_products", None)
            direct.pop("metal_fused_attention", None)
            persistent = direct | {"mode": "persistent", "trace": trace}
            audit(persistent)
            audit(persistent | {"metal_qkv_queries": 4})
            audit(persistent | {"metal_qkv_queries": 3})
            check_rejection(persistent, metal_action_rows=[514, 528])
            for bad in (None, 514, [514, 544], [514.0, 528], [528, 528]):
                check_rejection(persistent, metal_qkv_queries=3, metal_action_rows=bad)
            check_rejection(persistent, metal_qkv_queries=2)
            check_rejection(persistent, metal_qkv_queries=4, metal_indirect_commands=0)
            if record["mode"] == "specialized":
                compact = direct | {"metal_indirect_commands": 118, "metal_qkv_queries": 4}
                audit(compact)
                rows = [[66, 80], [129, 136]]
                shared = compact | {"metal_mlp_rows": rows}
                audit(shared)
                specialized = shared | {"metal_condition_pipelines": 5}
                audit(specialized)
                audit(specialized | {"metal_fixed_products": 35})
                fused = specialized | {
                    "metal_fused_attention": 16, "metal_qkv_queries": 3,
                    "metal_indirect_commands": 102, "metal_fixed_products": 19,
                }
                audit(fused)
                audit(fused | {"metal_residency": "queue"})
                audit(specialized | {
                    "metal_fused_attention": 16, "metal_qkv_queries": 3,
                    "metal_indirect_commands": 0,
                })
                for bad in (True, 16.0, 0, 8, 15, 17):
                    check_rejection(fused, metal_fused_attention=bad)
                check_rejection(fused, metal_qkv_queries=4)
                check_rejection(fused, metal_fixed_products=35)
                check_rejection(fused, metal_indirect_commands=118)
                check_rejection(specialized, metal_indirect_commands=102)
                check_rejection(persistent, metal_fused_attention=16)
                check_rejection(shared, metal_fixed_products=35)
                check_rejection(specialized, metal_indirect_commands=0, metal_fixed_products=35)
                for bad in (True, 35.0, 0, 32, 36):
                    check_rejection(specialized, metal_fixed_products=bad)
                check_rejection(direct, metal_condition_pipelines=5)
                check_rejection(persistent, metal_qkv_queries=4, metal_condition_pipelines=5)
                for bad in (True, 5.0, 1, 4, 6):
                    check_rejection(shared, metal_condition_pipelines=bad)
                for policy in ("encoder", "queue"):
                    audit(shared | {"metal_residency": policy})
                    check_rejection(shared, metal_residency=policy, metal_indirect_commands=0)
                    check_rejection(compact, metal_residency=policy)
                for policy in (True, None, "direct", ""):
                    check_rejection(shared, metal_residency=policy)
                check_rejection(direct, metal_mlp_rows=rows)
                check_rejection(persistent, metal_qkv_queries=4, metal_mlp_rows=rows)
                for bad in ([[66, 72], [129, 136]], [[66.0, 80], [129, 136]], [[66, 80]]):
                    check_rejection(compact, metal_mlp_rows=bad)
                audit(compact | {"metal_indirect_commands": 0})
                for value in (True, 4.0, 3, 5, 6):
                    check_rejection(compact, metal_qkv_queries=value)
                check_rejection(compact, metal_indirect_commands=125)
                check_rejection(direct, metal_qkv_queries=4)
                for count in (0, 118, 125):
                    audit(direct | {"metal_indirect_commands": count})
                for count in (True, 117, 119, 124, 126, 166, 173):
                    check_rejection(record, metal_indirect_commands=count)
            check_rejection(record, mode="specialized", trace=trace)
        else:
            check_rejection(record, metal_indirect_commands=125)
            check_rejection(record, metal_qkv_queries=4)
            check_rejection(record, mode="persistent", trace=trace)
        if record["target"] == "m3-max-cpu" and record["mode"] == "specialized":
            for value in (8.0, True, 6, 9, 10):
                check_rejection(record, apple_attention_pairs=value)
        else:
            check_rejection(record, apple_attention_pairs=8)
        if "apple_attention_pairs" in run:
            for rows in ([[18, 20], [33, 32]], [[18.0, 20], [33, 36]], [[20, 20], [36, 36]]):
                check_rejection(record, apple_prefix_rows=rows)
        else:
            check_rejection(record, apple_prefix_rows=[[18, 20], [33, 36]])
        if "apple_prefix_rows" in run:
            for rows in (True, 130.0, 128, 132, 160):
                check_rejection(record, apple_action_rows=rows)
        else:
            check_rejection(record, apple_action_rows=130)
        if "apple_action_rows" in run:
            for rows in (True, 4.0, 1, 8):
                check_rejection(record, apple_condition_rows=rows)
        else:
            check_rejection(record, apple_condition_rows=4)
        if "apple_condition_rows" in run:
            for rows in ([18, 33.0], [20, 36], [18, 48], None, 18):
                check_rejection(record, apple_qkv_rows=rows)
        else:
            check_rejection(record, apple_qkv_rows=[18, 33])
        if "apple_qkv_rows" in run:
            for queries in ([18, 33] + [16.0] * 6, [16] * 8, [18, 33], None, 16):
                check_rejection(record, apple_last_queries=queries)
        else:
            check_rejection(record, apple_last_queries=[18, 33] + [16] * 6)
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


def check_wide_product(backend, target):
    results = bench / "results"
    product = json.loads((results / f"{backend}-products-ecd0e95.json").read_text())
    score = json.loads((results / f"{target}-ecd0e95.json").read_text())
    expected = [backend, backend + "-packed", backend + "-tiled"] * 2 + [backend + "-wide"] * 2
    if [run["target"] for run in product["series"]] != expected:
        raise AssertionError("incorrect wide product schedule")
    if len(audit(score)) != 4 or not all(r["met_latency_target"] for r in score["series"]):
        raise AssertionError("wide product comparison requires four passing score processes")
    original = product | {"series": product["series"][:-2]}
    old_threshold, old_ratios = limits(original, score)
    threshold, ratios = limits(product, score)
    if min(ratios) <= 1.5:
        raise AssertionError("archived products no longer exclude the 1.5x claim")
    if backend == "hip" and (max(old_ratios) > 1.5 or threshold >= old_threshold):
        raise AssertionError("wide HIP product should change the verdict")
    if backend == "cuda" and threshold != old_threshold:
        raise AssertionError("packed BLAS should remain the fastest CUDA product")
    unknown = product["series"][-1] | {"target": backend + "-unknown"}
    for bad in (product["series"][-2:], product["series"] + [unknown]):
        try:
            limits(product | {"series": bad}, score)
        except ValueError:
            continue
        raise AssertionError("accepted incomplete or unrecognized product family")


check_wide_product("cuda", "4090-laptop")
check_wide_product("hip", "z1-extreme")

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


def check_cuda_schedules():
    # Keep both the clock-sensitive runs and the per-process preconditioning.
    # Every process must use the same harness, inputs and build settings.
    a, b, c = "08890c9", "ea668b3", "84ecada"
    order = [a, b, c, c, b, a, c, b, a, a, b, c]
    configs, libraries = [], {}
    for label, interval in (("pair", 6), ("warm", 1)):
        observed = []
        for revision in (a, b, c):
            path = bench / "results" / f"4090-laptop-{label}-{revision}.json"
            record = json.loads(path.read_text())
            if (
                record["revision"] != revision
                or record["target"] != "4090-laptop"
                or record["product_interval_processes"] != interval
                or libraries.setdefault(revision, record["libjepa_sha256"])
                != record["libjepa_sha256"]
            ):
                raise AssertionError(f"mismatched CUDA run {path.name}")
            configs.append(
                [record[k] for k in ("platform", "compiler", "driver", "build", "executable_sha256")]
            )
            for run in audit(record):
                if run["mode"] != "specialized" or run["post_sm_mhz"] <= 0:
                    raise AssertionError(f"invalid CUDA process {path.name}")
                observed.append((run["order"], revision))
        if sorted(observed) != list(enumerate(order, 1)):
            raise AssertionError("incomplete or reordered CUDA comparison")
        path = bench / "results" / f"cuda-products-{label}-{c}.json"
        products = json.loads(path.read_text())
        expected = ["cuda", "cuda-packed", "cuda-tiled"] * (len(order) // interval)
        if [r["target"] for r in products["series"]] != expected:
            raise AssertionError("incorrect product preconditioning schedule")
    if len(set(libraries.values())) != 3 or any(v != configs[0] for v in configs):
        raise AssertionError("CUDA comparison requires three builds and a common harness")


check_cuda_schedules()


def check_pairs(target, experiment, before, after, mode="specialized"):
    results = bench / "results"
    records = [
        json.loads((results / f"{target}-{experiment}-{rev}.json").read_text())
        for rev in (before, after)
    ]
    for data, revision in zip(records, (before, after)):
        if data["target"] != target or data["revision"] != revision:
            raise AssertionError(f"mislabeled {experiment} comparison")
        if any(run["mode"] != mode for run in audit(data)):
            raise AssertionError(f"unexpected {experiment} dispatch")
    if records[0]["libjepa_sha256"] == records[1]["libjepa_sha256"]:
        raise AssertionError(f"duplicate {experiment} comparison library")
    for field in ("build", "executable_sha256", "compiler", "driver", "platform", "affinity"):
        if records[0].get(field) != records[1].get(field):
            raise AssertionError(f"mismatched {experiment} comparison {field}")
    order = sorted((r["order"], i) for i, d in enumerate(records) for r in audit(d))
    if order != list(enumerate([0, 1, 1, 0, 1, 0, 0, 1], 1)):
        raise AssertionError(f"incorrect {experiment} comparison order")
    return records[1]


def check_projection_capture():
    archive = json.loads((bench / "results/hip-kernels-frame64-28f138e.json").read_text())
    rows = archive["series"]
    score = json.loads((bench / "results/z1-extreme-frame64-28f138e.json").read_text())

    def capture(error, series):
        output = "\n".join(map(json.dumps, series))
        result = CompletedProcess([], 0, output, f"max_abs={error}\n")
        return projection_profile(result, "hip", score["series"][0])

    if capture(2e-5, rows) != dict(max_abs=2e-5, series=rows):
        raise AssertionError("projection capture changed the measurements")
    for error, series in [
        ("nan", rows), ("inf", rows), (-1, rows), (2.001e-5, rows),
        (0, []), (0, rows[1:]), (0, rows[:-1]), (0, rows + rows[:1]),
        (0, [rows[0] | {"median_us": 0}, *rows[1:]]),
        (0, [rows[0] | {"samples_us": [True] * 120, "median_us": 1, "p95_us": 1}, *rows[1:]]),
    ]:
        try:
            capture(error, series)
        except ValueError:
            continue
        raise AssertionError("accepted invalid GPU projection measurements")


check_projection_capture()


def check_hip_projection_order(data, revision):
    check_projection_error(data["max_abs"])
    if data["revision"] != revision:
        raise AssertionError("incorrect HIP query profile")
    variants = ("qkv", "qkv_skip_one", "qkv_skip_two")
    schedule = [name for order in permutations(variants) for name in order]
    for name, row in zip(schedule, data["series"], strict=True):
        if row["kernel"] != name or row["rows"] != 192:
            raise AssertionError("incorrect HIP projection order")
        check_event_samples(row)


check_hip_projection_order(
    json.loads((bench / "results" / "hip-kernels-order-9d612cf.json").read_text()), "9d612cf"
)


def check_metal_kernel_samples(
    revision, *, residuals=False, finish=False, products=None, attention=False, action_rows=640
):
    label = f"{products}-{revision}" if products else revision
    path = bench / f"results/metal-kernels-{label}.json"
    data = json.loads(path.read_text())
    expected = {
        ("output", 64): 8, ("output", 192): 4,
        ("qkv", 192): 1, ("qkv_last", 192): 1,
        ("action", action_rows): 1, ("modulation", action_rows): 1,
        ("attention", 192): 1, ("attention", 64): 1,
        **{("fused_ffn", rows): 16 for rows in (64, 80, 136, 192)},
    }
    if residuals:
        expected.update({
            ("prepare", action_rows): 1,
            ("history_initial", 192): 16, ("history_rotate", 192): 16,
            ("attention_residual", 192): 4, ("attention_residual", 64): 8,
            ("mlp_shared_two", 192): 16, ("mlp_shared_one", 192): 16,
            ("mlp_residual", 192): 16, ("mlp_residual", 64): 16,
        })
    if finish:
        expected["finish", 64] = 16
    if attention:
        expected.update({("qkv_attention", rows): 1 for rows in (64, 192)})
    if (
        data["revision"] != revision or data["device"] != "Apple M3 Max"
        or data["precision"] != "FP32" or data["warmups"] != 4
        or len(data["series"]) != 4
    ):
        raise AssertionError("incorrect Metal kernel experiment")
    seen = set()
    for series in data["series"]:
        check_event_series(series, set(expected))
        for row in series:
            key = row["kernel"], row["rows"]
            if type(row["parts"]) is not int or row["parts"] != expected[key]:
                raise AssertionError("unexpected Metal partition count")
            limit = {"fused_ffn": 2e-5, "finish": 1e-4}.get(row["kernel"], 1e-5)
            error = row["max_abs"]
            if type(error) not in (float, int) or not 0 <= error <= limit:
                raise AssertionError("incorrect Metal kernel output")
            samples = tuple(row["samples_us"])
            if samples in seen:
                raise AssertionError("duplicate Metal kernel samples")
            seen.add(samples)
    return data


def check_matched_products():
    generic, fixed = (
        check_metal_kernel_samples("a7ec07a", residuals=True, finish=True, products=kind)
        for kind in ("generic", "fixed")
    )
    for key in ("executable_sha256", "shader_sha256", "platform", "os_build", "compiler", "flags"):
        if generic[key] != fixed[key]:
            raise AssertionError("inconsistent Metal product control")
    seen = set()
    reference = None
    for config, label, positions in (
        (generic, "generic", [1, 4, 6, 7]), (fixed, "fixed", [2, 3, 5, 8])
    ):
        if config["products"] != label or config["order"] != positions:
            raise AssertionError("invalid Metal product order")
        for series in config["series"]:
            shapes = [(r["kernel"], r["rows"], r["parts"]) for r in series]
            if reference is None:
                reference = shapes
            if shapes != reference:
                raise AssertionError("different Metal kernel order")
            for row in series:
                times = tuple(row["samples_us"])
                if times in seen:
                    raise AssertionError("reused Metal kernel samples")
                seen.add(times)


check_matched_products()


check_metal_kernel_samples("ed03d1a")
check_metal_kernel_samples("b74dac5", residuals=True)
check_metal_kernel_samples("95f5db8", residuals=True)
check_metal_kernel_samples("3474a37", residuals=True, finish=True)
check_metal_kernel_samples("9f2a81f", residuals=True, finish=True)
check_metal_kernel_samples("dbceb29", residuals=True, finish=True)
check_metal_kernel_samples("2bc3961", residuals=True, finish=True, attention=True)
check_metal_kernel_samples("ef4c1d4", residuals=True, finish=True, attention=True)
check_metal_kernel_samples("b7cf673", residuals=True, finish=True, attention=True, action_rows=528)


def check_gpu_events(backend, label, score, wide=False, prefix=False, compact=False):
    results = bench / "results"
    events = json.loads((results / f"{backend}-kernels-{label}.json").read_text())
    for field in ("revision", "compiler", "driver", "platform"):
        if events.get(field) != score.get(field):
            raise AssertionError(f"mismatched GPU event configuration {field}")
    # Early timing archives predate the projection error field.
    legacy = ("mlp-", "rows-", "history-", "queries-")
    if not label.startswith(legacy) or "max_abs" in events:
        check_projection_error(events["max_abs"])
        if events["device"] != score["device"]:
            raise AssertionError("unexpected projection device")
    action_rows = {run.get("gpu_action_rows", [640, 640])[1] for run in audit(score)}
    grids = {run.get("gpu_modulation_grids", 2) for run in audit(score)}
    if len(action_rows) != 1 or len(grids) != 1:
        raise AssertionError("mixed GPU projection schedules")
    expected = projection_shapes(
        backend, wide=wide, prefix=prefix, compact=compact, action_rows=action_rows.pop(),
        paired=grids.pop() == 1,
        projected="cuda_projected_attention" in score["series"][0],
        prefix_tile=score["series"][0].get("gpu_mlp_rows", [[66, 96]])[0][1] - 64,
    )
    check_event_series(events["series"], expected)
    if score["series"][0].get("gpu_action_grids") == 1:
        check_action_events(events["action_comparison"])
    return events


def check_gpu_queries(backend, target, old, new):
    key = f"{backend}_qkv_queries"
    results = bench / "results"
    score = check_pairs(target, "queries", old, new)
    check_gpu_events(backend, f"queries-{new}", score, wide=True, prefix=True, compact=True)
    idle = json.loads((results / f"{target}-idle-{new}.json").read_text())
    if len(audit(idle)) != 4 or any(score[k] != idle[k] for k in score.keys() - {"series"}):
        raise AssertionError("incorrect compact GPU idle build")
    if any(run.get(key) != 3 for run in audit(score) + audit(idle)):
        raise AssertionError("missing compact GPU dispatch")
    base = json.loads((results / f"{target}-queries-{old}.json").read_text())
    prior = json.loads((results / f"{target}-history-e323592.json").read_text())
    if base["libjepa_sha256"] != prior["libjepa_sha256"] or any(
        key in run or "gpu_mlp_rows" not in run for run in audit(base)
    ):
        raise AssertionError("wrong GPU query baseline")
    product = json.loads((results / f"{backend}-products-queries-{new}.json").read_text())
    full = deepcopy(score)
    for run in full["series"]:
        del run[key]
    ratio = limits(product, score)[0] / limits(product, full)[0]
    saved = 64 * 8 * (3 * 2 * 64 * 256 + 3 * 4 * 256)
    if not math.isclose(ratio, (1686798336 - saved) / 1686798336):
        raise AssertionError("wrong compact GPU query work")


check_gpu_queries("cuda", "4090-laptop", "e323592", "c196d26")
check_gpu_queries("hip", "z1-extreme", "c196d26", "95b8716")


for backend, target in (("hip", "z1-extreme"), ("cuda", "4090-laptop")):
    candidate = check_pairs(target, "history", "e3682f6", "e323592")
    if any(run.get("gpu_mlp_rows") != [[66, 96], [129, 160]] for run in audit(candidate)):
        raise AssertionError("missing compact GPU MLP dispatch")
    check_gpu_events(backend, "history-e323592", candidate, wide=True, prefix=True)
    results = bench / "results"
    idle = json.loads((results / f"{target}-idle-e323592.json").read_text())
    if (
        len(audit(idle)) != 4
        or any(candidate[key] != idle[key] for key in candidate.keys() - {"series"})
        or any("gpu_mlp_rows" not in run for run in idle["series"])
    ):
        raise AssertionError("unmatched idle GPU comparison")
    base = json.loads((results / f"{target}-history-e3682f6.json").read_text())
    original = json.loads((results / f"{target}-sequence-e3682f6.json").read_text())
    if base["libjepa_sha256"] != original["libjepa_sha256"] or any(
        "gpu_mlp_rows" in run for run in audit(base)
    ):
        raise AssertionError("incorrect GPU history baseline")
    product = json.loads((results / f"{backend}-products-history-e323592.json").read_text())
    full = deepcopy(candidate)
    for run in full["series"]:
        del run["gpu_mlp_rows"]
    ratio = limits(product, candidate)[0] / limits(product, full)[0]
    if not math.isclose(ratio, 1686798336 / (1686798336 + 189 * 2 * 2 * 64 * 2048)):
        raise AssertionError("incorrect GPU history work count")
    candidate = check_pairs(target, "mlp", "84ecada", "f9e32bd")
    check_gpu_events(backend, "mlp-f9e32bd", candidate)
    candidate = check_pairs(target, "rows", "ecd0e95", "6c1f09e")
    results = bench / "results"
    base = json.loads((results / f"{target}-rows-ecd0e95.json").read_text())
    original = json.loads((results / f"{target}-ecd0e95.json").read_text())
    if base["libjepa_sha256"] != original["libjepa_sha256"]:
        raise AssertionError("incorrect baseline library for the MLP tile comparison")
    check_gpu_events(backend, "rows-ecd0e95", base, wide=True)
    check_gpu_events(backend, "rows-6c1f09e", candidate, wide=True)
    products = json.loads((results / f"{backend}-products-rows-6c1f09e.json").read_text())
    order = [backend, backend + "-packed", backend + "-tiled"] * 4 + [backend + "-wide"] * 2
    if [r["target"] for r in products["series"]] != order:
        raise AssertionError("incorrect product order for the MLP tile comparison")

def check_pair_inputs():
    with tempfile.TemporaryDirectory() as tmp:
        a, b = [Path(tmp) / name for name in ("before", "after")]
        for root in (a, b):
            root.mkdir()
            for name in ("jepa-bench", "libjepa.so", "test-gpu-projection", "CMakeCache.txt"):
                (root / name).write_bytes(b"same")
        (b / "jepa-gpu-product").write_bytes(b"probe")
        for library, executable in ((b"same", b"same"), (b"new", b"different")):
            (b / "libjepa.so").write_bytes(library)
            (b / "jepa-bench").write_bytes(executable)
            try:
                identities([a, b])
            except ValueError:
                continue
            raise AssertionError("accepted stale libraries or a different benchmark")
        (b / "jepa-bench").write_bytes(b"same")
        identities([a, b])


def check_gpu_pair(backend, target, label, before, after):
    results = bench / "results"

    def read(name):
        return json.loads((results / f"{name}.json").read_text())

    candidate = check_pairs(target, label, before, after)
    baseline = read(f"{target}-{label}-{before}")
    products = read(f"{backend}-products-{label}-{after}")
    expected = [backend, backend + "-packed", backend + "-tiled"] * 4 + [backend + "-wide"] * 2
    if [r["target"] for r in products["series"]] != expected:
        raise AssertionError("incorrect paired product order")
    for score in (baseline, candidate):
        rev = score["revision"]
        check_gpu_events(backend, f"{label}-{rev}", score, wide=True)
        events = read(f"{backend}-kernels-{label}-{rev}")
        if backend == "cuda" and any(r["post_sm_mhz"] <= 0 for r in score["series"]):
            raise AssertionError("missing post-run clock")
        if score is baseline or backend == "hip":
            # The rerun must use the binaries from the earlier MLP tile experiment.
            for current, name in ((score, target), (events, f"{backend}-kernels")):
                original = read(f"{name}-rows-{rev}")
                for key in ("executable_sha256", "libjepa_sha256", "build"):
                    if original.get(key) != current.get(key):
                        raise AssertionError(f"mismatched {name} rerun at {rev}")


check_pair_inputs()
if ORDER != (0, 1, 1, 0, 1, 0, 0, 1):
    raise AssertionError("paired runner changed the archived experiment order")
check_gpu_pair("cuda", "4090-laptop", "frames", "6c1f09e", "0c03bd3")
check_gpu_pair("hip", "z1-extreme", "verify", "ecd0e95", "6c1f09e")


def check_zen_panels():
    results = bench / "results"
    before, after = "beadd36", "d44d971"
    new = check_pairs("zen4-cpu", "panels", before, after)
    old = json.loads((results / f"zen4-cpu-panels-{before}.json").read_text())
    original = json.loads((results / f"zen4-cpu-{before}.json").read_text())
    if old["libjepa_sha256"] != original["libjepa_sha256"] or old["affinity"] != "0-7":
        raise AssertionError("incorrect Zen 4 baseline or affinity")
    # Zen 4 includes an initial diagnostic before the paired sequence.
    check_sustained("zen4-panels", old, new, diagnostic=True)


def check_sustained(label, old, new, *, diagnostic=False, reverse_repeat=False):
    path = bench / "results" / "sustained" / f"{label}.json"
    sustained = json.loads(path.read_text())
    for key in old.keys() - {"revision", "libjepa_sha256", "target_ms", "series"}:
        if sustained[key] != old[key] or sustained[key] != new[key]:
            raise AssertionError(f"mismatched sustained measurement {key}")
    # Keep the challenge at 120 calls and audit these longer runs separately.
    expected = ([new] if diagnostic else []) + [(old, new)[i] for i in ORDER]
    if reverse_repeat:
        expected.extend((new, old)[i] for i in ORDER)
    audit_sustained_runs(label, sustained, expected)
    if reverse_repeat and old["target"] != "m3-max-metal":
        check_rejection(sustained, target_ms=old["target_ms"])
        try:
            sustained_pair(old)
        except ValueError:
            pass
        else:
            raise AssertionError("accepted challenge as a sustained comparison")


def audit_sustained_runs(label, sustained, expected):
    runs = sustained["series"]
    if len(runs) != len(expected) or sustained["calls_per_process"] != 1920:
        raise AssertionError("incomplete sustained campaign")
    for index, (run, source) in enumerate(zip(runs, expected)):
        values = run["samples_ms"]
        if (
            run["order"] != index
            or not math.isfinite(run["first_ms"])
            or run["first_ms"] <= 0
            or run["revision"] != source["revision"]
            or run["libjepa_sha256"] != source["libjepa_sha256"]
            or run["best"] != 26
            or not 0 <= run["max_abs"] <= 1e-4
            or len(values) != 1920
            or not all(math.isfinite(x) and x > 0 for x in values)
            or not math.isclose(statistics.median(values), run["median_ms"], abs_tol=1e-6)
            or not math.isclose(sorted(values)[1823], run["p95_ms"], abs_tol=1e-6)
        ):
            raise AssertionError(f"invalid sustained {label} run {index}")


def check_zen_prefix():
    label = "zen4-cpu-prefix"
    old = json.loads((bench / f"results/{label}-ba7b43a.json").read_text())
    new = check_pairs("zen4-cpu", "prefix", "ba7b43a", "e620b4a")
    for source, enabled in ((old, False), (new, True)):
        if source["affinity"] != "0-7":
            raise AssertionError("unexpected Zen prefix affinity")
        for run in audit(source):
            rows = [[10, 16, 12], [17, 24, 18]] if enabled else None
            actions = [66, 72] if enabled else None
            if run.get("avx512_prefix_rows") != rows or run.get("avx512_action_rows") != actions:
                raise AssertionError("unexpected Zen prefix schedule")
    check_sustained(label, old, new)


check_zen_prefix()


def check_paired_duration(label, baseline, candidate):
    check_sustained(label, baseline, candidate, reverse_repeat=True)
    comparison = json.loads((bench / "results" / "sustained" / f"{label}.json").read_text())
    for row in sustained_pair(comparison):
        origin = baseline if row["revision"] == baseline["revision"] else candidate
        if schedule(row) != schedule(origin["series"][0]):
            raise AssertionError("sustained dispatch changed")
    return comparison


def check_cpu_storage(target, records):
    reference = schedule(records[0]["series"][0])
    if target == "m3-max-cpu":
        workers, actions, width = 4, 130, 2048
        if reference["apple_last_queries"] != [18, 33] + [16] * 6:
            raise AssertionError("incorrect Apple query schedule")
    else:
        workers, actions, width = 8, 66, 512
        if reference["avx512_kv_rows"] != [10, 17]:
            raise AssertionError("incorrect Zen 4 KV schedule")
    # Two modulation tables, history and residual state, attention output
    # and hidden channels. The original also owned two extra [64,3,64] arrays.
    payload = 2 * workers * actions * 384 + 64 * 3 * (2 * 64 + 256 + width)
    for record, elements in zip(records, (payload + 2 * 64 * 3 * 64, payload), strict=True):
        expected = reference | {"cpu_workspace_bytes": 4 * elements}
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("incorrect CPU workspace footprint or dispatch")


def check_mlp_contraction():
    data = json.loads((bench / "results/x86-mlp-contraction.json").read_text())
    if (data["target"], data["affinity"], data["warmup"]) != ("zen4-cpu", "0", 20):
        raise AssertionError("unexpected MLP kernel setup")
    binaries = {}
    unique = set()
    order = ["b7b7314", "a3db8b2", "a3db8b2", "b7b7314"]
    for revision, process in zip(order, data["processes"], strict=True):
        digest = process["executable_sha256"]
        if (process["revision"] != revision or not 0 <= process["max_abs"] <= 5e-5
                or binaries.setdefault(revision, digest) != digest):
            raise AssertionError("MLP contraction build or correctness changed")
        for rows, record in zip((8, 24, 12, 18, 10, 17), process["series"], strict=True):
            samples = record["samples_us"]
            if (record["kernel"] != "avx512_mlp" or record["rows"] != rows
                    or len(samples) != 201 or any(not math.isfinite(x) or x <= 0 for x in samples)
                    or record["median_us"] != statistics.median(samples)
                    or record["p95_us"] != sorted(samples)[190]):
                raise AssertionError("invalid MLP contraction kernel profile")
            unique.add(tuple(samples))
    if len(set(binaries.values())) != 2 or len(unique) != 24:
        raise AssertionError("duplicate MLP contraction builds or results")


check_mlp_contraction()


def check_dot64_events():
    results = bench / "results"
    report = json.loads((results / "x86-attention-dot64.json").read_text())
    if (report["target"], report["affinity"], report["groups"], report["launches"]) != (
        "zen4-cpu", "0", 8, 32
    ):
        raise AssertionError("unexpected compact attention setup")
    hashes = {}
    fingerprints = {}
    revisions = ["8f5fc4d", "fc2e48f"]
    for rev, process in zip(revisions + revisions[::-1], report["processes"], strict=True):
        score = json.loads((results / f"zen4-cpu-dot64-{rev}.json").read_text())
        if process["revision"] != rev or any(report[k] != score[k] for k in ("compiler", "platform")):
            raise AssertionError("mismatched compact attention build")
        digest = process["executable_sha256"]
        if hashes.setdefault(rev, digest) != digest or len(bytes.fromhex(digest)) != 32:
            raise AssertionError("compact attention binary changed")
        shapes = [(shared, last) for last in (False, True) for shared in (2, 1, 0)]
        for shape, row in zip(shapes, process["series"], strict=True):
            if (row["shared"], row["last"]) != shape:
                raise AssertionError("unexpected attention shape")
            output = row["output_hash"]
            if fingerprints.setdefault(shape, output) != output or len(bytes.fromhex(output)) != 8:
                raise AssertionError("compact attention outputs changed")
            samples = row["samples_us"]
            if len(samples) != 120 or any(not math.isfinite(x) or x <= 0 for x in samples):
                raise AssertionError("invalid compact attention timing")
    if len(set(hashes.values())) != 2:
        raise AssertionError("identical attention builds")


check_dot64_events()


def check_visible_metal():
    label = "m3-max-metal-visible"
    builds = []
    for side, revision in enumerate(("90f4368", "e6939b9")):
        record = json.loads((bench / f"results/{label}-{revision}.json").read_text())
        builds.append(record)
        rows = audit(record)
        order = ORDER + tuple(1 - i for i in ORDER)
        if (record["revision"] != revision or record["target"] != "m3-max-metal"
                or [row["order"] for row in rows] != [i + 1 for i, k in enumerate(order) if k == side]
                or any(schedule(r) != schedule(rows[0]) for r in rows)
                or rows[0].get("metal_attention_pairs") != (8 if side else None)
                or rows[0].get("metal_fused_attention") != 16):
            raise AssertionError("unexpected paired Metal attention trace")
        if score_work(record)[0] != (1_620_918_784 if side else 1_621_443_072):
            raise AssertionError("incorrect visible Metal work")
        check_metal_kernel_samples(revision, residuals=True, finish=True, attention=True, action_rows=528)
    check_paired_duration(label, *builds)
    mixed = deepcopy(builds[1])
    del mixed["series"][0]["metal_attention_pairs"]
    try:
        score_work(mixed)
    except ValueError as error:
        if "mixed GPU attention schedules" not in str(error):
            raise
    else:
        raise AssertionError("combined masked and causal Metal bounds")


check_visible_metal()


def check_fixed_metal_attention():
    revisions = ("2675926", "6a25d4a")
    for revision in revisions:
        check_metal_kernel_samples(revision, residuals=True, finish=True, attention=True, action_rows=528)
    order = ORDER + tuple(1 - i for i in ORDER)
    for experiment, selection, queries, work in (
        ("splitfixed", "forced-split", 4, 1_637_696_000),
        ("fusedcontrol", "automatic", 3, 1_620_918_784),
    ):
        label = f"m3-max-metal-{experiment}"
        builds = []
        for side, revision in enumerate(revisions):
            record = json.loads((bench / f"results/{label}-{revision}.json").read_text())
            builds.append(record)
            rows = audit(record)
            if (record["revision"] != revision or record["target"] != "m3-max-metal"
                    or [r["order"] for r in rows] != [i + 1 for i, k in enumerate(order) if k == side]
                    or any(schedule(r) != schedule(builds[0]["series"][0]) for r in rows)
                    or rows[0]["metal_qkv_queries"] != queries
                    or rows[0]["metal_attention_pairs"] != 8 or score_work(record)[0] != work):
                raise AssertionError("unexpected fixed Metal attention schedule")
        comparison = check_paired_duration(label, *builds)
        if any(r["attention_selection"] != selection for r in [*builds, comparison]):
            raise AssertionError("incorrect Metal attention selection")


check_fixed_metal_attention()


def check_cpu_workspace(target, experiment, revisions):
    label = f"{target}-{experiment}"
    results = bench / "results"
    records = [
        json.loads((results / f"{label}-{rev}.json").read_text())
        for rev in revisions
    ]
    order = ORDER + tuple(1 - i for i in ORDER)
    if records[0]["libjepa_sha256"] == records[1]["libjepa_sha256"]:
        raise AssertionError("duplicate CPU workspace builds")
    for index, record in enumerate(records):
        if record["target"] != target or record["revision"] != revisions[index]:
            raise AssertionError("incorrect CPU workspace comparison")
        if target == "zen4-cpu" and record["affinity"] != "0-7":
            raise AssertionError("incorrect Zen 4 CPU affinity")
        rows = audit(record)
        if [r["order"] for r in rows] != [i for i, k in enumerate(order, 1) if k == index]:
            raise AssertionError("incorrect CPU workspace run order")
        for row in rows:
            if row["mode"] != "specialized":
                raise AssertionError("unexpected CPU workspace dispatch")
            if experiment in ("scratch", "tail", "bias", "facgt", "affine4", "finalshift", "arena"):
                continue
            if target == "zen4-cpu":
                if row["avx512_action_rows"] != [66, 66] or row["avx512_condition_rows"] != 4:
                    raise AssertionError("unexpected Zen 4 workspace schedule")
                shared = experiment in ("coordinate", "compactloop", "dot64", "contraction") or (experiment == "kvshare" and index == 1)
                if ("avx512_kv_rows" in row) != shared:
                    raise AssertionError("incorrect Zen 4 KV trace")
            elif row["apple_action_rows"] != 130 or row["apple_condition_rows"] != 4:
                raise AssertionError("unexpected Apple workspace schedule")
            shared = experiment == "lastq" or (experiment == "qkvshare" and index == 1)
            if ("apple_qkv_rows" in row) != shared:
                raise AssertionError("incorrect Apple QKV trace")
            if ("apple_last_queries" in row) != (experiment == "lastq" and index == 1):
                raise AssertionError("incorrect Apple final query trace")
    if experiment == "scratch":
        check_cpu_storage(target, records)
        check_paired_duration(label, *records)
    elif experiment == "finalshift":
        source = "scratch-5ab3f21" if target == "m3-max-cpu" else "coordinate-4fee84b"
        previous = json.loads((results / f"{target}-{source}.json").read_text())
        reference = schedule(previous["series"][0])
        if any(schedule(row) != reference for record in records for row in audit(record)):
            raise AssertionError("final history shift changed CPU dispatch or workspace")
        check_paired_duration(label, *records)
    elif experiment in ("coordinate", "compactloop", "dot64", "arena", "contraction"):
        if experiment in ("arena", "contraction"):
            backend = "cpu" if target == "zen4-cpu" else "apple"
            control = "b612f3c" if experiment == "contraction" else "0d417fb"
            path = results / f"challenge/{control}/{backend}/{target}.json"
            archive = json.loads(path.read_text())
            original = archive | archive["series"][0]
            if any(record["compiler"] != archive["compiler"] for record in records):
                raise AssertionError("activation storage compiler changed")
        elif experiment == "coordinate":
            original = json.loads((results / "continuous/zen4-cpu-20609f2.json").read_text())
        else:
            archive = json.loads((results / "zen4-cpu-finalshift-f4a7906.json").read_text())
            original = archive | archive["series"][0]
        for key in ("libjepa_sha256", "executable_sha256"):
            if records[0][key] != original[key]:
                raise AssertionError("CPU paired baseline changed")
        if target == "m3-max-cpu":
            if any(schedule(row) != schedule(original) for record in records for row in audit(record)):
                raise AssertionError("activation storage changed Apple dispatch or payload size")
            check_paired_duration(label, *records)
            return records[1]
        unique = set()
        for index, record in enumerate(records):
            expected = schedule(original)
            if experiment == "dot64" and index == 1:
                expected["avx512_dot64_lanes"] = 16
                full = {k: v for k, v in record.items() if k != "series"} | record["series"][0]
                check_rejection(full, avx512_dot64_lanes=8)
                check_rejection(full, avx512_dot64_lanes=16.0)
            name = f"zen4-cpu-cycles-{experiment}-{record['revision']}.json"
            timed = json.loads((results / name).read_text())
            for key in record.keys() - {"series"}:
                if record[key] != timed[key]:
                    raise AssertionError(f"Zen 4 paired cycle comparison changed {key}")
            ordinary, counters = audit(record), audit(timed)
            if any("team_user_cycles" in row for row in ordinary):
                raise AssertionError("instrumented ordinary CPU timing")
            if [row["order"] for row in ordinary] != [row["order"] for row in counters]:
                raise AssertionError("Zen 4 paired cycle comparison changed visit order")
            for row in ordinary + counters:
                if schedule(row) != expected:
                    raise AssertionError("Zen 4 paired comparison changed the scorer schedule")
            for row in counters:
                cycles = row["team_user_cycles"]
                if not row["team_running_ns"] or any(sum(v) < 1603948544 // 32 for v in cycles):
                    raise AssertionError("invalid Zen 4 paired worker counters")
                unique.add(tuple(map(tuple, cycles)))
        if len(unique) != len(order):
            raise AssertionError("duplicate Zen 4 paired worker traces")
        check_paired_duration(label, *records)
    elif experiment in ("tail", "bias", "facgt", "affine4"):
        reference = schedule(records[0]["series"][0])
        if any(schedule(row) != reference for record in records for row in audit(record)):
            raise AssertionError(f"{experiment} experiment changed the CPU schedule")
        check_paired_duration(label, *records)
        if experiment in ("bias", "facgt", "affine4"):
            control = json.loads((results / f"m3-max-metal-{experiment}-{revisions[1]}.json").read_text())
            if control["libjepa_sha256"] != records[1]["libjepa_sha256"]:
                raise AssertionError("Metal control differs from the measured Apple library")
            source = {
                "bias": "fb44f73",
                "facgt": "bias-3343764",
                "affine4": "arena-da8a10b",
            }[experiment]
            previous = json.loads((results / f"m3-max-cpu-{source}.json").read_text())
            if any(records[0][k] != previous[k] for k in ("libjepa_sha256", "executable_sha256")):
                raise AssertionError("Apple comparison changed the baseline")
            if reference != schedule(previous["series"][0]):
                raise AssertionError("Apple comparison changed dispatch or workspace")
        probe = results / f"apple-products-{experiment}-{revisions[1]}.json"
        limits(json.loads(probe.read_text()), records[1])
    else:
        check_sustained(label, *records, reverse_repeat=True)
    return records[1]


def check_apple_schedule(label, revisions, field, error_name, work_ratio):
    score = check_cpu_workspace("m3-max-cpu", label, revisions)
    path = bench / f"results/apple-products-{label}-{revisions[1]}.json"
    products = json.loads(path.read_text())
    previous = deepcopy(score)
    del previous["series"][0][field]
    try:
        limits(products, previous)
    except ValueError as error:
        if error_name not in str(error):
            raise
    else:
        raise AssertionError("mixed Apple schedules accepted")
    for row in previous["series"][1:]:
        del row[field]
    ratio = limits(products, score)[0] / limits(products, previous)[0]
    if not math.isclose(ratio, work_ratio):
        raise AssertionError("incorrect Apple schedule bound")


check_cpu_workspace("zen4-cpu", "kvshare", ("49b510e", "883c6c0"))
check_cpu_workspace("zen4-cpu", "coordinate", ("0aad63b", "4fee84b"))
check_cpu_workspace("zen4-cpu", "contraction", ("b7b7314", "a3db8b2"))
check_cpu_workspace("zen4-cpu", "compactloop", ("c9e6ab2", "a9272e4"))
check_cpu_workspace("zen4-cpu", "dot64", ("8f5fc4d", "fc2e48f"))
for cpu_target in ("m3-max-cpu", "zen4-cpu"):
    check_cpu_workspace(cpu_target, "arena", ("85836f8", "da8a10b"))
    check_cpu_workspace(cpu_target, "finalshift", ("f4a7906", "2d5de98"))
    check_cpu_workspace(cpu_target, "actspace", ("436e065", "83cc224"))
check_apple_schedule(
    "qkvshare", ("982aea4", "5ce226c"), "apple_qkv_rows", "mixed Apple QKV", 1635198976 / 1670711296
)
check_apple_schedule(
    "lastq", ("5ce226c", "45029b9"), "apple_last_queries", "mixed Apple final query", 1610033152 / 1635198976
)


def check_zen_schedule(label, revisions, condition_rows, prefix_rows, *, repeat=False):
    results = bench / "results"
    records = [
        json.loads((results / f"{label}-{rev}.json").read_text())
        for rev in revisions
    ]
    sustained = json.loads((results / "sustained" / f"{label}.json").read_text())
    order = ORDER + tuple(1 - i for i in ORDER)
    if repeat:
        order += tuple(1 - i for i in order)
    for i, record in enumerate(records):
        if (
            record["target"] != "zen4-cpu" or record["affinity"] != "0-7"
            or record["revision"] != revisions[i]
            or records[0]["libjepa_sha256"] == records[1]["libjepa_sha256"]
        ):
            raise AssertionError("invalid Zen conditioning build")
        for key in record.keys() - {"revision", "libjepa_sha256", "target_ms", "series"}:
            if record[key] != sustained[key]:
                raise AssertionError(f"inconsistent Zen conditioning metadata {key}")
        runs = audit(record)
        if [r["order"] for r in runs] != [j for j, b in enumerate(order, 1) if i == b]:
            raise AssertionError("incorrect Zen conditioning order")
        if any("avx512_prefix_rows" not in r or r["max_abs"] > 1e-4 for r in runs):
            raise AssertionError("missing Zen prefix or inaccurate scores")
    audit_sustained_runs(label, sustained, [records[b] for b in order])
    for runs in (sorted(records[0]["series"] + records[1]["series"], key=lambda r: r["order"]),
                 sustained["series"]):
        for run, build in zip(runs, order):
            if run.get("avx512_condition_rows") != condition_rows[build]:
                raise AssertionError("incorrect Zen conditioning dispatch")
            if "mode" in run or label != "zen4-cpu-cond4":
                schedule = prefix_rows[build]
                actions = [66, 66] if schedule[0][1] == 10 else [66, 72]
                if run["avx512_prefix_rows"] != schedule or run["avx512_action_rows"] != actions:
                    raise AssertionError("incorrect Zen panel sizes")


padded = [[10, 16, 12], [17, 24, 18]]
exact = [[10, 16, 10], [17, 24, 17]]
check_zen_schedule("zen4-cpu-cond4", ("390cb5b", "968e1e8"), (None, 4), (padded, padded))
check_zen_schedule("zen4-cpu-mlp5", ("968e1e8", "f36300e"), (4, 4), (padded, exact))
check_zen_schedule(
    "zen4-cpu-exact", ("f36300e", "2af37d0"), (4, 4),
    (exact, [[10, 10, 10], [17, 17, 17]]), repeat=True,
)


def check_zen_short_runs():
    results = bench / "results"
    name = "zen4-cpu-short4-2af37d0.json"
    short = json.loads((results / name).read_text())
    long = json.loads((results / "sustained" / name).read_text())
    original = json.loads((results / "zen4-cpu-exact-2af37d0.json").read_text())
    for key in original.keys() - {"series"}:
        if short[key] != original[key]:
            raise AssertionError("Zen 4 binary or configuration changed")
        if key not in {"target_ms", "revision", "libjepa_sha256"} and long[key] != short[key]:
            raise AssertionError("Zen 4 sustained configuration changed")
    if [run["order"] for run in audit(short)] != [1, 2, 3, 4]:
        raise AssertionError("incorrect Zen 4 short run order")
    for run in short["series"]:
        for key in ("mode", "avx512_condition_rows", "avx512_prefix_rows", "avx512_action_rows"):
            if run[key] != original["series"][0][key]:
                raise AssertionError("Zen 4 schedule changed")
    audit_sustained_runs(name, long, [short] * 4)


check_zen_short_runs()


def check_gpu_duration(revision):
    results = bench / "results"
    for target, backend in (("4090-laptop", "cuda"), ("z1-extreme", "hip")):
        name = f"{target}-duration-{revision}.json"
        original = json.loads((results / f"{target}-actions-3647a67.json").read_text())
        short = json.loads((results / name).read_text())
        long = json.loads((results / "sustained" / name).read_text())
        if short["revision"] != revision or short["target"] != target:
            raise AssertionError("incorrect GPU duration identity")
        for key in original.keys() - {"series"}:
            if revision == "3647a67" and short[key] != original[key]:
                raise AssertionError(f"different GPU duration binary or configuration {key}")
            if key not in {"target_ms", "revision", "libjepa_sha256"} and long[key] != short[key]:
                raise AssertionError(f"mismatched GPU duration series {key}")
        runs = audit(short)
        if [run["order"] for run in runs] != [1, 2, 3, 4] or any(
            run.get("gpu_action_rows") != [514, 544]
            or run.get(f"{backend}_qkv_queries") != 3
            or run.get("gpu_mlp_rows") != [[66, 96], [129, 160]]
            for run in runs
        ):
            raise AssertionError("incorrect GPU duration schedule")
        audit_sustained_runs(name, long, [short] * 4)
        for run in [*runs, *long["series"]]:
            fields = ("post_sm_mhz", "post_memory_mhz") if backend == "cuda" else ("post_sclk_mhz",)
            if any(type(run[key]) is not int or run[key] <= 0 for key in fields):
                raise AssertionError("invalid post-process GPU clock")


check_gpu_duration("3647a67")
check_gpu_duration("390cb5b")


def check_gpu_short_runs():
    results = bench / "results"
    for target, backend in (("4090-laptop", "cuda"), ("z1-extreme", "hip")):
        baseline = json.loads((results / f"{target}-duration-390cb5b.json").read_text())
        probe = json.loads((results / f"{backend}-products-short4-390cb5b.json").read_text())
        for tag in (("short4", "after1920") if backend == "cuda" else ("short4",)):
            name = f"{target}-{tag}-390cb5b.json"
            score = json.loads((results / name).read_text())
            if any(score[key] != baseline[key] for key in baseline.keys() - {"series"}):
                raise AssertionError("short run reference build mismatch")
            if [r["order"] for r in audit(score)] != [1, 2, 3, 4]:
                raise AssertionError("incorrect short run order")
            for run in score["series"]:
                for key in ("mode", "gpu_action_rows", "gpu_mlp_rows", f"{backend}_qkv_queries"):
                    if run[key] != baseline["series"][0][key]:
                        raise AssertionError("short run schedule changed")
            limits(probe, score)
            if tag == "after1920":
                long = json.loads((results / "sustained" / name).read_text())
                for key in score.keys() - {"series", "revision", "target_ms", "libjepa_sha256"}:
                    if long[key] != score[key]:
                        raise AssertionError("preceding score build changed")
                audit_sustained_runs(name, long, [score] * 4)


check_gpu_short_runs()


def check_hip_rebuild():
    results = bench / "results"
    control = json.loads((results / "sustained/z1-extreme-rebuild-390cb5b.json").read_text())
    builds = [
        json.loads((results / f"z1-extreme-duration-{rev}.json").read_text())
        for rev in ("3647a67", "390cb5b")
    ]
    schedule = [builds[i] for i in (0, 1, 1, 0, 1, 0, 0, 1)]
    audit_sustained_runs("HIP rebuild", control, schedule)
    for run, source in zip(control["series"], schedule):
        if run["executable_sha256"] != source["executable_sha256"]:
            raise AssertionError("incorrect HIP rebuild executable")
        for key in ("build", "device", "platform", "compiler", "model_sha256", "reference_sha256"):
            if control[key] != source[key]:
                raise AssertionError(f"inconsistent HIP rebuild {key}")


check_hip_rebuild()


def check_linux_sequence():
    results = bench / "results"
    for target in ("4090-laptop", "z1-extreme", "zen4-cpu"):
        name = f"{target}-sequence-e3682f6.json"
        short = json.loads((results / name).read_text())
        sustained = json.loads((results / "sustained" / name).read_text())
        if short["revision"] != "e3682f6" or short["target"] != target:
            raise AssertionError(f"incorrect sequence identity for {target}")
        if len(audit(short)) != 4 or any(
            run["mode"] != "specialized" or run["max_abs"] > 1e-4 for run in short["series"]
        ):
            raise AssertionError(f"invalid short sequence for {target}")
        for key in short.keys() - {"series"}:
            if short[key] != sustained[key]:
                raise AssertionError(f"inconsistent sequence {key}")
        audit_sustained_runs(target, sustained, [short] * 4)
        if target == "zen4-cpu":
            rest = json.loads((results / "zen4-cpu-rest-e3682f6.json").read_text())
            if len(audit(rest)) != 4 or any(
                short[key] != rest[key] for key in short.keys() - {"series"}
            ):
                raise AssertionError("unmatched CPU recovery run")


check_linux_sequence()


def check_hip_frame_tile(label, old, new, previous):
    results = bench / "results"
    candidate = check_pairs("z1-extreme", label, old, new)
    baseline = json.loads((results / f"z1-extreme-{label}-{old}.json").read_text())
    prior = json.loads((results / f"z1-extreme-{previous}.json").read_text())
    if prior["libjepa_sha256"] != baseline["libjepa_sha256"]:
        raise AssertionError("incorrect HIP tile baseline")
    check_sustained(f"z1-extreme-{label}", baseline, candidate)
    products = json.loads((results / f"hip-products-{label}-{new}.json").read_text())
    limits(products, candidate)
    profiles = json.loads((results / f"hip-kernels-order-{label}.json").read_text())
    for data, score in zip(profiles, (baseline, candidate, candidate, baseline), strict=True):
        rev = score["revision"]
        if any(run.get("hip_qkv_queries") != 3 for run in audit(score)):
            raise AssertionError("incorrect HIP query schedule")
        check_hip_projection_order(data, rev)
        events = json.loads((results / f"hip-kernels-{label}-{rev}.json").read_text())
        for key in ("executable_sha256", "compiler", "platform", "device"):
            if events[key] != data[key]:
                raise AssertionError(f"unmatched HIP projection profile {key}")
        check_gpu_events("hip", f"{label}-{rev}", score, wide=True, prefix=True, compact=True)


check_hip_frame_tile("frame64", "d00d34d", "28f138e", "queries-95b8716")
check_hip_frame_tile("pipeline", "a684302", "bd34b3c", "frame64-28f138e")


def check_gpu_actions(backend, target):
    results = bench / "results"
    old, new = "96e4c4f", "3647a67"
    candidate = check_pairs(target, "actions", old, new)
    baseline = json.loads((results / f"{target}-actions-{old}.json").read_text())
    prior = json.loads((results / f"{target}-af4dd10.json").read_text())
    key = "gpu_action_rows"
    if baseline["libjepa_sha256"] != prior["libjepa_sha256"] or any(
        key in run or run.get(f"{backend}_qkv_queries") != 3 for run in audit(baseline)
    ):
        raise AssertionError("unexpected action baseline")
    if any(run.get(key) != [514, 544] for run in audit(candidate)):
        raise AssertionError("missing GPU action reuse")
    single = {k: v for k, v in candidate.items() if k != "series"} | candidate["series"][0]
    for bad in ([514, 514], [544, 544], [514.0, 544], 514, None):
        check_rejection(single, gpu_action_rows=bad)
    for record in (baseline, candidate):
        check_gpu_events(backend, "actions-" + record["revision"], record, True, True, True)
    check_sustained(target + "-actions", baseline, candidate)
    products = json.loads((results / f"{backend}-products-actions-{new}.json").read_text())
    full = deepcopy(candidate)
    for run in full["series"]:
        del run[key]
    ratio = limits(products, candidate)[0] / limits(products, full)[0]
    saved = (640 - 514) * 2 * (2 * 64 + 64 * 64 + 2 * 64 * 384)
    if not math.isclose(ratio, 1 - saved / 1634893824):
        raise AssertionError("incorrect GPU action count")


check_gpu_actions("hip", "z1-extreme")
check_gpu_actions("cuda", "4090-laptop")



def check_modulation(backend, target):
    results = bench / "results"
    old, new = "d5d8d5d", "6c0cd7a"
    candidate = check_pairs(target, "mod2", old, new)
    baseline = json.loads((results / f"{target}-mod2-{old}.json").read_text())
    probes = json.loads((results / f"{backend}-products-mod2-{new}.json").read_text())
    for record, grids in ((baseline, None), (candidate, 1)):
        for row in audit(record):
            if row.get("gpu_modulation_grids") != grids or row.get("gpu_action_rows") != [514, 544]:
                raise AssertionError("incorrect modulation dispatch")
        check_gpu_events(backend, "mod2-" + record["revision"], record, True, True, True)
    # Scheduling the two planes together preserves every matrix dimension.
    two_grids = deepcopy(candidate)
    for row in two_grids["series"]:
        del row["gpu_modulation_grids"]
    if limits(probes, two_grids) != limits(probes, candidate):
        raise AssertionError("paired grid changed the dense bound")
    check_sustained(target + "-mod2", baseline, candidate, reverse_repeat=True)


check_modulation("cuda", "4090-laptop")
check_modulation("hip", "z1-extreme")


def check_cuda_stages():
    results = bench / "results"
    target = "4090-laptop"
    old, new = "53779c7", "84e6300"
    candidate = check_pairs(target, "stages", old, new)
    baseline = json.loads((results / f"{target}-stages-{old}.json").read_text())
    probes = json.loads((results / f"cuda-products-stages-{new}.json").read_text())
    expected = ["cuda", "cuda-packed", "cuda-tiled"] * 4 + ["cuda-wide"] * 2
    if [r["target"] for r in probes["series"]] != expected:
        raise AssertionError("incomplete CUDA MLP product controls")
    for score in (baseline, candidate):
        for row in audit(score):
            if (row["gpu_modulation_grids"] != 1 or row["gpu_action_rows"] != [514, 544]
                    or row["cuda_qkv_queries"] != 3 or row["post_sm_mhz"] <= 0):
                raise AssertionError("unexpected paired CUDA MLP schedule")
        check_gpu_events("cuda", "stages-" + score["revision"], score, True, True, True)
    limits(probes, candidate)
    check_sustained(target + "-stages", baseline, candidate, reverse_repeat=True)


check_cuda_stages()


for cpu_target in ("m3-max-cpu", "zen4-cpu"):
    check_cpu_workspace(cpu_target, "scratch", ("58be583", "5ab3f21"))


check_cpu_workspace("m3-max-cpu", "affine4", ("f22e34f", "3456db2"))
check_cpu_workspace("m3-max-cpu", "facgt", ("3343764", "cf34818"))
check_cpu_workspace("m3-max-cpu", "bias", ("dfa36c1", "3343764"))
check_cpu_workspace("m3-max-cpu", "tail", ("e584d11", "b78fa04"))


def check_metal_workspace(mode, label):
    target = "m3-max-metal"
    after = check_pairs(target, label, "6e6ecf7", "1fa29f5", mode)
    before = check_pairs(target, label + "rev", "1fa29f5", "6e6ecf7", mode)
    # Three state arrays, two modulation tables, attention and split projections.
    elements = 192 * (3 * 64 + 256 + 16 * 64) + 2 * 528 * 384
    reference = schedule(before["series"][0])
    if mode == "persistent":
        elements += 192 * 768
    elif reference.get("metal_fused_attention") != 16:
        raise AssertionError("missing fused Metal attention")
    for record, extra in ((before, 2 * 528 * 64), (after, 0)):
        expected = reference | {"metal_workspace_bytes": 4 * (elements + extra)}
        for suffix in ("", "rev"):
            filename = f"{target}-{label}{suffix}-{record['revision']}.json"
            archive = json.loads((bench / "results" / filename).read_text())
            for key in ("executable_sha256", "libjepa_sha256", "build", "compiler", "platform"):
                if archive[key] != record[key]:
                    raise AssertionError("Metal workspace comparison changed builds")
            if any(schedule(row) != expected for row in audit(archive)):
                raise AssertionError("incorrect Metal private allocation or dispatch")


check_metal_workspace("specialized", "workspace")
check_metal_workspace("persistent", "persistent-workspace")


def check_gpu_scratch(backend, target):
    results = bench / "results"
    candidate = check_pairs(target, "scratch", "96e5e51", "fc4920b")
    baseline = json.loads((results / f"{target}-scratch-96e5e51.json").read_text())
    cuda = backend == "cuda"
    # FP32 elements in input/costs, modulation, recurrent state, attention,
    # packed products, split reductions, planner statistics and noise.
    shared = (1284 + 64 + 2 * 544 * 384 + 3 * 192 * 64 + 192 * 256
              + (2 * 64 * 768 if cuda else 0) + 3 * 2 * 64 * 2048
              + (32 if cuda else 16) * 192 * 64 + 32 + 32 * 64 * 8 * 2)
    removed = 2 * 544 * 64 + (0 if cuda else 192 * 768)
    for score, elements in ((baseline, shared + removed), (candidate, shared)):
        if any(run["gpu_workspace_bytes"] != 4 * elements for run in audit(score)):
            raise AssertionError("unexpected GPU workspace footprint")
        check_gpu_events(backend, "scratch-" + score["revision"], score, True, True, True)
    label = target + "-scratch"
    comparison = check_paired_duration(label, baseline, candidate)
    for change in ({"order": 2}, {"samples_ms": comparison["series"][3]["samples_ms"]},
                   {"gpu_workspace_bytes": 4 * shared}):
        invalid = deepcopy(comparison)
        invalid["series"][0].update(change)
        try:
            sustained_pair(invalid)
        except ValueError:
            continue
        raise AssertionError("accepted inconsistent sustained archive")


check_gpu_scratch("cuda", "4090-laptop")
check_gpu_scratch("hip", "z1-extreme")


def check_hip_output():
    results = bench / "results"
    baseline = json.loads((results / "z1-extreme-output-d566507.json").read_text())
    candidate = check_pairs("z1-extreme", "output", "d566507", "61bc682")
    original = schedule(baseline["series"][0])
    if "hip_output_tile" in original or original["gpu_workspace_bytes"] != 6083984:
        raise AssertionError("unexpected baseline HIP output schedule")
    for score, expected in ((baseline, original), (candidate, original | {"hip_output_tile": [16, 4]})):
        if any(schedule(run) != expected for run in audit(score)):
            raise AssertionError("unexpected HIP output schedule")
        check_gpu_events("hip", "output-" + score["revision"], score, True, True, True)
    check_paired_duration("z1-extreme-output", baseline, candidate)


check_hip_output()


def check_hip_mlp(name, before, after, change):
    results = bench / "results"
    label = f"z1-extreme-{name}"
    old = json.loads((results / f"{label}-{before}.json").read_text())
    original = json.loads((results / f"z1-extreme-{before}.json").read_text())
    new = check_pairs("z1-extreme", name, before, after)
    reference = schedule(original["series"][0])
    for field in ("libjepa_sha256", "executable_sha256"):
        if old[field] != original[field]:
            raise AssertionError(f"HIP {name} comparison changed its baseline")
    for record, extra in ((old, {}), (new, change)):
        if any(schedule(row) != (reference | extra) for row in audit(record)):
            raise AssertionError("unexpected HIP MLP schedule")
        check_gpu_events("hip", name + "-" + record["revision"], record, True, True, True)
    check_paired_duration(label, old, new)


check_hip_mlp("direct", "74e0afe", "fb44f73", {"hip_mlp_direct_depth": 32})
check_hip_mlp("grouped", "fb44f73", "005e8b1", {"hip_mlp_split_group": 8})
check_hip_mlp("bias4", "6e4afa2", "0d2256f", {})


def check_product_limit(backend, new, suffix):
    path = bench / "results" / f"{backend}-products-{suffix}.json"
    product = json.loads(path.read_text())
    results = path.parent
    probe, expected = {
        "hip": ("short4-390cb5b", 1.401178),
        "cuda": ("74e0afe", 0.116774),
    }[backend]
    earlier = json.loads((results / f"{backend}-products-{probe}.json").read_text())
    threshold, _ = limits(product, new, additional=[earlier])
    if round(threshold, 6) != expected:
        raise AssertionError(f"incorrect {backend} {suffix} compute limit")


def check_gpu_panels(backend, target):
    results = bench / "results"
    source = f"{target}-panels-9354ef1.json"
    old = json.loads((results / source).read_text())
    new = check_pairs(target, "panels", "9354ef1", "0b1afd0")
    previous = json.loads((results / f"{target}-disjoint-6f9e418.json").read_text())
    reference = schedule(previous["series"][0])
    packed = 4 * (3 * 2 * 64 * 2048 + (2 * 64 * 768 if backend == "cuda" else 0))
    split = reference | dict(gpu_weights_bytes=5790720, gpu_panels_bytes=packed,
                             gpu_workspace_bytes=reference["gpu_workspace_bytes"] - packed)
    for record, expected in ((old, reference), (new, split)):
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("unexpected GPU allocation or dispatch")
        check_gpu_events(backend, "panels-" + record["revision"], record, True, True, True)
    complete = {k: v for k, v in new.items() if k != "series"} | new["series"][0]
    for key in ("gpu_workspace_bytes", "gpu_weights_bytes", "gpu_panels_bytes"):
        check_rejection(complete, **{key: None})
    check_rejection(complete, gpu_panels_bytes=packed - 16)
    check_product_limit(backend, new, "panels-0b1afd0")
    check_paired_duration(target + "-panels", old, new)
    check_model_contexts(backend, target, source, new)


check_gpu_panels("cuda", "4090-laptop")
check_gpu_panels("hip", "z1-extreme")


def check_gpu_layout(backend, target, experiment, revision):
    results = bench / "results"
    previous = json.loads((results / f"{target}-panels-0b1afd0.json").read_text())
    old = json.loads((results / f"{target}-{experiment}-062f019.json").read_text())
    new = check_pairs(target, experiment, "062f019", revision)
    if old["libjepa_sha256"] != previous["libjepa_sha256"]:
        raise AssertionError("GPU layout comparison changed the baseline library")
    original = schedule(previous["series"][0])
    small = [[66, 80], [129, 144]]
    updated = original.copy()
    if backend == "hip":
        if experiment == "prefix16":
            updated["gpu_mlp_rows"] = small
        else:
            updated["gpu_workspace_bytes"] -= 4 * 3 * 64 * 64
    for record, expected in ((old, original), (new, updated)):
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("unexpected GPU layout or dispatch")
        check_gpu_events(backend, experiment + "-" + record["revision"], record, True, True, True)
    check_paired_duration(target + "-" + experiment, old, new)
    check_product_limit(backend, new, experiment + "-" + revision)
    if experiment == "prefix16":
        complete = {k: v for k, v in new.items() if k != "series"} | new["series"][0]
        check_rejection(complete, gpu_mlp_rows=[[66, 80], [129, 160]])
        if backend == "cuda":
            check_rejection(complete, gpu_mlp_rows=small)
        else:
            check_rejection(complete, gpu_mlp_rows=[[66, 80.0], [129, 144]])
            check_rejection({k: v for k, v in complete.items() if k != "hip_mlp_split_group"})


def check_action_fusion(backend, target):
    results = bench / "results"
    old = json.loads((results / f"{target}-actfusion-e2b2d75.json").read_text())
    new = check_pairs(target, "actfusion", "e2b2d75", "8479b72")
    original = schedule(old["series"][0])
    if "gpu_action_grids" in original:
        raise AssertionError("expected split action control")
    for record, expected in ((old, original), (new, original | {"gpu_action_grids": 1})):
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("unexpected action dispatch")
        check_gpu_events(backend, "actfusion-" + record["revision"], record, True, True, True)
    check_paired_duration(target + "-actfusion", old, new)
    check_product_limit(backend, new, "actfusion-8479b72")
    events = json.loads((results / f"{backend}-kernels-actfusion-8479b72.json").read_text())
    comparison = events["action_comparison"]
    replay = CompletedProcess(
        [], 0, stdout="\n".join(map(json.dumps, comparison["series"])),
        stderr=f"max_abs={comparison['max_abs']}\n",
    )
    if action_profile(replay) != comparison:
        raise AssertionError("action event round trip failed")
    complete = {k: v for k, v in new.items() if k != "series"} | new["series"][0]
    check_rejection(complete, gpu_action_grids=True)
    check_rejection(complete, gpu_action_grids=3)


def check_cuda_mlp_scratch():
    root = bench / "results"
    target = "4090-laptop"
    label = "mlpscratch"
    old = json.loads((root / f"{target}-{label}-80a7995.json").read_text())
    new = check_pairs(target, label, "80a7995", "a5e7eed")
    previous = json.loads((root / "cuda-kernels-mixedspace-f08fbdc.json").read_text())
    control = json.loads((root / f"{target}-mixedspace-f08fbdc.json").read_text())
    expected = schedule(control["series"][0])
    probes = []
    for record in (old, new):
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("CUDA shared tile changed dispatch or global workspace")
        events = check_gpu_events("cuda", f"{label}-{record['revision']}", record, True, True, True)
        probes.append(events["executable_sha256"])
    if probes[0] != previous["executable_sha256"] or probes[0] == probes[1]:
        raise AssertionError("unexpected CUDA MLP benchmark binaries")
    check_paired_duration(f"{target}-{label}", old, new)
    check_product_limit("cuda", new, f"{label}-a5e7eed")


check_cuda_mlp_scratch()


def check_cuda_isolation(name, isolated, before, after, threshold, probe_count, *, projected=False):
    root = bench / "results"
    target = "4090-laptop"
    schedules = []
    probes = []
    for label in (name, isolated):
        old = json.loads((root / f"{target}-{label}-{before}.json").read_text())
        new = check_pairs(target, label, before, after)
        for record in (old, new):
            work, runs = score_work(record)
            if work != 1_620_918_784 or any(r["max_abs"] > 1e-4 for r in runs):
                raise AssertionError("unexpected CUDA paired work or score error")
            for run in runs:
                dispatch = schedule(run)
                expected = 16 if projected and record is new else None
                if dispatch.pop("cuda_projected_attention", None) != expected:
                    raise AssertionError("unexpected projected attention dispatch")
                schedules.append(dispatch)
            key = f"{name}-{record['revision']}"
            if label == name:
                events = check_gpu_events("cuda", key, record, True, True, True)
                probes.append(events["executable_sha256"])
            else:
                paired = json.loads((root / f"{target}-{key}.json").read_text())
                if (record["product_interleaved"] is not False
                        or any(record[k] != v for k, v in paired.items() if k != "series")):
                    raise AssertionError("isolated CUDA benchmark configuration changed")
        if label == name:
            check_paired_duration(f"{target}-{label}", old, new)
            product = json.loads((root / f"cuda-products-{label}-{after}.json").read_text())
            if round(limits(product, new)[0], 6) != threshold:
                raise AssertionError("unexpected CUDA paired compute limit")
    if any(s != schedules[0] for s in schedules) or len(set(probes)) != probe_count:
        raise AssertionError("unexpected CUDA schedule or projection probe count")


check_cuda_isolation("mlpprefetch", "mlpisolated", "1e1a9b9", "a9686cc", 0.117151, 2)
check_cuda_isolation("rowbound", "rowbound-isolated", "674b98b", "3442300", 0.117056, 1)
check_cuda_isolation("headout", "headout-isolated", "ad9a1ff", "b612f3c", 0.117010, 2, projected=True)


def check_cuda_projected_attention():
    source = bench / "results/4090-laptop-rowbound-3442300.json"
    data = json.loads(source.read_text())
    run = data.pop("series")[0]
    complete = data | run | {"cuda_projected_attention": 16}
    audit(complete)
    for bad in (8, 16.0, True):
        check_rejection(complete, cuda_projected_attention=bad)
    check_rejection({k: v for k, v in complete.items() if k != "gpu_attention_pairs"})
    old = projection_shapes("cuda")
    new = projection_shapes("cuda", projected=True)
    if (old - new != {("fused_attention", r) for r in (64, 192)}
            or new - old != {("projected_attention", r) for r in (64, 192)}):
        raise AssertionError("incorrect projected attention events")


check_cuda_projected_attention()


def check_cuda_row_trace():
    root = bench / "results"
    trace = json.loads((root / "cuda-rows-3442300.json").read_text())
    builds = [json.loads((root / f"4090-laptop-rowbound-{r}.json").read_text())
              for r in ("674b98b", "3442300")]
    if (trace["activity"] != "CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL"
            or trace["executable_sha256"] == builds[0]["executable_sha256"]):
        raise AssertionError("expected separate CUDA tracing executable")
    for index, (row, side) in enumerate(zip(trace["series"], ORDER, strict=True), 1):
        build = builds[side]
        if (any(trace[k] != build[k] for k in ("device", "driver", "platform", "compiler",
                                               "model_sha256", "reference_sha256", "profile"))
                or row["revision"] != build["revision"] or row["order"] != index
                or row["libjepa_sha256"] != build["libjepa_sha256"]
                or not 0 <= row["max_abs"] <= 1e-4
                or not all(math.isfinite(row[k]) and row[k] > 0 for k in ("first_ms", "median_ms", "p95_ms"))
                or len(row["row_kernel_ns"]) != 120):
            raise AssertionError("invalid CUDA row trace configuration")
        # Five row kernels per step, then one final cost reduction.
        for times in row["row_kernel_ns"]:
            if len(times) != 8 * 5 + 1 or any(type(t) is not int or t <= 0 for t in times):
                raise AssertionError("incomplete CUDA row timing")


check_cuda_row_trace()


def check_mixed_storage(backend, target):
    root = bench / "results"
    previous = json.loads((root / "challenge/0d417fb" / backend / f"{target}.json").read_text())
    old = json.loads((root / f"{target}-mixedspace-871a0c7.json").read_text())
    new = check_pairs(target, "mixedspace", "871a0c7", "f08fbdc")
    for key in ("libjepa_sha256", "executable_sha256"):
        if old[key] != previous[key]:
            raise AssertionError("mixed storage control differs from the challenge")
    original = schedule(previous["series"][0])
    # The old HIP conditioning occupied part of mixed. Reserve its 64
    # channels separately when moving the 256-channel output into proj.
    saved = 4 * 192 * (256 if backend == "cuda" else 256 - 64)
    updated = original | {"gpu_workspace_bytes": original["gpu_workspace_bytes"] - saved}
    for record, expected in ((old, original), (new, updated)):
        if any(schedule(row) != expected for row in audit(record)):
            raise AssertionError("unexpected attention storage or dispatch")
        check_gpu_events(backend, "mixedspace-" + record["revision"], record, True, True, True)
    check_paired_duration(target + "-mixedspace", old, new)
    check_product_limit(backend, new, "mixedspace-f08fbdc")


for backend, target in (("cuda", "4090-laptop"), ("hip", "z1-extreme")):
    check_mixed_storage(backend, target)
    check_action_fusion(backend, target)
    check_gpu_layout(backend, target, "prefix16", "bd84800")
    check_gpu_layout(backend, target, "condspace", "e334259")


def check_gpu_disjoint(backend, target, name="disjoint"):
    results = bench / "results"
    label = target + "-" + name
    original = json.loads((results / "continuous" / f"{target}-20609f2.json").read_text())
    old = json.loads((results / f"{label}-20609f2.json").read_text())
    new = check_pairs(target, name, "20609f2", "6f9e418")
    for field in ("libjepa_sha256", "executable_sha256"):
        if old[field] != original[field]:
            raise AssertionError(f"{backend} conditioning comparison changed its baseline")
    for record in (old, new):
        if any(schedule(row) != schedule(original) for row in audit(record)):
            raise AssertionError(f"{backend} conditioning comparison changed its schedule")
        check_gpu_events(backend, name + "-" + record["revision"], record, True, True, True)
    check_paired_duration(label, old, new)
    check_product_limit(backend, new, name + "-6f9e418")

    return old, new


def check_hip_load_repeat():
    loaded = check_gpu_disjoint("hip", "z1-extreme")
    quiet = check_gpu_disjoint("hip", "z1-extreme", "quiet")
    for before, repeat in zip(loaded, quiet):
        for field in ("libjepa_sha256", "executable_sha256", "build", "compiler", "platform",
                      "model_sha256", "reference_sha256"):
            if before[field] != repeat[field]:
                raise AssertionError(f"HIP load repeat changed {field}")
        if before["series"] == repeat["series"]:
            raise AssertionError("HIP load repeat reused the first measurements")


check_gpu_disjoint("cuda", "4090-laptop")
check_hip_load_repeat()


def check_cuda_vectors():
    results = bench / "results"
    baseline = json.loads((results / "4090-laptop-vectors-7d36438.json").read_text())
    candidate = check_pairs("4090-laptop", "vectors", "7d36438", "b8a150e")
    reference = schedule(baseline["series"][0])
    if reference["cuda_qkv_queries"] != 3 or reference["gpu_workspace_bytes"] != 7263632:
        raise AssertionError("incorrect CUDA vector comparison")
    probes = set()
    for score in (baseline, candidate):
        if any(schedule(run) != reference for run in audit(score)):
            raise AssertionError("changed dispatch during CUDA vector comparison")
        label = "vectors-" + score["revision"]
        check_gpu_events("cuda", label, score, True, True, True)
        events = json.loads((results / f"cuda-kernels-{label}.json").read_text())
        probes.add(events["executable_sha256"])
    if len(probes) != 2:
        raise AssertionError("same attention executable for both layouts")
    check_paired_duration("4090-laptop-vectors", baseline, candidate)


check_cuda_vectors()


def check_worker_cycles(revision, *, runtime=False):
    results = bench / "results"
    data = json.loads((results / f"zen4-cpu-team-{revision}.json").read_text())
    base = json.loads((results / "zen4-cpu-kvshare-883c6c0.json").read_text())
    for key in ("target", "compiler", "platform", "affinity", "build", "libjepa_sha256"):
        if data[key] != base[key]:
            raise AssertionError(f"changed worker cycle configuration {key}")
    runs = audit(data)
    order = (ORDER + tuple(1 - i for i in ORDER)) * 2
    if (data["revision"] != revision or data["conditioning_calls"] != 4800
            or data["core_ids"] != list(range(8)) or len(runs) != len(order)):
        raise AssertionError("inconsistent Zen 4 counter experiment")
    if len({tuple(r["samples_ms"]) for r in runs}) != len(runs):
        raise AssertionError("repeated worker timing samples")
    unique = set()
    for i, (run, timed) in enumerate(zip(runs, order, strict=True), 1):
        if (run["order"] != i or run.get("avx512_kv_rows") != [10, 17]
                or ("team_running_ns" in run) != (runtime and bool(timed))
                or ("team_user_cycles" in run) != bool(timed)):
            raise AssertionError("incorrect worker cycle order or dispatch")
        if timed:
            rows = run["team_user_cycles"]
            unique.add(tuple(map(tuple, rows)))
            if any(sum(row) < 1603948544 // 32 for row in rows):
                raise AssertionError("cycle samples below the Zen 4 dense bound")
    if len(unique) != sum(order):
        raise AssertionError("duplicate worker cycle traces")
    record = {k: v for k, v in data.items() if k != "series"} | runs[1]
    rows = record["team_user_cycles"]
    audit(dict(record, team_running_ns=rows))
    check_rejection({k: v for k, v in record.items() if k != "team_user_cycles"}, team_running_ns=rows)
    for bad in (None, rows[:-1], [rows[0][:-1]], 0):
        check_rejection(record, team_running_ns=bad)
        check_rejection(record, team_user_cycles=bad)
    for row in (rows[0][:-1], [0] * 8, [1.0] * 8, [True] * 8, [2**64] * 8):
        check_rejection(record, team_user_cycles=[row] + rows[1:])
        check_rejection(record, team_running_ns=[row] + rows[1:])


check_worker_cycles("db75d9e")
check_worker_cycles("567dfa3", runtime=True)


def check_clock_windows(label, source):
    results = bench / "results"
    data = json.loads((results / "sustained" / label).read_text())
    reference = json.loads((results / source).read_text())
    for key in reference.keys() - {"target_ms", "series"}:
        if data[key] != reference[key]:
            raise AssertionError(f"mismatched clock diagnostic {key}")
    times = data["samples_ms"]
    if (
        len(times) != 7680
        or data["best"] != 26
        or data["verified_costs"] != 64
        or not 0 <= data["max_abs"] <= 1e-4
        or not all(math.isfinite(x) and x > 0 for x in times)
        or not math.isclose(statistics.median(times), data["median_ms"], abs_tol=1e-6)
        or not math.isclose(sorted(times)[7295], data["p95_ms"], abs_tol=1e-6)
    ):
        raise AssertionError("invalid clock diagnostic score summary")
    pairs = data.get("smt_pairs")
    if data["revision"] == "a6d8b52" and pairs != [[i, i + 8] for i in range(8)]:
        raise AssertionError("unexpected SMT topology")
    previous = -1
    for stamp, khz, temperature in data["telemetry"]:
        if not (previous < stamp < previous + 200 and len(khz) == (16 if pairs else 8)):
            raise AssertionError("missing clock sample")
        if not all(math.isfinite(x) and x > 0 for x in khz + [temperature]):
            raise AssertionError("invalid sensor reading")
        previous = stamp
    if abs(previous - sum(times)) > 200:
        raise AssertionError("incomplete clock trace")
    # Sampling starts at process launch. Trim the edges to allow for setup.
    start = 0
    for offset in range(0, len(times), 960):
        window = times[offset : offset + 960]
        stop = start + sum(window)
        rates = [
            freq / 1000
            for stamp, khz, _ in data["telemetry"]
            if start + 100 <= stamp < stop - 100
            for freq in ([max(khz[a], khz[b]) for a, b in pairs] if pairs else khz)
        ]
        print("window", offset, "ms", statistics.median(window), "MHz", statistics.median(rates))
        start = stop


def check_power_trace(name, source="zen4-cpu-74e0afe.json"):
    check_clock_windows(name, source)
    data = json.loads((bench / "results/sustained" / name).read_text())
    if data["policy"] != {
        "ac_online": 1,
        "profile": "balanced",
        "governor": "powersave",
        "epp": "balance_performance",
    }:
        raise AssertionError("unexpected Zen 4 power policy")
    validate_trace(data)
    power = data["ppt_average_w"]
    for bad in (power[:-1], [float("nan")] + power[1:], [0] + power[1:]):
        try:
            validate_trace(data | {"ppt_average_w": bad})
        except ValueError:
            continue
        raise AssertionError("accepted missing or invalid PPT reading")


check_power_trace("zen4-power-74e0afe.json")
check_power_trace("zen4-power-repeat-74e0afe.json")
check_power_trace("zen4-power-coordinate-4fee84b.json", "zen4-cpu-coordinate-4fee84b.json")
check_clock_windows("zen4-clocks-a6d8b52.json", "zen4-cpu-a6d8b52.json")
check_clock_windows("zen4-clocks.json", "zen4-cpu-panels-d44d971.json")
check_clock_windows("zen4-clocks-2af37d0.json", "zen4-cpu-short4-2af37d0.json")
check_zen_panels()
for target in ("m3-max-cpu", "zen4-cpu"):
    check_pairs(target, "reuse", "f9e32bd", "5975bbb")
check_pairs("m3-max-metal", "split", "14b9bab", "9ee6603")
recorded = check_pairs("m3-max-metal", "icb", "9ee6603", "4d6c224")
if any(run.get("metal_indirect_commands") != 125 for run in recorded["series"]):
    raise AssertionError("missing Metal replay evidence")
for label in ("split-9ee6603", "icb-4d6c224"):
    path = bench / "results" / f"apple-products-{label}.json"
    products = json.loads(path.read_text())
    if [run["target"] for run in products["series"]] != ["cpu-4", "metal"] * 4:
        raise AssertionError("expected one product round per Metal pair")

def check_metal_transition(label, before, after, count, previous_count=125, mode="specialized"):
    results = bench / "results"
    candidate = check_pairs("m3-max-metal", label, before, after, mode)
    baseline = json.loads((results / f"m3-max-metal-{label}-{before}.json").read_text())
    control = json.loads((results / f"m3-max-cpu-{label}-{after}.json").read_text())
    products = json.loads((results / f"apple-products-{label}-{after}.json").read_text())
    if [r["target"] for r in products["series"]] != ["cpu-4", "metal"] * 4:
        raise AssertionError(f"incorrect Apple product order for {label}")
    if len(audit(control)) != 4 or control["target"] != "m3-max-cpu":
        raise AssertionError("incomplete CPU control")
    for key in ("build", "revision", "compiler", "executable_sha256", "libjepa_sha256"):
        if control[key] != candidate[key]:
            raise AssertionError(f"unmatched CPU control {key}")
    for record, commands in ((baseline, previous_count), (candidate, count)):
        if any(run.get("metal_indirect_commands") != commands for run in audit(record)):
            raise AssertionError(f"incorrect Metal dispatch count for {label}")
    return baseline, candidate


_, packed = check_metal_transition("mlppack", "107029e", "d7a2347", 125)
shifted, rotated = check_metal_transition("ring", "d7a2347", "f0a92e3", 118)
if packed["libjepa_sha256"] != shifted["libjepa_sha256"]:
    raise AssertionError("Metal experiments must share the intermediate library")


def check_query_schedules():
    before, after = "09710a3", "d9d97f9"
    base, compact = check_metal_transition("queries", before, after, 118, 118)
    check_pairs("m3-max-metal", "queriesreverse", after, before)
    check_pairs("m3-max-metal", "queriestimed", before, after)
    results = bench / "results"
    for label in ("queries", "queriesreverse", "queriestimed"):
        for ref in (base, compact):
            rev = ref["revision"]
            path = results / f"m3-max-metal-{label}-{rev}.json"
            record = json.loads(path.read_text())
            timed = label == "queriestimed"
            if (record["libjepa_sha256"] == ref["libjepa_sha256"]) == timed:
                raise AssertionError("incorrect Metal timing binary")
            for run in audit(record):
                if run.get("metal_qkv_queries") != (4 if rev == after else None):
                    raise AssertionError("wrong Metal projection schedule")
                if ("metal_timing_ms" in run) != timed:
                    raise AssertionError("wrong Metal instrumentation")

    product = json.loads((results / f"apple-products-queries-{after}.json").read_text())
    threshold, _ = limits(product, compact)
    full = deepcopy(compact)
    for run in full["series"]:
        del run["metal_qkv_queries"]
    old, _ = limits(product, full)
    if not math.isclose(threshold / old, 1_752_334_336 / 1_785_888_768):
        raise AssertionError("incorrect compact projection bound")
    full["series"][0]["metal_qkv_queries"] = 4
    try:
        limits(product, full)
    except ValueError:
        return
    raise AssertionError("accepted mixed Metal projection counts")


check_query_schedules()


def check_metal_series(label, old, new, *, queue=False):
    base, compact = check_metal_transition(label, old, new, 118, 118)
    reverse = check_metal_transition(label + "rev", new, old, 118, 118)
    timed = check_metal_transition(label + "timed", old, new, 118, 118)
    for regular, flipped, instrumented in zip((base, compact), reversed(reverse), timed, strict=True):
        if regular["libjepa_sha256"] != flipped["libjepa_sha256"]:
            raise AssertionError("different reverse Metal binary")
        if regular["libjepa_sha256"] == instrumented["libjepa_sha256"]:
            raise AssertionError("missing instrumented Metal binary")
        for record in (regular, flipped, instrumented):
            candidate = record["revision"] == new
            rows = [[66, 80], [129, 136]] if queue or candidate else None
            residency = "queue" if queue and candidate else None
            for run in audit(record):
                if run.get("metal_mlp_rows") != rows or run.get("metal_qkv_queries") != 4:
                    raise AssertionError("incorrect Metal prefix schedule")
                if run.get("metal_residency") != residency:
                    raise AssertionError("incorrect Metal residency policy")
                if ("metal_timing_ms" in run) != (record is instrumented):
                    raise AssertionError("incorrect Metal timing configuration")

    return base, compact


def check_metal_specialization(name, old, new, before, after, *, reverse=False):
    current = check_pairs("m3-max-metal", name, old, new)
    original = check_pairs("m3-max-metal", name + "rev", new, old)
    pair = (current, original) if reverse else (original, current)
    check_sustained(f"m3-max-metal-{name}", *pair)
    for source, schedule, label in ((original, before, name + "rev"), (current, after, name)):
        rev = source["revision"]
        if name == "act16":
            label = name  # Both CPU revisions ran in one interleaved control.
        control = json.loads((bench / f"results/m3-max-cpu-{label}-{rev}.json").read_text())
        if len(audit(control)) != 4 or any(
            run.get("apple_condition_rows") != 4 for run in control["series"]
        ):
            raise AssertionError("missing four-row CPU control")
        for order in (name, name + "rev"):
            path = bench / f"results/m3-max-metal-{order}-{rev}.json"
            record = json.loads(path.read_text())
            for key in ("compiler", "build", "executable_sha256", "libjepa_sha256"):
                if record[key] != source[key] or record[key] != control[key]:
                    raise AssertionError("inconsistent Metal specialization comparison")
            for run in audit(record):
                actual = (run.get("metal_condition_pipelines"), run.get("metal_fixed_products"))
                fused = schedule == (5, 19)
                if (actual != schedule
                        or run.get("metal_residency") != "queue"
                        or run.get("metal_fused_attention") != (16 if fused else None)
                        or run.get("metal_indirect_commands") != (102 if fused else 118)):
                    raise AssertionError("incorrect Metal specialization schedule")
    return original, current


check_metal_specialization("cond5", "b74dac5", "95f5db8", (None, None), (5, None))
primary = check_metal_specialization("prod6", "3474a37", "9f2a81f", (5, None), (5, 35))
repeat = check_metal_specialization("prod6b", "3474a37", "9f2a81f", (5, None), (5, 35), reverse=True)
for first, second in zip(primary, repeat, strict=True):
    for field in ("libjepa_sha256", "executable_sha256", "build", "platform", "compiler"):
        if first[field] != second[field]:
            raise AssertionError("different Metal projection repeat")


def check_fused_attention():
    baseline, candidate = check_metal_specialization(
        "fuse16", "dbceb29", "2bc3961", (5, 35), (5, 19)
    )
    if baseline["libjepa_sha256"] != primary[1]["libjepa_sha256"]:
        raise AssertionError("incorrect pre-fusion binary")
    products = json.loads((bench / "results/apple-products-fuse16-2bc3961.json").read_text())
    # Hold the product rate fixed while comparing useful FLOPs.
    unfused = deepcopy(candidate)
    for run in unfused["series"]:
        del run["metal_fused_attention"]
        run.update(metal_qkv_queries=4, metal_indirect_commands=118, metal_fixed_products=35)
    ratio = limits(products, candidate)[0] / limits(products, unfused)[0]
    if not math.isclose(ratio, 1_634_893_824 / 1_653_243_904):
        raise AssertionError("incorrect fused Metal work ratio")


check_fused_attention()


def check_metal_actions():
    old, new = "ef4c1d4", "b7cf673"
    _, candidate = check_metal_specialization("act16", old, new, (5, 19), (5, 19))
    check_pairs("m3-max-cpu", "act16", old, new)
    check_pairs("m3-max-metal", "act16persist", old, new, mode="persistent")
    for revision in (old, new):
        for suffix in ("", "rev", "persist"):
            path = bench / f"results/m3-max-metal-act16{suffix}-{revision}.json"
            expected = [514, 528] if revision == new else None
            if any(row.get("metal_action_rows") != expected for row in audit(json.loads(path.read_text()))):
                raise AssertionError("incorrect Metal action rows")
    products = json.loads((bench / "results/apple-products-act16-b7cf673.json").read_text())
    original = deepcopy(candidate)
    for row in original["series"]:
        del row["metal_action_rows"]
    ratio = limits(products, candidate)[0] / limits(products, original)[0]
    if not math.isclose(ratio, 1_621_443_072 / 1_634_893_824):
        raise AssertionError("incorrect Metal action work ratio")


check_metal_actions()


def check_metal_prefix():
    old, new = "7f966cd", "7531558"
    _, compact = check_metal_series("mtlprefix", old, new)
    queue_base, queue = check_metal_series("queue", "957c09e", "9239b8a", queue=True)
    check_sustained("m3-max-metal-queue", queue_base, queue)
    if queue_base["libjepa_sha256"] != compact["libjepa_sha256"]:
        raise AssertionError("queue baseline must match the shared MLP library")
    path = bench / "results" / f"apple-products-mtlprefix-{new}.json"
    product = json.loads(path.read_text())
    full = deepcopy(compact)
    for run in full["series"]:
        del run["metal_mlp_rows"]
    ratio = limits(product, compact)[0] / limits(product, full)[0]
    if not math.isclose(ratio, 1_653_243_904 / 1_752_334_336):
        raise AssertionError("incorrect Metal MLP work ratio")
    full["series"][0] = compact["series"][0]
    try:
        limits(product, full)
    except ValueError:
        return
    raise AssertionError("mixed Metal MLP schedules accepted")


check_metal_prefix()


def check_persistent_tiles():
    before = "d9d97f9"
    results = bench / "results"
    for label, rev, queries in (("ptiles", "13f5093", 4), ("causal", "5ae508a", 3)):
        old, new = check_metal_transition(label, before, rev, None, None, "persistent")
        check_pairs("m3-max-metal", label + "rev", rev, before, "persistent")
        labels = [label, label + "rev"]
        if queries == 3:
            labels.append("causaltimed")
            check_pairs("m3-max-metal", "causaltimed", before, rev, "persistent")
        for run_label in labels:
            timed = run_label == "causaltimed"
            for ref, count in ((old, None), (new, queries)):
                path = results / f"m3-max-metal-{run_label}-{ref['revision']}.json"
                data = json.loads(path.read_text())
                if (data["libjepa_sha256"] == ref["libjepa_sha256"]) == timed:
                    raise AssertionError("incorrect persistent timing binary")
                for run in audit(data):
                    if run.get("metal_qkv_queries") != count:
                        raise AssertionError("wrong persistent Metal projection count")
                    if ("metal_timing_ms" in run) != timed:
                        raise AssertionError("incorrect persistent timing mode")
        product = json.loads((results / f"apple-products-{label}-{rev}.json").read_text())
        full = deepcopy(new)
        for run in full["series"]:
            del run["metal_qkv_queries"]
        work = 1_733_984_256 if queries == 3 else 1_752_334_336
        ratio = limits(product, new)[0] / limits(product, full)[0]
        if not math.isclose(ratio, work / 1_785_888_768):
            raise AssertionError("incorrect persistent work ratio")


check_persistent_tiles()


def check_apple_cpu_pair(label, old, new, previous):
    results = bench / "results"
    after = check_pairs("m3-max-cpu", label, old, new)
    before = json.loads((results / f"m3-max-cpu-{label}-{old}.json").read_text())
    control = json.loads((results / f"m3-max-metal-{label}-{new}.json").read_text())
    products = json.loads((results / f"apple-products-{label}-{new}.json").read_text())
    if before["libjepa_sha256"] != previous["libjepa_sha256"]:
        raise AssertionError(f"incorrect {label} baseline")
    if len(audit(control)) != 4 or any(
        run.get("metal_indirect_commands") != 118 for run in control["series"]
    ):
        raise AssertionError("missing Metal control or history rotation")
    for field in ("revision", "compiler", "build", "executable_sha256", "libjepa_sha256"):
        if control[field] != after[field]:
            raise AssertionError(f"unmatched {label} control {field}")
    if [r["target"] for r in products["series"]] != ["cpu-4", "metal"] * 4:
        raise AssertionError(f"unexpected {label} product order")
    for key in ("revision", "compiler", "platform"):
        if products[key] != after[key]:
            raise AssertionError(f"unmatched {label} product {key}")
    return after


def check_apple_schedule(label, old, new, previous, key, value, work_ratio):
    results = bench / "results"
    candidate = check_apple_cpu_pair(label, old, new, previous)
    check_pairs("m3-max-cpu", label + "rev", new, old)
    for rev, ref in ((old, previous), (new, candidate)):
        for name in (label, label + "rev"):
            path = results / f"m3-max-cpu-{name}-{rev}.json"
            data = json.loads(path.read_text())
            if data["libjepa_sha256"] != ref["libjepa_sha256"]:
                raise AssertionError(f"incorrect {label} binary")
            for run in audit(data):
                if run.get(key) != (value if rev == new else None):
                    raise AssertionError(f"incorrect {label} schedule")

    product = json.loads((results / f"apple-products-{label}-{new}.json").read_text())
    full = deepcopy(candidate)
    for run in full["series"]:
        del run[key]
    ratio = limits(product, candidate)[0] / limits(product, full)[0]
    if not math.isclose(ratio, work_ratio):
        raise AssertionError(f"incorrect {label} work ratio")
    full["series"][0][key] = value
    try:
        limits(product, full)
    except ValueError:
        return candidate
    raise AssertionError(f"mixed {label} schedules accepted")


baseline = json.loads((bench / "results/m3-max-cpu-causal-5ae508a.json").read_text())
last_row = check_apple_schedule(
    "lastrow", "5ae508a", "6d73e1e", baseline, "apple_attention_pairs", 8,
    1_783_791_616 / 1_784_840_192,
)
check_apple_schedule(
    "prefix", "6d73e1e", "b2ffec8", last_row, "apple_prefix_rows", [[18, 20], [33, 36]],
    1_683_521_536 / 1_783_791_616,
)


def check_apple_followup(label, old, new, previous):
    updated = check_apple_cpu_pair(label, old, new, previous)
    original = check_apple_cpu_pair(label + "rev", new, old, updated)
    if original["libjepa_sha256"] != previous["libjepa_sha256"]:
        raise AssertionError(f"incorrect reverse {label} baseline")
    check_sustained(f"m3-max-cpu-{label}", original, updated)
    for record in (original, updated):
        if any(run.get("apple_prefix_rows") != [[18, 20], [33, 36]] for run in audit(record)):
            raise AssertionError("incorrect four-worker prefix schedule")
    return updated


queue_score = json.loads((bench / "results/m3-max-metal-queue-9239b8a.json").read_text())
normalized = check_apple_followup("norm64", "93193f5", "5a88aa6", queue_score)
interleaved = check_apple_followup("chains", "ebae283", "6f5429d", normalized)
masked = check_apple_followup("cutoff", "58dc182", "3391ed5", interleaved)
fused = check_apple_followup("fms", "98c1bda", "dfb2cc4", masked)
past = check_apple_schedule(
    "past", "1d9933b", "4310037", fused, "apple_action_rows", 130,
    1_670_711_296 / 1_683_521_536,
)
previous = check_apple_cpu_pair("pastrev", "4310037", "1d9933b", past)
check_sustained("m3-max-cpu-past", previous, past)
norm_base = json.loads((bench / "results/m3-max-cpu-norm4-e85eea7.json").read_text())
norm_group = check_apple_followup("norm4", "e85eea7", "8b60251", norm_base)
for label in ("norm4", "norm4rev"):
    for rev, rows in (("e85eea7", None), ("8b60251", 4)):
        record = json.loads((bench / f"results/m3-max-cpu-{label}-{rev}.json").read_text())
        if any(run.get("apple_condition_rows") != rows for run in audit(record)):
            raise AssertionError("incorrect Apple conditioning schedule")



def check_repeated_products():
    results = bench / "results"
    primary = json.loads((results / "apple-products-norm64-5a88aa6.json").read_text())
    extra = json.loads((results / "apple-products-queue-9239b8a.json").read_text())
    threshold, _ = limits(primary, normalized, additional=[extra, primary])
    if not math.isclose(threshold, 1.205080226, rel_tol=1e-8):
        raise AssertionError("incorrect repeated probe threshold")
    try:
        limits(extra, normalized)
    except ValueError:
        pass
    else:
        raise AssertionError("unmatched primary revision accepted")
    invalid = deepcopy(extra)
    invalid["series"][0]["median_ms"] *= 2
    for bad in (
        invalid,
        extra | {"executable_sha256": "0" * 64},
        extra | {"driver": "other"},
        extra | {"platform": "other"},
        extra | {"compiler": "other"},
        extra | {"device": "other"},
    ):
        try:
            limits(primary, normalized, additional=[bad])
        except ValueError:
            continue
        raise AssertionError("unmatched or invalid additional product accepted")


check_repeated_products()


neon = check_apple_cpu_pair("neon", "f0a92e3", "8a68712", rotated)
channels = check_apple_cpu_pair("channels", "8a68712", "61fb40e", neon)
dynamic, fixed = check_metal_transition("sums", "79f8f23", "fb58013", 118, 118)
if dynamic["libjepa_sha256"] != channels["libjepa_sha256"]:
    raise AssertionError("unexpected binary before fixed Metal reductions")
for record in (dynamic, fixed):
    if record["build"].get("JEPA_METAL_TIMING") != "OFF":
        raise AssertionError("unexpected Metal instrumentation")


with_initial = ("6e4afa2", "fb44f73", "74e0afe", "93c8da1", "7bb4c7c", "a6d8b52", "af4dd10")
for revision in ("08890c9", "f9e32bd", "beadd36", *with_initial):
    challenge = []
    initial_records = []
    for target in PROFILE["targets"]:
        path = bench / "results" / f"{target}-{revision}.json"
        data = json.loads(path.read_text())
        if data["target"] != target or data["revision"] != revision:
            raise AssertionError(f"mislabeled challenge archive {path.name}")
        if revision == "beadd36" and target == "m3-max-metal":
            if any(run.get("metal_indirect_commands") != 125 for run in data["series"]):
                raise AssertionError("challenge skipped Metal replay")
        if revision in with_initial:
            initial = json.loads(path.with_name(f"{target}-initial-{revision}.json").read_text())
            initial_records.append(initial)
            runs = initial["series"] + data["series"]
            expected = {
                "m3-max-cpu": {"apple_action_rows": 130},
                "m3-max-metal": {"metal_indirect_commands": 118, "metal_qkv_queries": 4},
                "4090-laptop": {"cuda_qkv_queries": 3},
                "z1-extreme": {"hip_qkv_queries": 3},
            }.get(target, {})
            if revision in ("a6d8b52", "7bb4c7c", "93c8da1", "74e0afe", "fb44f73", "6e4afa2"):
                expected = {
                    "m3-max-cpu": {"apple_last_queries": [18, 33] + [16] * 6},
                    "m3-max-metal": {"metal_indirect_commands": 102, "metal_qkv_queries": 3},
                    "4090-laptop": {"gpu_modulation_grids": 1, "gpu_action_rows": [514, 544]},
                    "z1-extreme": {"hip_qkv_queries": 3, "gpu_action_rows": [514, 544]},
                    "zen4-cpu": {"avx512_action_rows": [66, 66], "avx512_condition_rows": 4},
                }[target]
                if target == "zen4-cpu" and revision in ("7bb4c7c", "93c8da1", "74e0afe", "fb44f73", "6e4afa2"):
                    expected["avx512_kv_rows"] = [10, 17]
            if revision in ("74e0afe", "fb44f73", "6e4afa2"):
                source = {
                    "m3-max-cpu": "scratch-5ab3f21",
                    "m3-max-metal": "workspace-1fa29f5",
                    "zen4-cpu": "scratch-5ab3f21",
                }.get(target, "93c8da1")
                if revision == "fb44f73":
                    source = "direct-fb44f73" if target == "z1-extreme" else "74e0afe"
                if revision == "6e4afa2":
                    source = {
                        "m3-max-cpu": "facgt-cf34818",
                        "m3-max-metal": "facgt-cf34818",
                        "z1-extreme": "grouped-005e8b1",
                    }.get(target, "fb44f73")
                previous = json.loads(path.with_name(f"{target}-{source}.json").read_text())
                if ((revision == "fb44f73" and target == "z1-extreme")
                        or (revision == "6e4afa2" and target != "4090-laptop")):
                    if any(d["libjepa_sha256"] != previous["libjepa_sha256"] for d in (initial, data)):
                        raise AssertionError("recheck differs from the previous library")
                if any(schedule(r) != schedule(previous["series"][0]) for r in runs):
                    raise AssertionError("unexpected recheck schedule or private workspace")
                if target == "zen4-cpu" and data.get("affinity") != "0-7":
                    raise AssertionError("unexpected Zen 4 CPU placement")
                if initial["series"][0]["met_latency_target"] != (target != "4090-laptop"):
                    raise AssertionError("unexpected initial latency verdict")
            if revision == "93c8da1":
                source = {"4090-laptop": "vectors-b8a150e", "z1-extreme": "output-61bc682"}.get(
                    target, "7bb4c7c"
                )
                previous = json.loads(path.with_name(f"{target}-{source}.json").read_text())
                if data["libjepa_sha256"] != previous["libjepa_sha256"]:
                    raise AssertionError("challenge runtime differs from its checked build")
                if any(schedule(r) != schedule(previous["series"][0]) for r in runs):
                    raise AssertionError("challenge dispatch differs from its checked build")
                if initial["series"][0]["met_latency_target"] != (target != "4090-laptop"):
                    raise AssertionError("unexpected initial latency verdict")
            if any(r["mode"] != "specialized" or any(r.get(k) != v for k, v in expected.items()) for r in runs):
                raise AssertionError("incorrect challenge schedule")
        challenge.append(data)
    check_challenge(challenge, initial_records or None)
    misses = {
        (data["target"], i)
        for data in challenge
        for i, run in enumerate(data["series"], 1)
        if not run["met_latency_target"]
    }
    expected_misses = {
        "93c8da1": {("zen4-cpu", 3), ("zen4-cpu", 4)},
        "a6d8b52": {("zen4-cpu", 3), ("zen4-cpu", 4)},
        "7bb4c7c": {("zen4-cpu", i) for i in range(1, 5)},
    }.get(revision, set())
    if misses != expected_misses:
        raise AssertionError(f"unexpected challenge verdicts for {revision}")
    for backend, order in (
        ("apple", ["cpu-4", "metal"]),
        ("cuda", ["cuda", "cuda-packed", "cuda-tiled"]),
        ("hip", ["hip", "hip-packed", "hip-tiled"]),
    ):
        path = bench / "results" / f"{backend}-products-{revision}.json"
        products = json.loads(path.read_text())["series"]
        if revision in with_initial and backend != "apple":
            order.append(backend + "-wide")
        if [run["target"] for run in products] != order * 2:
            raise AssertionError(f"expected two complete product rounds in {path.name}")

# The initial CUDA miss is diagnostic. It must not invalidate the warm archive.
check_challenge(challenge, initial_records[::-1])
first_initial = next(r for r in initial_records if r["target"] == "4090-laptop")
remaining_initial = [r for r in initial_records if r is not first_initial]
warm_cuda = next(r for r in challenge if r["target"] == "4090-laptop")
wrong_schedule = deepcopy(first_initial)
del wrong_schedule["series"][0]["cuda_qkv_queries"]
for invalid in (
    remaining_initial,
    remaining_initial + remaining_initial[:1],
    [first_initial | {"compiler": "different"}, *remaining_initial],
    [first_initial | {"series": warm_cuda["series"][:1]}, *remaining_initial],
    [first_initial | {"series": first_initial["series"] * 2}, *remaining_initial],
    [wrong_schedule, *remaining_initial],
):
    try:
        check_challenge(challenge, invalid)
    except ValueError:
        continue
    raise AssertionError("invalid initial process accepted")

# Instrumented CPU timings cannot qualify as ordinary wall-time measurements.
def reject_cycle_challenge():
    results = bench / "results"
    scores = [json.loads((results / f"{name}-7bb4c7c.json").read_text()) for name in PROFILE["targets"]]
    zen = next(r for r in scores if r["target"] == "zen4-cpu")
    zen["series"][0]["team_user_cycles"] = [[100] * 8 for _ in range(PROFILE["iterations"])]
    audit(zen)
    try:
        check_challenge(scores)
    except ValueError as error:
        if "instrumented" not in str(error):
            raise
    else:
        raise AssertionError("instrumented CPU process accepted in challenge")


reject_cycle_challenge()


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
