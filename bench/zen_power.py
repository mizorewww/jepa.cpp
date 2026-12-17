"""Collect a separate 7,680-call Zen 4 clock, temperature and PPT diagnostic."""

import argparse
import json
import math
import os
import platform
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from latency import digest
from report import audit

CALLS = 7680
CPU = Path("/sys/devices/system/cpu")
HWMON = Path("/sys/class/hwmon")


def read(path):
    return path.read_text().strip()


def sensor(driver, label, field):
    matches = [
        p.with_name(field)
        for p in HWMON.glob("hwmon*/" + label[0])
        if read(p.parent / "name") == driver and read(p) == label[1]
    ]
    if len(matches) != 1:
        raise ValueError(f"expected one {driver} {label[1]} sensor")
    return matches[0]


def settings():
    return {
        "profile": read(Path("/sys/firmware/acpi/platform_profile")),
        "ac_online": int(read(Path("/sys/class/power_supply/AC0/online"))),
        "governor": read(CPU / "cpu0/cpufreq/scaling_governor"),
        "epp": read(CPU / "cpu0/cpufreq/energy_performance_preference"),
    }


def validate_trace(data):
    trace, power = data["telemetry"], data["ppt_average_w"]
    if not trace or len(trace) != len(power):
        raise ValueError("missing PPT or clock samples")
    previous = -1
    for (stamp, khz, temperature), watts in zip(trace, power, strict=True):
        if not (0 <= stamp and previous < stamp < previous + 200 and len(khz) == 8):
            raise ValueError("invalid telemetry cadence or core count")
        if not all(
            type(v) in (int, float) and math.isfinite(v) and v > 0
            for v in [*khz, temperature, watts]
        ):
            raise ValueError("invalid sensor reading")
        previous = stamp
    if abs(previous - sum(data["samples_ms"])) > 200:
        raise ValueError("incomplete telemetry")


def collect(args):
    record = json.loads(args.score.read_text())
    runs = audit(record)
    if (
        record["target"] != "zen4-cpu"
        or record["platform"] != platform.platform()
        or record["affinity"] != "0-7"
        or any(r["mode"] != "specialized" for r in runs)
    ):
        raise ValueError("expected a matching Zen 4 specialized run on CPUs 0-7")
    cpus = list(range(8))
    pairs = [read(CPU / f"cpu{i}/topology/thread_siblings_list") for i in cpus]
    if pairs != [f"{i},{i + 8}" for i in cpus]:
        raise ValueError("unexpected SMT topology")
    paths = {
        "executable_sha256": args.build / "jepa-bench",
        "libjepa_sha256": args.build / "libjepa.so",
        "model_sha256": args.model,
        "reference_sha256": args.reference,
    }

    def verify():
        for key, path in paths.items():
            if digest(path) != record[key]:
                raise ValueError(f"mismatched {key}")

    verify()
    freq = [CPU / f"cpu{i}/cpufreq/scaling_cur_freq" for i in cpus]
    temp = sensor("k10temp", ("temp1_label", "Tctl"), "temp1_input")
    ppt = sensor("amdgpu", ("power1_label", "PPT"), "power1_average")
    initial = settings()
    trace, power = [], []
    cmd = [
        "taskset",
        "-c",
        "0-7",
        paths["executable_sha256"],
        args.model,
        "CPU",
        "8",
        "64",
        "8",
        str(CALLS),
        args.reference,
    ]
    env = dict(
        os.environ,
        JEPA_SCORE_MODE="specialized",
        JEPA_TRACE_DISPATCH="1",
        JEPA_BENCH_SAMPLES="1",
        JEPA_BENCH_EXPECT_LIBRARY=str(paths["libjepa_sha256"]),
    )
    if "JEPA_BENCH_TEAM_CYCLES" in env or "JEPA_BENCH_CYCLES" in env:
        raise ValueError("disable cycle counters for power measurements")
    # Keep sample printing from blocking the benchmark on a full pipe.
    with tempfile.TemporaryFile(mode="w+") as output:
        start = time.monotonic_ns()
        with subprocess.Popen(cmd, env=env, stdout=output, stderr=output) as process:
            while process.poll() is None:
                stamp = (time.monotonic_ns() - start) / 1e6
                trace.append(
                    [stamp, [int(read(f)) for f in freq], int(read(temp)) / 1000]
                )
                power.append(int(read(ppt)) / 1e6)
                time.sleep(0.05)
        output.seek(0)
        log = output.read()
    if process.returncode:
        raise RuntimeError(log[-1000:])
    verify()
    fields = dict(re.findall(r"(\w+)=([^\s]+)", log))
    expected = {
        "device": "CPU",
        "threads": 8,
        "runs": CALLS,
        "verified_costs": 64,
        "best": 26,
        "verified_library": 1,
        "S": 64,
        "H": 3,
        "K": 8,
    }
    if (
        initial != settings()
        or any(fields.get(k) != str(v) for k, v in expected.items())
        or [s for s in log.splitlines() if s.startswith("jepa: executor=")]
        != runs[0]["trace"]
    ):
        raise ValueError("unexpected configuration or dispatch")
    samples = re.findall(r"^sample=(\d+) elapsed_ms=([0-9.]+)$", log, re.MULTILINE)
    if [int(i) for i, _ in samples] != list(range(CALLS)):
        raise ValueError("missing score samples")
    times = [float(t) for _, t in samples]
    metrics = {
        k: float(fields[k])
        for k in ("load_ms", "first_ms", "max_abs", "median_ms", "p95_ms")
    }
    if (
        not 0 <= metrics["max_abs"] <= 1e-4
        or not all(t > 0 for t in times + power)
        or not math.isclose(
            statistics.median(times), metrics["median_ms"], abs_tol=1e-6
        )
        or not math.isclose(sorted(times)[7295], metrics["p95_ms"], abs_tol=1e-6)
    ):
        raise ValueError("invalid diagnostic measurements")
    metadata = {k: v for k, v in record.items() if k not in ("series", "target_ms")}
    data = dict(
        metadata,
        **metrics,
        verified_costs=64,
        best=26,
        telemetry=trace,
        ppt_average_w=power,
        policy=initial,
        samples_ms=times,
    )
    validate_trace(data)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("score", "build", "model", "reference"):
        parser.add_argument(name, type=lambda p: Path(p).resolve(strict=True))
    print(json.dumps(collect(parser.parse_args()), indent=2, allow_nan=False))
