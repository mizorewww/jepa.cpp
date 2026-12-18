"""Align Linux NVML readings with sustained synchronous scores on one GPU."""

import argparse
import ctypes as ct
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from gpu_pair import check_cuda_clients, nvidia
from report import audit

WINDOW = 240


def windows(record):
    score = record["score"]
    if (score["target"] != "4090-laptop" or score["mode"] != "specialized"
            or score["max_abs"] > 1e-4 or "series" in score or "start_ns" not in score
            or not score.get("libjepa_sha256")):
        raise ValueError("expected one checked CUDA score series")
    audit(score, sustained=True)
    starts, samples = score["start_ns"], score["samples_ms"]
    last = 0
    for begin, end, sm, mem in record["readings"]:
        if (any(type(x) is not int for x in (begin, end, sm, mem))
                or not last < begin <= end or min(sm, mem) <= 0):
            raise ValueError("invalid NVML reading")
        last = end
    result = []
    for i in range(0, len(starts), WINDOW):
        j = i + WINDOW - 1
        stop = starts[j] + round(samples[j] * 1e6)
        # Drop queries straddling boundaries. Never extrapolate the clock
        # of a single call from a much slower telemetry stream.
        inside = [(sm, mem) for a, b, sm, mem in record["readings"] if starts[i] <= a and b <= stop]
        if len(inside) < 3:
            raise ValueError("insufficient clock coverage")
        sm, mem = zip(*inside)
        result.append((statistics.median(samples[i:j + 1]), statistics.median(sm),
                       statistics.median(mem), len(inside)))
    return result


def collect(cmd, env):
    nvml = ct.CDLL("libnvidia-ml.so.1")

    def check(status):
        if status:
            raise RuntimeError(f"NVML error {status}")

    check(nvml.nvmlInit_v2())
    try:
        gpu = ct.c_void_p()
        check(nvml.nvmlDeviceGetHandleByIndex_v2(0, ct.byref(gpu)))
        sm, mem = ct.c_uint(), ct.c_uint()
        readings = []
        with tempfile.TemporaryFile() as output:
            with subprocess.Popen(cmd, stdout=output, env=env) as process:
                while process.poll() is None:
                    begin = time.monotonic_ns()
                    # nvmlClockType_t: SM = 1, MEM = 2.
                    check(nvml.nvmlDeviceGetClockInfo(gpu, 1, ct.byref(sm)))
                    check(nvml.nvmlDeviceGetClockInfo(gpu, 2, ct.byref(mem)))
                    readings.append([begin, time.monotonic_ns(), sm.value, mem.value])
                    time.sleep(0.005)
                if process.returncode:
                    raise RuntimeError("CUDA score failed")
            output.seek(0)
            score = json.load(output)
    finally:
        check(nvml.nvmlShutdown())
    return score, readings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("model")
    parser.add_argument("reference")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--compiler", required=True)
    parser.add_argument("--cuda-clients", nargs="*", default=[])
    args = parser.parse_args()
    build = args.build.resolve()
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = os.pathsep.join(filter(None, [str(build), env.get("LD_LIBRARY_PATH")]))
    device, driver = nvidia("name,driver_version")
    check_cuda_clients(args.cuda_clients)
    score, readings = collect([
        sys.executable, Path(__file__).with_name("latency.py"), "4090-laptop", build,
        args.model, args.reference, "--revision", args.revision, "--mode", "specialized",
        "--sustained", "--timeline",
    ], env)
    check_cuda_clients(args.cuda_clients)
    record = dict(device=device, driver=driver, compiler=args.compiler, score=score, readings=readings)
    for ms, sm, mem, count in windows(record):
        print(f"{ms:.6f} ms  SM {sm} MHz  memory {mem} MHz  n={count}", file=sys.stderr)
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
