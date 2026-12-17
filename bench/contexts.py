"""Measure checked first scores with an active CPU or GPU scorer."""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from latency import PROFILE, digest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--mode", required=True, choices=["specialized", "persistent"])
    parser.add_argument(
        "--target", choices=PROFILE["targets"], default="m3-max-metal"
    )
    args = parser.parse_args()
    target = PROFILE["targets"][args.target]
    metal = target["device"] == "MTL0"
    gpu = target["device"] in ("CUDA0", "ROCm0")
    if not metal and args.mode != "specialized":
        parser.error("persistent scoring requires Metal")
    if sys.platform != ("darwin" if args.target.startswith("m3-max-") else "linux"):
        parser.error("unexpected host platform")
    if args.target == "zen4-cpu" and os.sched_getaffinity(0) != set(range(8)):
        parser.error("bind the process to CPUs 0-7")
    for key in ("model", "reference"):
        if digest(getattr(args, key)) != PROFILE[key + "_sha256"]:
            parser.error(f"unexpected {key} digest")
    name = "libjepa.dylib" if sys.platform == "darwin" else "libjepa.so"
    lib = (args.build / name).resolve(strict=True)
    sha = digest(lib)
    os.environ.update(
        JEPA_LIB=str(lib), JEPA_SCORE_MODE=args.mode, JEPA_TRACE_DISPATCH="1"
    )
    if gpu:
        os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    oracle = np.fromfile(args.reference, dtype="<f4")
    rng = np.random.RandomState(PROFILE["seed"])

    def sample(*shape):
        words = rng.randint(0, 2**32, size=shape, dtype=np.uint32)
        return (words >> 8).astype(np.float32) * np.float32(2**-23) - 1

    states, past, plans, goal = (
        sample(3, 64),
        sample(2, 2),
        sample(64, 8, 2),
        sample(64),
    )
    worst = 0.0

    def timed(ctx, shift):
        nonlocal worst
        candidates = np.roll(plans, shift, axis=0)
        ref = np.roll(oracle, shift)
        start = time.perf_counter_ns()
        got = ctx.score(states, past, candidates, goal)
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        if not np.isfinite(got).all() or got.argmin() != ref.argmin():
            raise ValueError("nonfinite cost or changed winner")
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)
        worst = max(worst, float(np.max(np.abs(got - ref))))
        return elapsed

    # Only Metal pipelines span independently loaded models.
    with ExitStack() as stack:
        def load():
            model = jepa.Model(args.model, device=target["device"], threads=target["threads"],
                               lib_path=lib)
            return stack.enter_context(model)

        a = load()
        b = load() if metal else a
        anchor = stack.enter_context(a.context())
        cold = timed(anchor, 0)
        first, create = [], []
        for shift in range(1, 17):
            start = time.perf_counter_ns()
            with b.context() as ctx:
                create.append((time.perf_counter_ns() - start) * 1e-6)
                first.append(timed(ctx, shift))
        with b.context() as ctx:
            setup = timed(ctx, 17)
            for _ in range(PROFILE["warmup_after_first"]):
                timed(ctx, 0)
            warm = [timed(ctx, 0) for _ in range(PROFILE["iterations"])]
        timed(anchor, 0)
    if digest(lib) != sha:
        raise ValueError("library changed during measurement")
    record = dict(
        profile=PROFILE["name"],
        mode=args.mode,
        revision=args.revision,
        platform=platform.platform(),
        libjepa_sha256=sha,
        model_sha256=digest(args.model),
        reference_sha256=digest(args.reference),
        anchor_first_ms=cold,
        first_ms=first,
        warm_context_first_ms=setup,
        warm_ms=warm,
        max_abs=worst,
    )
    if not metal:
        record.update(target=args.target, threads=target["threads"], same_model=True)
    samples = {"first": first, "warm": warm}
    if gpu:
        record["create_ms"] = create
        samples["create"] = create
    for key, values in samples.items():
        record[key + "_median_ms"] = statistics.median(values)
        record[key + "_p95_ms"] = sorted(values)[math.ceil(len(values) * 0.95) - 1]
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
