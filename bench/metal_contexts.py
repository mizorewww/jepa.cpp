"""Measure checked first scores with another model's Metal scorer kept alive."""

import argparse
import json
import math
import os
import platform
import statistics
import sys
import time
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
    args = parser.parse_args()
    for key in ("model", "reference"):
        if digest(getattr(args, key)) != PROFILE[key + "_sha256"]:
            parser.error(f"unexpected {key} digest")
    lib = (args.build / "libjepa.dylib").resolve(strict=True)
    sha = digest(lib)
    os.environ.update(
        JEPA_LIB=str(lib), JEPA_SCORE_MODE=args.mode, JEPA_TRACE_DISPATCH="1"
    )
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

    # Load both models independently. Keep the anchor alive across all measurements.
    with (
        jepa.Model(args.model, device="MTL0") as a,
        jepa.Model(args.model, device="MTL0") as b,
    ):
        with a.context() as anchor:
            cold = timed(anchor, 0)
            first = []
            for shift in range(1, 17):
                with b.context() as ctx:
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
    for key, values in (("first", first), ("warm", warm)):
        record[key + "_median_ms"] = statistics.median(values)
        record[key + "_p95_ms"] = sorted(values)[math.ceil(len(values) * 0.95) - 1]
    print(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    main()
