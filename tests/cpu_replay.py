"""Require bitwise replay of FP32 scores and iterative plans across two builds."""

import argparse
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa

WORKERS = (1, 2, 4, 8, 16, 32, 64) if platform.system() == "Darwin" else (1, 2, 4, 8)
ITERATIONS = (1, 3, 32)


def workers(device):
    return WORKERS if device == "CPU" else (1,)


def capture(library, models, output, device):
    rng = np.random.default_rng(42)
    samples = [
        tuple(
            rng.uniform(-1, 1, shape).astype(np.float32)
            for shape in ((3, 64), (2, 2), (64, 8, 2), (64,))
        )
        for _ in range(10)
    ]
    states, past, _, goal = samples[0]
    arrays = {}
    threads = 4 if device == "CPU" else 1
    for i, path in enumerate(models):
        with jepa.Model(path, device=device, threads=threads, lib_path=library) as model:
            for n in workers(device):
                with model.context(threads=n) as ctx:
                    key = f"model_{i}_workers_{n}"
                    arrays[f"{key}_scores"] = np.stack([ctx.score(*args) for args in samples])
                    for method in ("cem", "mppi"):
                        for count in ITERATIONS:
                            params = jepa.Plan(
                                method=method,
                                horizon=8,
                                samples=64,
                                elites=8,
                                iterations=count,
                                seed=12,
                            )
                            arrays[f"{key}_{method}_{count}"] = ctx.plan(states, past, goal, params)
                            # A resident plan replays the same scorer with different
                            # candidates. Check the first score after that handoff.
                            if device != "CPU":
                                idx = count % len(samples)
                                actual = ctx.score(*samples[idx])
                                if actual.tobytes() != arrays[f"{key}_scores"][idx].tobytes():
                                    raise ValueError(f"score changed after {key} {method} {count}")
    np.savez(output, **arrays)


def compare(before, after):
    if not before.files or before.files != after.files:
        raise ValueError("incomplete replay")
    failures = winners = decisions = 0
    worst_first = {}
    for key in before.files:
        a, b = before[key], after[key]
        for x in (a, b):
            shape = (10, 64) if key.endswith("_scores") else (8, 2)
            if x.dtype != np.float32 or x.shape != shape or not np.isfinite(x).all():
                raise ValueError(f"invalid replay output {key}")
        if key.endswith("_scores"):
            decisions += len(a)
            winners += np.count_nonzero(a.argmin(axis=1) != b.argmin(axis=1))
        else:
            # Only the first action is applied by receding-horizon control.
            method, iterations = key.rsplit("_", 2)[1:]
            group = (method, int(iterations))
            first = np.max(np.abs(a[0].astype(np.float64) - b[0]))
            worst_first[group] = max(worst_first.get(group, 0.0), first)
        if a.tobytes() != b.tobytes():
            failures += 1
            print(f"{key} max_abs={np.abs(a - b).max():.9g}", file=sys.stderr)
    if failures:
        print(f"score_winner_changes={winners}/{decisions}", file=sys.stderr)
        for (method, iterations), error in sorted(worst_first.items()):
            print(
                f"{method} iterations={iterations} first_action_max_abs={error:.9g}",
                file=sys.stderr,
            )
        raise SystemExit(f"{failures} replay arrays changed")
    print(f"identical FP32 arrays={len(before.files)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument(
        "--device", default="CPU", help="CPU uses host plans, GPUs use resident plans"
    )
    parser.add_argument("--mode", choices=("specialized", "persistent"), default="specialized")
    args = parser.parse_args()
    if args.mode == "persistent" and args.device != "MTL0":
        parser.error("persistent replay requires MTL0")
    # Separate processes keep the two runtimes and their dependent libraries isolated.
    with tempfile.TemporaryDirectory() as temp:
        files = [Path(temp) / name for name in ("before.npz", "after.npz")]
        for library, output in zip((args.before, args.after), files, strict=True):
            env = dict(
                os.environ,
                JEPA_SCORE_MODE=args.mode,
                JEPA_PLAN_MODE="host" if args.device == "CPU" else "resident",
                JEPA_TRACE_DISPATCH="1",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--capture",
                    library.resolve(strict=True),
                    output,
                    args.device,
                    *args.models,
                ],
                env=env,
                stderr=subprocess.PIPE,
                text=True,
            )
            trace = f"jepa: executor={args.mode} batch=64 history=3 graph_steps=8"
            expected = len(workers(args.device)) * len(args.models)
            if (
                result.returncode
                or result.stderr.splitlines().count(trace) != expected
                or "executor=ggml" in result.stderr
            ):
                raise RuntimeError(
                    f"{args.mode} {args.device} replay failed for {library}\n{result.stderr}"
                )
        with np.load(files[0]) as before, np.load(files[1]) as after:
            compare(before, after)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--capture"]:
        capture(sys.argv[2], sys.argv[5:], sys.argv[3], sys.argv[4])
    else:
        main()
