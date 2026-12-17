"""Exercise one device upload per live model across GGML and native scorers."""

import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import gguf
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


def context(model, native):
    # Configure every context before starting worker threads.
    os.environ["JEPA_SCORE_MODE"] = "specialized" if native else "step"
    os.environ["JEPA_PLAN_MODE"] = "resident" if native else "host"
    return model.context()


def exercise(device, path, other):
    rng = np.random.default_rng(197)
    samples = [
        tuple(rng.standard_normal(s, dtype=np.float32) for s in ((3, 64), (2, 2), (64, 8, 2), (64,)))
        for _ in range(3)
    ]

    def run(ctx, native, i):
        states, past, plans, goal = samples[i]
        costs = ctx.score(states, past, plans, goal)
        if not native:
            return costs
        params = jepa.Plan(method="cem" if i % 2 else "mppi", horizon=8, samples=64,
                           iterations=3, seed=74 + i, elites=8, temperature=4.0)
        return np.concatenate((costs, ctx.plan(states, past, goal, params).ravel()))

    with jepa.Model(path, device=device) as a, jepa.Model(other, device=device) as b:
        refs = {}
        for model in (a, b):
            for native in (False, True):
                with context(model, native) as ctx:
                    refs[model, native] = [run(ctx, native, i) for i in range(3)]
        if np.array_equal(refs[a, True][0], refs[b, True][0]):
            raise AssertionError("different prediction heads produced identical scores")

        with ExitStack() as stack:
            live = [(m, native, stack.enter_context(context(m, native)))
                    for m in (a, b) for native in (True, True, False)]
            barrier = Barrier(len(live), timeout=30)

            def replay(item):
                model, native, ctx = item
                barrier.wait()
                for i in (2, 0, 1, 2):
                    actual = run(ctx, native, i)
                    if not np.isfinite(actual).all():
                        raise AssertionError("nonfinite GPU output")
                    np.testing.assert_array_equal(actual, refs[model, native][i])

            with ThreadPoolExecutor(max_workers=len(live)) as pool:
                list(pool.map(replay, live))
            live[0][2].close()
            np.testing.assert_array_equal(run(live[1][2], True, 1), refs[a, True][1])
            live[1][2].close()
            # Only the GGML context still owns this upload.
            with context(a, True) as replacement:
                np.testing.assert_array_equal(run(replacement, True, 0), refs[a, True][0])
            np.testing.assert_array_equal(run(live[2][2], False, 1), refs[a, False][1])
        with context(a, True) as fresh:
            np.testing.assert_array_equal(run(fresh, True, 2), refs[a, True][2])


def check(device, path):
    with TemporaryDirectory() as root:
        other = Path(root) / "other.gguf"
        shutil.copyfile(path, other)
        reader = gguf.GGUFReader(other, mode="r+")
        matrix = next(t for t in reader.tensors if t.name == "pred_head.net.3.weight")
        matrix.data[:] *= np.float32(-1)
        reader.data.flush()
        result = subprocess.run(
            [sys.executable, __file__, device, path, str(other)],
            env=dict(os.environ, JEPA_TRACE_DISPATCH="1", NVIDIA_TF32_OVERRIDE="0"),
            capture_output=True, text=True, timeout=120,
        )
        if result.returncode:
            raise RuntimeError(result.stderr[-3000:])
        events = re.findall(r"^jepa: gpu weights=(\w+) bytes=(\d+)$", result.stderr, re.M)
        expected = ["created"] * 4 + ["created", "shared", "shared"] * 2 + ["shared", "created"]
        sizes = {int(n) for _, n in events}
        if [k for k, _ in events] != expected or len(sizes) != 1 or min(sizes) <= 0:
            raise AssertionError(f"unexpected upload lifetime: {events}")
        panels = re.findall(r"^jepa: gpu panels=(\w+) bytes=(\d+)$", result.stderr, re.M)
        expected_bytes = 4 * (3 * 2 * 64 * 2048 + (2 * 64 * 768 if device == "CUDA0" else 0))
        if len(panels) != 8 or any(int(n) != expected_bytes for _, n in panels):
            raise AssertionError(f"unexpected packed matrix allocations: {panels}")
        # Model-independent FP32 payload. HIP reuses the mixed buffer
        # for conditioning. CUDA has to read and write both concurrently.
        frames = 3 * 64
        inputs = 3 * 64 + 4 + 64 * 8 * 2 + 64
        planner = 32 + 32 * 64 * 8 * 2
        splits = 32 if device == "CUDA0" else 16
        rows = 2 + (device == "CUDA0")  # history, state, optional conditioned input
        workspace = inputs + 64 + 2 * 544 * 384 + planner
        workspace += frames * (256 + (rows + splits) * 64)
        sizes = re.findall(r"^jepa: gpu workspace_bytes=(\d+)$", result.stderr, re.M)
        if sizes != [str(4 * workspace)] * len(panels):
            raise AssertionError(f"unexpected private workspace sizes: {sizes}")
        actions = [event for event, _ in panels]
        if (actions[:2] != ["created"] * 2 or actions[-2:] != ["created"] * 2
                or sorted(actions[2:6]) != ["created"] * 2 + ["shared"] * 2):
            raise AssertionError(f"unexpected packed matrix lifetime: {actions}")
        for mode in ("ggml", "specialized"):
            if f"executor={mode} batch=64" not in result.stderr:
                raise AssertionError(f"missing {mode} dispatch")
        print(f"{device} model_bytes={events[0][1]} uploads={expected.count('created')}")


if __name__ == "__main__":
    if len(sys.argv) == 3:
        check(*sys.argv[1:])
    else:
        exercise(*sys.argv[1:])
