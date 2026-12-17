"""Check concurrent first use, isolation and expiry of shared Metal pipelines."""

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

MODES = ("specialized", "persistent")


def change_head(path):
    model = gguf.GGUFReader(path, mode="r+")
    bias = next(t for t in model.tensors if t.name == "pred_head.net.3.bias")
    bias.data[:] += np.float32(0.125)
    model.data.flush()


def exercise(path, other):
    rng = np.random.default_rng(42)
    samples = [
        tuple(rng.standard_normal(s, dtype=np.float32) for s in ((3, 64), (2, 2), (64, 8, 2), (64,)))
        for _ in range(3)
    ]

    def open_context(stack, model, mode):
        os.environ["JEPA_SCORE_MODE"] = mode
        return stack.enter_context(model.context())

    def fresh(model, mode):
        with ExitStack() as stack:
            ctx = open_context(stack, model, mode)
            return np.stack([ctx.score(*args) for args in samples])

    with jepa.Model(path, device="MTL0") as a, jepa.Model(other, device="MTL0") as b:
        keys = [(model, mode) for model in (a, b) for mode in MODES]
        refs = {key: fresh(*key) for key in keys}
        for mode in MODES:
            if np.array_equal(refs[a, mode], refs[b, mode]):
                raise AssertionError("model fixture did not change scores")
        barrier = Barrier(len(keys), timeout=30)
        with ExitStack() as keep, ExitStack() as first:
            # Choose policies before launching threads. Workers never mutate the environment.
            contexts = {
                key: open_context(first if key[0] is a else keep, *key) for key in keys
            }

            def run(key):
                barrier.wait()
                for i in (0, 2, 1, 0):
                    got = contexts[key].score(*samples[i])
                    if not np.isfinite(got).all():
                        raise AssertionError("nonfinite cost")
                    np.testing.assert_array_equal(got, refs[key][i])

            with ThreadPoolExecutor(max_workers=len(keys)) as pool:
                list(pool.map(run, keys))
            first.close()
            for mode in MODES:
                np.testing.assert_array_equal(contexts[b, mode].score(*samples[1]), refs[b, mode][1])
        for mode in MODES:
            np.testing.assert_array_equal(fresh(a, mode), refs[a, mode])


def check(path):
    with TemporaryDirectory() as root:
        other = Path(root) / "changed.gguf"
        shutil.copyfile(path, other)
        change_head(other)
        result = subprocess.run(
            [sys.executable, __file__, path, str(other)],
            env=dict(os.environ, JEPA_TRACE_DISPATCH="1"),
            stderr=subprocess.PIPE,
            text=True,
            timeout=90,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        # Each specialized context owns its resource declarations, including
        # the two that share pipeline states. Direct encoding has no list.
        commands = re.findall(r"^jepa: metal indirect_commands=(\d+)$", result.stderr, re.M)
        policies = re.findall(r"^jepa: metal residency=(.*)$", result.stderr, re.M)
        fused = re.findall(r"^jepa: metal fused_attention=(.*)$", result.stderr, re.M)
        if fused and fused != ["16"] * 5:
            raise AssertionError(f"unexpected Metal attention schedule: {fused}")
        count = "102" if fused else "118"
        if len(commands) != 5 or any(c not in ("0", count) for c in commands):
            raise AssertionError(f"unexpected Metal recordings: {commands}")
        if len(policies) != commands.count(count) or any(
            policy not in ("queue", "encoder") for policy in policies
        ):
            raise AssertionError(f"unexpected Metal residency policies: {policies}")
        for mode in MODES:
            events = re.findall(rf"^jepa: metal pipelines=(\w+) schedule={mode}$", result.stderr, re.M)
            # Two isolated references, a racing pair, and a fresh scorer after teardown.
            if events != ["created", "created", "created", "shared", "created"]:
                raise AssertionError(f"{mode} pipeline lifetime: {events}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1])
    else:
        exercise(*sys.argv[1:])
