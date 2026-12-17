"""Check model-local CPU weight packing across competing first calls and teardown."""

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


def exercise(path, other):
    rng = np.random.default_rng(42)
    samples = [
        tuple(rng.standard_normal(s, dtype=np.float32) for s in ((3, 64), (2, 2), (64, 8, 2), (64,)))
        for _ in range(3)
    ]
    with jepa.Model(path, device="CPU") as a, jepa.Model(other, device="CPU") as b:
        keys = [(m, n) for m in (a, b) for n in (1, 4)]
        refs = {}
        for m, n in keys:
            with m.context(threads=n) as ctx:
                refs[m, n] = np.stack([ctx.score(*sample) for sample in samples])
        if np.array_equal(refs[a, 1], refs[b, 1]):
            raise AssertionError("changed matrix did not affect the scores")
        barrier = Barrier(len(keys), timeout=30)
        with ExitStack() as stack:
            contexts = {key: stack.enter_context(key[0].context(threads=key[1])) for key in keys}

            def run(key):
                barrier.wait()
                for i in (0, 2, 1, 0):
                    got = contexts[key].score(*samples[i])
                    if not np.isfinite(got).all():
                        raise AssertionError("nonfinite cost")
                    np.testing.assert_array_equal(got, refs[key][i])

            with ThreadPoolExecutor(max_workers=len(keys)) as pool:
                list(pool.map(run, keys))
            contexts[a, 1].close()
            with a.context(threads=1) as replacement:
                np.testing.assert_array_equal(replacement.score(*samples[2]), refs[a, 1][2])
            np.testing.assert_array_equal(contexts[a, 4].score(*samples[1]), refs[a, 4][1])
        with a.context(threads=4) as fresh:
            np.testing.assert_array_equal(fresh.score(*samples[0]), refs[a, 4][0])


def check(path):
    with TemporaryDirectory() as root:
        other = Path(root) / "other.gguf"
        shutil.copyfile(path, other)
        reader = gguf.GGUFReader(other, mode="r+")
        matrix = next(t for t in reader.tensors if t.name == "pred_head.net.3.weight")
        matrix.data[:] *= np.float32(-1)
        reader.data.flush()
        result = subprocess.run(
            [sys.executable, __file__, path, str(other)],
            env=dict(os.environ, JEPA_SCORE_MODE="specialized", JEPA_TRACE_DISPATCH="1"),
            stderr=subprocess.PIPE, text=True, timeout=90,
        )
        if result.returncode:
            raise RuntimeError(result.stderr)
        events = re.findall(r"^jepa: cpu panels=(\w+)$", result.stderr, re.M)
        # Isolated references expire. Each racing pair shares one packing.
        # The replacement borrows a live pack, the final scorer must repack.
        if (events[:4] != ["created"] * 4 or sorted(events[4:8]) != ["created"] * 2 + ["shared"] * 2
                or events[8:] != ["shared", "created"]):
            raise AssertionError(f"unexpected packed panel lifetime: {events}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        check(sys.argv[1])
    else:
        exercise(*sys.argv[1:])
