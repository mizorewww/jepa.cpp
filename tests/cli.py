"""Check raw tensor files, planning, and error handling against the generated fixture."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

tool, root = Path(sys.argv[1]), Path(sys.argv[2])
model = root / "model.gguf"
env = dict(
    os.environ,
    JEPA_THREADS="2",
    JEPA_PLAN_SAMPLES="16",
    JEPA_PLAN_ELITES="4",
    JEPA_PLAN_ITERATIONS="2",
)


def read(name):
    return np.fromfile(root / f"{name}.bin", "<f4")


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    states = read("states").reshape(4, -1)
    states[:3].tofile(work / "history")
    states[3].tofile(work / "goal")
    read("actions")[:4].tofile(work / "past")

    def run(command, *args):
        out = work / "out"
        subprocess.run([tool, command, model, *args, out], env=env, check=True)
        return np.fromfile(out, "<f4")

    for actual, expected in [
        (run("encode", root / "pixels.bin"), read("states")),
        (run("rollout", work / "history", root / "actions.bin"), read("trajectory")),
        (
            run(
                "score",
                work / "history",
                work / "past",
                root / "candidates.bin",
                work / "goal",
                "8",
            ),
            read("scores"),
        ),
    ]:
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)

    for method in ("cem", "mppi"):
        env["JEPA_PLAN_METHOD"] = method
        plan = run("plan", work / "history", work / "past", work / "goal", "2")
        assert plan.size == 4 and np.isfinite(plan).all()

    # A wrong input size must leave a preexisting output alone.
    saved = (work / "out").read_bytes()
    error = subprocess.run([tool, "encode", model, work / "past", work / "out"], env=env)
    assert error.returncode == 1 and (work / "out").read_bytes() == saved
