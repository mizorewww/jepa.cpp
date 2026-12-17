"""Check compact GPU history against the full CPU graph and isolate each candidate."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa

rng = np.random.default_rng(2026)
states, past, plans, goal = [
    rng.uniform(-1, 1, shape).astype(np.float32)
    for shape in ((3, 64), (2, 2), (64, 8, 2), (64,))
]
os.environ["JEPA_SCORE_MODE"] = "step"
with jepa.Model(sys.argv[1], device="CPU", threads=1) as model, model.context() as cpu:
    os.environ["JEPA_SCORE_MODE"] = "specialized"
    with model.context(device=sys.argv[2]) as gpu:
        def check(actions):
            actual = gpu.score(states, past, actions, goal)
            expected = cpu.score(states, past, actions, goal)
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False)
            return actual

        baseline = check(plans)
        for index in (0, 1, 15, 16, 31, 32, 47, 48, 62, 63):
            changed = plans.copy()
            changed[index, 0] *= -1
            other = np.arange(64) != index
            np.testing.assert_array_equal(check(changed)[other], baseline[other])
        # Every candidate now has the same first action, then distinct suffixes.
        shared = plans.copy()
        shared[:, 0] = plans[0, 0]
        check(shared)
        past *= -1
        check(plans)
        past *= -1
        np.testing.assert_array_equal(check(plans), baseline)
