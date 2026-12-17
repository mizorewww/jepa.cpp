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
        # Exercise the two compact windows, the first dense window and
        # every subsequent ring rotation. Move candidates across tile edges.
        order = rng.permutation(len(plans))
        for depth in range(1, plans.shape[1] + 1):
            shared = plans.copy()
            shared[:, :depth] = plans[0, :depth]
            scores = check(shared)
            np.testing.assert_array_equal(check(shared[order]), scores[order])
            if depth == plans.shape[1]:
                np.testing.assert_array_equal(scores, np.full_like(scores, baseline[0]))
        # Change each history action separately, then both on the same graph.
        for history in (*past, past):
            history *= -1
            check(plans)
            history *= -1
            np.testing.assert_array_equal(check(plans), baseline)
