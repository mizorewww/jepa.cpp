"""Compare every state from one-graph rollouts and sliding windows."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa

rng = np.random.default_rng(41)
with jepa.Model(sys.argv[1], device=sys.argv[2], threads=1) as model:
    cfg = model.config
    h = cfg.history
    os.environ["JEPA_ROLLOUT_MODE"] = "step"
    with model.context() as step:
        os.environ["JEPA_ROLLOUT_MODE"] = "resident"
        with model.context() as resident:
            folder = Path(sys.argv[1]).parent

            def tensor(name, width):
                return np.fromfile(folder / f"{name}.bin", dtype="<f4").reshape(
                    -1, width
                )

            predicted = resident.rollout(
                tensor("states", cfg.dim)[:h], tensor("actions", cfg.action_dim)
            )
            np.testing.assert_allclose(
                predicted,
                tensor("trajectory", cfg.dim),
                rtol=1e-4,
                atol=1e-4,
                equal_nan=False,
            )
            for k in (1, 2, 8, 8, 16, 2):
                states = rng.standard_normal((h, cfg.dim), dtype=np.float32)
                actions = rng.standard_normal(
                    (h + k - 1, cfg.action_dim), dtype=np.float32
                )
                expected = step.rollout(states, actions)
                actual = resident.rollout(states, actions)
                print(sys.argv[2], k, np.max(np.abs(actual - expected)))
                np.testing.assert_array_equal(actual[:h], states)
                np.testing.assert_allclose(
                    actual, expected, rtol=1e-4, atol=1e-4, equal_nan=False
                )
            for length, k in [(h, 17), (h - 1, 2)]:
                actions = np.zeros((length + k - 1, cfg.action_dim), dtype=np.float32)
                try:
                    resident.rollout(states[:length], actions)
                except jepa.JepaError:
                    continue
                raise AssertionError("unsupported resident shape accepted")
