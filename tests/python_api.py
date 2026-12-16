"""Exercise the installed C ABI through the public NumPy binding."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa

root = Path(sys.argv[1])
for kind in ["", "token", "factorized", "ac-block", "ac-interleaved", "vjepa2"]:
    folder = root / kind
    with jepa.Model(folder / "model.gguf", threads=2) as model:
        cfg = model.config
        shape = (3,) + ((model.frames,) if model.frames > 1 else ()) + (cfg.image_size,) * 2
        pixels = np.fromfile(folder / "pixels.bin", "<f4").reshape((-1, *shape))
        states = model.encode(pixels)
        np.testing.assert_allclose(
            states.ravel(), np.fromfile(folder / "states.bin", "<f4"), atol=1e-4, rtol=1e-4
        )
        if not cfg.action_dim:
            continue
        assert model.cost == ("mean_l1" if kind.startswith("ac") else "squared_l2")
        actions = np.fromfile(folder / "actions.bin", "<f4").reshape(-1, cfg.action_dim)
        trajectory = model.rollout(states[:3], actions)
        np.testing.assert_allclose(
            trajectory.ravel(), np.fromfile(folder / "trajectory.bin", "<f4"), atol=1e-4, rtol=1e-4
        )
        for method in ("cem", "mppi"):
            params = jepa.Plan(method=method, samples=8, elites=2, iterations=2, horizon=2)
            plan = model.plan(states[:3], actions[:2], states[3], params)
            assert plan.shape == (2, cfg.action_dim)
            costs = model.score(states[:3], actions[:2], plan[None], states[3])
            assert costs.shape == (1,) and np.isfinite(costs).all()
