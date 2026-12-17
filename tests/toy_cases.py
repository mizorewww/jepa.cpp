"""Cross-check saved tasks and every native-resolution Toy Square frame."""

import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from cleanjepa.worlds import toy

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
from toy import _prep_frame, tasks

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "inputs.json"
    args = SimpleNamespace(
        seed=42,
        tasks=32,
        reach_steps=3,
        threshold=0.1,
        step_size=0.15,
        cases=None,
        save_cases=path,
    )
    expected = tasks(args)
    args.cases, args.save_cases = path, None
    np.testing.assert_array_equal(tasks(args), expected)
    args.seed += 1
    try:
        tasks(args)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted wrong seed")

mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
grid = torch.arange(25, dtype=torch.float32) / 24
positions = torch.cartesian_prod(grid, grid)
frames = (toy.render(positions, size=16) - mean) / std
for pos, frame in zip(positions, frames, strict=True):
    np.testing.assert_array_equal(
        _prep_frame(pos[None].numpy(), 16, 16)[0], frame.numpy()
    )
