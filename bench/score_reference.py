"""Generate all FP32 reference costs for jepa-bench's deterministic LeWM inputs."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from cleanjepa import from_pretrained


@torch.inference_mode()
def generate(bundle, samples, horizon, output):
    model = from_pretrained(bundle, device="cpu").eval()
    if getattr(model, "representation", None) != "cls":
        raise ValueError("Expected a CLS world model")
    rng = np.random.RandomState(2026)

    def inputs(*shape):
        # Match std::mt19937 and tools/bench.cpp's upper-24-bit mapping.
        words = rng.randint(0, 2**32, size=math.prod(shape), dtype=np.uint32)
        return torch.from_numpy((words >> 8).astype(np.float32)).reshape(shape) * 2**-23 - 1

    h, d, a = model.history_size, model.embed_dim, model.action_dim
    states = inputs(h, d)
    past = inputs(h - 1, a)
    plans = inputs(samples, horizon, a)
    goal = inputs(d)
    actions = torch.cat((past.expand(samples, -1, -1), plans), dim=1)
    path = model.rollout(states.expand(samples, -1, -1), actions)
    costs = (path[:, -1] - goal).square().sum(dim=1)
    if not torch.isfinite(costs).all():
        raise ValueError("Nonfinite score in reference model")
    costs.numpy().astype("<f4", copy=False).tofile(output)
    print(f"best={costs.argmin().item()} cost={costs.min().item():.8g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("samples", type=int)
    parser.add_argument("horizon", type=int)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.horizon < 1:
        parser.error("Expected positive sample count and horizon")
    generate(args.bundle, args.samples, args.horizon, args.output)
