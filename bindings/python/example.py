"""Minimal end-to-end example exercising load, encode, rollout, and score."""

from __future__ import annotations

import argparse
import sys

import jepa
import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser(description="Run a minimal libjepa Python smoke demo.")
    parser.add_argument("model", help="Path to a JEPA GGUF model file.")
    parser.add_argument("--device", default="CPU", help="ggml device name (default: CPU).")
    parser.add_argument("--threads", type=int, default=1, help="CPU thread count (default: 1).")
    parser.add_argument("--lib", default=None, help="Explicit path to shared libjepa.")
    args = parser.parse_args()

    rng = np.random.default_rng(0)

    with jepa.load(
        args.model, device=args.device, threads=args.threads, lib_path=args.lib
    ) as model:
        cfg = model.config
        print(f"config: {cfg}")

        h = min(3, max(1, cfg.history)) if cfg.history > 0 else 1
        frames = rng.standard_normal((h + 1, 3, cfg.image_size, cfg.image_size), dtype=np.float32)

        with model.context(device=args.device, threads=args.threads) as ctx:
            encoded = ctx.encode(frames)
            print(f"encode: {frames.shape} -> {encoded.shape}")

            if cfg.pred_depth == 0 or cfg.action_dim == 0 or cfg.history == 0:
                print("encoder-only model; skipping rollout and score")
                return 0

            states = encoded[:h]
            goal = encoded[h]
            horizon = 2
            candidates_n = 4

            actions = rng.standard_normal((h - 1 + horizon, cfg.action_dim), dtype=np.float32)
            trajectory = ctx.rollout(states, actions)
            print(f"rollout: states={states.shape}, actions={actions.shape} -> {trajectory.shape}")

            past = actions[: h - 1]
            candidates = rng.standard_normal(
                (candidates_n, horizon, cfg.action_dim), dtype=np.float32
            )
            costs = ctx.score(states, past, candidates, goal)
            best = int(np.argmin(costs))
            print(f"score: costs={costs.tolist()} (best={best})")

    return 0


if __name__ == "__main__":
    sys.exit(main())
