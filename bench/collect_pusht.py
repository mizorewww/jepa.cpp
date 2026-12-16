"""Collect small gym-pusht rollouts in the CleanJepa trajectory layout."""

import argparse
import os
from pathlib import Path

import h5py
import numpy as np


def collect(path: Path, episodes: int, seed: int):
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    rng = np.random.default_rng(seed)
    env = gym.make(
        "gym_pusht/PushT-v0", obs_type="pixels", observation_width=96, observation_height=96
    )
    try:
        with h5py.File(path, "x") as file:
            columns = {}
            for key, shape, dtype in (
                ("pixels", (96, 96, 3), "u1"),
                ("action", (2,), "f4"),
                ("episode_idx", (), "i8"),
                ("step_idx", (), "i8"),
            ):
                columns[key] = file.create_dataset(
                    key,
                    (episodes * 48, *shape),
                    dtype=dtype,
                    chunks=(48, *shape),
                    maxshape=(None, *shape),
                )
            row = 0
            for i in range(episodes):
                obs, info = env.reset(seed=13000 + i)
                for t in range(48):
                    if t % 4 == 0:
                        target = info["block_pose"][:2] + rng.normal(0, 120, 2)
                        action = np.clip(target, 20, 492).astype(np.float32)
                    columns["pixels"][row] = obs
                    columns["action"][row] = action
                    columns["episode_idx"][row] = i
                    columns["step_idx"][row] = t
                    row += 1
                    obs, _, done, trunc, info = env.step(action)
                    if done or trunc:
                        break
            for column in columns.values():
                column.resize(row, axis=0)
            print(f"steps={row} episodes={episodes}")
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--episodes", type=int, default=128)
    parser.add_argument("--seed", type=int, default=434)
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("episodes must be positive")
    collect(args.output, args.episodes, args.seed)
