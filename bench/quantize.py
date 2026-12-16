#!/usr/bin/env python3
"""Evaluate LeWM GGUF quantization (f32, f16, q8_0, q4_0) against f32 via libjepa."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "convert"), str(ROOT / "bindings" / "python")]

import jepa  # noqa: E402
from convert_to_gguf import convert_bundle  # noqa: E402

PRECISIONS = ("f32", "f16", "q8_0", "q4_0")


def _pair(actual: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if actual.shape != ref.shape:
        raise ValueError(f"Shape mismatch: {actual.shape} vs {ref.shape}")
    return np.asarray(actual, np.float64).ravel(), np.asarray(ref, np.float64).ravel()


def rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    a, r = _pair(actual, ref)
    return float(np.linalg.norm(a - r)) / max(1e-10, float(np.linalg.norm(r)))


def pairwise_agreement(actual: np.ndarray, ref: np.ndarray) -> float:
    a, r = _pair(actual, ref)
    if r.size < 2:
        return 1.0
    i, j = np.triu_indices(r.size, k=1)
    return float(np.mean(np.sign(a[i] - a[j]) == np.sign(r[i] - r[j])))


def evaluate(
    model: jepa.Model, pixels: np.ndarray, actions: np.ndarray, cands: np.ndarray, tag: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h = model.config.history
    states = model.encode(pixels)
    past = actions[: h - 1] if h > 1 else None
    traj = model.rollout(states[:h], actions)
    costs = model.score(states[:h], past, cands, states[h])
    for name, arr in (("states", states), ("trajectory", traj), ("costs", costs)):
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite {name} for {tag}")
    return states, traj, costs


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path, help="Local cleanjepa/v2 LeWM bundle directory.")
    p.add_argument("output", type=Path, help="Output directory for converted GGUF files.")
    p.add_argument("--device", default="CPU")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--candidates", type=int, default=16)
    p.add_argument("--seed", type=int, default=41)
    args = p.parse_args(argv)
    if not args.bundle.is_dir():
        p.error(f"Bundle directory not found: {args.bundle}")
    if args.threads < 1 or args.steps < 1 or args.candidates < 1 or args.seed < 0:
        p.error("--threads, --steps, --candidates must be >= 1 and --seed >= 0")

    args.output.mkdir(parents=True, exist_ok=True)
    h, ref = 0, None
    pixels = actions = cands = None

    for prec in PRECISIONS:
        path = args.output / f"{prec}.gguf"
        convert_bundle(args.bundle, path, quant_type=prec)
        with jepa.load(path, device=args.device, threads=args.threads) as model:
            if ref is None:
                cfg = model.config
                if not (cfg.action_dim and cfg.history and cfg.pred_depth):
                    raise ValueError("Expected a LeWM world model bundle")
                h, f32 = cfg.history, np.float32
                rng = np.random.default_rng(args.seed)
                pixels = rng.standard_normal((h + 1, 3, cfg.image_size, cfg.image_size), f32)
                actions = rng.standard_normal((h - 1 + args.steps, cfg.action_dim), f32)
                cands = rng.standard_normal((args.candidates, args.steps, cfg.action_dim), f32)
                print(
                    f"device={args.device} threads={args.threads} "
                    f"H={h} K={args.steps} S={args.candidates} seed={args.seed}"
                )
                print(
                    f"{'type':<5} {'bytes':>10} {'enc_rel_l2':>11} {'traj_rel_l2':>11} "
                    f"{'cost_rel_l2':>11} {'top1':>4} {'pairwise':>8}"
                )
            states, traj, costs = evaluate(model, pixels, actions, cands, prec)
        if ref is None:
            ref = (states, traj, costs)
        enc_e, traj_e = rel_l2(states, ref[0]), rel_l2(traj[h:], ref[1][h:])
        cost_e, pair = rel_l2(costs, ref[2]), pairwise_agreement(costs, ref[2])
        top1 = int(int(np.argmin(costs)) == int(np.argmin(ref[2])))
        if not all(math.isfinite(v) for v in (enc_e, traj_e, cost_e, pair)):
            raise ValueError(f"Non-finite metric for {prec}")
        print(
            f"{prec:<5} {path.stat().st_size:>10d} {enc_e:>11.6g} "
            f"{traj_e:>11.6g} {cost_e:>11.6g} {top1:>4d} {pair:>8.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
