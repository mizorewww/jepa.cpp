"""Evaluate CEM or MPPI on Gymnasium gym_pusht/PushT-v0.

Use a model trained on the same RGB observations and absolute [0, 512] pusher
targets. Each model action represents frameskip consecutive raw actions. Use
--use-history to retain up to the model's context length across replans.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa

MEAN = np.array((0.485, 0.456, 0.406), np.float32).reshape(1, 3, 1, 1)
STD = np.array((0.229, 0.224, 0.225), np.float32).reshape(1, 3, 1, 1)
F32 = ("init_std", "min_std", "momentum", "temperature", "action_min", "action_max")


def _load_stats(bundle: Path, cfg: jepa.Config, raw_dim: int) -> tuple[np.ndarray, np.ndarray, int]:
    path = bundle / "config.json" if bundle.is_dir() else bundle
    data = json.loads(path.read_text(encoding="utf-8"))
    bcfg = data.get("config") or {}
    dcfg = bcfg.get("data") if isinstance(bcfg.get("data"), dict) else {}
    fs = bcfg["frameskip"] if bcfg.get("frameskip") is not None else dcfg.get("frameskip")
    hs = bcfg["history_size"] if bcfg.get("history_size") is not None else dcfg.get("history_size")
    frameskip = cfg.action_dim // raw_dim
    if (
        data.get("format") != "cleanjepa/v2"
        or bcfg.get("img_size") not in (None, cfg.image_size)
        or hs not in (None, cfg.history)
        or cfg.action_dim % raw_dim
        or frameskip < 1
        or (fs is not None and int(fs) != frameskip)
    ):
        raise ValueError(f"{path}: incompatible cleanjepa/v2 PushT bundle")
    stats = (data.get("metadata") or {}).get("action_stats") or data.get("action_stats")
    if not isinstance(stats, dict) or not {"mean", "std"} <= set(stats):
        raise ValueError(f"{path}: missing action_stats mean/std")
    mean, std = np.asarray(stats["mean"], np.float32), np.asarray(stats["std"], np.float32)
    if (
        mean.shape != (raw_dim,)
        or std.shape != (raw_dim,)
        or not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all())
    ):
        raise ValueError(f"{path}: invalid action_stats")
    return mean, std, frameskip


def _prep(env, obs, size: int) -> np.ndarray:
    arr = np.asarray(obs["pixels"] if isinstance(obs, dict) and "pixels" in obs else obs)
    if arr.ndim != 3 or arr.shape[2] != 3:
        arr = np.asarray(env.render())
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected HWC RGB frame, got shape {arr.shape}")
    x = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None], dtype=np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        x *= np.float32(1.0 / 255.0)
    if x.shape[2:] != (size, size):
        import torch

        x = torch.nn.functional.interpolate(
            torch.from_numpy(x), (size, size), mode="bilinear", align_corners=False
        ).numpy()
    return np.ascontiguousarray((x - MEAN) / STD, dtype=np.float32)


def _reset_task(env, ep_seed: int, size: int) -> tuple[np.ndarray, np.ndarray, dict]:
    _, info0 = env.reset(seed=ep_seed)
    gp = info0.get("goal_pose")
    gp = getattr(env.unwrapped, "goal_pose", None) if gp is None else gp
    if gp is None or len(gp) != 3:
        raise ValueError("PushT environment must expose 3D goal_pose")
    gx, gy, gt = (float(v) for v in gp)
    ax, ay = (448.0, 448.0) if np.hypot(gx - 64.0, gy - 64.0) < 160.0 else (64.0, 64.0)
    target = np.array([ax, ay, gx, gy, gt], np.float64)
    gobs, ginfo = env.reset(seed=ep_seed, options={"reset_to_state": target})
    # Pymunk rotates around the T's center of gravity, shifting the body's origin.
    # Measure the displacement at this angle, compensate and verify the actual goal pose.
    delta = np.asarray(ginfo["block_pose"])[:2] - target[2:4]
    target[2:4] -= delta
    gobs, ginfo = env.reset(seed=ep_seed, options={"reset_to_state": target})
    if not np.allclose(ginfo["block_pose"], [gx, gy, gt], atol=1e-4):
        raise RuntimeError("environment did not reach the requested goal pose")
    goal_px = _prep(env, gobs, size)
    obs, info = env.reset(seed=ep_seed)
    return _prep(env, obs, size), goal_px, info


def _summarize(eps: list[tuple[bool, int, float, float]]) -> dict:
    n, steps, succ = len(eps), [s for _, s, _, _ in eps], [s for ok, s, _, _ in eps if ok]
    return {
        "successes": len(succ),
        "tasks": n,
        "success_rate": len(succ) / n,
        "steps": {
            "total": sum(steps),
            "mean": sum(steps) / n,
            "mean_success": sum(succ) / len(succ) if succ else None,
            "per_task": steps,
        },
        "coverage": {
            "final_mean": sum(c for _, _, c, _ in eps) / n,
            "max_mean": sum(m for _, _, _, m in eps) / n,
            "per_task_final": [c for _, _, c, _ in eps],
            "per_task_max": [m for _, _, _, m in eps],
        },
    }


def _rollout(env, args: argparse.Namespace, size: int, model=None, params=None, stats=None):
    low, high = (
        np.asarray(env.action_space.low, np.float32),
        np.asarray(env.action_space.high, np.float32),
    )
    if model is None and not (np.isfinite(low).all() and np.isfinite(high).all()):
        raise ValueError("random baseline requires finite action bounds")
    act_dtype, eps, lat = env.action_space.dtype, [], []
    hist = (model.config.history if args.use_history else 1) if model else 0
    mean, std, fs = stats or (None, None, 1)
    for i in range(args.tasks):
        obs_px, goal_px, info = _reset_task(env, args.seed + i, size)
        rng, taken, replans = np.random.default_rng(args.seed + i), 0, 0
        goal_z = model.encode(goal_px)[0] if model else None
        states, past = None, np.empty((0, model.config.action_dim if model else 0), np.float32)
        final_cov = max_cov = float(info.get("coverage", 0.0))
        ok = done = bool(info.get("is_success", False))
        while not done and taken < args.budget:
            if model:
                t0 = time.perf_counter()
                z = model.encode(obs_px)
                states = (
                    np.concatenate([states[-(hist - 1) :], z], axis=0)
                    if hist > 1 and states is not None
                    else z
                )
                tp0 = time.perf_counter()
                plan = model.plan(
                    states,
                    past if len(past) else None,
                    goal_z,
                    replace(params, seed=args.seed + i * args.budget + replans),
                )
                t1 = time.perf_counter()
                lat.append(((t1 - t0) * 1000.0, (t1 - tp0) * 1000.0))
                replans += 1
                chunks = (
                    plan[: args.receding_horizon].reshape(args.receding_horizon, fs, len(mean))
                    * std
                    + mean
                )
            else:
                chunks = [[rng.uniform(low, high)]]
            for b, chunk in enumerate(chunks):
                exec_raw = []
                for raw in chunk[: args.budget - taken]:
                    act = np.clip(raw, low, high).astype(np.float32)
                    obs, rew, term, trunc, info = env.step(act.astype(act_dtype))
                    taken, final_cov = taken + 1, float(info.get("coverage", rew))
                    max_cov, ok = max(max_cov, final_cov), ok or bool(info.get("is_success", term))
                    done = ok or bool(term or trunc)
                    exec_raw.append(act)
                    if done:
                        break
                if model and not done and taken < args.budget:
                    if b + 1 == len(chunks) or hist > 1:
                        obs_px = _prep(env, obs, size)
                    if hist > 1:
                        past = np.concatenate(
                            [
                                past,
                                ((np.asarray(exec_raw, np.float32) - mean) / std).reshape(1, -1),
                            ],
                            axis=0,
                        )[-(hist - 1) :]
                        if b + 1 < len(chunks):
                            states = np.concatenate(
                                [states[-(hist - 1) :], model.encode(obs_px)], axis=0
                            )
                if done or taken >= args.budget:
                    break
        eps.append((ok, taken, final_cov, max_cov))
    return eps, lat


def run(args: argparse.Namespace) -> dict:
    if (
        min(
            args.tasks,
            args.threads,
            args.horizon,
            args.receding_horizon,
            args.budget,
            args.render_size,
        )
        < 1
        or args.receding_horizon > args.horizon
        or args.seed < 0
        or any(
            (v := getattr(args, n)) is not None and v < 1
            for n in ("samples", "iterations", "elites")
        )
    ):
        raise ValueError("invalid benchmark parameter")
    if args.planner != "random" and (args.bundle is None or args.model is None):
        raise ValueError("bundle and model paths are required unless --planner random")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    try:
        import gym_pusht  # noqa: F401
        import gymnasium as gym
    except ImportError as exc:
        raise SystemExit(f"Install local `gymnasium` and `gym-pusht` ({exc}).") from exc
    env = gym.make(
        args.env_id,
        obs_type="pixels",
        render_mode="rgb_array",
        observation_width=args.render_size,
        observation_height=args.render_size,
        max_episode_steps=args.budget,
    )
    try:
        if len(env.action_space.shape) != 1 or env.action_space.shape[0] != 2:
            raise ValueError(f"expected 2D PushT action space, got {env.action_space}")
        base = {
            k: getattr(args, k)
            for k in (
                "env_id",
                "device",
                "threads",
                "planner",
                "seed",
                "tasks",
                "budget",
                "render_size",
                "receding_horizon",
            )
        }
        if args.planner == "random":
            return {
                "world": "pusht",
                "params": base,
                **_summarize(_rollout(env, args, args.render_size)[0]),
            }
        with jepa.load(
            args.model, device=args.device, threads=args.threads, lib_path=args.lib
        ) as model:
            cfg = model.config
            if (
                model.frames != 1
                or model.level != 1
                or cfg.action_dim < 2
                or cfg.history < 1
                or cfg.pred_depth < 1
            ):
                raise ValueError(f"PushT requires single-frame world model, got {cfg}")
            stats = _load_stats(args.bundle, cfg, 2)
            opts = {
                k: getattr(args, k)
                for k in ("samples", "iterations", "elites", *F32)
                if getattr(args, k) is not None
            }
            if args.samples is not None:
                opts.setdefault("elites", max(1, args.samples // 10))
            params = jepa.Plan(method=args.planner, horizon=args.horizon, **opts)
            eps, lat = _rollout(env, args, cfg.image_size, model, params, stats)
        d, p = [x[0] for x in lat], [x[1] for x in lat]
        out = {
            "world": "pusht",
            "params": {
                **base,
                "bundle": str(args.bundle),
                "model": str(args.model),
                "frameskip": stats[2],
                "history_len": cfg.history if args.use_history else 1,
                "image_size": cfg.image_size,
                "history": cfg.history,
                "dim": cfg.dim,
                "action_dim": cfg.action_dim,
                **{
                    k: int(getattr(params, k))
                    for k in ("horizon", "samples", "iterations", "elites")
                },
                **{k: float(f"{getattr(params, k):.7g}") for k in F32},
            },
            **_summarize(eps),
            "latency_ms": {
                "calls": len(lat),
                "median": float(np.median(d)) if d else 0.0,
                "p95": float(np.percentile(d, 95)) if d else 0.0,
                "plan_median": float(np.median(p)) if p else 0.0,
                "plan_p95": float(np.percentile(p, 95)) if p else 0.0,
            },
        }
        if not args.no_random:
            out["random_baseline"] = _summarize(_rollout(env, args, cfg.image_size)[0])
        return out
    finally:
        env.close()


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Closed-loop PushT benchmark (jepa.cpp + gym-pusht).")
    p.add_argument("bundle", nargs="?", type=Path, help="cleanjepa/v2 bundle dir or config.json.")
    p.add_argument("model", nargs="?", type=Path, help="Trained LeWM GGUF model path.")
    for a in ("--lib", "--out"):
        p.add_argument(a, type=Path)
    for k, d in (("env_id", "gym_pusht/PushT-v0"), ("device", "CPU")):
        p.add_argument(f"--{k.replace('_', '-')}", default=d)
    p.add_argument("--planner", choices=("cem", "mppi", "random"), default="cem")
    for k in ("use_history", "no_random"):
        p.add_argument(f"--{k.replace('_', '-')}", action="store_true")
    for k, d in (
        ("threads", 1),
        ("tasks", 50),
        ("seed", 42),
        ("horizon", 5),
        ("receding_horizon", 5),
        ("budget", 200),
        ("render_size", 96),
        ("samples", None),
        ("iterations", None),
        ("elites", None),
    ):
        p.add_argument(f"--{k.replace('_', '-')}", type=int, default=d)
    for k in F32:
        p.add_argument(f"--{k.replace('_', '-')}", type=float, default=None)
    args = p.parse_args(argv)
    text = json.dumps(run(args), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
