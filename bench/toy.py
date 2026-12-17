"""Closed-loop Toy Square benchmark using jepa.cpp and its C planner (jepa-plan.h)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bindings" / "python"))
import jepa

IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32).reshape(1, 3, 1, 1)
METHODS = {"cem": 0, "mppi": 1}
F32_PARAMS = (
    "init_std",
    "min_std",
    "momentum",
    "temperature",
    "action_min",
    "action_max",
)


def _load_action_stats(bundle: Path, cfg: jepa.Config) -> tuple[np.ndarray, np.ndarray]:
    cfg_path = bundle / "config.json" if bundle.is_dir() else bundle
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    bcfg = data.get("config") or {}
    fs = (
        bcfg["frameskip"]
        if bcfg.get("frameskip") is not None
        else (
            bcfg["data"].get("frameskip")
            if isinstance(bcfg.get("data"), dict)
            else None
        )
    )
    if (
        data.get("format") != "cleanjepa/v2"
        or fs not in (None, 1)
        or bcfg.get("img_size") not in (None, cfg.image_size)
        or bcfg.get("history_size") not in (None, cfg.history)
    ):
        raise ValueError(f"{cfg_path}: incompatible cleanjepa/v2 Toy Square bundle")
    stats = (data.get("metadata") or {}).get("action_stats")
    if not isinstance(stats, dict) or not {"mean", "std"} <= set(stats):
        raise ValueError(f"{cfg_path}: missing metadata.action_stats mean/std")
    mean, std = (
        np.asarray(stats["mean"], dtype=np.float32),
        np.asarray(stats["std"], dtype=np.float32),
    )
    if (
        mean.shape != (cfg.action_dim,)
        or std.shape != (cfg.action_dim,)
        or not (np.isfinite(mean).all() and np.isfinite(std).all() and (std > 0).all())
    ):
        raise ValueError(f"{cfg_path}: invalid metadata.action_stats")
    return mean, std


def _prep_frame(pos: np.ndarray, render_size: int, img_size: int) -> np.ndarray:
    if render_size == img_size:
        # Toy Square has a four-pixel white square and rounds ties up.
        x, y = np.floor(pos[0] * (render_size - 4) + 0.5).astype(int)
        px = np.zeros((1, 3, img_size, img_size), dtype=np.float32)
        px[:, :, y : y + 4, x : x + 4] = 1.0
    else:
        import torch
        import torch.nn.functional as F
        from cleanjepa.worlds import toy

        px = (
            toy.render(torch.from_numpy(pos), size=render_size, dtype=torch.uint8)
            .float()
            .mul_(1.0 / 255.0)
        )
        px = F.interpolate(
            px, size=(img_size, img_size), mode="bilinear", align_corners=False
        ).numpy()
    return np.ascontiguousarray((px - IMAGENET_MEAN) / IMAGENET_STD, dtype=np.float32)


def tasks(args):
    params = {
        key: getattr(args, key)
        for key in ("seed", "tasks", "reach_steps", "step_size", "threshold")
    }
    if args.cases:
        data = json.loads(args.cases.read_text())
        if data["params"] != params:
            raise ValueError("Toy Square task parameters differ from saved cases")
        positions = np.asarray(data["positions"], dtype=np.float32)
        if (
            positions.shape != (2, args.tasks, 2)
            or not ((positions >= 0) & (positions <= 1)).all()
        ):
            raise ValueError("invalid Toy Square positions")
        return positions
    import torch
    from cleanjepa.worlds import toy

    positions = np.stack(
        [
            x.numpy()
            for x in toy.sample_tasks(
                args.tasks,
                args.reach_steps,
                args.step_size,
                args.threshold,
                torch.Generator().manual_seed(args.seed),
            )
        ]
    )
    if args.save_cases:
        args.save_cases.write_text(
            json.dumps({"params": params, "positions": positions.tolist()}) + "\n"
        )
    return positions


def run(args: argparse.Namespace) -> dict:
    horizon, budget = (
        (args.reach_steps if args.horizon is None else args.horizon),
        (2 * args.reach_steps if args.budget is None else args.budget),
    )
    if (
        min(args.tasks, args.threads, args.reach_steps, horizon, budget) < 1
        or args.seed < 0
        or args.size < 4
        or args.step_size <= 0
        or not 0 < args.threshold < 0.5
        or any(
            (v := getattr(args, n)) is not None and v < 1
            for n in ("samples", "iterations", "elites")
        )
    ):
        raise ValueError("invalid benchmark parameter")
    with jepa.load(
        args.model, device=args.device, threads=args.threads, lib_path=args.lib
    ) as model:
        cfg = model.config
        if cfg.action_dim != 2 or cfg.history < 1 or cfg.pred_depth < 1:
            raise ValueError(f"Toy Square requires action_dim=2 world model, got {cfg}")
        act_mean, act_std = _load_action_stats(args.bundle, cfg)
        rest_norm = (-act_mean / act_std).astype(np.float32)
        starts, goals = tasks(args)
        with model.context(device=args.device, threads=args.threads) as ctx:
            options = {
                k: getattr(args, k)
                for k in ("samples", "iterations", "elites", *F32_PARAMS)
                if getattr(args, k) is not None
            }
            if args.samples is not None:
                options.setdefault("elites", max(1, args.samples // 10))
            params = jepa.Plan(method=args.planner, horizon=horizon, **options)
            h = cfg.history
            episodes, lat_ms = [], []
            for i in range(args.tasks):
                pos, goal_pos = starts[i : i + 1].copy(), goals[i : i + 1]
                goal_z = ctx.encode(_prep_frame(goal_pos, args.size, cfg.image_size))[0]
                states, past = None, np.repeat(rest_norm[None], h - 1, axis=0)
                dist, taken = float(np.linalg.norm(pos - goal_pos)), 0
                while dist >= args.threshold and taken < budget:
                    obs_px = _prep_frame(pos, args.size, cfg.image_size)
                    t0 = time.perf_counter()
                    z = ctx.encode(obs_px)
                    states = (
                        np.repeat(z, h, axis=0)
                        if states is None
                        else np.concatenate([states[1:], z], axis=0)
                    )
                    # Per-episode seeds stay aligned when another precision finishes sooner.
                    current = replace(params, seed=args.seed + i * budget + taken)
                    tp0 = time.perf_counter()
                    plan_buf = ctx.plan(states, past, goal_z, current)
                    t1 = time.perf_counter()
                    lat_ms.append(((t1 - t0) * 1000.0, (t1 - tp0) * 1000.0))
                    exec_raw = np.clip(
                        plan_buf[0] * act_std + act_mean, -1.0, 1.0
                    ).astype(np.float32)
                    pos = np.clip(pos + args.step_size * exec_raw[None], 0.0, 1.0)
                    taken += 1
                    if h > 1:
                        past = np.concatenate(
                            [past[1:], ((exec_raw - act_mean) / act_std)[None]], axis=0
                        )
                    dist = float(np.linalg.norm(pos - goal_pos))
                episodes.append((dist < args.threshold, taken, dist))

    def _pct(vals: list[float]) -> tuple[float, float]:
        return (
            (float(np.median(vals)), float(np.percentile(vals, 95)))
            if vals
            else (0.0, 0.0)
        )

    dec_med, dec_p95 = _pct([x[0] for x in lat_ms])
    plan_med, plan_p95 = _pct([x[1] for x in lat_ms])
    steps, succ = [s for _, s, _ in episodes], [s for ok, s, _ in episodes if ok]
    return {
        "world": "toy_square",
        "params": {
            **{
                k: getattr(args, k)
                for k in (
                    "device",
                    "threads",
                    "planner",
                    "seed",
                    "tasks",
                    "reach_steps",
                    "threshold",
                    "step_size",
                    "size",
                )
            },
            "bundle": str(args.bundle),
            "model": str(args.model),
            "budget": budget,
            "image_size": cfg.image_size,
            "history": cfg.history,
            "dim": cfg.dim,
            "action_dim": cfg.action_dim,
            **{
                k: int(getattr(params, k))
                for k in ("horizon", "samples", "iterations", "elites")
            },
            **{k: float(f"{getattr(params, k):.7g}") for k in F32_PARAMS},
        },
        "successes": len(succ),
        "tasks": args.tasks,
        "success_rate": len(succ) / args.tasks,
        "budget": budget,
        "steps": {
            "total": sum(steps),
            "mean": sum(steps) / args.tasks,
            "mean_success": (sum(succ) / len(succ)) if succ else None,
            "per_task": steps,
        },
        "final_dist_mean": sum(d for _, _, d in episodes) / args.tasks,
        "latency_ms": {
            "calls": len(lat_ms),
            "median": dec_med,
            "p95": dec_p95,
            "plan_median": plan_med,
            "plan_p95": plan_p95,
        },
    }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description="Closed-loop Toy Square benchmark (jepa.cpp + jepa_plan)."
    )
    for a in ("bundle", "model", "--lib", "--out"):
        p.add_argument(a, type=Path)
    cases = p.add_mutually_exclusive_group()
    cases.add_argument(
        "--cases", type=Path, help="Load exact Toy Square task positions from JSON"
    )
    cases.add_argument(
        "--save-cases", type=Path, help="Save CleanJepa task positions to JSON"
    )
    p.add_argument("--device", default="CPU")
    p.add_argument("--planner", choices=tuple(METHODS), default="cem")
    for k, d in (
        ("threads", 1),
        ("tasks", 100),
        ("seed", 0),
        ("reach_steps", 3),
        ("size", 16),
        ("horizon", None),
        ("budget", None),
        ("samples", None),
        ("iterations", None),
        ("elites", None),
    ):
        p.add_argument(f"--{k.replace('_', '-')}", type=int, default=d)
    for k, d in (
        ("threshold", 0.1),
        ("step_size", 0.15),
        *((n, None) for n in F32_PARAMS),
    ):
        p.add_argument(f"--{k.replace('_', '-')}", type=float, default=d)
    args = p.parse_args(argv)
    text = json.dumps(run(args), indent=2)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
