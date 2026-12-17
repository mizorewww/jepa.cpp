"""Independent NumPy CEM and MPPI updates driven by the public scorer."""

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


def mix(x):
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & 0xFFFFFFFF
    x = ((x ^ (x >> 15)) * 0x846CA68B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def draws(seed, iteration):
    index = np.arange(2048, dtype=np.uint32) + 2048 * iteration
    hashed = mix((index ^ (seed & 0xFFFFFFFF)) + mix(seed >> 32))
    u, v = ((hashed >> 9).astype(np.float32) + 0.5).reshape(64, 16, 2).T / 8388608.0
    return (np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)).T


def oracle(model, states, past, goal, p):
    lo, hi = p.action_min, p.action_max
    mean = np.full(16, 0 if lo < 0 < hi else (lo + hi) / 2, np.float32)
    sigma = np.full(16, p.init_std, np.float32)
    for t in range(p.iterations):
        candidates = mean + sigma * draws(p.seed, t)
        if lo < hi:
            candidates = candidates.clip(lo, hi)
        costs = model.score(
            states, past, np.ascontiguousarray(candidates.reshape(64, 8, 2)), goal
        )
        if p.method == "cem":
            selected = candidates[np.argsort(costs, kind="stable")[: p.elites]]
            center = selected.mean(axis=0)
            variance = selected.var(axis=0, ddof=int(p.elites > 1))
        else:
            weights = np.exp((costs.min() - costs) / p.temperature)
            weights /= weights.sum()
            center = weights @ candidates
            variance = (
                weights @ (candidates - center) ** 2 + (weights @ weights) * sigma**2
            )
        mean = p.momentum * mean + (1 - p.momentum) * center
        sigma = np.maximum(
            p.min_std, p.momentum * sigma + (1 - p.momentum) * np.sqrt(variance)
        )
    return mean.reshape(8, 2)


rng = np.random.default_rng(2026)
states, past, goal = [
    rng.standard_normal(s).astype(np.float32) for s in [(3, 64), (2, 2), (64,)]
]
with jepa.Model(sys.argv[1], device=sys.argv[2], threads=1) as model:
    base = jepa.Plan(
        horizon=8,
        samples=64,
        iterations=3,
        seed=0xFEDCBA9876543210,
        temperature=4.0,
        elites=8,
        action_min=-1,
        action_max=1,
    )
    for params in [
        base,
        replace(base, method="mppi"),
        replace(base, elites=1, action_min=0.2),
        replace(base, action_min=0, action_max=0, elites=64, seed=17),
    ]:
        actual = model.plan(states, past, goal, params)
        expected = oracle(model, states, past, goal, params)
        print(
            params.method, params.elites, "max_abs", np.max(np.abs(actual - expected))
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
        np.testing.assert_array_equal(actual, model.plan(states, past, goal, params))
    try:
        model.plan(states, past, goal, replace(base, iterations=33))
    except jepa.JepaError:
        pass
    else:
        raise AssertionError("accepted more than 32 device iterations")

# Compare both updates with the host normal distribution and identical score kernels.
os.environ["JEPA_PLAN_MODE"] = "host"
with (
    jepa.Model(sys.argv[1], device=sys.argv[2], threads=1) as weights,
    weights.context() as host,
):
    os.environ["JEPA_PLAN_MODE"] = "replay"
    with weights.context() as replay:
        for params in [base, replace(base, method="mppi")]:
            expected = host.plan(states, past, goal, params)
            actual = replay.plan(states, past, goal, params)
            print("replay", params.method, "max_abs", np.max(np.abs(actual - expected)))
            np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-4)
