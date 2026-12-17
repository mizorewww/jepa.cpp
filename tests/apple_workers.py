"""Check both Apple MLP layouts and independent contexts against CleanJepa."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import numpy as np
import torch
from cleanjepa import from_pretrained

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


@torch.inference_mode()
def oracle(model, states, past, plans, goal):
    actions = torch.cat((torch.from_numpy(past).expand(64, -1, -1), torch.from_numpy(plans)), 1)
    path = model.rollout(torch.from_numpy(states).expand(64, -1, -1), actions)
    return (path[:, -1] - torch.from_numpy(goal)).square().sum(dim=1).numpy()


def cases():
    rng = np.random.default_rng(42)

    def inputs():
        return tuple(
            rng.uniform(-1, 1, shape).astype(np.float32)
            for shape in ((3, 64), (2, 2), (64, 8, 2), (64,))
        )

    a, b = inputs(), inputs()
    yield a
    for i in range(4):
        yield a[:i] + (b[i],) + a[i + 1 :]
    yield b
    yield a[0], a[1], a[2][::-1].copy(), a[3]
    yield a[0], a[1], a[2][np.arange(64) % 5], a[3]


def check_prefix(ctx, ref, sample):
    states, past, plans, goal = sample
    baseline = ctx.score(*sample)
    # A worker keeps its first candidate's prefix. Changing either end of
    # a worker slice must leave all 63 unrelated candidates untouched.
    for index in (0, 15, 16, 31, 32, 47, 48, 63):
        edited = plans.copy()
        edited[index, 0] *= -1
        args = states, past, edited, goal
        got = ctx.score(*args)
        other = np.arange(64) != index
        np.testing.assert_array_equal(got[other], baseline[other])
        np.testing.assert_allclose(got, oracle(ref, *args), atol=1e-4, rtol=1e-4, equal_nan=False)

    # Move every candidate across a worker boundary and change its row
    # within the worker. Follow with the original input to catch stale state.
    order = np.roll(np.arange(64), 17)
    np.testing.assert_array_equal(ctx.score(states, past, plans[order], goal), baseline[order])
    np.testing.assert_array_equal(ctx.score(*sample), baseline)


def main(path, bundle):
    torch.set_num_threads(1)
    ref = from_pretrained(bundle, device="cpu").eval()
    samples = list(cases())
    expected = [oracle(ref, *args) for args in samples]
    if not np.isfinite(expected).all():
        raise ValueError("nonfinite reference costs")
    with jepa.Model(path, device="CPU", threads=4) as model:
        for workers in (1, 2, 4, 8, 16, 32, 64):
            with model.context(threads=workers) as ctx:
                results = [ctx.score(*args) for args in samples]
                for got, want in zip(results, expected, strict=True):
                    np.testing.assert_allclose(got, want, atol=1e-4, rtol=1e-4, equal_nan=False)
                    np.testing.assert_equal(got.argmin(), want.argmin())
                np.testing.assert_array_equal(ctx.score(*samples[0]), results[0])
                if workers == 4:
                    check_prefix(ctx, ref, samples[0])
                    serial = results

        # Share immutable weights while each context reuses its own scratch.
        barrier = Barrier(4, timeout=30)

        def replay(offset):
            with model.context() as ctx:
                barrier.wait()
                for step in range(2 * len(samples)):
                    i = (step + offset) % len(samples)
                    np.testing.assert_array_equal(ctx.score(*samples[i]), serial[i])

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(replay, range(4)))


if __name__ == "__main__":
    main(*sys.argv[1:])
