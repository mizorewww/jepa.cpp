"""Check reordered, duplicated and replaced candidates across Metal contexts."""

import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


def sample(rng):
    return tuple(
        rng.standard_normal(s, dtype=np.float32)
        for s in ((3, 64), (2, 2), (64, 8, 2), (64,))
    )


path = sys.argv[1]
os.environ["JEPA_SCORE_MODE"] = "specialized"
with jepa.Model(path, device="MTL0", threads=1) as m_ref, m_ref.context() as c_ref:
    os.environ["JEPA_SCORE_MODE"] = "persistent"
    with (
        m_ref.context() as c_same,
        jepa.Model(path, device="MTL0", threads=1) as m_per,
        m_per.context() as c_per,
    ):

        def check(name, states, past, plans, goal, idx=None):
            args = tuple(
                np.ascontiguousarray(a, dtype=np.float32)
                for a in (states, past, plans, goal)
            )
            ref = np.asarray(c_ref.score(*args))
            assert ref.shape == (64,) and np.isfinite(ref).all(), f"{name}: bad ref"
            outs = {}
            for tag, ctx in (("same", c_same), ("other", c_per)):
                got = np.asarray(ctx.score(*args))
                assert got.shape == (64,) and np.isfinite(got).all(), (
                    f"{name}/{tag}: bad out"
                )
                np.testing.assert_allclose(
                    got,
                    ref,
                    rtol=1e-6,
                    atol=1e-6,
                    equal_nan=False,
                    err_msg=f"{name}/{tag}",
                )
                if idx is not None:
                    np.testing.assert_allclose(
                        got,
                        base[tag][idx],
                        rtol=1e-6,
                        atol=1e-6,
                        equal_nan=False,
                        err_msg=f"{name}/{tag}/idx",
                    )
                outs[tag] = got
            return outs

        rng = np.random.default_rng(1234)
        states, past, plans, goal = sample(rng)
        base = check("base", states, past, plans, goal)

        for name, idx in (
            ("perm_roll", np.roll(np.arange(64), 17)),
            ("perm_rev", np.arange(63, -1, -1)),
            ("perm_stride", np.arange(64).reshape(8, 8).T.ravel()),
            ("perm_rand", rng.permutation(64)),
            ("dup_tiled", np.arange(64) % 7),
            ("dup_all", np.full(64, 33)),
        ):
            check(name, states, past, plans[idx], goal, idx)

        states2, past2, plans2, goal2 = sample(rng)
        check("past_change", states, past2, plans, goal)
        check("goal_change", states, past, plans, goal2)
        check("state_change", states2, past, plans, goal)
        check("all_changed", states2, past2, plans2, goal2)
        check("reseed_new", *sample(np.random.default_rng(5678)))
        check("reseed_orig", *sample(np.random.default_rng(1234)), np.arange(64))

    # Planning writes its sampled actions into the scorer's input buffer.
    # A subsequent score must see the caller's candidates, history and goal.
    os.environ["JEPA_SCORE_MODE"] = "specialized"
    expected = c_ref.score(states, past, plans, goal)
    for mode in ("resident", "replay"):
        os.environ["JEPA_PLAN_MODE"] = mode
        with m_ref.context() as ctx:
            for method in ("cem", "mppi"):
                for iterations in (1, 32):
                    params = jepa.Plan(
                        method=method, horizon=8, samples=64, elites=8,
                        seed=12, iterations=iterations, temperature=4.0,
                        action_min=-1, action_max=1,
                    )
                    action = ctx.plan(states2, past2, goal2, params)
                    assert np.isfinite(action).all()
                    np.testing.assert_array_equal(
                        ctx.score(states, past, plans, goal), expected
                    )
                    np.testing.assert_array_equal(
                        ctx.plan(states2, past2, goal2, params), action
                    )
