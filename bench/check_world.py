"""Check trained CleanJepa checkpoints against FP32 execution at each timescale."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from cleanjepa import save_pretrained
from cleanjepa.checkpoint import load_world_model
from cleanjepa.models.hjepa import HJEPAWorldModel

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "bindings" / "python"), str(root)]
import jepa

from convert.convert_to_gguf import convert_bundle


def compare(actual, expected, label):
    ref = expected.numpy().reshape(actual.shape)
    if not np.isfinite(ref).all() or not np.isfinite(actual).all():
        raise ValueError(f"non-finite {label}")
    np.testing.assert_allclose(actual, ref, atol=1e-4, rtol=1e-4, err_msg=label)
    return float(np.max(np.abs(actual - ref)))


def evaluate(ctx, level, states, actions, native_states, native_actions, rng):
    h = level.history_size
    plans = torch.randn(5, 8, actions.size(-1), generator=rng)
    sequence = torch.cat((actions[:, : h - 1].expand(5, -1, -1), plans), dim=1)
    init = states[:, :h].expand(5, *states[:, :h].shape[1:])
    paths = level.rollout(init, sequence)
    costs = level.goal_cost(paths[None], states[:, -1:])[0]
    past = native_actions[: h - 1]
    trajectories = np.stack(
        [
            ctx.rollout(native_states[:h], np.concatenate((past, plan.numpy())))
            for plan in plans
        ]
    )
    scores = ctx.score(native_states[:h], past, plans.numpy(), native_states[-1])
    result = {
        "states": compare(native_states, states, "states"),
        "actions": compare(native_actions, actions, "actions"),
        "trajectory": compare(trajectories, paths, "trajectory"),
        "reference_costs": costs.tolist(),
        "native_costs": scores.tolist(),
        "costs": compare(scores, costs, "costs"),
        "best": int(scores.argmin()),
    }
    if result["best"] != int(costs.argmin()):
        raise ValueError("candidate order changed at the minimum")
    return result


def verify(model, files, device):
    rng = torch.Generator().manual_seed(2026)
    hierarchy = isinstance(model, HJEPAWorldModel)
    frames = model.required_level1_steps(8) if hierarchy else model.history_size + 8
    results = []
    embedded = native_embedded = None
    for i, path in enumerate(files, start=1):
        level = model.get_level(i) if hierarchy else model
        with (
            jepa.Model(path, device=device, threads=1) as native,
            native.context() as ctx,
        ):
            if i == 1:
                size = native.config.image_size
                pixels = torch.randn(frames, 3, size, size, generator=rng)
                states = level.encode_pixels(pixels[None])
                actions = torch.randn(
                    1, frames - 1, native.config.action_dim, generator=rng
                )
                native_states = ctx.encode(pixels.numpy())
                native_actions = actions[0].numpy()
            else:
                states = level.encode_states(states)
                actions, _ = level.encode_macro_actions(
                    embedded, states.size(1) - 1, update_queue=False
                )
                native_states = ctx.compress_states(native_states)
                native_actions = ctx.compress_actions(native_embedded)
            row = evaluate(
                ctx, level, states, actions, native_states, native_actions, rng
            )
            if i < len(files):
                embedded = level.encode_actions(actions)
                native_embedded = ctx.embed_actions(native_actions)
                row["embeddings"] = compare(native_embedded, embedded, "embeddings")
            results.append(row)
    return results


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--devices", nargs="+", default=["CPU"])
    args = parser.parse_args()
    os.environ.update(
        JEPA_ROLLOUT_MODE="resident", JEPA_SCORE_MODE="step", JEPA_PLAN_MODE="host"
    )
    torch.set_num_threads(1)
    with args.checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    model, cfg, _ = load_world_model(args.checkpoint)
    hierarchy = isinstance(model, HJEPAWorldModel)
    with TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "bundle"
        save_pretrained(model, bundle, cfg, kind="world_model")
        files = []
        for i in range(1, (model.num_levels if hierarchy else 1) + 1):
            files.append(Path(tmp) / f"level{i}.gguf")
            convert_bundle(bundle, files[-1], level=i if hierarchy else None)
        print(
            json.dumps(
                {
                    "checkpoint_sha256": digest,
                    "model": type(model).__name__,
                    "levels": {
                        device: verify(model, files, device) for device in args.devices
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
