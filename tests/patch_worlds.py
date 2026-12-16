"""Generate deterministic patch-state world model references for the C API."""

import sys
from pathlib import Path

import torch
from cleanjepa import ACPredictor, VideoViTEncoder, VJEPA2ACWorldModel, save_pretrained

from reference import _write_f32_bin, convert_bundle


def action_conditioned(layout):
    encoder = dict(
        num_frames=2,
        tubelet_size=2,
        img_size=8,
        patch_size=4,
        embed_dim=32,
        depth=2,
        heads=4,
        pos_embed_type="rope",
    )
    predictor = dict(
        embed_dim=32, action_dim=2, grid_size=2, pred_dim=64, depth=2, heads=4, rope_layout=layout
    )
    model = VJEPA2ACWorldModel(VideoViTEncoder(**encoder), ACPredictor(**predictor), 3)
    cfg = dict(
        arch="vjepa2_ac",
        encoder=dict(name="video_vit", **encoder),
        predictor=dict(name="ac", **predictor),
        history_size=3,
        normalize_reps=True,
    )
    return model.eval(), dict(arch="vjepa2_ac", model_config=cfg)


@torch.inference_mode()
def generate(folder, model, config):
    save_pretrained(model, folder / "bundle", config=config)
    convert_bundle(folder / "bundle", folder / "model.gguf")
    pixels = torch.randn(4, 3, 8, 8)
    states = model.encode_pixels(pixels[None])[0]
    actions = torch.randn(10, 2)
    candidates = torch.randn(5, 8, 2)
    trajectory = model.rollout(states[None, :3], actions[None])[0]
    short = model.rollout(states[None, :1], actions[None, :8])[0]
    paths = model.rollout(
        states[None, :3].expand(5, -1, -1, -1),
        torch.cat((actions[:2].expand(5, -1, -1), candidates), dim=1),
    )
    scores = model.goal_cost(paths[None], states[None, None, 3])[0]
    for name, value in dict(
        pixels=pixels,
        states=states,
        actions=actions,
        candidates=candidates,
        trajectory=trajectory,
        short=short,
        scores=scores,
    ).items():
        _write_f32_bin(folder / f"{name}.bin", value)


if __name__ == "__main__":
    torch.manual_seed(41)
    root = Path(sys.argv[1])
    for layout in ("block", "interleaved"):
        generate(root / f"ac-{layout}", *action_conditioned(layout))
