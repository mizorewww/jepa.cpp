"""Generate deterministic patch-state world model references for the C API."""

import sys
from pathlib import Path

import torch
from cleanjepa import ACPredictor, VideoViTEncoder, VJEPA2ACWorldModel, save_pretrained

from cleanjepa import JEPAWorldModel, ViTEncoder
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


def tokens(factorized):
    cfg = dict(
        arch="jepa",
        encoder="vit",
        img_size=8,
        patch_size=2,
        embed_dim=32,
        enc_depth=2,
        enc_heads=4,
        history_size=3,
        rep="patches",
        pool=2,
        head="residual" if factorized else "direct",
        pred_depth=2,
        pred_heads=2,
        factorized=factorized,
        projector_act="gelu",
    )
    enc = ViTEncoder(img_size=8, patch_size=2, embed_dim=32, depth=2, heads=4)
    model = JEPAWorldModel(
        enc,
        2,
        embed_dim=32,
        representation="patches",
        pool=2,
        head_mode=cfg["head"],
        predictor_depth=2,
        predictor_heads=2,
        factorized_predictor=factorized,
    )
    with torch.no_grad():
        for layer in model.predictor.layers:
            layer.ada[1].weight.normal_(std=0.15)
        if factorized:
            model.pred_head.weight.normal_(std=0.03)
    return model.eval(), cfg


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
    generate(root / "token", *tokens(False))
    generate(root / "factorized", *tokens(True))
