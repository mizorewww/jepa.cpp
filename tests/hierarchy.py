"""Check learned H-JEPA state and action compression between three timescales."""

import sys
from pathlib import Path

import torch
from cleanjepa import save_pretrained
from cleanjepa.checkpoint import build_world_model
import numpy as np
from reference import convert_bundle, _write_f32_bin


@torch.inference_mode()
def generate(root):
    torch.manual_seed(1234)
    cfg = dict(
        arch="hjepa",
        encoder="vit",
        img_size=8,
        patch_size=4,
        embed_dim=32,
        enc_depth=2,
        enc_heads=4,
        history_size=3,
        head="direct",
        pred_depth=2,
        pred_heads=2,
        pred_dim_head=16,
        pred_mlp_dim=64,
        projector_hidden=64,
        num_levels=3,
        strides=[2, 2],
        windows=[1, 2],
        upper_embed_dim=16,
        upper_action_dim=8,
        upper_encoder="latent_mlp",
        upper_encoder_final_ln=True,
        upper_pred_depth=2,
        upper_pred_heads=2,
        upper_pred_mlp_dim=64,
        action_encoder_dim=16,
    )
    model = build_world_model(cfg, 2, device="cpu").eval()
    for i in range(1, 4):
        for layer in model.get_level(i).predictor.layers:
            layer.ada[1].weight.normal_(std=0.12)
    save_pretrained(model, root / "bundle", cfg, kind="world_model")
    pixels = torch.randn(1, 21, 3, 8, 8)
    states = model.level1.encode_pixels(pixels)
    actions = torch.randn(1, 20, 2)
    _write_f32_bin(root / "pixels.bin", pixels)
    for i in range(1, 4):
        convert_bundle(root / "bundle", root / f"level{i}.gguf", level=i)
        level = model.get_level(i)
        if i > 1:
            states = level.encode_states(states)
            actions, _ = level.encode_macro_actions(
                embedded, states.size(1) - 1, update_queue=False
            )
        embedded = level.encode_actions(actions)
        _write_f32_bin(root / f"states{i}.bin", states)
        _write_f32_bin(root / f"actions{i}.bin", actions)
        _write_f32_bin(root / f"rollout{i}.bin", level.rollout(states[:, :2], actions))


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


def verify(root, device):
    def read(name):
        return np.fromfile(root / f"{name}.bin", "<f4")

    for i in range(1, 4):
        with jepa.Model(root / f"level{i}.gguf", device=device) as m, m.context() as ctx:
            assert m.level == i
            if i == 1:
                states = ctx.encode(read("pixels").reshape(-1, 3, 8, 8))
                actions = read("actions1").reshape(-1, m.config.action_dim)
            else:
                states = ctx.compress_states(states)
                actions = ctx.compress_actions(embedded)
            embedded = ctx.embed_actions(actions)
            trajectory = ctx.rollout(states[:2], actions)
            for name, result in (("states", states), ("actions", actions), ("rollout", trajectory)):
                ref = read(f"{name}{i}")
                print(i, name, result.shape, np.abs(result.ravel() - ref).max())
                np.testing.assert_allclose(result.ravel(), ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    generate(folder)
    verify(folder, sys.argv[2] if len(sys.argv) > 2 else "CPU")
