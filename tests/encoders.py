"""Export patch-mean I-JEPA and CLS LeJEPA encoders and compare against eval mode."""

import sys
from pathlib import Path

import torch
from cleanjepa import ViTEncoder, save_pretrained
from cleanjepa.models.video_vit import VideoViTEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convert"))
from convert_to_gguf import convert_bundle


@torch.inference_mode()
def generate(root):
    torch.manual_seed(2026)
    x = torch.randn(4, 3, 16, 16)
    for cls in (True, False):
        folder = root / ("lejepa" if cls else "ijepa")
        model = ViTEncoder(
            img_size=16,
            patch_size=4,
            embed_dim=32,
            depth=2,
            heads=4,
            use_cls_token=cls,
            pos_embed_type="learned" if cls else "sincos",
            norm_eps=1e-5 if cls else 1e-6,
        ).eval()
        save_pretrained(model, folder / "bundle")
        convert_bundle(folder / "bundle", folder / "model.gguf")
        ref = model(x, return_tokens="cls") if cls else model(x, return_tokens="patches").mean(1)
        x.numpy().tofile(folder / "pixels.bin")
        ref.numpy().tofile(folder / "states.bin")

    for name, position, size, dim, heads in [
        ("vjepa", "sincos", 16, 64, 4),
        ("vjepa2", "rope", 16, 64, 4),
        # 512 tokens and 64 channels per head exercise long-clip attention.
        ("long-video", "rope", 64, 128, 2),
    ]:
        clip = torch.randn(2, 3, 4, size, size)
        folder = root / name
        model = VideoViTEncoder(
            num_frames=4,
            img_size=size,
            patch_size=4,
            tubelet_size=2,
            embed_dim=dim,
            depth=2,
            heads=heads,
            pos_embed_type=position,
        ).eval()
        save_pretrained(model, folder / "bundle")
        convert_bundle(folder / "bundle", folder / "model.gguf")
        clip.numpy().tofile(folder / "pixels.bin")
        model(clip).mean(1).numpy().tofile(folder / "states.bin")


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
