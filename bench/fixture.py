"""Create a trained LeWM test case for jepa-parity using a local v2 bundle."""

import argparse
import sys
from pathlib import Path

import torch
from cleanjepa import from_pretrained

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "convert"))
from convert_to_gguf import convert_bundle


@torch.inference_mode()
def generate(bundle, folder):
    m = from_pretrained(bundle, device="cpu").eval()
    if getattr(m, "representation", None) != "cls" or m.history_size != 3:
        raise ValueError("Expected a three-frame CLS world model")
    convert_bundle(bundle, folder / "model.gguf")
    torch.manual_seed(41)
    size = m.encoder.img_size
    pixels = torch.randn(1, 4, 3, size, size)
    states = m.encode_pixels(pixels)
    actions = torch.randn(1, 10, m.action_dim)
    trajectory = m.rollout(states[:, :3], actions)
    candidates = torch.randn(5, 8, m.action_dim)
    paths = m.rollout(
        states[:, :3].expand(5, -1, -1),
        torch.cat([actions[:, :2].expand(5, -1, -1), candidates], 1),
    )
    scores = (paths[:, -1] - states[:, 3]).square().sum(1)
    short = m.rollout(states[:, :1], actions[:, :8])
    for name, x in dict(
        pixels=pixels,
        states=states,
        actions=actions,
        trajectory=trajectory,
        candidates=candidates,
        scores=scores,
        short=short,
    ).items():
        if not torch.isfinite(x).all():
            raise ValueError(f"nonfinite {name}")
        x.numpy().astype("<f4", copy=False).tofile(folder / f"{name}.bin")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    generate(args.bundle, args.folder)
