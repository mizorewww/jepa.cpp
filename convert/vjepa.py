"""Extract a Meta ViT-L/16 video target encoder from a local checkpoint."""

import argparse
import hashlib
from pathlib import Path

import torch
from cleanjepa import save_pretrained
from cleanjepa.hub.official import PRETRAINED_MODELS, load_official_vjepa_encoder
from cleanjepa.models.video_vit import VideoViTEncoder


def import_encoder(name: str, checkpoint: Path, bundle: Path, frames: int | None):
    cfg = PRETRAINED_MODELS[name]
    if frames is not None and (name != "vjepa2-vitl16" or frames < 2 or frames % 2):
        raise ValueError("A custom even clip length is supported for V-JEPA 2 only")
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    print("checkpoint sha256", digest)
    # Pass a mapping so the upstream loader cannot fall back to unrestricted pickle.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = load_official_vjepa_encoder(
        payload,
        which="target_encoder",
        heads=cfg["heads"],
        num_frames=frames or cfg["num_frames"],
        img_size=cfg["img_size"],
        norm_eps=cfg["norm_eps"],
        pos_embed_type=cfg["pos_embed_type"],
        uniform_power=cfg.get("uniform_power", False),
    )
    if (
        not isinstance(model, VideoViTEncoder)
        or model.embed_dim != 1024
        or len(model.blocks) != 24
        or model.patch_size != 16
        or model.tubelet_size != 2
    ):
        raise ValueError("Expected ViT-L/16")
    save_pretrained(model, bundle, metadata={"source": name, "checkpoint_sha256": digest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("vjepa-vitl16", "vjepa2-vitl16"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--frames", type=int, help="Override the V-JEPA 2 rotary grid length")
    args = parser.parse_args()
    import_encoder(args.name, args.checkpoint, args.bundle, args.frames)
