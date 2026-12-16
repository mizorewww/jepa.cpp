"""Import a local Hugging Face IJepaModel safetensors snapshot as a CleanJepa v2 encoder."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from cleanjepa import ViTEncoder, save_pretrained
from safetensors.torch import load_file


def import_encoder(snapshot: Path, bundle: Path):
    cfg = json.loads((snapshot / "config.json").read_text())
    if (
        cfg.get("model_type") != "ijepa"
        or cfg["hidden_act"] != "gelu"
        or not cfg["qkv_bias"]
        or cfg["num_channels"] != 3
    ):
        raise ValueError("Expected an RGB IJepaModel with GELU and QKV bias")
    weights = snapshot / "model.safetensors"
    state = load_file(str(weights), device="cpu")
    with torch.device("meta"):
        model = ViTEncoder(
            img_size=cfg["image_size"],
            patch_size=cfg["patch_size"],
            embed_dim=cfg["hidden_size"],
            depth=cfg["num_hidden_layers"],
            heads=cfg["num_attention_heads"],
            use_cls_token=False,
            mlp_ratio=cfg["intermediate_size"] / cfg["hidden_size"],
            norm_eps=cfg["layer_norm_eps"],
        )
    target = {"pos_embed": state.pop("embeddings.position_embeddings")}
    for suffix in ("weight", "bias"):
        target["patch_embed." + suffix] = state.pop(
            "embeddings.patch_embeddings.projection." + suffix
        )
        target["norm." + suffix] = state.pop("layernorm." + suffix)
        for i in range(len(model.blocks)):
            src = f"encoder.layer.{i}."
            dst = f"blocks.{i}."
            target[dst + "qkv." + suffix] = torch.cat(
                [
                    state.pop(src + "attention.attention." + name + "." + suffix)
                    for name in ("query", "key", "value")
                ]
            )
            for name, mapped in (
                ("layernorm_before", "norm1"),
                ("layernorm_after", "norm2"),
                ("attention.output.dense", "proj"),
                ("intermediate.dense", "mlp.0"),
                ("output.dense", "mlp.3"),
            ):
                target[dst + mapped + "." + suffix] = state.pop(src + name + "." + suffix)
    if state:
        raise ValueError(f"Unexpected IJepaModel weights: {list(state)}")
    model.load_state_dict(target, strict=True, assign=True)
    with weights.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    save_pretrained(model.eval(), bundle, metadata={"ijepa_sha256": digest})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    import_encoder(args.snapshot, args.bundle)
