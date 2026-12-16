"""Export a CleanJepa v2 ViT encoder or projected CLS LeWM to the jepa.cpp GGUF schema."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import gguf
import numpy as np
import torch
from cleanjepa.hub import CONFIG_FILENAME, HUB_FORMAT, WEIGHTS_FILENAME, from_pretrained
from cleanjepa.models import ARPredictor, JEPAWorldModel, MLPProjector, ViTEncoder
from cleanjepa.models.ac_predictor import VJEPA2ACWorldModel, ac_rope_cos_sin_3d
from cleanjepa.models.hjepa import HJEPAWorldModel, SequenceActionEncoder
from cleanjepa.models.predictor import TokenPredictor
from cleanjepa.models.video_vit import VideoViTEncoder, rope_cos_sin_3d
from torch import nn

TYPES = {name.lower(): gguf.GGMLQuantizationType[name] for name in ("F32", "F16", "Q8_0", "Q4_0")}


def rope_tables(prefix, width, cos, sin):
    if width % 2:
        raise ValueError("RoPE needs even head width")
    pad = (0, width - cos.shape[-1])
    sin = sin.clone()
    sin[..., ::2] *= -1
    return {
        prefix + ".rope_cos": nn.functional.pad(cos[0, 0], pad, value=1),
        prefix + ".rope_sin": nn.functional.pad(sin[0, 0], pad),
    }


def prepare_ac(model):
    enc, pred = model.encoder, model.predictor
    fields, state = prepare(enc)
    if isinstance(enc, VideoViTEncoder):
        if enc.t_grid != 1:
            raise ValueError("AC frame encoding needs one tubelet")
        # The video encoder sees a single image repeated over one tubelet.
        key = "encoder.patch_embed.weight"
        state[key] = state[key].sum(2)
        fields.update(frames=1, tubelet=1)
    side = fields["image_size"] // fields["patch_size"]
    if pred.grid != (side, side) or not pred.blocks or pred.state_encoder is not None:
        raise ValueError("Expected matching AC patch grids and action-only conditioning")
    fields.update(
        predictor="ac",
        action_dim=model.action_dim,
        history=model.history_size,
        pred_depth=len(pred.blocks),
        pred_heads=pred.blocks[0].heads,
        normalize=int(model.normalize_reps),
    )
    width = pred.blocks[0].head_dim
    pos = pred.positions(model.history_size, torch.device("cpu"))
    state.update(pred.state_dict(prefix="predictor."))
    state.update(
        rope_tables("predictor", width, *ac_rope_cos_sin_3d(width, pos, layout=pred.rope_layout))
    )
    return fields, state


def fold_projector(projector):
    if isinstance(projector, (nn.Linear, nn.Identity)):
        return
    if not isinstance(projector, MLPProjector) or projector.relu_out:
        raise ValueError("Expected an unconstrained MLP projector")
    net = projector.net
    net[0] = torch.nn.utils.fusion.fuse_linear_bn_eval(net[0], net[1])
    net[1] = nn.Identity()


def prepare_upper(model, level):
    """Keep each timescale independently loadable, including both learned compression paths."""
    upper = model.get_level(level)
    fold_projector(upper.pred_head)
    sequence = upper.action_encoder.encoder.layers
    fields = dict(
        version=1,
        level=level,
        lower_dim=upper.input_dim,
        dim=upper.embed_dim,
        stride=upper.temporal_stride,
        window=upper.temporal_window_size,
        sequence_depth=len(sequence),
        sequence_heads=sequence[0].self_attn.num_heads,
        action_dim=upper.action_dim,
        history=upper.history_size,
        identity=1,
        pred_depth=len(upper.predictor.layers),
        pred_heads=upper.predictor.layers[0].heads,
        residual=int(upper.head_mode == "residual"),
        activation="silu"
        if isinstance(upper.pred_head, MLPProjector) and isinstance(upper.pred_head.net[2], nn.SiLU)
        else "gelu",
    )
    if isinstance(upper.encoder, SequenceActionEncoder):
        fields["state_encoder"] = "sequence"
    elif isinstance(upper.encoder, nn.Identity):
        fields["state_encoder"] = "identity"
    else:
        fields["state_encoder"] = "mlp"
        fields["final_norm"] = int(isinstance(upper.encoder.final_norm, nn.LayerNorm))
    state = {}
    for key, tensor in upper.state_dict().items():
        if key == "latent_action_queue":
            continue
        key = key.replace("action_encoder.", "macro.").replace("action_embed.", "action_encoder.")
        key = key.replace("self_attn.in_proj_", "qkv.").replace("self_attn.out_proj.", "proj.")
        state[key] = tensor
    return fields, state


def prepare(model: nn.Module) -> tuple[dict, dict[str, torch.Tensor]]:
    """Fold inference-only affine transforms and preserve CleanJepa parameter names."""
    if isinstance(model, VJEPA2ACWorldModel):
        return prepare_ac(model)
    wm = model if isinstance(model, JEPAWorldModel) else None
    enc = wm.encoder if wm else model
    video = isinstance(enc, VideoViTEncoder)
    if (
        not isinstance(enc, (ViTEncoder, VideoViTEncoder))
        or enc.num_register_tokens
        or (enc.tubelet_embed if video else enc.patch_embed).in_channels != 3
    ):
        raise ValueError("Expected a three-channel ViT without registers")
    fields = dict(
        version=1,
        image_size=enc.h_grid * enc.patch_size if video else enc.img_size,
        patch_size=enc.patch_size,
        dim=enc.embed_dim,
        depth=len(enc.blocks),
        heads=enc.blocks[0].heads,
        cls=int(not video and enc.use_cls_token),
        norm_eps=float(enc.norm_eps),
        action_dim=0,
    )
    if video:
        if wm:
            raise ValueError("Expected a standalone VideoViTEncoder")
        rope = enc.pos_embed_type == "rope"
        fields.update(
            frames=enc.t_grid * enc.tubelet_size,
            tubelet=enc.tubelet_size,
            position="rope" if rope else "absolute",
        )
        state = {
            k.replace("tubelet_embed", "patch_embed"): v
            for k, v in enc.state_dict(prefix="encoder.").items()
        }
        if rope:
            width = enc.embed_dim // enc.heads
            cos, sin = rope_cos_sin_3d(
                width, (enc.t_grid, enc.h_grid, enc.w_grid), theta=enc.rope_theta
            )
            state.update(rope_tables("encoder", width, cos, sin))
        return fields, state
    if wm:
        if (
            (wm.representation == "cls" and not enc.use_cls_token)
            or not isinstance(wm.predictor, (ARPredictor, TokenPredictor))
            or wm.pred_input is not None
            or wm.embed_dim != enc.embed_dim
            or any(
                x is not None
                for x in (wm.intent_actor, wm.goal_critic, wm.action_proposer, wm.dsreg_head)
            )
        ):
            raise ValueError("Expected a ViT world model without auxiliary heads")
        if isinstance(wm.predictor, TokenPredictor):
            fields.update(predictor="token", pool=wm.pool, factorized=int(wm.predictor.factorized))
        if wm.head_mode == "residual":
            fields["residual"] = 1
        elif wm.head_mode != "direct" or not isinstance(wm.pred_head, MLPProjector):
            raise ValueError("Unsupported prediction head")
        if isinstance(wm.projector, nn.Identity):
            fields["identity"] = 1
        fold_projector(wm.projector)
        fold_projector(wm.pred_head)
        fields.update(
            action_dim=wm.action_dim,
            history=wm.history_size,
            pred_depth=len(wm.predictor.layers),
            pred_heads=wm.predictor.layers[0].heads,
            activation=next(
                (
                    {nn.GELU: "gelu", nn.SiLU: "silu"}[type(p.net[2])]
                    for p in (wm.projector, wm.pred_head)
                    if isinstance(p, MLPProjector)
                ),
                "gelu",
            ),
        )
    return fields, model.state_dict(prefix="" if wm else "encoder.")


def convert_bundle(
    bundle_dir: Path, out_path: Path, quant_type: str = "f32", *, level: int | None = None
) -> dict:
    """Export local weights atomically. Quantize only block-aligned linear matrices."""
    config = json.loads((bundle_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
    if config.get("format") != HUB_FORMAT:
        raise ValueError(f"Expected a {HUB_FORMAT} bundle")
    weights = bundle_dir / WEIGHTS_FILENAME
    model = from_pretrained(bundle_dir, device="cpu", strict=True).eval()
    if isinstance(model, HJEPAWorldModel):
        if level is None or not 1 <= level <= model.num_levels:
            raise ValueError(f"Select an H-JEPA level from 1 to {model.num_levels}")
        fields, state = prepare(model.level1) if level == 1 else prepare_upper(model, level)
    else:
        if level is not None:
            raise ValueError("--level requires H-JEPA")
        fields, state = prepare(model)
    with weights.open("rb") as file:
        fields["source.sha256"] = hashlib.file_digest(file, "sha256").hexdigest()
    revision = config.get("provenance", {}).get("git_commit")
    if revision:
        fields["source.revision"] = revision
    fields["precision"] = quant_type
    fields["inputs"] = "normalized"
    cfg = config["config"]
    stride = cfg.get(
        "frameskip",
        cfg.get("data", {}).get("frameskip") if isinstance(cfg.get("data"), dict) else None,
    )
    if stride is not None:
        fields["frameskip"] = stride
    stats = config.get("metadata", {}).get("action_stats")
    if stats and level in (None, 1):
        for stat in ("mean", "std"):
            fields["action." + stat] = [float(v) for v in stats[stat]]

    target = TYPES[quant_type]
    block, _ = gguf.GGML_QUANT_SIZES[target]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    writer = gguf.GGUFWriter(tmp, "jepa")
    try:
        setters = {
            int: writer.add_uint32,
            float: writer.add_float32,
            str: writer.add_string,
            list: writer.add_array,
        }
        for key, value in fields.items():
            setters[type(value)]("jepa." + key, value)
        for name, tensor in state.items():
            if name == "encoder.patch_embed.weight":
                tensor = tensor.flatten(1)
            elif name in ("predictor.frame_pos", "predictor.token_pos"):
                tensor = tensor.reshape(-1, tensor.shape[-1])
            elif tensor.ndim == 3:
                tensor = tensor.squeeze(0)
            arr = tensor.float().contiguous().numpy()
            if not np.isfinite(arr).all():
                raise ValueError(f"Nonfinite values in {name}")
            if name.endswith(".weight") and arr.ndim == 2 and arr.shape[-1] % block == 0:
                arr = gguf.quants.quantize(arr, target)
                if not np.isfinite(arr).all():
                    raise ValueError(f"Overflow converting {name}")
                writer.add_tensor(name, arr, raw_dtype=target)
            else:
                writer.add_tensor(name, arr)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        tmp.replace(out_path)
    finally:
        writer.close()
        tmp.unlink(missing_ok=True)
    return fields


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--type", choices=TYPES, default="f32")
    parser.add_argument("--level", type=int, help="H-JEPA level, starting from 1")
    args = parser.parse_args()
    convert_bundle(args.bundle, args.output, args.type, level=args.level)
