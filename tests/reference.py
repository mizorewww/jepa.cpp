#!/usr/bin/env python3
"""Generate a deterministic, nontrivial LeWM fixture and PyTorch parity reference outputs.

Usage:
    python tests/reference.py OUT_DIR

Writes into OUT_DIR:
    - bundle/         cleanjepa/v2 pretrained bundle saved via `cleanjepa.save_pretrained`
    - model.gguf      FP32 GGUF converted via `convert/convert_to_gguf.py`
    - pixels.bin      float32 [4, 3, 16, 16]
    - states.bin      float32 [4, D]
    - actions.bin     float32 [10, 2]
    - trajectory.bin  float32 [11, D] (rollout from states[:3], K=8)
    - candidates.bin  float32 [5, 8, 2]
    - scores.bin      float32 [5] (past actions[:2], goal states[3])
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from cleanjepa import JEPAWorldModel, ViTEncoder, from_pretrained, save_pretrained
from torch import nn

REPO_ROOT = Path(__file__).resolve().parent.parent
CONVERT_DIR = REPO_ROOT / "convert"
if str(CONVERT_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERT_DIR))

from convert_to_gguf import convert_bundle  # noqa: E402

SEED = 2026
IMAGE_SIZE = 16
PATCH_SIZE = 4
ENC_DEPTH = 2
ENC_HEADS = 4
HISTORY_SIZE = 3
PRED_DEPTH = 2
PRED_HEADS = 2
ACTION_DIM = 2
NUM_FRAMES = 4
HORIZON = 8
NUM_CANDIDATES = 5


def _write_f32_bin(path: Path, tensor: torch.Tensor) -> None:
    arr = np.ascontiguousarray(
        tensor.detach().cpu().to(dtype=torch.float32).numpy(), dtype="<f4"
    )
    if not np.isfinite(arr).all():
        raise ValueError(f"Refusing to write non-finite values to {path}.")
    arr.tofile(path)


def _build_nontrivial_lewm(
    width: int, heads: int = PRED_HEADS
) -> tuple[JEPAWorldModel, dict[str, object]]:
    """Build a tiny deterministic LeWM world model with nontrivial norms, BN stats, and AdaLN gates."""
    torch.manual_seed(SEED)
    encoder = ViTEncoder(
        img_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        in_chans=3,
        embed_dim=width,
        depth=ENC_DEPTH,
        heads=ENC_HEADS,
        dropout=0.0,
        use_cls_token=True,
    )
    model = JEPAWorldModel(
        encoder=encoder,
        action_dim=ACTION_DIM,
        embed_dim=width,
        history_size=HISTORY_SIZE,
        representation="cls",
        head_mode="direct",
        predictor_depth=PRED_DEPTH,
        predictor_heads=heads,
        dropout=0.0,
        use_projector=True,
        projector_act="gelu",
    )

    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.LayerNorm) and module.elementwise_affine:
                module.weight.normal_(mean=1.0, std=0.15)
                module.bias.normal_(mean=0.0, std=0.15)
            elif isinstance(module, nn.BatchNorm1d):
                if module.running_mean is not None:
                    module.running_mean.normal_(mean=0.0, std=0.5)
                if module.running_var is not None:
                    module.running_var.uniform_(0.25, 2.0)
                if module.weight is not None:
                    module.weight.uniform_(0.5, 1.5)
                if module.bias is not None:
                    module.bias.normal_(mean=0.0, std=0.25)
                if module.num_batches_tracked is not None:
                    module.num_batches_tracked.fill_(10)

        # AdaLNBlock zero-initializes its modulation projection; randomize so gates and
        # action conditioning are genuinely active in parity checks.
        for layer in model.predictor.layers:
            ada_linear = layer.ada[1]
            ada_linear.weight.normal_(mean=0.0, std=0.25)
            ada_linear.bias.normal_(mean=0.0, std=0.2)

        model.predictor.frame_pos.normal_(mean=0.0, std=0.2)

    model.eval()
    wm_args: dict[str, object] = {
        "arch": "jepa",
        "encoder": "vit",
        "img_size": IMAGE_SIZE,
        "patch_size": PATCH_SIZE,
        "embed_dim": width,
        "enc_depth": ENC_DEPTH,
        "enc_heads": ENC_HEADS,
        "history_size": HISTORY_SIZE,
        "rep": "cls",
        "head": "direct",
        "pred_depth": PRED_DEPTH,
        "pred_heads": heads,
        "projector_act": "gelu",
    }
    return model, wm_args


def generate_fixture(out_dir: Path, width: int = 32, heads: int = PRED_HEADS) -> None:
    """Save a synthetic LeWM bundle, convert it to GGUF, and write PyTorch parity binaries."""
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle_dir = out_dir / "bundle"
    gguf_path = out_dir / "model.gguf"

    model, wm_args = _build_nontrivial_lewm(width, heads)
    save_pretrained(model, bundle_dir, wm_args, kind="world_model")
    convert_bundle(bundle_dir, gguf_path, quant_type="f32")

    ref_model = from_pretrained(bundle_dir, device="cpu")
    ref_model.eval()
    assert isinstance(ref_model, JEPAWorldModel)

    gen = torch.Generator().manual_seed(SEED + 1)
    pixels = torch.randn(
        (NUM_FRAMES, 3, IMAGE_SIZE, IMAGE_SIZE), generator=gen, dtype=torch.float32
    )
    actions = torch.randn(
        (HISTORY_SIZE - 1 + HORIZON, ACTION_DIM), generator=gen, dtype=torch.float32
    )
    candidates = torch.randn(
        (NUM_CANDIDATES, HORIZON, ACTION_DIM), generator=gen, dtype=torch.float32
    )

    with torch.no_grad():
        states = ref_model.encode_pixels(pixels.unsqueeze(0)).squeeze(0)  # [4, D]
        init_states = states[:HISTORY_SIZE].unsqueeze(0)  # [1, 3, D]
        trajectory = ref_model.rollout(init_states, actions.unsqueeze(0)).squeeze(
            0
        )  # [11, D]

        past_actions = actions[: HISTORY_SIZE - 1].unsqueeze(0)  # [1, 2, 2]
        goal = states[HISTORY_SIZE]
        paths = ref_model.rollout(
            init_states.expand(NUM_CANDIDATES, -1, -1),
            torch.cat([past_actions.expand(NUM_CANDIDATES, -1, -1), candidates], dim=1),
        )
        scores = (paths[:, -1] - goal).square().sum(-1)
        short = ref_model.rollout(states[None, :1], actions[None, :HORIZON])[0]
        _write_f32_bin(out_dir / "short.bin", short)

        # Verify the fixture is genuinely nontrivial and action-sensitive.
        zero_traj = ref_model.rollout(
            init_states, torch.zeros_like(actions).unsqueeze(0)
        ).squeeze(0)
        action_delta = float(
            (trajectory[HISTORY_SIZE:] - zero_traj[HISTORY_SIZE:]).abs().max().item()
        )
        score_span = float((scores.max() - scores.min()).item())

    assert states.shape == (NUM_FRAMES, width)
    assert trajectory.shape == (HISTORY_SIZE + HORIZON, width)
    assert torch.equal(trajectory[:HISTORY_SIZE], states[:HISTORY_SIZE])
    assert scores.shape == (NUM_CANDIDATES,)
    if action_delta <= 1e-2:
        raise RuntimeError(
            f"Generated fixture is not action-sensitive (delta={action_delta})."
        )
    if score_span <= 1e-2:
        raise RuntimeError(
            f"Generated fixture candidate scores are degenerate (span={score_span})."
        )

    _write_f32_bin(out_dir / "pixels.bin", pixels)
    _write_f32_bin(out_dir / "states.bin", states)
    _write_f32_bin(out_dir / "actions.bin", actions)
    _write_f32_bin(out_dir / "trajectory.bin", trajectory)
    _write_f32_bin(out_dir / "candidates.bin", candidates)
    _write_f32_bin(out_dir / "scores.bin", scores)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a tiny nontrivial LeWM GGUF fixture and PyTorch parity reference files."
    )
    parser.add_argument(
        "out_dir",
        type=Path,
        metavar="OUT_DIR",
        help="Output directory for fixture files.",
    )
    parser.add_argument("--heads", type=int, choices=(2, 4), default=PRED_HEADS)
    parser.add_argument("--width", type=int, choices=(32, 64), default=32)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    generate_fixture(args.out_dir, args.width, args.heads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
