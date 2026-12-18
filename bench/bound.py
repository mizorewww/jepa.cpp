"""Compute a conditional dense FP32 work bound for the full-history jepa-bench workload."""

import argparse
import hashlib
import math
from pathlib import Path

from gguf import GGMLQuantizationType, GGUFReader


def prefix_row_flops(reader, *, mlp_only=False):
    """Both MLP matrices and optionally the first block output projection."""
    expected = {"to_out.0": (256, 64), "mlp.1": (64, 2048), "mlp.4": (2048, 64)}
    if mlp_only:
        del expected["to_out.0"]
    matrices = {t.name: tuple(t.shape) for t in reader.tensors}
    if any(matrices.get(f"predictor.layers.0.{k}.weight") != v for k, v in expected.items()):
        raise ValueError("Unsupported prefix projection shapes")
    return 2 * sum(n * k for n, k in expected.values())


METAL_ACTION_MODES = {
    "metal-causal": "metal-fused",
    "metal-split-causal": "metal-prefix",
    "metal-persistent-causal": "metal-persistent",
    "metal-actions": "metal-fused",
    "metal-split-actions": "metal-prefix",
    "metal-persistent-actions": "metal-persistent",
}


def avx512_padding(reader, *, exact_mlp):
    """Scheduled extra work for eight workers, each serving eight candidates."""
    mlp = prefix_row_flops(reader, mlp_only=True)
    projection = prefix_row_flops(reader) - mlp
    extra_rows = 0 if exact_mlp else (12 - 10) + (18 - 17)
    return 8 * (6 * action_row_flops(reader) + 13 * projection + extra_rows * mlp)


def dense_flops(
    reader,
    samples: int,
    steps: int,
    *,
    metal=False,
    cpu=False,
    avx512_single=False,
    specialized=None,
) -> int:
    """Count multiply-adds as two FLOPs, excluding activations and normalization."""
    if sum((metal, cpu, avx512_single, specialized is not None)) > 1:
        raise ValueError("Choose only one backend")
    if samples <= 0 or steps <= 0:
        raise ValueError("Samples and horizon must be positive")
    if any(name in reader.fields for name in ("jepa.predictor", "jepa.residual")):
        raise ValueError("This count covers the direct CLS LeWM graph only")
    history = int(reader.fields["jepa.history"].contents())
    final = int(reader.fields["jepa.pred_depth"].contents()) - 1
    avx_kv = specialized == "avx512-kv"
    avx_prefix = specialized in ("avx512-prefix", "avx512-exact-mlp", "avx512-exact", "avx512-kv")
    if avx_prefix:
        specialized = "avx512"
    apple_last = specialized == "apple-last"
    apple_qkv = apple_last or specialized == "apple-qkv"
    shared_actions = apple_qkv or specialized == "apple-actions"
    prefix = shared_actions or specialized == "apple-prefix"
    causal_gpu = specialized in ("gpu-causal", "metal-causal", "metal-split-causal", "metal-persistent-causal")
    gpu_actions = specialized in ("gpu-actions", "gpu-causal", "hip-prefix16")
    compact_gpu = gpu_actions or specialized in ("cuda-compact", "hip-compact")
    gpu_prefix = compact_gpu or specialized == "gpu-prefix"
    if gpu_prefix:
        specialized = "gpu"
    metal_actions = specialized in METAL_ACTION_MODES
    specialized = METAL_ACTION_MODES.get(specialized, specialized)
    fused_attention = specialized == "metal-fused"
    metal_prefix = fused_attention or specialized == "metal-prefix"
    if metal_prefix:
        specialized = "metal"
    if prefix:
        specialized = "apple"
    if specialized is not None:
        dims = tuple(
            int(reader.fields[f"jepa.{name}"].contents())
            for name in ("dim", "action_dim", "pred_heads")
        )
        matrices = {t.name: tuple(t.shape) for t in reader.tensors}
        if (
            specialized not in ("cpu", "apple", "avx512", "gpu", "metal", "metal-persistent")
            or (samples, steps, history, final) != (64, 8, 3, 1)
            or dims != (64, 2, 4)
            or reader.fields["jepa.activation"].contents() != "gelu"
            or matrices.get("pred_head.net.0.weight") != (64, 2048)
            or any(
                matrices.get(f"predictor.layers.{i}.{name}.weight") != (64, width)
                for i in (0, 1)
                for name, width in (("to_qkv", 768), ("mlp.1", 2048))
            )
        ):
            raise ValueError("Unsupported specialized score workload")
    packed = avx512_single and samples >= 16 and samples % 8 == 0
    reuse = (
        (metal or packed or specialized is not None)
        and 1 < steps <= 16
        and steps * (final + 1) <= 128
    )
    work = 0
    for tensor in reader.tensors:
        if not tensor.name.startswith(("action_encoder.", "predictor.", "pred_head.")):
            continue
        if not tensor.name.endswith(".weight") or len(tensor.shape) != 2:
            continue
        if tensor.tensor_type != GGMLQuantizationType.F32:
            raise ValueError("Use FP32 weights for this bound")
        last_frame = (
            "pred_head.",
            f"predictor.layers.{final}.to_out.",
            f"predictor.layers.{final}.mlp.",
        )
        rows = 1 if tensor.name.startswith(last_frame) else history
        positions = rows * steps
        if reuse and (
            tensor.name.startswith("action_encoder.") or ".ada." in tensor.name
        ):
            positions = history + steps - 1
        work += 2 * positions * int(tensor.n_elements)
        if tensor.name.endswith(".to_qkv.weight"):
            inner = int(tensor.shape[1]) // 3
            pairs = 5 if causal_gpu else history**2
            if compact_gpu or fused_attention or specialized in ("avx512", "metal-persistent"):
                # Both blocks project every K/V. Q at frame zero is
                # redundant, and only the final query survives block two.
                last = tensor.name.startswith(f"predictor.layers.{final}.")
                skipped = history - 1 if last else 1
                work -= 2 * steps * skipped * inner * int(tensor.shape[0])
                # Earlier three-query GPU paths include the masked third key.
                visible_only = causal_gpu or specialized == "avx512"
                pairs = 3 if last else (5 if visible_only else 6)
            width = inner // int(reader.fields["jepa.pred_heads"].contents())
            if (
                (cpu or avx512_single or specialized in ("cpu", "apple"))
                and history <= 8
                and width <= 128
                and width % 16 == 0
            ):
                # The first causal row is copied directly. Count both QK and weighted V.
                pairs = history * (history + 1) // 2 - 1
            if specialized in ("gpu", "metal", "apple") and tensor.name.startswith(
                f"predictor.layers.{final}."
            ):
                # The compact Metal grid also omits the two unread Q projections.
                if specialized == "metal" and not fused_attention:
                    work -= 2 * steps * (history - 1) * inner * int(tensor.shape[0])
                pairs = history
            work += steps * 4 * pairs * inner
    if not work:
        raise ValueError("Missing predictor matrices")
    if prefix:
        # Four workers each keep one common prefix per step. Charge only
        # useful rows. Extra SIMD lanes cannot raise the compute bound.
        removed = 4 * (2 * 48 - 18 - 33)
        total = samples * work - removed * prefix_row_flops(reader)
        if shared_actions:
            # Each worker keeps a single copy of each historical action.
            total -= (samples - 4) * (history - 1) * action_row_flops(reader)
        if apple_qkv:
            # Both QKV layers share the prefix. Only the middle query in
            # the first layer saves attention products (two causal pairs).
            total -= removed * 2 * (2 * 64 * 768)
            total -= (samples - 4) * 2 * 4 * 256
        if apple_last:
            # Only the six dense steps omit earlier second-block queries.
            total -= (steps - 2) * samples * (history - 1) * 2 * 64 * 256
        return total
    if avx_prefix:
        # Eight workers share the two past actions and 2 + 1 causal prefixes.
        duplicates = samples - 8
        total = samples * work - duplicates * (
            3 * prefix_row_flops(reader) + (history - 1) * action_row_flops(reader)
        )
        if avx_kv:
            # Three prefix frames share K and V in both layers. The
            # middle frame also shares its first-layer Q and two pairs.
            total -= duplicates * ((3 * 2 * 2 + 1) * 2 * 64 * 256 + 2 * 4 * 256)
        return total
    total = samples * work
    if metal_prefix or gpu_prefix:
        removed = (2 + 1) * (samples - 1)
        total -= removed * prefix_row_flops(reader, mlp_only=True)
    if gpu_actions or metal_actions:
        total -= (samples - 1) * (history - 1) * action_row_flops(reader)
    return total


def action_row_flops(reader):
    return 2 * sum(
        int(t.n_elements) for t in reader.tensors
        if len(t.shape) == 2 and t.name.endswith(".weight")
        and (t.name.startswith("action_encoder.") or (t.name.startswith("predictor.") and ".ada." in t.name))
    )


def packed_gelu_flops(reader, samples: int, steps: int) -> int:
    """Additional work in activate4, conditional on AVX-512 dispatch."""
    history = int(reader.fields["jepa.history"].contents())
    final = int(reader.fields["jepa.pred_depth"].contents()) - 1
    gelu_head = reader.fields["jepa.activation"].contents() == "gelu"
    outputs = 0
    for tensor in reader.tensors:
        name = tensor.name
        if name.startswith("predictor.layers.") and name.endswith(".mlp.1.weight"):
            frames = 1 if name.startswith(f"predictor.layers.{final}.") else history
        elif gelu_head and name == "pred_head.net.0.weight":
            frames = 1
        else:
            continue
        rows = samples * frames
        k, n = map(int, tensor.shape)
        # Mirror graph::linear. Exclude unfused kernels even if they also use Horner.
        if (
            tensor.tensor_type == GGMLQuantizationType.F32
            and rows >= 16
            and rows % 8 == 0
            and k >= 32
            and n % 32 == 0
            and k * n <= 1024 * 1024
        ):
            outputs += rows * n * steps
    return 2 * 5 * outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("samples", type=int)
    parser.add_argument("horizon", type=int)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument(
        "--avx512-single", action="store_true", help="AVX-512, one CPU worker"
    )
    backend.add_argument(
        "--cpu", action="store_true", help="Count short causal CPU attention"
    )
    backend.add_argument(
        "--metal",
        "--resident",
        action="store_true",
        help="Account for device-resident action reuse",
    )
    backend.add_argument(
        "--specialized",
        choices=("cpu", "apple", "apple-prefix", "apple-actions", "apple-qkv", "apple-last", "avx512", "avx512-prefix", "avx512-exact-mlp", "avx512-exact", "avx512-kv", "gpu", "gpu-prefix", "cuda-compact", "hip-compact", "gpu-actions", "gpu-causal", "hip-prefix16", "metal", "metal-prefix", "metal-fused", "metal-persistent", *METAL_ACTION_MODES),
        help="Use the fixed-shape native scorer schedule",
    )
    parser.add_argument(
        "--packed-gelu",
        action="store_true",
        help="Also report a separate implementation bound for the AVX-512 polynomial",
    )
    parser.add_argument(
        "--peak-gflops", type=float, required=True, help="FP32 upper bound"
    )
    parser.add_argument("--median-ms", type=float, required=True)
    args = parser.parse_args()
    if not all(math.isfinite(v) and v > 0 for v in (args.peak_gflops, args.median_ms)):
        parser.error("Peak and latency must be finite and positive")
    if args.packed_gelu and not (
        args.cpu or args.avx512_single or args.specialized == "avx512"
    ):
        parser.error("Packed GELU requires an AVX-512 CPU build")
    reader = GGUFReader(args.model)
    work = dense_flops(
        reader,
        args.samples,
        args.horizon,
        metal=args.metal,
        cpu=args.cpu,
        avx512_single=args.avx512_single,
        specialized=args.specialized,
    )
    lower_ms = work / (args.peak_gflops * 1e6)
    ratio = args.median_ms / lower_ms
    with args.model.open("rb") as f:
        print("sha256", hashlib.file_digest(f, "sha256").hexdigest())
    print(
        f"dense_flops={work} lower_ms={lower_ms:.6f} target_ms={1.5 * lower_ms:.6f} ratio={ratio:.3f}"
    )
    if args.specialized in ("avx512-prefix", "avx512-exact-mlp", "avx512-exact", "avx512-kv"):
        padding = 0
        if args.specialized not in ("avx512-exact", "avx512-kv"):
            padding = avx512_padding(reader, exact_mlp=args.specialized == "avx512-exact-mlp")
        print(f"padding_flops={padding} executed_dense_flops={work + padding}")
    schedule = METAL_ACTION_MODES.get(args.specialized, args.specialized)
    if schedule in ("hip-prefix16", "gpu-prefix", "cuda-compact", "hip-compact", "gpu-actions", "gpu-causal",
                    "metal-prefix", "metal-fused") or args.specialized in METAL_ACTION_MODES:
        padding = 0
        if schedule != "metal-persistent":
            first, second = (80, 136) if schedule.startswith("metal") else (96, 160)
            if schedule == "hip-prefix16":
                first, second = 80, 144
            padding = ((first - 66) + (second - 129)) * prefix_row_flops(reader, mlp_only=True)
        if args.specialized in METAL_ACTION_MODES:
            padding += (16 - 2) * action_row_flops(reader)
        if schedule in ("gpu-actions", "gpu-causal", "hip-prefix16"):
            padding += (32 - 2) * action_row_flops(reader)
        print(f"padding_flops={padding} executed_dense_flops={work + padding}")
    if args.specialized in ("apple-prefix", "apple-actions", "apple-qkv", "apple-last"):
        padding = 4 * ((20 - 18) + (36 - 33)) * prefix_row_flops(reader)
        print(f"padding_flops={padding} executed_dense_flops={work + padding}")
    if args.packed_gelu:
        extra = packed_gelu_flops(reader, args.samples, args.horizon)
        total = work + extra
        fixed_ms = total / (args.peak_gflops * 1e6)
        ratio = args.median_ms / fixed_ms
        print(
            f"gelu_flops={extra} fixed_flops={total} fixed_lower_ms={fixed_ms:.6f} "
            f"fixed_target_ms={1.5 * fixed_ms:.6f} fixed_ratio={ratio:.3f}"
        )
    if ratio < 1:
        raise SystemExit("Inconsistent peak or workload. Check the assumptions.")


if __name__ == "__main__":
    main()
