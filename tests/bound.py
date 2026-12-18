"""Check each execution mode against an independent count for the tiny LeWM fixture."""

import sys
from pathlib import Path

from gguf import GGUFReader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.bound import avx512_padding, dense_flops, packed_gelu_flops


def check(model, samples, horizon, *, causal=False, reuse=False, **backend):
    # Two blocks, three observed frames, 32 channels and 2 heads of width 64.
    pairs = 5 if causal else 9
    attention = 2 * 2 * pairs * 128
    qkv = 2 * 3 * 32 * (3 * 128)
    # Block 0 processes all frames. Block 1 keeps only the last after attention.
    projected = (3 + 1) * (128 * 32 + 2 * 32 * 2048)
    head = 2 * 32 * 2048
    action = 2 * 32 + 32 * 32 + 2 * 32 * (6 * 32)
    positions = horizon + 2 if reuse else horizon * 3
    macs = horizon * (attention + qkv + projected + head) + positions * action
    expected = 2 * samples * macs
    actual = dense_flops(model, samples, horizon, **backend)
    if actual != expected:
        raise AssertionError((backend, samples, horizon, actual, expected))


if __name__ == "__main__":
    fixture = GGUFReader(sys.argv[1])
    for samples, rows in [(8, 24), (16, 80), (17, 0), (64, 320)]:
        expected = rows * 2048 * 8 * 5 * 2
        if packed_gelu_flops(fixture, samples, 8) != expected:
            raise AssertionError(f"wrong packed GELU count for batch {samples}")
    for s in (8, 16, 17, 64):
        for k in (1, 2, 8, 16, 17):
            reuse = 1 < k <= 16
            check(fixture, s, k)
            check(fixture, s, k, cpu=True, causal=True)
            check(fixture, s, k, metal=True, reuse=reuse)
            check(
                fixture,
                s,
                k,
                avx512_single=True,
                causal=True,
                reuse=reuse and s >= 16 and s % 8 == 0,
            )

    if len(sys.argv) > 2:
        full = GGUFReader(sys.argv[2])
        assert avx512_padding(full, exact_mlp=False) == 21_114_880
        assert avx512_padding(full, exact_mlp=True) == 8_531_968
        for mode, pairs in (
            ("gpu", 9 + 3),
            ("gpu-prefix", 9 + 3),
            ("cuda-compact", 6 + 3),
            ("hip-compact", 6 + 3),
            ("gpu-actions", 6 + 3),
            ("gpu-causal", 5 + 3),
            ("hip-prefix16", 6 + 3),
            ("metal", 9 + 3),
            ("metal-prefix", 9 + 3),
            ("metal-persistent", 6 + 3),
            ("metal-fused", 6 + 3),
            ("metal-causal", 5 + 3),
            ("metal-persistent-causal", 5 + 3),
            ("metal-split-causal", 5 + 3),
            ("metal-actions", 6 + 3),
            ("metal-split-actions", 9 + 3),
            ("metal-persistent-actions", 6 + 3),
            ("cpu", 5 + 5),
            ("apple", 5 + 3),
            ("apple-prefix", 5 + 3),
            ("apple-actions", 5 + 3),
            ("apple-qkv", 5 + 3),
            ("apple-last", 5 + 3),
            ("avx512", 5 + 3),
            ("avx512-prefix", 5 + 3),
            ("avx512-exact-mlp", 5 + 3),
            ("avx512-exact", 5 + 3),
            ("avx512-kv", 5 + 3),
        ):
            # Ten unique actions, three frames per layer, four MLP frame rows
            # and one additional pair of projections in the prediction head.
            # Pair count changes independently of the matrix and action shapes.
            layout = mode.replace("-causal", "-actions") if mode.startswith("metal") else mode
            actions = 10 * (2 * 64 + 64 * 64 + 2 * 64 * 384)
            # The AVX-512 schedule projects three Q rows and six K/V pairs.
            qkv = (3 + 2 * 6) * 64 * 256 if mode.startswith("avx512") else 6 * 64 * 768
            if layout in ("metal", "metal-prefix", "metal-split-actions"):
                qkv = 3 * 64 * 768 + 2 * 64 * 512 + 64 * 768
            if layout in ("cuda-compact", "hip-compact", "gpu-actions", "gpu-causal", "hip-prefix16", "metal-persistent", "metal-fused", "metal-actions", "metal-persistent-actions"):
                qkv = 3 * 64 * 512 + 3 * 64 * 768
            blocks = qkv + 4 * 256 * 64 + 5 * 2 * 64 * 2048
            expected = 2 * 64 * (actions + 8 * (blocks + 2 * pairs * 256))
            if layout in ("gpu-prefix", "cuda-compact", "hip-compact", "gpu-actions", "gpu-causal", "hip-prefix16", "metal-prefix", "metal-fused", "metal-actions", "metal-split-actions"):
                expected -= (2 * 192 - 66 - 129) * 2 * 2 * 64 * 2048
            if mode in ("apple-prefix", "apple-actions", "apple-qkv", "apple-last"):
                expected -= 2 * 4 * 15 * 3 * (256 * 64 + 2 * 64 * 2048)
            if mode == "avx512-kv":
                expected -= 8 * (48 - 10 - 17) * 2 * 2 * 64 * 512
                expected -= 8 * (16 - 9) * (2 * 64 * 256 + 2 * 4 * 256)
            if mode in ("avx512-prefix", "avx512-exact-mlp", "avx512-exact", "avx512-kv"):
                expected -= 2 * 8 * 7 * 3 * (256 * 64 + 2 * 64 * 2048)
                expected -= 2 * (640 - 8 * 66) * (2 * 64 + 64 * 64 + 2 * 64 * 384)
            if layout in ("gpu-actions", "gpu-causal", "hip-prefix16", "metal-actions", "metal-split-actions", "metal-persistent-actions"):
                expected -= 2 * (640 - 514) * (2 * 64 + 64 * 64 + 2 * 64 * 384)
            if mode == "apple-last":
                expected -= 4 * 6 * (48 - 16) * 2 * 64 * 256
            if mode in ("apple-qkv", "apple-last"):
                expected -= 4 * 15 * (3 * 2 * 2 * 64 * 768 + 2 * 4 * 256)
            if mode in ("apple-actions", "apple-qkv", "apple-last"):
                expected -= 2 * (640 - 4 * 130) * (2 * 64 + 64 * 64 + 2 * 64 * 384)
            assert dense_flops(full, 64, 8, specialized=mode) == expected
            try:
                dense_flops(full, 16, 8, specialized=mode)
            except ValueError:
                pass
            else:
                raise AssertionError("accepted unsupported batch")
