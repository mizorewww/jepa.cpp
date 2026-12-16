"""Check an image or video GGUF against a local CleanJepa encoder and time the public API."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import torch
from cleanjepa import ViTEncoder, from_pretrained
from cleanjepa.models.video_vit import VideoViTEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


@torch.inference_mode()
def run(args):
    encoder = from_pretrained(args.bundle, device="cpu").eval()
    rng = torch.Generator().manual_seed(41)
    if isinstance(encoder, VideoViTEncoder):
        frames = encoder.t_grid * encoder.tubelet_size
        size = encoder.h_grid * encoder.patch_size
        x = torch.randn(1, 3, frames, size, size, generator=rng)
        expected = encoder(x).mean(1)
    elif isinstance(encoder, ViTEncoder):
        x = torch.randn(1, 3, encoder.img_size, encoder.img_size, generator=rng)
        if encoder.use_cls_token:
            expected = encoder(x, return_tokens="cls")
        else:
            expected = encoder(x, return_tokens="patches").mean(1)
    else:
        raise ValueError("Expected an image or video encoder")
    pixels, ref = x.numpy(), expected.numpy()
    with args.gguf.open("rb") as f:
        print("sha256", hashlib.file_digest(f, "sha256").hexdigest())
    print(f"input={pixels.shape} output={ref.shape} threads={args.threads} runs={args.runs}")
    for device in args.devices:
        with jepa.Model(args.gguf, device=device, threads=args.threads) as m:
            start = time.perf_counter_ns()
            got = m.encode(pixels)
            first = (time.perf_counter_ns() - start) / 1e6
            rel = np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-12)
            print(f"{device} rel_l2={rel:.6g} max_abs={np.max(np.abs(got - ref)):.6g}")
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4, equal_nan=False)
            timings = []
            for _ in range(args.runs):
                start = time.perf_counter_ns()
                m.encode(pixels)
                timings.append((time.perf_counter_ns() - start) / 1e6)
            median, p95 = np.percentile(timings, [50, 95])
            print(f"first_ms={first:.3f} median_ms={median:.3f} p95_ms={p95:.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("devices", nargs="*", default=["CPU"])
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--runs", type=int, default=10)
    args = parser.parse_args()
    if args.runs < 1 or args.threads < 1:
        parser.error("Expected positive thread and run counts")
    run(args)
