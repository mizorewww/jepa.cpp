"""Optional parity test using a local Transformers IJepaModel and the actual converted weights."""

import sys
from pathlib import Path

import numpy as np
import torch
from transformers import IJepaModel

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings" / "python"))
import jepa


@torch.inference_mode()
def check(snapshot, gguf, devices):
    encoder = IJepaModel.from_pretrained(snapshot, local_files_only=True).eval()
    size = encoder.config.image_size
    pixels = torch.randn(1, 3, size, size, generator=torch.Generator().manual_seed(41))
    ref = encoder(pixels).last_hidden_state.mean(1).numpy()
    for device in devices:
        with jepa.Model(gguf, device=device, threads=8) as m:
            got = m.encode(pixels.numpy())
            err = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            print(f"{device} rel_l2={err:.6g} max_abs={np.max(np.abs(got - ref)):.6g}")
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    check(sys.argv[1], sys.argv[2], sys.argv[3:] or ["CPU"])
