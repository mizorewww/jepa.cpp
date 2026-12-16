"""Exercise the C consumer on minimal encoder files and malformed variants."""

from pathlib import Path
import subprocess
import sys
import tempfile

import gguf
import numpy as np


def write(path, arch="jepa", omit=None, bad_shape=False, version=1):
    writer = gguf.GGUFWriter(path, arch)
    for key, value in dict(version=version, image_size=2, patch_size=1, dim=4, depth=1,
                           heads=2, cls=0, action_dim=0).items():
        writer.add_uint32("jepa." + key, value)
    writer.add_float32("jepa.norm_eps", 1e-5)
    tensors = {"pos_embed": (4, 4), "patch_embed.weight": (4, 3), "patch_embed.bias": (4,)}
    for name, shape in {
        "norm1": (4,), "norm2": (4,), "qkv": (12, 4), "proj": (4, 4),
        "mlp.0": (16, 4), "mlp.3": (4, 16),
    }.items():
        tensors[f"blocks.0.{name}.weight"] = shape
        tensors[f"blocks.0.{name}.bias"] = shape[:1]
    tensors["norm.weight"] = (4,)
    tensors["norm.bias"] = (5 if bad_shape else 4,)
    for name, shape in tensors.items():
        if name != omit:
            writer.add_tensor("encoder." + name, np.zeros(shape, dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def check_loader(executable):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "encoder.gguf"

        def check(code, message):
            run = subprocess.run([executable, path], capture_output=True, text=True)
            assert run.returncode == code, run
            assert message in run.stdout + run.stderr, run

        write(path)
        check(0, "image=2 patch=1 dim=4 depth=1 heads=2 cls=0")
        check(0, "frames=1 tokens=1 channels=4 level=1")
        path.write_bytes(path.read_bytes()[:-64])
        check(1, "could not read")
        write(path, arch="unsupported")
        check(1, "unsupported GGUF")
        write(path, version=2)
        check(1, "unsupported GGUF")
        write(path, omit="norm.weight")
        check(1, "encoder.norm.weight")
        write(path, bad_shape=True)
        check(1, "encoder.norm.bias")


if __name__ == "__main__":
    check_loader(sys.argv[1])
