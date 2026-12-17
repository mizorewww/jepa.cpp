"""Compare native packed Metal projections to independently decoded weights."""

import os
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import gguf
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / "bindings" / "python"), str(root)]
import jepa

from convert.convert_to_gguf import convert_bundle


def expand(source, template, target):
    shutil.copyfile(template, target)
    weights = {t.name: t for t in gguf.GGUFReader(source).tensors}
    output = gguf.GGUFReader(target, mode="r+")
    for t in output.tensors:
        q = weights[t.name]
        t.data[...] = gguf.quants.dequantize(q.data, q.tensor_type).reshape(
            t.data.shape
        )
    output.data.flush()


def score(path, inputs):
    with jepa.Model(path, device="MTL0", threads=1) as model:
        return np.stack([model.score(*sample) for sample in inputs])


rng = np.random.default_rng(2026)
samples = [
    [
        rng.standard_normal(s, dtype=np.float32)
        for s in [(3, 64), (2, 2), (64, 8, 2), (64,)]
    ]
    for _ in range(3)
]
bundle = Path(sys.argv[1])
with TemporaryDirectory() as tmp:
    f32, decoded = Path(tmp) / "model.gguf", Path(tmp) / "decoded.gguf"
    convert_bundle(bundle, f32)
    baseline = score(f32, samples)
    for encoding in ("f16", "q8_0", "q4_0"):
        packed = Path(tmp) / f"{encoding}.gguf"
        convert_bundle(bundle, packed, quant_type=encoding)
        os.environ["JEPA_SCORE_MODE"] = "persistent"
        try:
            score(packed, samples[:1])
        except jepa.JepaError as exc:
            assert "persistent scoring requires FP32 Metal" in str(exc)
        else:
            raise AssertionError(f"persistent accepted {encoding}")
        finally:
            os.environ["JEPA_SCORE_MODE"] = "specialized"
        expand(packed, f32, decoded)
        expected = score(decoded, samples)
        actual = score(packed, samples)
        print(
            encoding,
            "decode_max_abs",
            np.max(np.abs(actual - expected)),
            "weight_max_abs",
            np.max(np.abs(actual - baseline)),
        )
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(actual.argmin(1), expected.argmin(1))
