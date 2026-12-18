"""Compare host-to-host scoring in CleanJepa PyTorch eager and jepa.cpp."""
import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from cleanjepa import from_pretrained

from latency import digest
from report import PROFILE

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/python"))
import jepa


def measure(score, reference):
    samples = []
    worst = 0.
    for _ in range(1 + PROFILE["warmup_after_first"] + PROFILE["iterations"]):
        start = time.perf_counter_ns()
        result = score()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        if (result.dtype != np.float32 or result.shape != (64,) or not np.isfinite(result).all()
                or result.argmin() != reference.argmin()):
            raise ValueError("invalid scores or changed best candidate")
        worst = max(worst, float(np.abs(result - reference).max()))
    if worst > 1e-4:
        raise ValueError(f"maximum absolute cost error {worst}")
    warm = samples[1 + PROFILE["warmup_after_first"]:]
    return dict(first_ms=samples[0], samples_ms=warm, median_ms=statistics.median(warm),
                p95_ms=sorted(warm)[math.ceil(.95 * len(warm)) - 1], max_abs=worst,
                best=int(reference.argmin()))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("bundle", "gguf", "reference", "library"):
        parser.add_argument(field, type=Path)
    parser.add_argument("device", choices=("cpu", "mps"))
    args = parser.parse_args()
    if (digest(args.gguf) != PROFILE["model_sha256"]
            or digest(args.reference) != PROFILE["reference_sha256"]):
        parser.error("expected the frozen Toy Square FP32 model and costs")
    if os.environ.get("JEPA_SCORE_MODE") != "specialized":
        parser.error("set JEPA_SCORE_MODE=specialized")
    if args.device == "mps" and any(os.getenv(k, "0") != "0" for k in
                                   ("PYTORCH_MPS_FAST_MATH", "PYTORCH_ENABLE_MPS_FALLBACK")):
        parser.error("disable MPS fast math and CPU fallback")
    threads = 4 if args.device == "cpu" else 1
    device = "CPU" if args.device == "cpu" else "MTL0"
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model = from_pretrained(args.bundle, device="cpu").float().eval().to(args.device)
    reference = np.fromfile(args.reference, dtype="<f4")
    rng = np.random.RandomState(PROFILE["seed"])

    def inputs(*shape):
        words = rng.randint(0, 2**32, size=math.prod(shape), dtype=np.uint32)
        return (words >> 8).astype(np.float32).reshape(shape) * 2**-23 - 1

    arrays = (inputs(3, 64), inputs(2, 2), inputs(64, 8, 2), inputs(64))
    host = tuple(map(torch.from_numpy, arrays))

    def eager():
        states, past, plans, goal = (x.to(args.device) for x in host)
        actions = torch.cat((past.expand(64, -1, -1), plans), dim=1)
        path = model.rollout(states.expand(64, -1, -1), actions)
        return (path[:, -1] - goal).square().sum(dim=1).cpu().numpy()

    runs = []
    with jepa.Model(args.gguf, device=device, threads=threads, lib_path=args.library) as runtime:
        with runtime.context(threads=threads) as ctx:
            methods = {"torch": eager, "jepa": lambda: ctx.score(*arrays)}
            for key in ("torch", "jepa", "jepa", "torch") * 2:
                runs.append(dict(engine=key, **measure(methods[key], reference)))
    print(json.dumps(dict(torch_version=torch.__version__, python=platform.python_version(),
                          platform=platform.platform(), device=args.device, threads=threads,
                          hardware=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"],
                                                           text=True).strip(),
                          weights_sha256=digest(args.bundle / "model.safetensors"),
                          config_sha256=digest(args.bundle / "config.json"),
                          model_sha256=digest(args.gguf), reference_sha256=digest(args.reference),
                          library_sha256=digest(args.library), series=runs), allow_nan=False))


if __name__ == "__main__":
    main()
