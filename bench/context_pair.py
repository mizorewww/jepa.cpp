"""Pair CPU and GPU context startup and warm scores in independent processes."""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from latency import build_flags
from report import PAIR_ORDER, PROFILE


def collect(args):
    revisions, paths = zip(args.before, args.after)
    builds = [Path(p).resolve(strict=True) for p in paths]
    flags, candidate = [build_flags((b / "CMakeCache.txt").read_text()) for b in builds]
    if flags != candidate or revisions[0] == revisions[1]:
        raise ValueError("expected two revisions with the same build flags")
    gpu = PROFILE["targets"][args.target]["device"] != "CPU"
    rows = []
    libraries = {}
    for order, i in enumerate(PAIR_ORDER, 1):
        env = os.environ.copy()
        key = "DYLD_LIBRARY_PATH" if sys.platform == "darwin" else "LD_LIBRARY_PATH"
        env[key] = os.pathsep.join(filter(None, [str(builds[i]), env.get(key)]))
        cmd = [
            sys.executable, Path(__file__).with_name("contexts.py"), builds[i],
            args.model, args.reference, "--target", args.target, "--revision", revisions[i],
            "--mode", "specialized",
        ]
        result = subprocess.run(cmd, env=env, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        run = json.loads(result.stdout)
        expected = ["created"] + ["shared"] * 17
        if gpu:
            for name in ("weights", "panels"):
                matches = re.findall(
                    rf"^jepa: gpu {name}=(\w+) bytes=(\d+)$", result.stderr, re.M
                )
                actions = [action for action, _ in matches]
                if actions != expected and (i == 1 or matches):
                    raise ValueError(f"unexpected GPU {name} lifetime")
                if matches:
                    sizes = {int(size) for _, size in matches}
                    if len(sizes) != 1 or min(sizes) <= 0:
                        raise ValueError(f"inconsistent GPU {name} allocation")
                    run[f"gpu_{name}_bytes"] = sizes.pop()
                run[f"{name}_trace"] = actions
            work = re.findall(r"^jepa: gpu workspace_bytes=(\d+)$", result.stderr, re.M)
            if len(work) != 18 or len(set(work)) != 1:
                raise ValueError("inconsistent GPU workspace")
            run["gpu_workspace_bytes"] = int(work[0])
        else:
            events = re.findall(r"^jepa: cpu panels=(\w+)$", result.stderr, re.M)
            if events != expected and (i == 1 or events):
                raise ValueError("unexpected CPU panel lifetime")
            run["panel_trace"] = events
        if result.stderr.count("executor=specialized batch=64 history=3 graph_steps=8") != 18:
            raise ValueError("unexpected scorer dispatch")
        sha = run["libjepa_sha256"]
        if libraries.setdefault(i, sha) != sha or run["max_abs"] > 1e-4:
            raise ValueError("runtime library changed or score mismatch")
        rows.append(dict(run, order=order))
    if libraries[0] == libraries[1]:
        raise ValueError("identical runtime libraries")
    affinity = "0-7" if args.target == "zen4-cpu" else None
    return dict(compiler=args.compiler, build=flags, affinity=affinity, series=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", choices=("m3-max-cpu", "zen4-cpu", "4090-laptop", "z1-extreme"))
    parser.add_argument("model", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--compiler", required=True)
    for flag in ("--before", "--after"):
        parser.add_argument(flag, nargs=2, required=True, metavar=("REVISION", "BUILD"))
    print(json.dumps(collect(parser.parse_args()), indent=2, allow_nan=False))
