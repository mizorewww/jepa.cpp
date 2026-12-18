"""Run the published ABI 1 executables against a replacement shared package."""

import argparse
import hashlib
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

from check_package import check_layout, check_symlinks, run, runtime_env

RELEASE = {
    "Darwin-arm64": "c211929d0d17042ea208c935d725b499706af535e436f04ef02b030949499eb5",
    "Linux-x86_64": "9e774a9e5c2ae3e44c69edb681dc98ebb84d5611d55e02675eb743e3d7b60986",
}


def install_clients(archive, destination):
    host = f"{platform.system()}-{platform.machine()}"
    if host not in RELEASE:
        raise SystemExit(f"no v1.0.0 release for {host}")
    with archive.open("rb") as source:
        if hashlib.sha256(source.read()).hexdigest() != RELEASE[host]:
            raise SystemExit(f"unexpected v1.0.0 archive digest for {host}")
        source.seek(0)
        with tarfile.open(fileobj=source, mode="r:gz") as package:
            # Only copy old clients. Never put old libraries on the search path.
            for name in ("jepa-info", "jepa-cli", "jepa-bench"):
                member = f"jepa-1.0.0-{host}/bin/{name}"
                tool = destination / name
                tool.unlink()
                with (
                    package.extractfile(member) as executable,
                    tool.open("xb") as output,
                ):
                    shutil.copyfileobj(executable, output)
                tool.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "sample", "archive"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    stage, sample = args.stage.resolve(), args.sample.resolve()
    mac = sys.platform == "darwin"
    check_symlinks(stage)
    library = check_layout(stage, "libjepa.dylib" if mac else "libjepa.so")
    env = dict(runtime_env([]), JEPA_SCORE_MODE="step", JEPA_PLAN_MODE="host")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp).resolve() / "replacement package"
        shutil.copytree(stage, root, symlinks=True)
        install_clients(args.archive, root / "bin")
        info = run([root / "bin/jepa-info", sample / "model.gguf"], env, root)
        if "image=" not in info or "dim=" not in info:
            raise SystemExit("v1.0.0 could not read the model configuration")
        run(
            [
                sys.executable,
                Path(__file__).with_name("cli.py").resolve(),
                root / "bin/jepa-cli",
                sample,
            ],
            env,
            root,
        )

        # The old benchmark predates JEPA_BENCH_EXPECT_LIBRARY. Verify the
        # loaded path using the system loader, including the versioned alias.
        fixture = sample / "score64"
        env["JEPA_TRACE_DISPATCH"] = "1"
        env["DYLD_PRINT_LIBRARIES" if mac else "LD_DEBUG"] = "1" if mac else "libs"
        result = subprocess.run(
            [
                root / "bin/jepa-bench",
                fixture / "model.gguf",
                "CPU",
                "4",
                "64",
                "8",
                "3",
                fixture / "oracle.bin",
            ],
            env=env,
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise SystemExit(result.stdout + result.stderr)
        pattern = (
            r"^dyld\[\d+\]: (?:<[^>]+> )?(/.*)$" if mac else r"calling init: (/.+)$"
        )
        libraries = [
            Path(p)
            for p in re.findall(pattern, result.stderr, re.MULTILINE)
            if Path(p).name.startswith("libjepa.")
        ]
        if len(libraries) != 1 or not libraries[0].samefile(root / library):
            raise SystemExit(f"unexpected v1.0.0 library resolution: {libraries}")
        if (
            "verified_costs=64 " not in result.stdout
            or "executor=ggml batch=64 history=3 graph_steps=1" not in result.stderr
        ):
            raise SystemExit("missing v1.0.0 scoring or dispatch evidence")
        print("v1.0.0 clients passed with the relocated ABI 1 library")


if __name__ == "__main__":
    main()
