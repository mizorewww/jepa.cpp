#!/usr/bin/env python3
"""Verify a staged macOS or Linux shared jepa CMake installation after relocation."""

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def run(cmd: list[str | Path], env: dict[str, str] | None = None, cwd: Path | None = None) -> str:
    proc = subprocess.run(cmd, env=env, cwd=cwd, text=True, capture_output=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"command failed ({proc.returncode}): {cmd}\n{(proc.stdout + proc.stderr).strip()}"
        )
    return proc.stdout


def check_symlinks(root: Path) -> None:
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        parent = Path(dirpath)
        base = len(parent.relative_to(root).parts)
        for path in (parent / n for n in (*dirnames, *filenames)):
            if not path.is_symlink():
                continue
            target = os.readlink(path)
            if os.path.isabs(target):
                raise SystemExit(f"absolute symlink: {path} -> {target}")
            depth = base
            for part in Path(target).parts:
                depth += -1 if part == ".." else (0 if part in ("", ".") else 1)
                if depth < 0:
                    raise SystemExit(f"symlink escapes staged root: {path} -> {target}")
            try:
                resolved = path.resolve(strict=False)
            except (OSError, RuntimeError) as exc:
                raise SystemExit(f"invalid symlink: {path} -> {target} ({exc})") from None
            if not resolved.is_relative_to(root) or not resolved.exists():
                kind = "broken" if resolved.is_relative_to(root) else "escaping"
                raise SystemExit(f"{kind} symlink: {path} -> {target}")


def check_layout(root: Path, lib_name: str) -> Path:
    # Match the package layout produced by CPack, including both notices.
    notices = list((root / "share/doc").glob("*/ggml-LICENSE"))
    if len(notices) != 1 or not notices[0].is_file() or not notices[0].read_bytes().strip():
        raise SystemExit("missing, empty or ambiguous ggml-LICENSE in package")
    license_file = notices[0].with_name("LICENSE")
    source = Path(__file__).resolve().parents[1] / "LICENSE"
    if not license_file.is_file() or license_file.read_bytes() != source.read_bytes():
        raise SystemExit("package LICENSE does not match the project LICENSE")
    libdirs = list(
        dict.fromkeys(
            p.resolve()
            for pat in ("lib", "lib64", "lib/*")
            for p in root.glob(pat)
            if p.is_dir() and ((p / lib_name).is_file() or (p / "cmake/jepa").is_dir())
        )
    )
    if len(libdirs) != 1:
        raise SystemExit(f"expected one jepa lib directory in {root}, found {libdirs}")
    libdir = libdirs[0]
    for path in (
        root / "include/jepa.h",
        root / "include/jepa-plan.h",
        libdir / lib_name,
        libdir / "cmake/jepa/jepa-config.cmake",
        libdir / "cmake/jepa/jepa-config-version.cmake",
    ):
        if not path.is_file():
            raise SystemExit(f"missing expected file: {path}")
    for tool in (root / "bin" / n for n in ("jepa-info", "jepa-cli", "jepa-bench")):
        if not (tool.is_file() and os.access(tool, os.X_OK)):
            raise SystemExit(f"missing expected executable: {tool}")
    return (libdir / lib_name).relative_to(root)


def runtime_env(dirs: list[Path]) -> dict[str, str]:
    # Never inherit a build tree's loader search path. Only allow external
    # SDK dependencies, including for the consumer's link step.
    overrides = {"LD_LIBRARY_PATH", "LD_PRELOAD", "DYLD_LIBRARY_PATH",
                 "DYLD_FALLBACK_LIBRARY_PATH", "DYLD_INSERT_LIBRARIES"}
    env = {k: v for k, v in os.environ.items() if k not in overrides}
    paths = []
    for directory in dirs:
        path = directory.resolve()
        if not path.is_dir() or any(c in str(path) for c in ":;$"):
            raise SystemExit(f"invalid runtime directory: {path}")
        for prefix in ("libjepa", "libggml"):
            if any(path.glob(prefix + "*")) or any(path.glob("glibc-hwcaps/*/" + prefix + "*")):
                raise SystemExit(f"runtime directory could override {prefix}: {path}")
        paths.append(str(path))
    if paths:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(paths)
    return env


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "model"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--runtime-dir", type=Path, action="append", default=[],
                        help="External Linux GPU runtime directory (repeatable)")
    args = parser.parse_args(argv)
    is_mac, is_linux = sys.platform == "darwin", sys.platform.startswith("linux")
    if not (is_mac or is_linux):
        raise SystemExit(f"unsupported platform: {sys.platform}")
    if args.runtime_dir and not is_linux:
        parser.error("--runtime-dir requires Linux")
    stage, model = args.stage.resolve(), args.model.resolve()
    consumer = Path(__file__).resolve().parent / "consumer"
    if not stage.is_dir() or not model.is_file() or not consumer.is_dir():
        raise SystemExit(f"missing stage, model, or consumer: {stage}, {model}, {consumer}")
    check_symlinks(stage)
    library = check_layout(stage, "libjepa.dylib" if is_mac else "libjepa.so")
    env = runtime_env(args.runtime_dir)
    with tempfile.TemporaryDirectory(prefix="jepa-pkg-") as tmp:
        work = Path(tmp).resolve()
        relocated, build = work / "relocated jepa prefix", work / "consumer"
        shutil.copytree(stage, relocated, symlinks=True)
        check_symlinks(relocated)
        run(["cmake", "-S", consumer, "-B", build, f"-DCMAKE_PREFIX_PATH={relocated}"], env=env)
        run(["cmake", "--build", build], env=env)
        for name, arguments in (("check-abi", []), ("check-install", [model])):
            binary = next(
                (p for p in (build / name, *build.glob(f"*/{name}")) if p.is_file()),
                None,
            )
            if not binary:
                raise SystemExit(f"missing built {name} in {build}")
            run([binary, *arguments], env=env, cwd=work)
        info = run([relocated / "bin/jepa-info", model], env=env, cwd=work)
        if "image=" not in info or "dim=" not in info:
            raise SystemExit(f"unexpected jepa-info output: {info!r}")
        env["JEPA_BENCH_EXPECT_LIBRARY"] = str(relocated / library)
        bench = run(
            [relocated / "bin/jepa-bench", model, "CPU", "2", "5", "8", "3"], env=env, cwd=work
        )
        if "verified_library=1" not in bench.splitlines():
            raise SystemExit("benchmark did not verify the relocated scoring library")
        match = re.search(r"\bpeak_rss_kib=(-?\d+)\b", bench)
        if not match or int(match.group(1)) <= 0:
            raise SystemExit(f"invalid peak_rss_kib in jepa-bench output: {bench!r}")


if __name__ == "__main__":
    main()
