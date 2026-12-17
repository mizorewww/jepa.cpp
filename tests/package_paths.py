"""Keep build libraries out of the relocated package test."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from check_package import runtime_env


class PackagePaths(unittest.TestCase):
    def test_clean_environment(self):
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "old", "DYLD_LIBRARY_PATH": "old",
                                     "LD_PRELOAD": "stale", "PATH": "keep"}, clear=True):
            self.assertEqual(runtime_env([]), {"PATH": "keep"})

    def test_explicit_sdk(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            dirs = [root / "sdk lib", root / "llvm"]
            for path in dirs:
                path.mkdir()
            (dirs[0] / "libamdhip64.so.7").touch()
            self.assertEqual(runtime_env(dirs)["LD_LIBRARY_PATH"], os.pathsep.join(map(str, dirs)))
            with self.assertRaises(SystemExit):
                runtime_env([root / "missing"])
            for name in ("a:b", "a;b", "$ORIGIN"):
                (root / name).mkdir()
                with self.assertRaises(SystemExit):
                    runtime_env([root / name])

    def test_project_library_override(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("libjepa.so.1", "libggml-hip.so", "glibc-hwcaps/x86-64-v3/libggml.so.1"):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
                with self.assertRaisesRegex(SystemExit, "could override"):
                    runtime_env([root])
                path.unlink()


if __name__ == "__main__":
    unittest.main()
