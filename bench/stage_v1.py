"""Instrument a clean v1.0.0 source export for comparison with the current runner."""

import argparse
import hashlib
import shutil
from pathlib import Path

ROLLOUT_SHA256 = "9fcaade33fa401eb238d6c64b6dcb09d1ba712a7d5deb76bfe3641c7eb6ac217"
TRACE = r"""
    if (std::getenv("JEPA_TRACE_DISPATCH"))
        std::fprintf(stderr,
                     "jepa: executor=ggml batch=%lld history=%lld graph_steps=%lld\n",
                     static_cast<long long>(batch), static_cast<long long>(t),
                     static_cast<long long>(horizon));
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="directory from git archive 4904593")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    source = args.export / "src/rollout.cpp"
    if (
        root == args.export.resolve()
        or hashlib.sha256(source.read_bytes()).hexdigest() != ROLLOUT_SHA256
    ):
        parser.error("expected a separate, unmodified v1.0.0 rollout source")
    marker = "    f.horizon = horizon;"
    text = source.read_text()
    if text.count(marker) != 1:
        parser.error("unexpected graph construction site")
    source.write_text(
        "#include <cstdio>\n#include <cstdlib>\n" + text.replace(marker, marker + TRACE)
    )
    cmake = args.export / "CMakeLists.txt"
    cmake.write_text(
        cmake.read_text().replace(
            "target_link_libraries(jepa-bench PRIVATE jepa)",
            "target_link_libraries(jepa-bench PRIVATE jepa ${CMAKE_DL_LIBS})",
        )
    )
    shutil.copyfile(root / "tools/bench.cpp", args.export / "tools/bench.cpp")


if __name__ == "__main__":
    main()
