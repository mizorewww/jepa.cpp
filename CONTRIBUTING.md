# Contributing to jepa.cpp

Start with a small, reproducible example. Search open issues and pull requests before
starting a large feature. Describe the model, expected behavior, actual result and
hardware. Remove private observations, credentials and model weights.

## Build and test

Use CMake 3.24 or newer and a C++17 compiler. From the repository root run

```sh
cmake --preset cpu
cmake --build --preset cpu --parallel
ctest --preset cpu
```

For inference changes, activate a Python 3.11+ environment, install
`convert/requirements.txt` and repeat all three commands with `parity`. Use a
separate build directory for each backend. See [device builds](docs/install.md)
and [the developer guide](docs/development/index.md).

## Change boundaries

- Preserve the layout, ownership rules and calling conventions of `include/`.
  Test binding changes against the C API and the relocated shared library.
- Add a portable implementation and numerical fixtures before enabling specialized
  dispatch. Include shape rejection tests, tail dimensions and repeated calls
  with different inputs. Keep experimental implementations opt-in.
- For performance changes, compare the base revision and your revision on the
  same device with identical weights, precision and input. Include commands,
  median, p95, correctness checks and untested configurations. Follow the
  [benchmark protocol](docs/performance.md).
- Format changed C++ lines using the repository's `.clang-format`. Update
  affected documentation and check it with `zensical build --clean`.

## Review

Keep each commit buildable and focused. Use a short component prefix such as
`cuda: reuse action embeddings across prediction steps`. Separate mechanical
moves from algorithm changes. In the pull request explain why the change helps,
what you measured and how to reproduce it. Flag regressions and missing evidence.
Authors are responsible for reviewing and testing their submissions, including
AI-assisted work. Disclose material assistance in the pull request.

Contribute only code you may distribute under the project's [MIT license](LICENSE).
Preserve third-party notices and attribution.
