# Developing jepa.cpp

The public C API owns opaque model and context handles. A model holds validated GGUF
tensors and must outlive its contexts. Each context serves one call at a time and
owns its backend, weight storage, graphs and reusable activation arenas.

## Add a model

1. Describe the weight mapping, metadata and normalization in a converter under
   `convert/`. Validate dimensions, types and required tensors in `src/model.cpp`.
2. Build the encoder or predictor with portable operations. Match the time and
   token axes used by the training code. Keep the model independent of device names.
3. Generate small deterministic fixtures in `tests/`. Compare intermediate results
   and full trajectories to the original implementation. Register CTest fixtures
   in `tests/CMakeLists.txt` and update the [model table](../models.md).

## Add a kernel

Start with a scalar reference. For example, `tests/short_attention.cpp` checks
`kernels/cpu/short_attention.h` separately from graph execution. Run it with
`ctest --preset cpu -R short_attention` after building the CPU preset.

Specify tensor layout, scalar type, supported dimensions and synchronization.
Keep kernel math independent of the loader. Put ggml callbacks in adapters,
such as `src/ggml/avx512.cpp`. Compile specialized instruction sets only in
guarded translation units. Compare output to the reference, measure kernel time
and check [synchronous scoring](../performance.md) with the kernel enabled and disabled.

## Add a backend

Start with an optional build target. Record capabilities at context creation.
Define a narrow support predicate in `src/runtime/` and test both branches in
`tests/dispatch.cpp`. Reject unsupported explicitly selected modes. Automatic
dispatch can select a portable path before execution. Propagate device failures
after launch. Keep buffers alive across asynchronous work and test capture,
replay and shape changes. Check a CPU-only build with all optional SDKs disabled.

## Build the site

Run `zensical build --clean` from the repository root. Add pages to the navigation
in `zensical.toml`. Keep generated files under `site/` out of commits.

## Time a CPU kernel

Run `build/jepa-kernel-bench` in a Release build with tools enabled. It reports
single-threaded GELU and short-attention times in microseconds, after 20 warmups
and 201 samples. The checksum catches nonfinite output. Use the independent
`gelu` and `short_attention` CTest cases to verify numerical accuracy.
