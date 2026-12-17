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
single-threaded GELU, conditioning and short-attention times in microseconds, after 20 warmups
and 201 samples. The checksum catches nonfinite output. Use the independent
`gelu` and `short_attention` CTest cases to verify numerical accuracy.

The two compact attention cases use the eight candidates assigned to a
single Zen 4 worker. They share K/V and the final query. The full block
also receives the middle query and copies the first value directly.
The benchmark checks that both blocks agree on the final frame.

The `condition_mod` cases apply both normalization stages, modulation
and the final affine transform to 8, 10, 16, 17, 18, 24, 33 and 48 rows of 64 channels.
The `condition_head` case uses only the last normalization and affine
transform on 16 rows. The `normalize` test checks both paths against FP64
and covers in-place and disjoint buffers.

On arm64 with NEON the benchmark also compares portable and vectorized
bias plus GELU for 16, 20, 36 and 48 rows of 2,048 channels. The shared
prefix uses 18 and 33 logical rows for conditioning and pads those
batches to 20 and 36 rows for the MLP. The benchmark
restores the same input before each timed in-place operation.
The `gelu_broadcast_2048x*` cases time
the channel-major activation used by the four-worker scorer. Input
transposition and the elementwise comparison against the row-major
NEON output are outside the timer.

With parity, tools, shared libraries and the Apple CPU scorer enabled,
run `ctest --test-dir build -R apple_workers --output-on-failure`.
It checks all seven supported worker counts against CleanJepa, then
replays changed inputs through four concurrent contexts sharing a model.

For the complete Apple silicon MLP, enable `JEPA_APPLE_SCORE` and
`JEPA_TESTS`. Run `build/test-apple-mlp --profile` on macOS 15 or newer.
It checks the hidden activations and output against FP64 at two input
scales, then reports single-threaded latency for the two projections
and activation together. Each shape gets 20 warmups and 201 samples.

On native AVX-512F/FMA builds the `condition_mod4` cases time four
rows together. The 8, 10, 17 and 24 row cases match the logical rows
processed by one of eight workers. Each row contains 64 floats.
A partial group at the end uses the original one-row implementation.
The guarded projection test checks the four-row path against FP64,
including constant and low-variance inputs.

On x86 with AVX-512F and FMA, enable `JEPA_AVX512` and `JEPA_TESTS`.
Run `build/test-projection --profile > mlp.jsonl`. Four single-threaded
cases match the eight-worker scorer. The last block and head use 8 rows,
the first two compact windows use 10 and 17 rows, and a full window uses
24. Two additional cases time the old 12- and 18-row panels. The test
fills the extra input rows with NaNs in a separate correctness check
and requires identical finite outputs for every useful row.
Each timed call includes both projections, biases and GELU.
Packing and 64-byte weight alignment take place before the 20 warmups.
Each JSON line contains 201 samples in microseconds, median and p95.
The test checks guarded buffers and compares the final output against
the untimed kernel and an independent FP64 calculation before printing
timings. The maximum absolute error goes to stderr. Unsupported CPUs
return 77. These hot-weight measurements exclude thread coordination
and the other stages of synchronous scoring.

Filter the JSON lines by `kernel`. After `avx512_mlp`, the
`avx512_projection` records pair each eight-row padded control with
an exact projection. Inputs and weights are shared within each pair.
The input shape is `[rows,k]` and output is `[rows,n]`. The action
table uses 66 rows, while the first two output projections use 10 and
17. Bias-free products are also checked outside the timed runs.

## Time GPU kernels

Build with `JEPA_TESTS=ON`, `JEPA_GPU_SCORE=ON` and one of `GGML_CUDA=ON`
or `GGML_HIP=ON`. On the matching GPU, run

```sh
cmake --build build --target test-gpu-projection
build/test-gpu-projection --profile > kernels.jsonl
```

The test runs the first random input directly and captures 32 launches
on the second input. After four warmup replays, each of 120 samples
uses device events to time one replay on a private stream. The JSON
lines report microseconds per launch, including the median, p95 and
raw samples. The test publishes timings only after checking output
guards and comparing results with FP64 calculations.

On HIP, use `build/test-gpu-projection --profile-qkv` to isolate the
192-row QKV projection. It runs the full projection and both skipped
query variants in all six orders, with the same two input fixtures
for every variant. Each appears twice in each position. The skipped
slots must retain their NaN guards. Compare the six medians for each
variant and keep all 18 event records.

Both backends include the fused MLP and the individual projection tiles.
The `modulation` case times one 544 × 64 by 64 × 384 product.
On CUDA, `paired_modulation` times both layers in a single grid. Its two
planes share the input and use independent weights. The FP64 oracle checks
each plane on both inputs. A score trace with `gpu modulation_grids=1`
uses this paired kernel. HIP retains two grids after the [paired comparison](../results.md#scheduling-both-gpu-modulation-products-together). The FLOP count and output layout stay unchanged.
The `wide_product` case checks all outputs of a 256 × 1024 by 1024 × 256
product with guard regions and two independent inputs. This tests the
128 × 128 tile used by the larger [throughput probe](../results.md#wide-gpu-product).
CUDA also measures fused attention. Rows indicate output rows, so the
64-row fused attention case still reads all 192 inputs. The 64-row
standalone QKV projection is a diagnostic shape. Both layers of the
actual scorer project 192 rows. These repeated launches reuse the
same buffers and omit transfers, packing, normalization, residuals and
host synchronization. Measure [full API latency](../performance.md#check-the-five-device-challenge)
separately. Record device clocks and warmup conditions when comparing runs.

## Time Metal kernels

Configure a Release build on Apple silicon with `GGML_METAL=ON`,
`JEPA_METAL_SCORE=ON` and `JEPA_TESTS=ON`. Run

```sh
cmake --build build --target test-metal-projection
build/test-metal-projection --profile > metal.jsonl
build/test-metal-projection --profile-generic > metal-generic.jsonl
```

Both modes run the same cases in the same order. The first uses
function constants for the six fixed FP32 products. The second passes
the shapes in a constant buffer. Compare both modes in alternating
processes to control for the order of kernel dispatches.

The first input runs once. The changed input runs four warmup command
buffers and 120 measured buffers per shape. One serial encoder dispatches
the same kernel 32 times per buffer. The reported microseconds equal
the GPU interval from command buffer start to end divided by 32.
This includes device scheduling within the buffer. Reused buffers stay
resident, with compilation, CPU encoding and host waits outside the interval.

The program emits one JSON line per shape after checking both inputs
against FP64, including the last stored output after timing. Output guards,
unused query slots and reduction order are checked separately. The `prepare` case
covers 528 action rows (640 before `b7cf673`) and checks the accompanying
192-row state broadcast. The conditioning test fills all but the two
selected history rows in the first tile with NaNs to detect stray reads. Its reference walks the original candidate-major plan
input while checking the time-major output. For `fused_ffn`, rows count executed rows including padding. For `attention`,
rows count outputs, with three input frames in both cases. For
`qkv_last`, 192 includes the two frames that contribute only K and V.
`parts` is the number of independent reduction partitions.

For in-place residuals, the host initializes 32 disjoint state slices
before submitting each command buffer. Dispatches select successive slices
by buffer offset. Validation checks every final state slice, the last
normalized output and the history ring. Padded rows of the shared MLP
partials contain NaNs to catch a read outside the first eight-row tile.
Run without `--profile` to check rotation at all eight steps.

The `finish` case added at `f674640` reduces 16 partitions into all 64
squared distances. Its FP64 reference reads the target after the original
history and action arrays. The untimed tests also exercise 1, 4 and 8 parts.
The earlier [conditioning measurements](../results.md#specialized-metal-conditioning)
contain 21 cases per process. From `2bc3961`, the profiler emits 24 cases on devices
supporting 512 threads per fused attention group. The two extra
`qkv_attention` cases cover 192 and 64 output rows. They use all three
input frames, a 16 KiB threadgroup tile and FP32 weights packed by head.
The FP64 oracle starts from the unpacked projections. A device with a
smaller pipeline limit skips these two cases and uses separate kernels.
The scorer also keeps separate kernels for packed QKV weights.

See the [M3 Max measurements](../results.md#metal-kernel-timings).
Keep the command buffer measurements separate from synchronous scoring.
