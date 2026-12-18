# Build and install

Use a C++17 compiler and CMake 3.24 or newer. The first configure downloads the pinned
ggml source archive and checks its SHA-256. For offline builds, pass
`-DFETCHCONTENT_SOURCE_DIR_GGML=/path/to/ggml` with the revision from
[cmake/ggml.cmake](https://github.com/mizorewww/jepa.cpp/blob/main/cmake/ggml.cmake).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/build/installed"
```

The default shared library installs with the C headers and three command-line programs.
Follow the [README](https://github.com/mizorewww/jepa.cpp#try-it-with-a-small-model)
to generate a small model locally.

## Backends

Choose CMake flags when configuring the build. Use a separate build directory per toolchain.
Select a device at context creation or set `JEPA_DEVICE` for `jepa-cli`. Device numbers
depend on the machine. A device missing from the build or the host causes an error.

| Target | CMake option | Example device |
| --- | --- | --- |
| Host CPU | Enabled by default | `CPU` |
| Apple Silicon Metal | `-DGGML_METAL=ON` | `MTL0` |
| NVIDIA CUDA | `-DGGML_CUDA=ON` | `CUDA0` |
| AMD ROCm | `-DGGML_HIP=ON` | `ROCm0` |
| Vulkan | `-DGGML_VULKAN=ON` | `Vulkan0` |

GPU builds require the corresponding compiler toolchain and drivers. See the [precision
checks](results.md) before comparing backends. On Linux x86-64, GCC and Clang builds check for
AVX-512F and FMA at runtime before selecting the packed FP32 kernels. This works with
`-DGGML_NATIVE=OFF`. Use `-DJEPA_AVX512=OFF` to exclude these kernels entirely.
A native ggml build can still depend on instructions missing from a different host.

The Apple Silicon archive includes Accelerate and Metal LeWM scoring.
For the same options in a source build on macOS 15 or later, use
`-DGGML_METAL=ON -DJEPA_APPLE_SCORE=ON -DJEPA_METAL_SCORE=ON`.
For specialized CUDA or HIP scoring, add `-DJEPA_GPU_SCORE=ON` to
the corresponding GPU build. See [scoring modes](performance.md).

## Compatibility with 1.x

The stable interface consists of the C declarations in `jepa.h` and `jepa-plan.h`.
jepa.cpp 2.0 retains C ABI 1 and preserves struct field order and sizes, function signatures, enum values,
buffer shapes and ownership. New queries can be added without changing existing
structs. Existing GGUF schema 1 models retain their metadata and tensor conventions.
Incompatible ABI or schema changes require a new version of the corresponding
contract. The internal C++ implementation and the language wrappers may evolve
independently. Model weights and data preprocessing remain application-specific.

## Use from a CMake project

The installed shared package exposes the `jepa::jepa` target. A C application can use the
[example consumer](https://github.com/mizorewww/jepa.cpp/tree/main/tests/consumer).

```cmake
cmake_minimum_required(VERSION 3.24)
project(my_app LANGUAGES C)
find_package(jepa CONFIG REQUIRED)
add_executable(my_app main.c)
target_link_libraries(my_app PRIVATE jepa::jepa)
```

Configure it with `-DCMAKE_PREFIX_PATH=/absolute/path/to/installed`. Use the public
`jepa.h` and `jepa-plan.h` headers. Check `jepa_abi_version() == JEPA_ABI_VERSION`
before passing structures by value. For source embedding, use `add_subdirectory` and
link the same target. Tools and tests default to off in a parent build.

## Package and verify

To prepare an archive for another machine, start a clean shared build with
`-DGGML_NATIVE=OFF`. On x86_64 this still uses the pinned ggml defaults, including
AVX2, FMA, F16C and BMI2. Check the target CPU and shared system dependencies.
From the build directory, run the following commands.

```sh
cpack
cd packages
shasum -a 256 -c *.tar.gz.sha256
tar xzf *.tar.gz
```

Keep the extracted directory tree intact so binaries can find their libraries. Archives
contain the inference tools, headers, shared libraries, CMake files, jepa.cpp MIT
license and ggml license.
Supply the model separately. CI builds are development snapshots tied to a Git revision.

With the parity fixtures generated, run the package check from the extracted
archive's parent directory under `build/packages`.

```sh
python ../../tests/check_package.py jepa-*/ ../sample/model.gguf
```

This checks both license files, copies the package to a new location,
links the C ABI 1 suite against the installed target, loads a model and
runs the CLI. CI also runs the Python and Rust bindings against the
extracted library on macOS and Linux, plus Swift on macOS.

### Reuse published ABI 1 clients

CI also runs the original [v1.0.0 release](https://github.com/mizorewww/jepa.cpp/releases/tag/v1.0.0)
executables on Linux x86-64 and macOS arm64. To repeat from the repository
root, supply the path to the **original** release archive for the host.
Keep it separate from the newly built archive, even when filenames match.
The test uses the parity fixtures including `sample/score64/oracle.bin`.

```sh
python tests/v1_clients.py build/packages/jepa-*/ build/sample "$V1_ARCHIVE"
```

The test verifies the pinned release SHA-256 before copying only the three
executables into a temporary copy of the new package. The old tools read
model metadata, encode images, predict trajectories, score candidates and
run CEM and MPPI. The test checks the benchmark's loader trace against the
replacement library and compares all 64 costs with a PyTorch reference
on the CPU one-step graph. This compatibility check supplies no latency data.

### External runtime dependencies

The package check removes inherited loader overrides, then verifies that
`jepa-bench` loads the scoring library from the relocated installation.
On Linux, if a GPU SDK is installed outside the system loader's search
path, pass each required external library directory explicitly. For
example, a private ROCm installation might need both directories below.

```sh
python ../../tests/check_package.py jepa-*/ ../sample/model.gguf \
    --runtime-dir "$ROCM_PATH/lib" --runtime-dir "$ROCM_PATH/lib/llvm/lib"
```

Use trusted SDK directories only. The check rejects directories that
could supply jepa or ggml libraries. The option affects the check's
child processes only. GPU drivers and SDK libraries remain external
dependencies. The relocation check exercises the C consumer and CPU
scoring. Test the selected GPU separately with its reference costs.
