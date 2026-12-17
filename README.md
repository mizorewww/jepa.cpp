# jepa.cpp

[![Runtime](https://github.com/mizorewww/jepa.cpp/actions/workflows/ci.yml/badge.svg)](https://github.com/mizorewww/jepa.cpp/actions/workflows/ci.yml)
[Documentation](https://mizorewww.github.io/jepa.cpp/) · [Roadmap](ROADMAP.md) · [Issues](https://github.com/mizorewww/jepa.cpp/issues)

Run JEPA vision encoders and action-conditioned world models in C++17. Given a few observations,
the actions between them and a goal, jepa.cpp predicts where each candidate sequence will end.
A lower score means the predicted state is closer to the goal.

The runtime uses [ggml](https://github.com/ggml-org/ggml) and one GGUF file. Python is needed
for offline conversion and reference generation. The C library and command-line tools run offline.

## Install

[Download a release](https://github.com/mizorewww/jepa.cpp/releases) for Linux x86-64 or
Apple Silicon. [Verify the checksum](https://mizorewww.github.io/jepa.cpp/install/#package-and-verify)
and keep the extracted directory intact. Supply your own GGUF file or follow the small
model example below. Build from source for CUDA, ROCm or Vulkan.

## Build

Use CMake 3.24 or newer and a C++17 compiler. The first configure downloads a pinned ggml archive.

```sh
git clone https://github.com/mizorewww/jepa.cpp.git
cd jepa.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

For a relocatable shared installation on macOS or Linux, run
`cmake --install build --prefix "$PWD/build/installed"`. Link a C or C++ application
with `find_package(jepa CONFIG REQUIRED)` and `target_link_libraries(app PRIVATE jepa::jepa)`.
Set `CMAKE_PREFIX_PATH` to the installation directory. See the [C example](tests/consumer).

## Try it with a small model

Use Python 3.11 or newer in a virtual environment. The test creates deterministic weights and
input files locally. The example checks the runtime against PyTorch and requires no dataset.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r convert/requirements.txt
cmake -B build -DJEPA_PARITY=ON -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
build/jepa-info build/sample/model.gguf
build/jepa-cli encode build/sample/model.gguf build/sample/pixels.bin build/states.bin
build/jepa-bench build/sample/model.gguf CPU 4 64 8 20
```

The encoder writes four 32-dimensional float32 states. The benchmark scores 64 candidate
sequences of eight actions and reports the first call, median and p95 latency in milliseconds.

## Use your own weights

```sh
python convert/convert_to_gguf.py path/to/pretrained build/model.gguf --type f32
build/jepa-info build/model.gguf
```

The converter reads a [CleanJepa](https://github.com/HappyFox001/CleanJepa) v2 bundle containing
`config.json` and `model.safetensors`. The [support matrix](https://mizorewww.github.io/jepa.cpp/models/) covers
I-JEPA, CLS encoders, V-JEPA, V-JEPA 2, LeWM, patch prediction, V-JEPA 2-AC and H-JEPA. The CLI consumes
normalized tensors. See [file formats and planner options](https://mizorewww.github.io/jepa.cpp/cli/).

## Results and limitations

In a 32-task Toy Square run, CEM reached the goal
28 times with FP32, FP16 and Q8_0 weights and five times with Q4_0. PushT remains unsolved
in our small test. The [measurements](https://mizorewww.github.io/jepa.cpp/results/)
include reproducible commands and hardware details. On one Ryzen Z1 Extreme core,
FP32 LeWM scoring took 15.802 ms for 64 sequences of eight actions, 1.455× the dense
compute lower bound. The eight-core run took 4.453 ms, 3.113× its own lower bound.

The C interface is in [jepa.h](include/jepa.h)
and [jepa-plan.h](include/jepa-plan.h). [Language examples](https://mizorewww.github.io/jepa.cpp/bindings/)
cover encoding, rollout and scoring in Python, Rust and Swift. Python also supports planning.

## Contributing

See the [contribution guide](CONTRIBUTING.md) for builds, tests and review expectations.

For a bug report, include the model architecture, backend, build revision and a minimal reproduction.
For a new model, include a numerical comparison against the same weights in the reference runtime.
Keep checkpoints and private observations out of issue attachments.

[llama.cpp](https://github.com/ggml-org/llama.cpp) inspired the separation between the C interface,
model storage and execution contexts. This repository is an independent implementation.

## License

jepa.cpp is available under the [MIT License](LICENSE). Third-party libraries and model
weights retain their own licenses. Release archives include the ggml license separately.
