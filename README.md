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

## Experimental scoring on main

The default runtime uses ggml. The development branch also has opt-in
LeWM scorers for AVX-512, Accelerate, Metal, CUDA and HIP. They accept a
specific model and shape. The 32-channel example above exercises the
portable runtime. For a 64-channel test on Apple Silicon, use the same
Python environment on macOS 15 or newer and run

```sh
cmake -S . -B build-apple -DCMAKE_BUILD_TYPE=Release -DJEPA_PARITY=ON \
    -DGGML_METAL=ON -DJEPA_METAL_SCORE=ON -DJEPA_APPLE_SCORE=ON \
    -DPython3_EXECUTABLE="$VIRTUAL_ENV/bin/python"
cmake --build build-apple --parallel 4
ctest --test-dir build-apple -R 'score_MTL0|score_CPU|metal_planning' --output-on-failure
JEPA_SCORE_MODE=specialized JEPA_TRACE_DISPATCH=1 build-apple/jepa-bench \
    build-apple/sample/score64/model.gguf MTL0 1 64 8 120 build-apple/sample/score64/oracle.bin
```

This checks synthetic weights against a PyTorch reference. See the
[benchmark protocol](https://mizorewww.github.io/jepa.cpp/performance/)
for the trained checkpoint, Linux builds and device-side planning.

## Results and limitations

All five devices ran the specialized path from [one revision](https://mizorewww.github.io/jepa.cpp/results/#five-device-grouped-hip-recheck)
at `6e4afa2`. Each process measures 120 synchronous FP32 calls on the
same LeWM trained for 30 epochs on Toy Square. A call scores 64 candidate
sequences of eight actions from three 64-channel states and returns all
64 costs. Timing includes transfers and excludes image encoding and
[outer planning](https://mizorewww.github.io/jepa.cpp/results/#closed-loop-cuda-and-rocm-planning).

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.373086](bench/results/4090-laptop-initial-6e4afa2.json) | [0.299430](bench/results/4090-laptop-6e4afa2.json) | 0.299988 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.512952](bench/results/z1-extreme-initial-6e4afa2.json) | [1.518181](bench/results/z1-extreme-6e4afa2.json) | 3.063198 | 2.70 | 4/4 |
| M3 Max Metal | [0.747208](bench/results/m3-max-metal-initial-6e4afa2.json) | [0.730771](bench/results/m3-max-metal-6e4afa2.json) | 2.314958 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.554750](bench/results/m3-max-cpu-initial-6e4afa2.json) | [1.565656](bench/results/m3-max-cpu-6e4afa2.json) | 1.646312 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.317287](bench/results/zen4-cpu-initial-6e4afa2.json) | [2.317776](bench/results/zen4-cpu-6e4afa2.json) | 2.340978 | 2.60 | 4/4 |

**20 of 20 warm process medians passed.** The warm columns give the
median of each statistic across four processes. CUDA missed its target
in the separate initial process. ROCm and Metal exceeded their median
budgets at p95. Zen 4 used one logical CPU per core and passed the short
test. At `74e0afe`, two [7,680-call runs](https://mizorewww.github.io/jepa.cpp/results/#zen-4-power-and-clocks)
exceeded 2.60 ms at 2.723 and 2.735 ms.

In a [7,680-call check on all five devices](https://mizorewww.github.io/jepa.cpp/results/#continuous-scoring-on-five-devices)
at `20609f2`, four full-process medians passed. Zen 4 rose from 2.314 ms
in the first 960 calls to 2.724 ms in the last 960. Its overall median was
2.704 ms. CUDA exceeded its median budget in the first window only.

The [1.5× compute-bound goal](https://mizorewww.github.io/jepa.cpp/performance/#check-compute-gap-evidence)
remains unmet on all five targets. A [wider FP32 product](https://mizorewww.github.io/jepa.cpp/results/#wide-gpu-product)
made it possible to rule out the goal on ROCm too.

On the [RTX 4090 Laptop](https://mizorewww.github.io/jepa.cpp/results/#parallel-cuda-frame-projections),
projecting three attention frames in parallel reduced the warm median
from 0.3240 to 0.3143 ms. All four paired medians improved. The slowest
p95 was 0.338 ms with the new kernel.

On [Zen 4 with eight workers](https://mizorewww.github.io/jepa.cpp/results/#zen-4-panel-pairs),
processing two weight panels together reduced the warm median from
2.5623 to 2.4965 ms. A separate 7,680-call run had a median of 2.9477 ms
as reported clock speeds fell. Sustained latency can exceed the budget.

In a [paired comparison on Z1 Extreme](https://mizorewww.github.io/jepa.cpp/results/#eight-row-hip-mlp),
letting each HIP thread process eight rows reduced the median from
1.9561 to 1.8504 ms. The throughput measurements in that build require
at most 1.5583 ms to reach the compute goal.

On the [M3 Max CPU](https://mizorewww.github.io/jepa.cpp/results/#interleaved-neon-gelu),
interleaving independent GELU evaluations reduced the four-worker warm
median from 1.6802 to 1.6356 ms. All eight paired medians improved. With shared history the
strongest measured throughput requires at most 1.2051 ms for the compute goal.

On [M3 Max Metal](https://mizorewww.github.io/jepa.cpp/results/#metal-queue-residency),
registering resources once per context cut encoding time from 15.34 to
7.94 µs. The warm median fell from 0.8763 to 0.8603 ms across eight
pairs. In longer runs it rose from 0.8379 to 0.8437 ms. The same-revision
product probe requires at most 0.6149 ms for the compute goal.

In the [earlier Metal comparison](https://mizorewww.github.io/jepa.cpp/results/#metal-weight-layout-and-history),
contiguous expansion tiles reduced the warm median from 0.9614 to
0.9129 ms. Rotating three history slots removed seven dispatches.
The new schedule measured 0.9048 ms in a separate comparison, with
two of four pairs faster. Its slowest first call took 63.473 ms.

In a [paired Metal comparison](https://mizorewww.github.io/jepa.cpp/results/#metal-command-replay),
recording 125 dispatches per context reduced the median from 1.1600 to
0.9769 ms. All four warm medians were below 1 ms. The first score
including setup took 4.287–6.752 ms.

In a [separate paired comparison](https://mizorewww.github.io/jepa.cpp/results/#shared-cuda-and-hip-mlp),
latency at `f9e32bd` was 15.2% lower on ROCm and 1.6% lower on CUDA
than at `84ecada`. All eight new process medians passed with GPU warmup
before each pair. The [clock-sensitive CUDA measurements](https://mizorewww.github.io/jepa.cpp/results/#fused-cuda-attention)
show how a different warmup schedule can affect results.

In [paired runs against v1.0.0](https://mizorewww.github.io/jepa.cpp/results/#direct-comparison-with-v100),
the specialized scorer at `fb1604b` achieved speedups of 4.37× on Metal,
4.34× on CUDA, 3.76× on ROCm, 2.18× on M3 Max CPU and 1.18× on Zen 4 CPU.

### Earlier release measurements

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
