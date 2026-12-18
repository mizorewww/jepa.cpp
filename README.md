# jepa.cpp

[Download 2.0](https://github.com/mizorewww/jepa.cpp/releases/tag/v2.0.0) · [Documentation](https://mizorewww.github.io/jepa.cpp/) · [Examples](https://mizorewww.github.io/jepa.cpp/bindings/) · [Issues](https://github.com/mizorewww/jepa.cpp/issues)

Run JEPA vision encoders and world models locally in C++17. Give a world model a few
observations, the actions between them and a goal. jepa.cpp predicts how each proposed
sequence of actions will end and scores its distance from the goal. The lowest cost wins.

Use the command line, the [C API](include/jepa.h) or bindings for Python, Rust and Swift.
The runtime uses [ggml](https://github.com/ggml-org/ggml) and loads a single GGUF file.
Once you have the model, the native tools run offline without Python.

## Performance

On an Apple M3 Max, jepa.cpp 2.0 scored 64 candidate action sequences in **0.744 ms**
on Metal. The same task took **10.446 ms** with CleanJepa using PyTorch eager on MPS.

| Apple M3 Max | PyTorch 2.15 eager | jepa.cpp 2.0 | Speedup |
| --- | ---: | ---: | ---: |
| GPU, MPS vs Metal | 10.446 ms | 0.744 ms | **14.04×** |
| CPU, four threads | 19.193 ms | 2.182 ms | **8.80×** |

These are median times across 480 calls per implementation using the same FP32 LeWM
weights trained on Toy Square. Both Python interfaces start with three 64-dimensional
states, predict eight steps and return all 64 costs to the host. Timing includes transfers
and excludes image encoding and planner iterations. The jepa.cpp measurement uses the
specialized scorer. [See the comparison and raw timings](https://mizorewww.github.io/jepa.cpp/results/#pytorch-eager-comparison-on-apple-m3-max).

## Install

Download the [Linux x86-64 or Apple Silicon archive](https://github.com/mizorewww/jepa.cpp/releases/tag/v2.0.0)
and its SHA-256 file. [Verify the archive](https://mizorewww.github.io/jepa.cpp/install/#package-and-verify),
extract it and keep the directory intact. Model weights are supplied separately.

With a compatible GGUF model, run these commands from the extracted directory.

```sh
bin/jepa-info model.gguf
bin/jepa-bench model.gguf CPU 4 64 8 20
```

The benchmark uses four CPU threads and reports the first call, median and p95 latency
for scoring 64 sequences of eight actions. For the fixed FP32 LeWM configuration above,
enable the specialized scorer on Apple Silicon with

```sh
JEPA_SCORE_MODE=specialized bin/jepa-bench model.gguf MTL0 1 64 8 120
```

Leave `JEPA_SCORE_MODE` unset for general models and shapes.
[Supported models](https://mizorewww.github.io/jepa.cpp/models/) include I-JEPA, V-JEPA,
V-JEPA 2, LeWM, V-JEPA 2-AC and H-JEPA.

## Build from source

Use CMake 3.24 or newer and a C++17 compiler. The first configure downloads a pinned ggml
archive. See [backend options](https://mizorewww.github.io/jepa.cpp/install/#backends)
for CUDA, ROCm, Vulkan and Apple Silicon.

```sh
git clone --branch v2.0.0 https://github.com/mizorewww/jepa.cpp.git
cd jepa.cpp
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
```

## Try it with a small model

From the source directory, use Python 3.11 or newer to generate a small model and
example images locally. No training dataset is needed.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r convert/requirements.txt
python tests/reference.py build/sample
build/jepa-info build/sample/model.gguf
build/jepa-cli encode build/sample/model.gguf build/sample/pixels.bin build/states.bin
build/jepa-bench build/sample/model.gguf CPU 4 64 8 20
```

The encoder writes four 32-dimensional float32 states. The example uses the portable
runtime. See [CLI commands and input formats](https://mizorewww.github.io/jepa.cpp/cli/)
to roll out actions, score candidates or plan a sequence with CEM or MPPI.

## Use your own weights

Convert a [CleanJepa](https://github.com/HappyFox001/CleanJepa) v2 directory containing
`config.json` and `model.safetensors` in the same Python environment.

```sh
python convert/convert_to_gguf.py path/to/pretrained build/model.gguf --type f32
build/jepa-info build/model.gguf
```

## License and credits

jepa.cpp is an independent project inspired by [llama.cpp](https://github.com/ggml-org/llama.cpp).
The code is available under the [MIT License](LICENSE). Third-party libraries and weights
retain their own licenses. [Contributing](CONTRIBUTING.md)
