# Road to 2.0

| Milestone | Acceptance criteria |
| --- | --- |
| 1.1 | Contributor guides, portable builds, independently testable CPU kernels, reproducible benchmarks and v1 regression checks. |
| 1.2 | Observable dispatch, reusable device storage and verified multi-step scoring on CUDA, HIP and Metal. Retain the portable ggml path. |
| 1.3 | Specialized normalization, attention, projection, MLP and scoring kernels. Check unsupported shapes and compare against independent references. |
| 1.4 | Device-specific tuning and bounds. Check mixed precision and quantization separately against trajectory and closed-loop results. |
| 2.0 | Persistent rollout, device-side CEM and MPPI, multi-model reuse, regression reports and tested release packages. Preserve the C ABI, bindings and schema. |

## Latency gates

The [frozen profile](bench/profiles/lewm-latency.json) specifies **targets** for
synchronous FP32 scoring on the 30-epoch Toy Square LeWM model. Compare to v1.0.0
(`4904593`) on the same hardware. Include input transfers, eight prediction steps
and returning all 64 costs. Exclude image encoding and the outer planner. Use the
[measurement protocol](docs/performance.md), verify all scores and the winner on
every call, disable TF32 and report median and p95 over 120 warmed calls.

| Hardware | Backend | Workers | Target median |
| --- | --- | ---: | ---: |
| RTX 4090 Laptop | CUDA | 1 | 0.35 ms |
| Z1 Extreme | ROCm | 1 | 2.70 ms |
| M3 Max | Metal | 1 | 1.50 ms |
| M3 Max | CPU | 4 | 2.70 ms |
| Zen 4 | CPU | 8 | 2.60 ms |

Evaluate the 1.5× lower-bound criterion independently for each algorithm and
device. Report missing evidence explicitly. Preserve raw measurements, verify
device selection and repeat with changing inputs to catch stale graph replays.

# Road to 1.0

This table records the 1.0 scope and the evidence for each milestone.

| Milestone | Implemented | Evidence and remaining work |
| --- | --- | --- |
| 0.1 | LeWM conversion, encoding, rollout and batch scoring | Compared trained Toy Square trajectories at histories one and three against CleanJepa. |
| 0.2 | I-JEPA patch mean and LeJEPA CLS | Checked Meta ViT-H/14 and a locally trained SIGReg encoder. |
| 0.3 | CEM, adaptive MPPI and receding-horizon control | CEM solved 28 of 32 Toy Square tasks. PushT solved zero of eight with exploratory training data. |
| 0.4 | Metal execution and reuse across overlapping windows | Checked Metal outputs on trained models. Short full-history CLS plans use one graph submission. |
| 0.5 | FP16, Q8_0 and Q4_0 weights | Published trajectory, ranking and control results. Q4_0 degraded control substantially. |
| 0.6 | V-JEPA and V-JEPA 2 fixed-clip encoders | Verified Meta ViT-L/16 weights at 16 and 64 frames on CPU and Metal. |
| 0.7 | V-JEPA 2-AC, Token WM and H-JEPA | Generated fixtures cover action-only prediction, factorized and joint attention and three hierarchy levels. |
| 0.8 | ARM and x86 CPU, CUDA, ROCm and Vulkan | CUDA and Vulkan use separate mixed precision acceptance. MLX and Core ML are comparison programs. |
| 0.9 | Python, Swift, Rust, CMake install and C ABI checks | Linux and macOS CI verify numerical fixtures, bindings and downstream linkage. |
| 1.0 | Stable public C interface, GGUF schema and release packages | ABI 1 and schema 1. Relocatable macOS and Linux archives with SHA-256 checksums. |

## Release gates

- Validate the candidate revision with the full fixture suite and sanitizers. Link an
  external C program against the relocated installation. Check the three language bindings.
- Preserve ABI 1 and schema 1. Add functions for new queries. Changes to existing public
  layouts, signatures, tensor conventions or metadata semantics require explicit versioning.
- Publish the tested configurations, reference revisions, tolerances and limitations for
  every advertised model and device. Keep weights out of the source tree.
- Demonstrate a measured median at most 1.5 times an auditable theoretical lower bound
  for the declared inference workload. Record the model digest, precision and hardware.
  Keep unverified devices separate. The [checked Zen 4 series](docs/results.md#checked-zen-4-series)
  meets the median threshold on one worker. Eight workers still miss it.
- Verify distributable artifacts and checksums, then publish the release with its supported
  platforms, compatibility guarantees and known limitations.

See the [model contract](docs/models.md), [C API](include/jepa.h),
[planner interface](include/jepa-plan.h) and [benchmark protocol](docs/performance.md).


## After 1.0

- Improve multi-worker scaling and establish device-specific bounds for accelerated backends.
- Validate Token WM, H-JEPA and V-JEPA 2-AC against trained checkpoints.
- Evaluate PushT control on broader demonstrations with multiple seeds.
