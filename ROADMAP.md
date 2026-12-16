# Road to 1.0

The current development version is 0.9.0. The table tracks capabilities and evidence.
Its milestones describe scope and do not imply that a tag has been published.

| Milestone | Implemented | Evidence and remaining work |
| --- | --- | --- |
| 0.1 | LeWM conversion, encoding, rollout and batch scoring | Compare trained Toy Square trajectories at histories one and three against CleanJepa. |
| 0.2 | I-JEPA patch mean and LeJEPA CLS | Checked Meta ViT-H/14 and a locally trained SIGReg encoder. |
| 0.3 | CEM, adaptive MPPI and receding-horizon control | CEM solved 28 of 32 Toy Square tasks. PushT solved zero of eight with exploratory training data. |
| 0.4 | Metal execution and reuse across overlapping windows | Checked Metal outputs on trained models. Short full-history CLS plans use one graph submission. |
| 0.5 | FP16, Q8_0 and Q4_0 weights | Published trajectory, ranking and control results. Q4_0 degraded control substantially. |
| 0.6 | V-JEPA and V-JEPA 2 fixed-clip encoders | Verified Meta ViT-L/16 weights at 16 and 64 frames on CPU and Metal. |
| 0.7 | V-JEPA 2-AC, Token WM and H-JEPA | Generated fixtures cover action-only prediction, factorized and joint attention and three hierarchy levels. |
| 0.8 | ARM and x86 CPU, CUDA, ROCm and Vulkan | CUDA and Vulkan use separate mixed precision acceptance. MLX and Core ML are comparison programs. |
| 0.9 | Python, Swift, Rust, CMake install and C ABI checks | Linux and macOS CI verify numerical fixtures, bindings and downstream linkage. |
| 1.0 | Stable public C interface, GGUF schema and release packages | Open. Review the gates below before tagging. |

## Release gates

- Validate the candidate revision with the full fixture suite and sanitizers. Link an
  external C program against the relocated installation. Check the three language bindings.
- Preserve ABI 1 and schema 1. Add functions for new queries. Changes to existing public
  layouts, signatures, tensor conventions or metadata semantics require explicit versioning.
- Publish the tested configurations, reference revisions, tolerances and limitations for
  every advertised model and device. Keep weights out of the source tree.
- Demonstrate a measured median at most 1.5 times an auditable theoretical lower bound
  for the declared inference workload. Record the model digest, precision and hardware.
  Keep unverified devices separate. The latest [measurements](docs/results.md) show a
  remaining performance gap.
- Verify distributable artifacts and checksums, then publish the release with its supported
  platforms, compatibility guarantees and known limitations.

See the [model contract](docs/models.md), [C API](include/jepa.h),
[planner interface](include/jepa-plan.h) and [benchmark protocol](docs/performance.md).
