# Roadmap

## First release — score a batch of actions

Target a CleanJepa `toy,lewm` world model with a ViT encoder, one projected CLS vector per frame,
an action-conditioned autoregressive predictor and a direct prediction head. Begin with FP32 on
CPU. Use the small Toy Square environment to test the complete computation before optimizing it.

### Data contract

The first API accepts contiguous, row-major FP32 buffers in model space. The caller supplies
already normalized pixels and actions. The converter records the input conventions and frame
stride. Tools accepting raw inputs must require the relevant normalization metadata.

| Operation | Inputs | Output |
| --- | --- | --- |
| Encode | Frames `[T, 3, height, width]` | States `[T, D]` |
| Roll out one sequence | States `[H, D]`, actions `[H-1+K, A]` | Trajectory `[H+K, D]` including history |
| Score candidates | States `[H, D]`, past actions `[H-1, A]`, candidates `[S, K, A]`, goal `[D]` | Costs `[S]` in input order |

Here H is the observed history length, K the forecast horizon, S the number of candidates,
D the latent width and A the action width. T counts independent images. For the first release,
H ranges from one to the model's context length. K and S must be positive.

Action `a[t]` takes state `z[t]` to `z[t+1]`. With three observed states, the first prediction
conditions on `(z0,a0), (z1,a1), (z2,u0)`, where only `u0` comes from a candidate. The next
prediction drops the oldest pair when the context is full and starts positional indices at zero
again. A candidate's cost is the sum of squared differences between its final state and the goal.

Keep the observed history immutable across candidates. Scoring needs only a rolling window and
one scalar per candidate. Full trajectories are useful for diagnostics. Both paths use the same
prediction code. Start with serial candidates and keep that implementation as a test oracle for
batching.

### Library design

| Location | Responsibility |
| --- | --- |
| `include/jepa.h` | C-compatible declarations, opaque model and context handles, sizes and status codes |
| `src/` | GGUF validation, resource lifetimes, execution and model-specific graph construction |
| `convert/` | Offline Python export from CleanJepa weights and resolved configuration |
| `tools/` | Small executables linked only through the public inference interface |
| `tests/` | C API smoke test, malformed files, numerical parity and rollout invariants |

Create each directory with its first working consumer. Keep a single CMake library target with
private ggml linkage and a pinned upstream revision. Apply compiler options per target. A parent
project embedding the library should be able to omit tools, tests and Python.

- A model owns immutable weights and validated dimensions. It outlives all contexts using it.
  Each context owns mutable execution buffers and handles one in-flight call. Separate contexts
  can share a model. Temporal history stays explicit in the inputs.
- A synchronous call borrows input and output buffers until return. Validate counts and checked
  size products before writing. Report errors to the caller. Keep exceptions, STL types, ggml
  pointers and allocation ownership inside the library.
- Use RAII for files, weights and backend resources. Keep graph construction specific to the
  supported architecture. Extract shared blocks only when a second graph needs them.
- Use the GGUF reader and writer provided by the ecosystem. Define versioned JEPA metadata and
  canonical tensor names once. Keep source checkpoint names in the converter. Reject unsupported
  variants, missing tensors, inconsistent dimensions and unknown schema versions explicitly.

## Delivery order

### 1. Load a real model

Export an FP32 `cleanjepa/v2` world model from `config.json` and `model.safetensors`. Record
the source revision, weight digest and resolved inference parameters. Build a minimal
`jepa-info` consumer that loads the exported file, reports dimensions and releases all resources.

**Exit test.** A C consumer links against the C++ library. CTest checks the expected tensor shapes
and rejects a truncated file, a missing weight and an unsupported architecture. Build on Linux
and macOS. Run memory and undefined-behavior sanitizers on a debug build.

### 2. Match the reference one operation at a time

Generate deterministic fixtures offline using CleanJepa in evaluation mode. Pin the reference
revision and store input and weight hashes with the expected outputs. Keep trained weights out of
Git. Run a small deterministic fixture in CI and a trained Toy Square checkpoint before release.

**Exit test.** Compare patch embeddings, projected CLS, action embeddings, one predicted state
and every step of an eight-step rollout. Cover H=1 and H=3 with distinct past actions. Check
finite values and elementwise absolute and relative tolerances fixed per precision. Report the
first divergent tensor and step.

### 3. Score candidates and demonstrate a decision

Add a scoring tool that consumes a model and a fixed input case. Encode history and goal once.
Compare each score to an independent PyTorch rollout using the same candidates.

**Exit test.** With final states `(1, 2)` and `(3, 5)` and goal `(1, 1)`, costs are `1` and
`20`. Permuting candidates permutes costs. Duplicates agree. A hand-picked case with a clear
winning margin selects the same action as PyTorch. Repeat calls with unrelated histories to
detect leaked state.

### 4. Measure before extending

Use a trained Toy Square checkpoint and fixed tasks to measure closed-loop success with CEM.
Hold the model, starting states, goals, sampling inputs and action budgets constant. Record
warm and cold timings separately, median and p95 decision latency, peak memory and success rate.
Include model digest, build revision, backend, hardware, thread count, S and K in each report.

Compare serial and batched prediction first. Then test Metal on Apple Silicon. Evaluate FP16 and
Q8 independently against FP32 using trajectory drift, candidate rankings and closed-loop success.
Add CUDA, video encoders or additional planners when there is a reproducible workload and a
reference test for each. Training, serving and language bindings stay outside the first release.
