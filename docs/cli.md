# `jepa-cli`

Command-line interface (`tools/infer.cpp`) for running inference and planning through the public `include/jepa.h` and `include/jepa-plan.h` APIs.

## Usage

```text
jepa-cli encode  MODEL PIXELS OUT
jepa-cli rollout MODEL STATES ACTIONS OUT
jepa-cli score   MODEL STATES PAST CANDIDATES GOAL K OUT
jepa-cli plan    MODEL STATES PAST GOAL K OUT
jepa-cli --help
```

- `MODEL`: path to a `.gguf` model file.
- `K`: positive integer forecast horizon (`K >= 1`).
- `OUT`: output file path (created/truncated only after inference succeeds).

## Data Contract

All input and output tensor files are headerless, contiguous, row-major, **raw little-endian IEEE-754 `float32`** buffers in **normalized model space** (see `ROADMAP.md`). Callers supply already-normalized pixels and actions.

Let `img = image_size`, `D = dim`, `A = action_dim`, and `history` be read from the model config:

| Subcommand | Inputs | Output | Shape constraints |
| --- | --- | --- | --- |
| `encode` | `PIXELS` `[T, 3, img, img]` | `OUT` `[T, D]` | `T >= 1` (`floats % (3 * img * img) == 0`) |
| `rollout` | `STATES` `[H, D]`, `ACTIONS` `[H-1+K, A]` | `OUT` `[H+K, D]` | World model (`A > 0`), `1 <= H <= history`, `K >= 1` (`action_steps >= H`) |
| `score` | `STATES` `[H, D]`, `PAST` `[H-1, A]`, `CANDIDATES` `[S, K, A]`, `GOAL` `[D]`, `K` | `OUT` `[S]` | World model (`A > 0`), `1 <= H <= history`, `K >= 1`, `S >= 1` (`cand_floats % (K * A) == 0`) |
| `plan` | `STATES` `[H, D]`, `PAST` `[H-1, A]`, `GOAL` `[D]`, `K` | `OUT` `[K, A]` | World model (`A > 0`), `1 <= H <= history`, `K >= 1` |

For video, pass `[T, 3, frames, img, img]` with T independent clips. Check `frames` using `jepa-info`.

- **Empty past actions (`H = 1`)**: Pass `-` (or a 0-byte file) for `PAST` in `score` and `plan`. When `H > 1`, `PAST` must contain exactly `(H - 1) * A` floats.
- **`rollout` output**: Includes the `H` initial history states followed by `K` predicted states.
- **`score` output**: Final squared L2 distance to `GOAL` for each candidate in input order, or mean absolute error for V-JEPA 2-AC.
- **`plan` output**: Planned normalized action sequence `[K, A]` minimizing `jepa_score`.

## Environment Variables

Unset or empty environment variables use their defaults.

### Runtime (all subcommands)

| Variable | Type / Values | Default | Description |
| --- | --- | --- | --- |
| `JEPA_DEVICE` | ggml device name (e.g. `CPU`, `MTL0`, `CUDA0`) | `CPU` | Backend passed to `jepa_context_create`. |
| `JEPA_THREADS` | Positive integer (`>= 1`) | `min(hardware_concurrency, 64)` or `1` | Thread count for the CPU backend. |

### Planner (`plan` subcommand)

Overrides fields of `jepa_plan_default_params()`:

| Variable | Type / Values | Default | Description |
| --- | --- | --- | --- |
| `JEPA_PLAN_METHOD` | `cem` or `mppi` (lowercase or uppercase) | `cem` | Planning algorithm (`JEPA_PLAN_CEM` / `JEPA_PLAN_MPPI`). |
| `JEPA_PLAN_SAMPLES` | `uint32` (`>= 1`) | `128` | Candidate sequences per iteration (`S`). |
| `JEPA_PLAN_ITERATIONS` | `uint32` (`>= 1`) | `6` | Optimization iterations. |
| `JEPA_PLAN_ELITES` | `uint32` (`1 <= elites <= samples`) | `16` | Elite count (CEM only). |
| `JEPA_PLAN_INIT_STD` | `float` (`> 0`) | `1.0` | Initial sampling standard deviation. |
| `JEPA_PLAN_MIN_STD` | `float` (`0 <= min_std <= init_std`) | `0.01` | Standard deviation floor. |
| `JEPA_PLAN_MOMENTUM` | `float` (`0 <= momentum < 1`) | `0.1` | EMA smoothing factor for mean and std. |
| `JEPA_PLAN_TEMPERATURE` | `float` (`> 0`) | `0.1` | Boltzmann softmax temperature (MPPI only). |
| `JEPA_PLAN_ACTION_MIN` | `float` | `0.0` | Lower action clamp bound (both min/max `0` disables clamping; else `min < max`). |
| `JEPA_PLAN_ACTION_MAX` | `float` | `0.0` | Upper action clamp bound. |
| `JEPA_PLAN_SEED` | `uint64` (`>= 0`) | `0` | Deterministic PRNG seed. |

## Validation and Exit Codes

- Inputs are checked before context creation and inference: 4-byte alignment, non-empty required buffers, checked element products, model predictor presence, history bounds (`1 <= H <= history`), and exact tensor dimensions.
- On error, a message is printed to `stderr` and `OUT` is not written.
- On success, `stdout` is silent and the binary result is written to `OUT`.

| Exit code | Meaning |
| --- | --- |
| `0` | Success (or `--help` / `-h`). |
| `1` | Runtime, I/O, environment variable, shape/size, model, backend, or planner error. |
| `2` | CLI usage error (missing/unknown subcommand or wrong argument count). |

## Examples

```sh
# Encode normalized frames [T, 3, img, img] -> [T, D] on 4 CPU threads
JEPA_DEVICE=CPU JEPA_THREADS=4 \
  jepa-cli encode model.gguf pixels.f32 states.f32

# Roll out [H, D] with [H-1+K, A] actions -> [H+K, D]
jepa-cli rollout model.gguf states.f32 actions.f32 trajectory.f32

# Score candidates [S, K, A] with H=3 history and K=8 horizon -> [S]
jepa-cli score model.gguf states_h3.f32 past_2.f32 cands.f32 goal.f32 8 costs.f32

# Score with H=1 (no past actions)
jepa-cli score model.gguf state_h1.f32 - cands.f32 goal.f32 8 costs.f32

# Plan K=8 actions using CEM with custom sampling and seed
JEPA_PLAN_METHOD=cem JEPA_PLAN_SAMPLES=64 JEPA_PLAN_ELITES=8 JEPA_PLAN_SEED=42 \
  jepa-cli plan model.gguf states_h3.f32 past_2.f32 goal.f32 8 planned.f32

# Plan K=8 actions on Metal using MPPI and action clamping
JEPA_DEVICE=MTL0 JEPA_PLAN_METHOD=mppi JEPA_PLAN_TEMPERATURE=0.2 \
  JEPA_PLAN_ACTION_MIN=-1 JEPA_PLAN_ACTION_MAX=1 \
  jepa-cli plan model.gguf state_h1.f32 - goal.f32 8 planned.f32
```
