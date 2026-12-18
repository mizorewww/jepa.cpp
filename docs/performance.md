# Measuring a world model

The performance target is a measured latency at most **1.5 times a defensible lower bound**.
The ratio is specific to a model, precision, shape, device, memory boundary and execution mode.

## Derive the bound

For a fixed dense algorithm, multiplying matrices of shapes M × K and K × N requires
M × N × K multiply-accumulates. Count one fused multiply-add as two operations when the
hardware peak uses that convention. For each independent resource, divide its required work
by a documented upper bound on its throughput. Across resources that may overlap, take the
maximum. A simple instance is

```text
L = max(required FLOPs / peak FLOPs per second,
        compulsory bytes / peak bytes per second)
ratio = measured seconds / L
```

For one candidate batch with S sequences, T context steps, width D and action width A, the
two affine layers of the action encoder alone require 2 × S × T × (A × D + D²) operations
if evaluated densely for every input. Shared histories and reused action embeddings change that
count. Derive the count for the actual algorithm before using it. Sum bounds across stages
only when a dependency prevents overlap.

A cold load may require reading every weight from storage. A warm decision can reuse cached
weights. Charging full DRAM traffic for each step would overstate the warm lower bound.
Likewise a measured copy rate or the fastest observed run is an empirical baseline. Neither
establishes a hardware ceiling. Leave the ratio unverified when the ceiling is unknown.

## Reproduce a run

1. Identify the commit, weight digest, backend, device, build flags, threads and precision.
2. Fix the input seed, observed history, candidate count and horizon. Check predictions and
   cost rankings against the FP32 reference before timing.
3. Measure model loading, the first call and warmed decisions separately. Synchronize the
   device before stopping the clock. Include transfers required by the public API.
4. Report sample count, median, p95 and peak memory. Compare the median to the bound, flag
   ratios below one for investigation and keep the p95 visible.
5. Repeat with the same goals, action budgets and seeds in closed loop. Report task success
   separately from throughput.

## Reproduce the dense scoring count

`jepa-bench MODEL DEVICE THREADS S K RUNS` times the C scoring API with full history and
deterministic normalized inputs. It reports load time, first call, median and p95 in milliseconds.
The process peak resident set is reported in KiB on macOS and Linux, or zero when
unavailable. This includes model loading and excludes any separately allocated GPU memory
outside the process resident set.
The score includes the host-to-device transfers and cost reduction. It excludes image encoding,
candidate generation and the outer planning loop.

For a CLS world model, generate a reference file with exactly the benchmark inputs.
Both programs use MT19937 seeded with 2026 and the same mapping of the top 24 bits
to normalized FP32 inputs. The optional final argument to `jepa-bench` checks all
costs and the winning index after each call, outside the timed interval. A mismatch
fails the run. Use the same reference file on other hosts with the same weights.

```sh
python bench/score_reference.py build/sample/bundle 64 8 build/reference.bin
build/jepa-bench build/sample/model.gguf CPU 4 64 8 40 build/reference.bin
```

Let W count matrix elements evaluated on every frame. This includes the action encoder,
adaptive modulation, all QKV projections and all attention output and MLP projections except
in the final block. Let P count matrix elements in that last block's output projection,
its two MLP projections and the prediction head. Those projections process only the newest
frame. I is the sum of attention inner widths across layers. The default attention implementation
processes all H positions. With two FLOPs per multiply-add the work is

```text
F = S × K × (2 × H × W + 2 × P + 4 × H² × I)
L_compute_ms = F / (peak_GFLOP_per_second × 10⁶)
```

On CPU, pass `--cpu` to count the causal kernel. For H up to eight and head widths
divisible by 16 up to 128, replace H² by `H × (H + 1) / 2 − 1`. The first row copies
its single value without a dot product. Later rows evaluate only unmasked keys. The
QK dot products use FP64 accumulation. Using the FP32 ceiling for all products is
optimistic on processors where the FP64 ceiling is lower.

For full-history CLS scoring on Metal, horizons 2 through 16 with at most 128 total
predictor blocks use one graph submission. Each action is embedded and projected into
the adaptive modulation coefficients once. For A matrix elements in these projections,
subtract `2 × S × (H × K − (H + K − 1)) × A` from F. Pass `--metal` to apply this rule.
AVX-512 builds with one worker also reuse these projections for at least 16
candidates in multiples of eight. Use `--avx512-single` to combine this rule with
the causal CPU count. Use a single core's peak for that configuration.
For CUDA or HIP with an eight-step ggml graph, use the equivalent
`--resident` flag. Check the dispatch trace. Short histories and default trajectory
calls retain sliding-window execution. Mixing FP16, TF32 or packed products requires separate throughput ceilings.

The bound omits normalization, activation and memory costs, so the achievable latency can be
higher. This count applies only to the full-history dense FP32 algorithm. Recompute it when
reusing projections or changing the implementation.

Pass a documented peak for the active device and execution units, plus the measured median,
to `python bench/bound.py MODEL S K --peak-gflops PEAK --median-ms MEDIAN`. The script reads
matrix dimensions directly from the GGUF file. Keep the device specification with every report.

## Audit the AVX-512 activation cost separately

Use `--packed-gelu` only for an AVX-512 build with the fused piecewise degree-five kernel.
The first output line always preserves the dense bound. A second line reports the
extra work imposed by this particular implementation. Changing the polynomial,
fusion policy or ISA invalidates the second calculation.

For each eligible output element, `activate4` evaluates five vector multiply-adds in
Horner order. Each lane selects a half-unit interval or a zero coefficient column above six.
The polynomial itself executes for all lanes. That adds 10 operations per output
on the same floating-point units as the projections. The count excludes clipping,
transcendentals, normalization and other elementwise work. Use the original dense
bound to compare different activation implementations.

The [AVX-512 coordinate calculation](results.md#zen-4-gelu-coordinates)
uses the fact that adjacent FP32 values starting at 2²³ are one unit
apart. Let `u = min(2 * abs(x), 12)`. Adding 2²³ with round-down gives
`2²³ + floor(u)`. Its low four bits select the same coefficient as the
original integer conversion. Subtracting `2²³ - 0.5` gives the exact
interval center. Only the first addition uses an explicit rounding
direction. The five Horner FMAs and their order are unchanged.

For the trained model there are two predictor blocks and one GELU prediction head.
The respective numbers of rows per candidate at each step are three, one and one.
Each hidden width is 2,048. The extra count is

```text
64 × 8 × (3 + 1 + 1) × 2,048 × 5 × 2 = 52,428,800 FLOPs
```

The script checks the weight type, activation, widths, row counts and packing limits
before counting any of these terms. [Regression tests](https://github.com/mizorewww/jepa.cpp/blob/main/tests/bound.py)
calculate the work independently from the small reference architecture.

## Separate core cycles from wall time

For a single-worker Linux CPU run, enable the calling thread's pinned hardware
cycle counter. Use one physical core, keep any linked BLAS runtime single-threaded
and ensure that no other workers perform part of the score. For example, with CPU
4 available:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JEPA_BENCH_CYCLES=1 \
  taskset -c 4 build/jepa-bench build/trained/model.gguf CPU 1 64 8 50 build/reference.bin
```

The counter includes the two clock reads around scoring. It excludes kernel time,
hypervisor time and intervals when the thread is descheduled. If the event cannot
be opened or read, the requested measurement fails. The default benchmark runs
without a counter. For a processor with a peak of 32 FP32 FLOPs per core cycle,
divide the dense FLOPs by 32 and round up to get the cycle lower bound. Report
the median user cycles divided by this bound alongside the wall-time ratio.
Dynamic clock frequency, scheduling and system calls affect elapsed time. A good
cycle ratio alone cannot establish the wall-time target.

### Paired CPU measurements

Use two release builds with the same benchmark executable, compiler
flags and model. The runner checks the loaded library and records
eight short processes per build, followed by eight sustained processes
per build. Each phase uses the order AB BA BA AB followed by BA AB AB BA.
The short processes time 120 synchronous calls each and the sustained
processes time 1,920. The latter are diagnostic only. The paired
experiment has a different process count from the five-device gate.

```sh
python bench/cpu_pair.py m3-max-cpu model.gguf reference64.bin cpu-out \
    --name scratch --before 58be583 build-before --after 5ab3f21 build-after \
    --compiler 'Apple clang 21.0.0 (clang-2100.5.3.3)'
python bench/report.py cpu-out/m3-max-cpu-*.json
python bench/report.py --sustained cpu-out/sustained/*.json
```

For the [Metal causal mask comparison](results.md#metal-causal-mask) use
the same command with target `m3-max-metal`, `--name visible`,
`--before 90f4368 build-before` and `--after e6939b9 build-after`.
Use `m3-max-metal-*.json` for the short reports.

For the [fixed Metal attention comparison](results.md#fixed-metal-attention-pipelines)
use `m3-max-metal`, `--before 2675926 build-before` and
`--after 6a25d4a build-after`. Use `--name fusedcontrol` for unmodified
builds. For `--name splitfixed`, make diagnostic copies of both revisions,
replace `fuse_attention = !persistent;` with `fuse_attention = false;`
in `kernels/metal/score.mm` and rebuild both. Verify 118 indirect commands
and four queries per step for split, 102 and three for fused. The archived
short and sustained records include an additional top-level
`attention_selection` field (`forced-split` or `automatic` respectively).

For Zen 4 select `zen4-cpu`, supply the actual compiler version and
use `taskset -c 0-7` before the command if those logical CPUs occupy
eight different cores. The runner records the inherited CPU affinity.
Both platforms require a new output directory.

### Zen 4 power diagnostic

Run on the eight-core Z1 Extreme with Linux CPUs 0–7 on separate
cores, siblings 8–15, the AC0 supply and firmware platform profile
interfaces. Supply the short score archive from the **same build**.
The collector checks the executable, shared library, model and
reference SHA-256 digests before and after the run.

```sh
python bench/zen_power.py bench/results/zen4-cpu-74e0afe.json \
    build model.gguf reference64.bin > power.json
```

This launches a separate 7,680-call score process on CPUs 0–7.
The parent reads scaling_cur_freq in kHz for each logical CPU,
k10temp Tctl in °C and the amdgpu PPT power1_average in watts
after converting from microwatts. Each telemetry entry contains
elapsed milliseconds since launch, eight frequencies and temperature.
The corresponding `ppt_average_w` reading has the same array index.
The sampler sleeps 50 ms between reads. It records the power policy
at launch and checks it again at exit without changing it.

For the [window results](results.md#zen-4-power-and-clocks),
sum warm call durations in order to estimate the endpoints of
each 960-call window. Drop 100 ms at both edges for process startup,
warmup and sampling uncertainty. Take the median across eight CPU
readings per sample, then the median over the window. The power
sensor has its own averaging interval. Do not interpret it as
instantaneous CPU core power or use this run for the short gate.

### Linux CPU team cycles

For the [Zen 4 diagnostic](results.md#zen-4-worker-cycles), select one
logical CPU per physical core. The following command assumes that CPUs
0–7 are on different cores. Use the specialized eight-worker build and
the frozen model and reference.

```sh
taskset -c 0-7 python bench/latency.py zen4-cpu build model.gguf reference64.bin \
    --revision "$(git rev-parse --short HEAD)" --mode specialized --team-cycles > cycles.json
python bench/report.py cycles.json
```

To follow a clock transition within one instrumented process, collect all
7,680 scores with the same affinity. Run twice back to back to compare
the initial windows with another process under sustained load.

```sh
for run in first repeat; do
    taskset -c 0-7 python bench/latency.py zen4-cpu build model.gguf reference64.bin \
        --revision "$(git rev-parse --short HEAD)" --mode specialized --cycle-windows > "$run.json"
done
python bench/report.py --cycle-windows first.json repeat.json
```

Each 960-call window reports medians of per-call statistics. Mean and
maximum cycles are across eight workers. The rate divides total user
cycles by total event running time for each call. It includes user-mode
waiting and excludes kernel cycles, so it only approximates clock rate.
The uninstrumented `--continuous` audit rejects both counter archives.

The harness sets `JEPA_BENCH_TEAM_CYCLES=1` for the child process.
Leave that variable and `JEPA_BENCH_CYCLES` unset in the parent.
Neither the latency gate nor the initial process control accepts a
team cycle trace. Each row in `team_user_cycles` matches one warm
`samples_ms` value. The caller is first, then the remaining threads
in increasing Linux task ID order. Column order only applies within a
process. No task IDs are published.

On Linux each pinned counter read also returns the time in nanoseconds
that the event ran on the CPU. The matching `team_running_ns` matrix
uses the same worker order. Older traces contain only cycle counts.
For each call the report divides total user cycles by total event
running time and takes the median across calls. This ratio excludes
time off CPU from the denominator, but running time can include kernel
activity. It does not measure hardware clock frequency directly.

After warmup, the benchmark checks that the process has exactly the
requested number of tasks and opens one pinned user-cycle counter per
task. It reads the caller last before the clock starts and first after
the clock stops. It fails on counter errors, inactive workers or a change
in the final task list. This mode requires a fixed worker pool and access
to Linux user perf events. The counters include user-space scheduling
and synchronization inside the interval. They exclude time spent in
the kernel, blocked or descheduled. Reads can perturb subsequent calls,
so measure ordinary wall time in separate processes.

For each call, sum the counts for aggregate work and take the maximum
for the busiest worker. For equal shards on distinct Zen 4 physical cores,
compare those statistics against dense FLOPs divided by 32 and by
8 × 32 respectively. Take medians **after** aggregating each call.
The busiest worker can change from call to call. Neither ratio replaces
the synchronous wall-time gate.

To collect a paired comparison with worker counters, append
`--team-cycles` to the [paired CPU command](#paired-cpu-measurements)
on Zen 4. It first completes the ordinary short and sustained phases.
It then repeats the short process order with counters enabled. Each
instrumented process runs 120 calls with the same benchmark and library
as its ordinary counterpart. The two extra `zen4-cpu-cycles-*.json`
archives are diagnostics. Supply them separately to the budget tool.

### Worker cycle budget

Supply a hypothetical constant clock when reading a team counter archive.

```sh
python bench/report.py --worker-ghz 2.70 \
    bench/results/zen4-cpu-cycles-coordinate-4fee84b.json
```

For each device, revision and timed mode, pool the per-call maximum
worker cycles and take the median C. A fully scheduled worker at G GHz
has B = G × 10⁶ × T cycles in T milliseconds. The report prints the
minimum clock C / (10⁶ × T) for unchanged work, the budget B and the
optimistic saving max(0, C − B). Interruptions and time off CPU can
increase the required saving. This scenario uses a fixed clock supplied
by the caller and cannot certify the latency gate.

The [Zen 4 counter archive](results.md#zen-4-gelu-coordinates) gives
C = 7,323,923 and T = 2.60 ms, requiring at least 2.816893 GHz at that
cycle count. At 2.70 GHz the gap is 303,923 cycles (4.15%). At 2.346 GHz,
the final window median in a separate power run, the budget is 6,099,600
cycles. Even the [equal-shard dense estimate](results.md#zen-4-worker-cycles)
of 6,265,424 cycles exceeds that budget. Holding the same dense work and
peak throughput assumptions would require at least 2.410 GHz even with
perfect utilization. These scenarios combine independent traces.

## Score dispatch

Set `JEPA_TRACE_DISPATCH=1` before creating a context to log each new predictor
graph. `graph_steps=8` means a single submission contains eight successive
predictions. The final state is copied to the host for cost reduction.

`JEPA_SCORE_MODE=step` forces the one-step graph. `resident` requests a single
graph for full-history pooled scores with 2–16 predictions and at most 128
predictor layer executions. Unsupported requests fail. This diagnostic override
does not change trajectory generation. In the default `auto` mode, CUDA and ROCm
use the resident graph for FP32 pooled models with width 64, two predictor
layers, three history frames, 64 candidates and eight predictions. Other sizes
retain the step path on these devices. Set `NVIDIA_TF32_OVERRIDE=0` for strict
CUDA comparisons. Weight type alone does not determine arithmetic precision.

## Frozen latency profile

Use Python 3.11+ and a build from the indicated revision. The profile checks the
model and reference digests before running. The CLI permutes candidates once to
check graph replay, restores the original inputs and warms up three times.
`JEPA_BENCH_SAMPLES=1` prints individual observations after timing. For example,

```sh
python bench/latency.py m3-max-cpu build model.gguf reference64.bin \
    --revision "$(git rev-parse HEAD)" > cpu.json
```

Use a fresh build directory per source revision. On Linux and macOS the
current runner verifies that the shared library providing `jepa_score`
is the one in that directory. It checks executable and library digests
before and after timing, then audits the sample indices, launch parameters,
dispatch trace, median and p95. Rebuild the CLI if it predates the library
check. A matching path cannot detect a stale object inside an incremental
build. The earlier archives predate this runtime identity check.

Record the actual device model, driver and compiler with each result. The target
name and revision are supplied by the caller. Use `--mode step` for the one-step
control and `--require-target` to fail on a latency miss. This test checks a
latency budget independently of the theoretical bound.

## Experimental GPU scorer

Configure with `-DJEPA_GPU_SCORE=ON` and exactly one of `-DGGML_CUDA=ON` or
`-DGGML_HIP=ON`. The scorer requires graph capture with CUDA 12+
or ROCm. Select the scorer with `JEPA_SCORE_MODE=specialized`.
The product benchmark also links cuBLAS or hipBLAS.
Use `--mode specialized` with the profile runner. The default remains ggml.

The specialization accepts pooled FP32 GELU predictors with two layers, four
heads of width 64, a 64-wide state, two actions, 2048-wide MLPs and a
non-residual prediction head. It requires the complete three-frame history,
64 candidates and eight steps. It rejects other shapes before kernel launch.
It borrows the backend's contiguous device weights. The context owns an
independent stream, graph, activation workspace and pinned input/output buffers.
One graph replay runs all predictions and reduces distances on the device.
Only the initial inputs and final costs cross the host boundary per call.

#### GPU weight reuse

CUDA and ROCm contexts on the same device share one read-only upload
per loaded model. Loading the same file twice creates two independent
owners. The first specialized scorer packs three MLP weight pairs and,
on CUDA, two attention projections. It synchronizes the packing stream
before publishing the panels. Other scorers acquire a reference during
setup. Replay needs no cache lookup. Each context owns its own stream,
graph, transfers, activations, planner state and random sequence.

The last specialized scorer releases the panels after draining its
stream. A surviving ggml context can keep the upload alive. The next
specialized scorer then repacks. The last context releases the upload.

To reproduce the [paired measurements](results.md#gpu-weight-reuse),
use separate builds with the same benchmark executable. Run the context
comparison twice per device with distinct output files. Use the target
and compiler of each build for both commands.

```sh
python bench/context_pair.py 4090-laptop "$MODEL" "$REFERENCE" \
  --before 9354ef1 build-before --after 0b1afd0 build-after \
  --compiler 'GCC 16.2.1 + NVCC 13.5' > cuda-contexts.json
python bench/gpu_pair.py z1-extreme "$MODEL" "$REFERENCE" out \
  --name panels --before 9354ef1 build-before --after 0b1afd0 build-after \
  --compiler 'GCC 16.2.1 + HIP 7.17.0, AMD clang 24.0.0git' --sustained
```

#### GPU workspace lifetimes

The [workspace comparison](results.md#cuda-and-hip-workspace-reuse)
counts bytes requested for the scorer's device workspace. Before action fusion,
two 544 × 64 action arrays occupied the attention output and split
projection buffers. From `8479b72`, one grid broadcasts the initial
history and evaluates both affine layers with SiLU. The first activation
stays in block-local memory. Modulation consumes the second activation
from the split projection buffer before attention reuses it. Action
fusion alone did not shrink the allocations used by attention.

Use `test-gpu-projection --profile-actions` to compare the three-launch
control and the fused kernel in both orders. The GPU pair harness records
these [device events](results.md#gpu-action-fusion) separately from the
synchronous score when the dispatch trace reports `gpu action_grids=1`.

At `f08fbdc`, CUDA and HIP [stored mixed attention values inside
the split projection allocation](results.md#gpu-attention-output-storage).
Since `b612f3c`, CUDA keeps those values in block-local memory.
The full MLP needs 32 FP32 slices on CUDA and 16 on HIP. Each slice
holds 192 × 64 floats. Conditioning consumes the previous MLP result
before attention starts. The table shows half-open slice ranges for
the largest window, with 192 rows.

| Operation | CUDA reads | CUDA writes | HIP reads | HIP writes |
| --- | --- | --- | --- | --- |
| QKV | Fused | Fused | Conditioned input | [0, 12) |
| Attention | Conditioned input | Shared tile | [0, 12) | [12, 16) |
| Output projection | Shared tile | [0, 16) | [12, 16) | [0, 8) |
| Residual and normalization | [0, 16) | Conditioned input | [0, 8) | Conditioned input |
| MLP | Conditioned input | [0, 32) | Conditioned input | [0, 16) |

CUDA attention and output projection share one kernel with a block
barrier between the two operations. Separate kernels run in order on
the captured stream. The second block still consumes all three input
frames. Its 64-row HIP attention output starts at the same offset
and fits in the first third of the reserved region. The packed CUDA QKV weights remain shared
across calls. Each context owns its activation buffers.

The [earlier HIP layout](results.md#hip-conditioning-workspace) put
conditioned inputs inside a separate attention output allocation. Since
the MLP reads these inputs while writing every split, both backends now
keep 192 × 64 conditioned values outside the split allocation.

The input kernel broadcasts history and computes the two-channel action
projection, bias and SiLU. Each subsequent step replaces the oldest frame
while preparing the next attention input. The first MLP residual also
normalizes the next attention input. Each row owns a unique history slot.

During a conditioning launch, state, normalized output, projection
partials and history occupy separate arrays. The kernel declares these
four pointers `__restrict__` so the compiler can schedule loads across
stores to other arrays. State and history still update in place through
their respective pointers. The [paired measurements](results.md#gpu-conditioning)
keep the same reduction order and workspace size.

The standalone action, modulation and attention output projections use a 32 × 32 FP32 tile.
Each 64-thread block uses 16-byte loads and accumulates 16 outputs per
thread. Since `28f138e`, compact HIP QKV uses 64 × 64 tiles. A block
covers one frame across all 64 candidates. Each thread accumulates
an 8 × 8 patch in the original FP32 order. Each frame has four Q,
four K and four V blocks. Unused query blocks retire before loading
weights. From `bd34b3c`, compact HIP projections process 16 input
channels per stage. Two padded panels per operand occupy 16,896 bytes
of shared memory per block. A thread reads the next panel into registers
while the block computes the current panel. Its two four-channel
outputs are 32 columns apart. See the [paired timings](results.md#double-buffered-hip-qkv).
The separate expansion and
contraction kernels remain available as benchmark controls.

CUDA packs both QKV matrices once in 384 KiB per context. This replaces
the 576 KiB QKV intermediate and saves 16 launches per eight-step score.
Each block computes one attention head for four candidates.
Since `b8a150e` the first six warps copy the input as contiguous groups
of four FP32 channels into shared memory. Every projection warp reads
four candidate vectors per group and preserves channel order. See the
[layout comparison](results.md#cuda-attention-channel-vectors). Since `c196d26`,
512 threads in block one and 448 in block two project the frames
in parallel, each lane accumulating four
FP32 values in channel order. A warp then mixes each requested output row.
The shared input and QKV tiles occupy 12 KiB per block in total.
The [CUDA output projection](results.md#cuda-attention-output-fusion)
adds a transposed 64 × 68 FP32 weight panel and a 12 × 64 or 4 × 64
attention tile. The first 256 lanes each own one of four splits and
one output channel. Each split accumulates 16 consecutive channels
in the original order. The four heads write disjoint groups of four
splits, preserving the layout consumed by the attention residual.
The trace reports `cuda projected_attention=16` for this schedule.
The MLP still needs the whole split buffer, so total global workspace
is unchanged.

On both GPUs the first frame copies its causal value in block one.
Only the newest query survives in block two. Both blocks retain all
three K/V frames. See the [work count](#native-scorer-work-counts).

Both backends pack three pairs of MLP weight matrices once per context
into the 1.5 MiB previously used for intermediate activations. Each
block computes a 32 × 64 FP32 expansion tile, applies bias and GELU
and contracts the tile into FP32 sums. CUDA assigns a 4 × 4 patch to
each of 128 threads and stores one partial per tile. HIP assigns an
8 × 4 patch to each of 64 threads so each thread can reuse four
weights over eight rows. HIP accumulates two adjacent tiles before storing.
Since `fb44f73`, each lane reads four aligned weights directly from
the packed panel for each reduction channel. The inner loop unrolls
eight channels at a time.
The shared tile interleaves channels for four-row vector stores and
restores the original channel order on read.
This saves 24 kernel launches over the eight steps. The rolling history
update saves another seven on both backends.

| Backend | Projection load depth | MLP load depth | 256-channel splits | 2048-channel splits | Partial buffer |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA | 16 | 16 | 16 | 32 | 1.5 MiB |
| HIP | 8 for actions and modulation, 16 for attention output | 32 | 8 | 16 | 0.75 MiB |

Since `61bc682`, each HIP attention output block reads its 32 input
channels in two stages of 16. The first stage needs no barrier before
writing its shared arrays. A barrier after each load makes the tile visible
to the block, and another before the second load protects the first tile's
readers. The inner loop unrolls four channels at a time. The eight partial
sums keep their FP32 order and layout. See the [paired results](results.md#hip-attention-output-projection).

From `84e6300`, the [CUDA fused MLP](results.md#cuda-mlp-double-buffering)
alternates between two input and weight slots in shared memory. Each
16-wide product starts with a block barrier after its cooperative loads.
The same barrier completes reads of the previous slot before reuse.
Four depth steps per projection guarantee the last expansion and first
contraction use different weight slots. The first contraction barrier
also publishes the GELU outputs. Both paths keep the existing FP32 reduction order.

Starting with [CUDA MLP prefetch](results.md#cuda-mlp-weight-prefetch),
SM 80+ blocks issue the first 16 × 64 weight copy before loading
activations. Each lane waits for its two 16-byte transfers. The block
barrier then makes the entire tile readable. Lanes issue copies into
the opposite slot before computing the current product. The last
expansion step prefetches the first contraction panel across GELU.
The last contraction waits without issuing another copy. Earlier CUDA
targets retain synchronous copies.

Since [the CUDA shared tile change](results.md#cuda-mlp-shared-memory),
the two 16 × 36 input slots occupy the first 32 rows of the 64 × 36
GELU array. Each group of 16 lanes reads and writes the same four
candidate rows. After the last expansion barrier all remaining input
reads are local to that group. A warp barrier retires them before the
GELU stores reuse the slots. CUDA processes one panel per block. Two
16 × 64 weight slots and the GELU array require
`4 × (2 × 16 × 64 + 64 × 36) = 17,408` bytes per block.

The [HIP direct MLP](results.md#hip-direct-mlp-weights) stages only
activations. A 32 × 36 input tile and a 64 × 36 hidden tile use 13,824
bytes of shared memory per block. Each 64-channel expansion uses two
input stages. A block barrier publishes each stage, and another before
the second write protects readers of the first stage. One barrier
publishes all GELU values before contraction. The first input barrier
of the next panel retires the previous hidden reads before the next
GELU writes. No weight exchange or inter-block barrier is needed.
The trace records `hip_mlp_direct_depth=32` for the direct path.

The [grouped HIP grid](results.md#grouped-hip-mlp-blocks) gives
eight consecutive block indices to different weight partitions of
the same 32-row input tile. For a grid of width `w`, flatten each
group of eight split rows with `slot = x + (y % 8) * w`. The input tile
is `slot / 8` and the split is `8 * (y / 8) + slot % 8` using integer
division. This maps each group of `8 * w` blocks bijectively onto the
same output slices, including widths three and five. It changes neither
the workspace layout nor the summation order. The trace records
`hip_mlp_split_group=8`.

The next residual or history update sums partitions in a fixed order.
The largest partial buffer holds one 192 × 64 FP32 matrix per split.
See the [CUDA timing comparison](results.md#fused-cuda-attention) and
[paired CUDA and HIP measurements](results.md#shared-cuda-and-hip-mlp).

### Specialized CPU scorers

For the same specialized workload on macOS 15+ with a recent SDK, configure
`-DJEPA_APPLE_SCORE=ON` and use the CPU device. The number of workers must
divide 64. Each worker scores an independent group of candidates with
single-threaded Accelerate projections and its own scratch space. The scorer
transposes weights once at initialization. Both blocks project full QKV.
The [second block](results.md#final-row-attention-on-apple-cpu) computes
only the newest attention row and writes it directly to the output,
retaining all three keys and values. With `JEPA_TRACE_DISPATCH=1`,
`apple attention_pairs=8` identifies this schedule.
On Apple silicon, [NEON conditioning](results.md#neon-conditioning-on-apple-cpu)
keeps the eight FP32 reduction lanes in two vectors. Both normalization
stages reduce the lanes in scalar order before applying the reciprocal
standard deviation. Both output loops process the same four channels
across [four rows](results.md#interleaved-neon-conditioning) at a time.
NEON also adds the bias and applies GELU
in place. It keeps the portable FP32 polynomial of degree eight, its
evaluation order and three squarings. With four workers, the expansion
writes `[2048, rows]` directly and the reduction reads it as a transposed
operand. This [channel-major layout](results.md#apple-mlp-layout) lets
each worker broadcast one bias across 16, 20, 36 or 48 rows. Other worker
counts use `[rows, 2048]`. Other Apple CPUs use the portable activation loop.

**Shared causal history on Apple CPU**

From `4310037` each Apple silicon worker encodes the two past actions
once, followed by its contiguous eight-action plans. The two SiLU
stages and both modulation projections use this layout. A worker
with 16 candidates processes 130 rows instead of 160. Its two action
buffers and two modulation buffers together save 105 KiB, or 420 KiB
across four workers. The four-worker trace includes `apple action_rows=130`.

At four workers on Apple silicon, each worker owns 16 candidates. The
first two actions come from the same observation history. Causal attention
prevents future actions from affecting those earlier frames. At step zero
the first two rows are identical across candidates. At step one only the
first row remains shared. The scorer reuses their conditioned inputs in
both blocks and their output projection and MLP in the first block.
From `5ce226c`, both blocks project QKV directly from the compact input.
Each worker projects 2 + 16 = 18 rows at step zero and 1 + 32 = 33
at step one. The first block evaluates the middle query once at step
zero. Its first query always copies V. The final block still evaluates
only the newest query per candidate. Look for `apple qkv_rows=18,33`.

Earlier builds projected all 48 rows per worker in both steps and
compacted the first block's outputs after attention.
The residual path maps each compact row back to its original position.
It restores the common outputs before the next block. There is no shared
mutable storage between workers. From step two the usual layout applies.

With `JEPA_TRACE_DISPATCH=1`, look for `apple prefix_rows=18,33 padded=20,36`.
These [measurements](results.md#shared-history-on-apple-cpu) use the
same synchronous score as the earlier runs.

On Linux x86-64, build with `JEPA_AVX512=ON` and select the specialized CPU
scorer on a processor with AVX-512F and FMA. Use 1, 2, 4 or 8 workers. Each
owns a multiple of eight candidates, a private activation workspace and a
complete eight-step loop. All workers share read-only FP32 weights packed in
32-channel panels. Each worker reads two panels together so that each input
broadcast feeds four 16-lane FMAs. The first block uses groups of six rows.
The second block and prediction head use four. Each worker expands 64 MLP
channels, applies the same degree-five GELU polynomial and
contracts those channels before moving on. The contraction retains the full
2048-channel weight stride and adds its bias once. Attention reuses the same
scratch allocation for its 512 key and value channels. See the [paired and
continuous measurements](results.md#zen-4-panel-pairs).
Workers sleep between calls. The default ggml scorer still
works on processors without AVX-512. The parity test skips unsupported CPUs.

From `5975bbb`, neither CPU scorer allocates a separate QKV buffer.
Accelerate writes all 768 channels to the MLP workspace before the MLP
runs. AVX-512 originally wrote up to two 256-channel queries per candidate
to the action embedding workspace. The [paired CPU measurements](results.md#cpu-workspace-reuse)
cover four Apple workers and eight Zen 4 workers.

Starting at `83cc224`, each worker places the two-column action input
in the attention output buffer. Its first projection writes 64 channels
into the MLP buffer. The second writes back to the attention output
buffer. Both modulation products finish reading those values before the
first attention step. Only the active rows go through SiLU.

#### CPU projection storage

Since `5ab3f21`, the [native CPU workspace](results.md#cpu-projection-storage)
uses the beginning of the attention output array for conditioned
inputs. On Apple silicon the QKV product finishes before attention
writes any output. AVX-512 gathers query inputs into the unused KV
array and consumes them before computing KV.

For G candidates the conditioned rows occupy at most 3G × 64 floats.
AVX-512 queries start at G × 256 floats and consume at most 2G × 256
more. For candidate g and frame f (1 or 2), full attention reads row
G + 2g + f − 1 before writing row 3g + f, which cannot be later.
With a shared prefix, output row i reads its query at G + i − 1
for i > 0. Last-only attention reads G + g and writes g. All heads
finish reading their query before writing to overlapping addresses.

Once attention finishes, the projection writes to the former QKV
array. The residual consumes it before MLP expansion. MLP inputs and
outputs occupy two disjoint 3G × 64 regions of the idle attention
output array. The dispatch trace reports the sum of private FP32
array sizes across workers as `cpu_workspace_bytes`. This excludes
packed weights, alignment slack and allocator metadata.

Since [the CPU allocation change](results.md#aligned-cpu-activations),
one FP32 allocation per scorer backs all worker slices. The allocation
reserves 15 extra floats for the initial 64-byte alignment. Every slice
contains the attention output, expansion scratch, two modulation arrays,
history and residuals. Their lengths are multiples of 16 floats, so the
next slice starts on a 64-byte boundary too. The scorer owns the data
and the views for the lifetime of its context. No slice moves during
execution. The `activation_storage` test walks every region in order
for all supported worker counts and checks the reported payload.

### Metal scorer

On Apple Silicon enable `GGML_METAL` and `JEPA_METAL_SCORE` to test
`--mode specialized` on `m3-max-metal`. The scorer compiles the embedded
Metal source at runtime. It targets MTL0 on Apple GPU family 7 and newer
with 32-lane SIMD groups. Projections use FP32 SIMD-group matrix products.
Sixteen partial sums per output partition the 2048-wide reductions. The
entire score is encoded into one command buffer with shared host input and
output. Initial pipeline creation is included in first-call latency.

The specialized schedule also partitions each 256-wide attention output
projection along its reduction dimension. For 192 rows it uses four parts
of 64 elements. For 64 rows it uses eight parts of 32 elements. Each part
writes one FP32 matrix to the existing MLP partial buffer. The next residual
adds those matrices in index order before applying the bias and gate.
The [paired measurements](results.md#metal-output-projections) include
the cost of this reduction and the effect of the changed rounding order.

For `JEPA_SCORE_MODE=specialized`, the first score records the fixed
dispatches into a Metal indirect command buffer owned by that context.
The scorer updates the input buffer before each submission. It declares
the resources used indirectly and places a barrier between dependent
commands. The host still waits for completion and returns all 64 costs.
On macOS 15 and newer, `metal residency=queue` indicates that the
context's private command queue owns a [residency set](results.md#metal-queue-residency).
The context requests residency for the recorded list and its indirect
bindings until teardown. Earlier systems and set allocation failures use
`metal residency=encoder` and declare resources at each replay. Direct
encoding has no residency policy trace.

During device planning, the same recorded score runs between sampling
and distribution updates. Recording covers the score only.

The FP32 MLP stores expansion weights as [256, 64, 8] and contraction
weights as [2048, 64]. Each SIMD group reads an 8 × 8 expansion tile
from 64 adjacent floats. The specialized and persistent paths pack
these weights once per context. A pair with either matrix quantized
retains its original layout for the separate projection kernels.

History occupies three physical slots. At step t the logical frame f
maps to slot (t + f) modulo three. On steps 1–7 the newest frame reduces
the preceding prediction head's 16 partitions and replaces the retired
slot. The two older frames read different slots. The final head reduces
directly into the distance computation. This saves seven dispatches in
the [specialized score](results.md#metal-weight-layout-and-history)
and seven threadgroup barriers in the persistent loop.

The [compact Metal schedule](results.md#compact-metal-queries-and-fused-mlp)
keeps the first block's three queries. In block two only frame two needs a
query. A 16 × 14 grid covers 128 key/value tiles and 96 full QKV tiles.
Each group writes a 16 × 32 FP32 tile in the existing [3,64,768] buffer.
Attention reads only the newest query and all keys and values. The same
mapping applies to packed weights. For FP32 MLPs the specialized entry point
fixes 16 partitions and unrolls four expansion tiles per iteration.

Set `JEPA_TRACE_DISPATCH=1` to see `metal qkv_queries=4` and
`metal indirect_commands=118` for
FP32. A fully packed MLP schedule records 166 commands. If indirect
pipelines or recording buffers are unavailable, the scorer encodes the
same dispatches directly and reports zero. A failure during execution
propagates to the caller. See the [replay results](results.md#metal-command-replay)
for cold and warm timings.

Use `JEPA_SCORE_MODE=persistent` or `--mode persistent` to test a different
FP32 schedule on MTL0. After action encoding and modulation, one dispatch
runs the entire prediction loop and final squared distance. Eight threadgroups
each own eight consecutive candidates. The context owns disjoint device buffers
for time-major history, residuals, attention, activations and partial sums.
Each group reuses its slice after a device-memory barrier within the group.
FP32 weights share a read-only buffer with 8-byte aligned offsets. This path
keeps all 16 reduction partitions. It accepts the same fixed dimensions and
planning modes as the specialized Metal scorer and rejects packed weights.
From `5ae508a` each SIMD group projects 64 QKV channels or 16 output
channels for eight candidates. The first causal row copies V. Only the
middle and newest frames in block one and the newest frame in block two
need queries. The QKV tile counts are 32 and 28 per threadgroup. Each
tile writes its original position, so the attention reads use unchanged
strides. The trace reports `metal qkv_queries=3`. See the
[paired measurements](results.md#persistent-metal-tiles-and-causal-attention).

The specialized Metal scorer also accepts F16, Q8_0 and Q4_0 matrices. Projections decode packed
weights into an 8 × 8 threadgroup tile and accumulate in FP32. The two-input
action projection expands F16 weights once during setup. Other backends
still require FP32 for specialized execution. Run `ctest -R metal_packed_score`
in a shared parity build to compare the packed path against weights expanded
independently by Python GGUF. This isolates kernel error from quantization
loss. These configurations are excluded from the strict FP32 latency profile.

#### Metal private buffers

With `JEPA_TRACE_DISPATCH=1` the scorer reports the sum of requested
private Metal buffer lengths as `metal_workspace_bytes` in the latency
archive. Each context owns its scratch. The two disjoint [528, 64]
FP32 action arrays occupy the attention output and projection buffers
until the modulation products finish. Step zero reads history directly.
Later steps read the previous prediction before reusing its storage.

Serial encoding and recorded dispatch barriers order all uses. Split
attention consumes QKV before the projection writes its partial sums.
A packed MLP uses the attention output space after that projection.
Persistent threadgroups progress independently, so persistent QKV
keeps separate storage. See the [paired results](results.md#metal-private-workspace)
for measured sizes and the specialized p95 regression.

### CPU weight reuse

On Apple CPU and AVX-512 the first specialized score packs 14 predictor
matrices. Live contexts for the **same loaded model** share this read-only
copy across worker counts. Contexts retain private activation buffers and
execution state. Independently loaded models have independent packs, even
when the files have the same path. The model holds a weak reference and
serializes first use. The last scorer releases the packed matrix buffers.
The next score on an existing scorer needs no cache lookup or lock.

The packed payload in FP32 elements is
`2×64 + 64×64 + 2×(384×64 + 768×64 + 64×256 + 2×2048×64) + 2×2048×64`.
Each additional active scorer avoids 3,883,520 bytes of matrix data and
840 bytes of alignment padding. This calculation excludes allocator
overhead. `cpu workspace_bytes` continues to report private activations.
With `JEPA_TRACE_DISPATCH=1`, the first scorer reports `cpu panels=created`
and subsequent scorers report `cpu panels=shared`.

To reproduce the [CPU context comparison](results.md#cpu-weight-reuse),
use two shared builds with matching options. The harness rotates the
candidate order and checks all 64 costs and the winner. It times the
synchronous Python score call after context creation. Keep one scorer
alive while measuring the first call of 16 new contexts. Then warm a
separate context and measure 120 calls. Run each command twice for
independent repeats.

```sh
python bench/context_pair.py m3-max-cpu "$MODEL" "$REFERENCE" \
  --before 56abf1e build-before --after fad7768 build-after \
  --compiler "$(clang++ --version | head -1)" > apple-contexts.json
taskset -c 0-7 python bench/context_pair.py zen4-cpu "$MODEL" "$REFERENCE" \
  --before 56abf1e build-before --after fad7768 build-after \
  --compiler "GCC $(g++ -dumpfullversion)" > zen-contexts.json
```

With parity tests enabled, `ctest --test-dir build -R cpu_contexts`
exercises racing first calls on two different models, mixed worker
counts, replacement, and release after the last active context.

### Metal pipeline reuse

Active contexts on the same Metal device can share immutable compute
pipeline states across independently loaded models. Specialized and
persistent schedules use separate weak references. A mutex serializes
acquisition on first use of each context. Subsequent scores need no
cache lookup. The last scorer releases its ownership of the pipelines.
Weights, command queues, indirect commands and scratch buffers stay
private to each context. Persistent scoring skips five pipeline states
for stages already included in its rollout kernel.

To reproduce one process of the [startup comparison](results.md#sharing-metal-pipelines-across-models),
build a shared Metal scorer with timing instrumentation disabled and run

```sh
python bench/metal_contexts.py build "$MODEL" "$REFERENCE" \
  --mode specialized --revision "$(git rev-parse --short HEAD)"
```

Repeat with `--mode persistent`. The comparison uses the frozen model
and reference. Its dispatch trace goes to stderr. With parity tests
enabled, `ctest --test-dir build -R metal_contexts --output-on-failure`
also checks concurrent first use with two different sets of weights,
isolation after teardown and creation after the last owner exits.

### Metal command timing

For a diagnostic build on Apple silicon, use a separate build directory.
Set `MODEL` and `REFERENCE` to the frozen FP32 model and reference paths.

```sh
cmake -S . -B build/timing -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
  -DJEPA_METAL_SCORE=ON -DJEPA_METAL_TIMING=ON -DJEPA_TOOLS=ON
cmake --build build/timing --parallel
for mode in specialized persistent; do
  python bench/latency.py m3-max-metal build/timing "$MODEL" "$REFERENCE" \
    --revision "$(git rev-parse --short HEAD)" --mode "$mode" > "build/timing/$mode.json"
done
python bench/report.py build/timing/specialized.json build/timing/persistent.json
```

With dispatch tracing enabled by the harness, the context retains up to
256 synchronous calls and prints the trace at teardown. Each entry in
`metal_timing_ms` holds input preparation and encoding, commit through
completion, and the Metal command buffer GPU interval, in milliseconds.
The last interval overlaps the second. The first five entries precede
the 120 measured samples. Starting at `90771d8`, two more columns
measure the time from just before commit to GPU start, and from GPU
end to the return from the completion wait. They use Metal host
timestamps and `CLOCK_UPTIME_RAW`. The harness rejects missing or
reordered entries, negative intervals and inconsistent duration sums.
The split assumes aligned clocks. A constant clock offset may move
time between the two intervals without changing their sum. Treat these
as estimates on the tested host. Older archives report dashes for
these columns. [Timed runs](results.md#metal-command-timings)
are excluded from the five-device challenge. Leave `JEPA_METAL_TIMING`
off for normal benchmarking.

### Metal planning

With the specialized MTL0 scorer, set `JEPA_PLAN_MODE=resident` before creating
a context to run CEM or adaptive MPPI in one command buffer. Use 64 candidates,
eight steps and 1–32 iterations. Each iteration generates candidates, scores them
and updates the distribution on the device. Only the final normalized actions
are returned. The default `host` planner works independently of this option.

Device sampling uses a counter-based hash and Box–Muller transform. It is
repeatable on the same configuration but draws a different sequence from the
host planner. The update uses FP32 with sample variance for CEM and a
concentration correction for MPPI. Run `ctest --test-dir build -R metal_planning`
with parity and shared libraries enabled to check it against NumPy using the
same samples and public scorer. Assess control quality separately.

For a matched-sampling control, use `JEPA_PLAN_MODE=replay` with the same
specialized Metal scorer. This mode draws the host planner's standard normals
once per decision, converts them to FP32 and supplies all iterations in one
shared buffer. The device clamps the candidates, scores them and updates
the distribution. Unlike `resident`, this timing includes host random generation.
The host and replay modes may still differ due to floating-point reduction order.

### CUDA and HIP planning

The opt-in scorer also implements `resident` and `replay` for CUDA and HIP
with the same dimensions, sampling rule and iteration limits. The stream
orders candidate generation, captured score graph replay and a single
64-thread distribution update per iteration. The final 16 action coordinates
are copied back once. Replay uploads all host Gaussian draws before the loop.
Resident mode generates them from the seed on device.

Run `ctest --test-dir build -R gpu_planning --output-on-failure` in a shared
GPU parity build. Keep `JEPA_PLAN_MODE=host` as the default. See the
[GPU results](results.md#cuda-rocm-and-eight-worker-zen-4-verification) for
device planning parity on trained LeWM weights. The test compares action
coordinates. Closed-loop control is a separate evaluation.

## Native scorer work counts

Use `bench/bound.py MODEL 64 8 --specialized apple-last` for the
four-worker Apple silicon path from `45029b9`, `--specialized apple-qkv`
from `5ce226c`, `--specialized apple-actions`
for the path from `4310037` and `--specialized apple-prefix`
for the earlier path from `b2ffec8`. Use `--specialized apple`
for Accelerate with final-row attention but no prefix reuse from `6d73e1e`, `--specialized cpu` for historical Accelerate scores,
`--specialized avx512-kv` for eight AVX-512 workers with shared attention,
`--specialized avx512-exact` for the preceding path without row padding,
`--specialized avx512-exact-mlp` for five-row panels with padded projections,
`--specialized avx512-prefix` for the padded version from `e620b4a`,
`--specialized avx512` for the earlier compact AVX-512 scorer or `--specialized gpu`
for CUDA and HIP before `e323592` and older full-QKV Metal scores.
Use `--specialized gpu-prefix` for HIP from `e323592` until `95b8716` and CUDA at `e323592`.
Use `--specialized cuda-compact` for CUDA from `c196d26` and
`--specialized hip-compact` for HIP from `95b8716`. From `3647a67` use
`--specialized gpu-actions` for CUDA and HIP archives without a pair count.
For runs with `gpu attention_pairs=8`, use `--specialized gpu-causal`.
To reproduce the
[16-row HIP experiment](results.md#hip-prefix-tile-size) at `bd84800`,
select `--specialized hip-prefix16`. Only the executed padding changes.
Use `--specialized metal`
for four-query Metal scores before MLP sharing (specialized from `5486c2d`, persistent at
`13f5093`). Use `--specialized metal-fused` for recorded FP32 Metal with
`metal fused_attention=16` from `2bc3961`. Use `--specialized metal-prefix`
for the four-query schedule from `7531558`. Use `--specialized metal-persistent` for persistent scores
from `5ae508a`. When the trace includes `metal action_rows=514 padded=528`,
use `metal-actions` for fused attention, `metal-split-actions` for separate
QKV and attention, or `metal-persistent-actions` for persistent scores.
When `metal attention_pairs=8` is also present, use `metal-causal`,
`metal-split-causal` or `metal-persistent-causal` respectively.
Supply the
`--peak-gflops` and `--median-ms` arguments above. Before sharing, each candidate needs ten
action projections and eight predictor evaluations. Let Q count query-key
pairs across both layers per evaluation. The first block produces three
frames and the second one. The full projection schedule uses QKV on all three frames.

```text
A = 10 × (2 × 64 + 64² + 2 × 64 × 384)
P = 6 × 64 × 768 + 4 × 256 × 64 + 5 × 2 × 64 × 2048
F = 2 × 64 × (A + 8 × (P + 2 × Q × 256))
```

Earlier Accelerate builds copied the first causal row and computed five
pairs per block, giving Q = 10 and F = 1,784,840,192. From `6d73e1e`
the second block evaluates only the three pairs needed by the last row.
Q = 5 + 3 and F = 1,783,791,616. Both counts include all QKV projections.

The four-worker prefix schedule saves 15 copies of three rows per
worker. Each row costs 2 × (256 × 64 + 2 × 64 × 2048) FLOPs for the
first block's output projection and MLP. Deducting 180 rows gives
1,683,521,536 useful FLOPs. The 18 and 33 logical rows round up to
20 and 36 for NEON. These extra 20 rows across four workers add
11,141,120 FLOPs, bringing the executed dense count to 1,694,662,656.
Only useful rows enter the bound.

For the [shared action schedule](results.md#shared-action-encoding-on-apple-cpu),
four workers project 520 action rows. Subtract
120 × 2 × (2 × 64 + 64² + 2 × 64 × 384) = 12,810,240 FLOPs.
This gives 1,670,711,296 useful FLOPs and 1,681,852,416 executed
dense FLOPs. The earlier unshared schedule remains the default
for archived measurements without the action trace.

[Sharing QKV](results.md#shared-qkv-on-apple-cpu) removes 180 rows in
each of two projections, saving 180 × 2 × 2 × 64 × 768 = 35,389,440 FLOPs.
The 60 duplicate middle queries each save two pairs, another
60 × 2 × 4 × 256 = 122,880 FLOPs. This leaves 1,635,198,976 useful
and 1,646,340,096 executed dense FLOPs including projection and MLP padding.

From `45029b9` the final block projects only the newest query on
the six dense steps. Each worker still projects K and V on every input.
The trace `apple last_queries=18,33,16x6` records query rows per worker.
Subtract 6 × 64 × 2 × 2 × 64 × 256 = 25,165,824 FLOPs for the two
skipped queries per candidate. The [final query schedule](results.md#final-queries-on-apple-cpu)
uses 1,610,033,152 useful and 1,621,174,272 executed dense FLOPs.

The native GPU computes nine
pairs in the first block and three in the second, giving Q = 12 and
F = 1,785,888,768 for full QKV.

At `e323592`, CUDA and HIP kept full QKV but shared the first block's MLP results for
two history frames at step zero and one at step one. The state and
conditioning remain per candidate. This saves 3 × 63 copies of two
64 × 2048 projections, leaving 1,686,798,336 useful FLOPs. The trace
`gpu mlp_rows=66,129 padded=96,160` identifies this schedule. Each
step uses one 32-row tile for its shared frames. The 61 padding rows
add 31,981,568 FLOPs for 1,718,779,904 executed dense FLOPs. Exclude
the padding from the lower bound.

Compact CUDA and HIP keep the same shared MLP schedule. The first block copies
the first value and computes the two remaining queries. The second block
projects only the final query. Both retain all keys and values. With
`cuda qkv_queries=3` or `hip qkv_queries=3` and no pair count, Q = 6 + 3
because the middle row still evaluates one masked key. Subtract 64 × 8 × (3 × 2 × 64 × 256 + 3 × 4 × 256)
from 1,686,798,336 to get 1,634,893,824 useful FLOPs.

From `3647a67`, `gpu action_rows=514 padded=544` means the two past
actions occupy one 32-row tile shared by all candidates. Each past
action fills 16 rows. The following 512 rows keep all eight actions for
every candidate. The action encoder and both modulation projections
cost 2 × (2 × 64 + 64 × 64 + 2 × 64 × 384) = 106,752 FLOPs per row.
Subtract 126 redundant rows from the compact count for **1,621,443,072
useful FLOPs**. The 30 extra action rows and 61 extra MLP rows bring
the scheduled total to 1,656,627,200 FLOPs. Only useful work enters
the bound. The two action and two modulation buffers shrink by
96 × 2 × (64 + 384) × 4 bytes, or 336 KiB per scorer.

On CUDA and HIP, `gpu attention_pairs=8` means the middle query reads
only the first two keys and values. This prevents a masked future value
from entering the weighted sum through a zero multiplied by NaN.
The first block evaluates 2 + 3 pairs and the last block evaluates 3.
Each omitted pair saves one dot product and one weighted sum across four
64-channel heads. Subtract 64 × 8 × 4 × 256 = 524,288 FLOPs from the
previous action-sharing schedule for **1,620,918,784 useful FLOPs** and
1,656,102,912 scheduled FLOPs including padding. The FP32 order of
the visible terms is unchanged. Older nine-pair records retain their
original count. The [causal test](results.md#gpu-causal-mask) checks both backends.

Four-query Metal still evaluates those 12 pairs. Dropping two Q rows per
candidate per step saves 2 × 64 × 8 × 2 × 64 × 256 = 33,554,432 FLOPs.
Replace `6 × 64 × 768` in P by `(6 × 2 + 4) × 64 × 256` for
F = 1,752,334,336. The trace records the number of Q rows per candidate
per step. Keep full and compact schedules separate for `compute_gap.py`.

From `7531558`, the specialized FP32 Metal scorer keeps the four-query
schedule and shares the first block's MLP for the two common history
frames at step zero and one remaining frame at step one. The first
candidate action already differs at frame two of step zero. The first
two steps need 66 and 129 distinct rows. Deduct
3 × 63 × 2 × (2 × 64 × 2048) = 99,090,432 FLOPs from the four-query
count. This gives 1,653,243,904 useful FLOPs. Each shared frame occupies
one eight-row tile, so 80 and 136 rows execute. The 21 extra rows
add 11,010,048 FLOPs to the executed count only. Packed MLPs and
persistent rollouts retain their own schedules.

Persistent Metal at `5ae508a` projects three Q rows and six K/V pairs.
The first causal row copies V and each remaining query evaluates all three
keys, including the masked future key for the middle frame. Replace
`6 × 64 × 768` in P by `(6 × 2 + 3) × 64 × 256` and use Q = 6 + 3.
This gives F = 1,733,984,256.

Fused Metal at `2bc3961` uses the same three queries and nine pairs as
persistent Metal and shares the first block's MLP across common frames.
Subtract 99,090,432 from 1,733,984,256 for **1,634,893,824 useful FLOPs**.
The 21 padding rows bring the executed dense count to 1,645,903,872.
The 16 fused attention dispatches replace 16 QKV products and 16 attention
dispatches. The command count drops from 118 to 102. Direct encoding has
no command list and uses the same arithmetic when fusion is enabled.

From `b7cf673`, Metal uses one 16-row tile for the two past actions,
followed by 512 planned rows. The action encoder and both modulation
projections cost 106,752 FLOPs per row. Sharing removes 126 duplicate
rows from useful work and 112 rows from execution. Fused Metal therefore
needs **1,621,443,072 useful FLOPs**. The 14 redundant action rows and
21 MLP padding rows add 12,504,576 FLOPs for **1,633,947,648 executed**.
The persistent path shares the same action tile but keeps all MLP rows.

From `e6939b9` Metal attention uses 5 + 3 pairs. The fused and persistent
paths save one pair per candidate per step. The separate projection path
still projects four queries, but copies the first value and omits the
future key and value for the middle query, saving four pairs. Useful
dense counts are **1,620,918,784** for fused, **1,637,696,000** for split
and **1,720,009,216** for persistent scoring. Padding is unchanged.

From `97d7d8c` the AVX-512 scorer projects K and V for all six frame rows
but only three Q rows. The first frame always copies V. Only the newest
query affects the last block's result. Replace `6 × 64 × 768` in P by
`(6 × 2 + 3) × 64 × 256` and use Q = 5 + 3. This gives
F = 1,733,459,968. Older AVX-512 results use the Accelerate count.
These are conditional dense schedules. A defensible ceiling
for the active execution units is still necessary to convert work into a
latency bound. In particular, a CPU scalar peak alone cannot bound a run
that also uses matrix accelerators.

### Eight-worker AVX-512 prefix reuse

At `e620b4a` each worker has eight candidates. It encodes two past
actions once and 64 planned actions. It packs the first block's
shared history rows before the output projection and MLP at steps
zero and one. The trace reports these per-worker row counts.

| Stage | Useful rows | Executed rows |
| --- | ---: | ---: |
| Action encoding and modulation | 66 | 72 |
| Output projection, steps 0 and 1 | 10 and 17 | 16 and 24 |
| MLP, steps 0 and 1 | 10 and 17 | 12 and 18 |

Both MLP projections use six-row panels independently of the eight-row
attention output projection. This saves 8 × 7 × 3 copies of the
557,056-FLOP projection and MLP pair and 8 × 7 × 2 copies of a
106,752-FLOP action row. Starting from 1,733,459,968, this leaves
**1,627,918,336 useful FLOPs**. Padding adds 21,114,880 for
1,649,033,216 scheduled dense FLOPs. At the conditional 1,314.56
GFLOP/s ceiling the 1.5× threshold is 1.857563 ms.

The `avx512-exact-mlp` schedule uses two five-row panels at step zero
and panels of 6, 6 and 5 rows at step one. It retains the same action
and attention projection padding. The MLP skips 8 × (2 + 1) rows
of two 64 × 2,048 products at two FLOPs per multiply-add. That removes
12,582,912 scheduled FLOPs, leaving 8,531,968 padding FLOPs and
1,636,450,304 scheduled dense FLOPs. Useful work and its bound stay
unchanged. The dispatch trace includes `mlp=10,17`.

The `avx512-exact` schedule also removes the remaining 8,531,968
padding FLOPs. Six 11-row tiles cover the action table and a 10-row
tile covers the first output projection. The second uses an eight-row
tile and a nine-row tile. The trace reports
`projection=10,17 mlp=10,17 actions=66,66`. Both the scheduled and
useful counts are 1,627,918,336 dense FLOPs. This count excludes
normalization, nonlinearities and memory traffic.

For `avx512-kv` from `883c6c0`, each worker holds eight candidates.
Both blocks now project K/V on 10 and 17 rows in the first two steps,
down from 24 and 24. The first block projects 9 and 16 queries. The
second always projects eight newest queries. The trace adds
`avx512 kv_rows=10,17 first_queries=9,16`. The first frame simply
copies V. The remaining queries can share storage with their own outputs.

There are 56 duplicate copies of the history across the eight groups.
Each copy saves K and V for three rows in two blocks, plus one middle
query in the first block. That removes 56 × 13 × 2 × 64 × 256 FLOPs.
Omitting two causal pairs per middle query saves 56 × 2 × 4 × 256 more.
The total saving is 23,969,792 FLOPs, leaving 1,603,948,544 useful and
executed dense FLOPs.

Use these counts only for the eight-worker trace. Other supported worker
counts share past actions but retain full per-candidate projection
and MLP rows.

## Check CUDA clients

For CUDA measurements on a shared machine, append `--cuda-clients` to
the collection command in either protocol below. With no names this
requires an empty NVIDIA compute client list. To allow one desktop
compositor, for example, append `--cuda-clients /usr/bin/kwin_wayland`
if that exact name appears in the following output.

```sh
nvidia-smi --query-compute-apps=process_name --format=csv,noheader,nounits
```

Each name allows one instance. The collector checks before collection
and after each score process, product probe and kernel profile, outside
the timed calls. An unexpected client or failed query stops collection
before the output directory is created. The check leaves other processes
running and keeps process names out of the archive.

These snapshots can miss short jobs between checks. An idle compute
context can also trigger rejection. Omitting the option preserves the
original protocol and spacing between processes. Use the same option
for both builds in a comparison.

## Reproduce the five-device challenge

Use `bench/challenge.py` from `b612f3c` or later with the builds of the
scoring revision you want to measure. Use shared Release libraries,
enable product tools, and export the frozen checkpoint and 64-cost
reference paths as `MODEL` and `REFERENCE`. The revision argument labels
the binaries. Build from that commit before collecting. The harness
checks the loaded library and records its digest, but cannot infer a
source commit from a binary. Supply the actual compiler descriptions.

Run the three Linux commands sequentially in their corresponding SDK
environments. On the Z1 Extreme host, CPUs 0–7 select one logical CPU
on each of eight physical cores. Run the Apple command on the M3 Max
with both Apple CPU and Metal enabled in the same build. The Linux
GPU runs inherited CPUs 0–15. Use the actual permitted compositor
for the [CUDA client check](#check-cuda-clients).

```sh
rev=b612f3c
out="results/$rev"
taskset -c 0-7 python bench/challenge.py "$out" "$rev" cpu build-cpu "$MODEL" "$REFERENCE" --compiler "$CPU_CC"
python bench/challenge.py "$out" "$rev" cuda build-cuda "$MODEL" "$REFERENCE" --compiler "$CUDA_CC" --cuda-clients /usr/bin/kwin_wayland
python bench/challenge.py "$out" "$rev" hip build-hip "$MODEL" "$REFERENCE" --compiler "$HIP_CC"
python bench/challenge.py "$out" "$rev" apple build-apple "$MODEL" "$REFERENCE" --compiler "$APPLE_CC"
```

Each collector writes a new backend directory. Combine the four
directories under one root without renaming files. To audit the
[published run](results.md#five-device-challenge-at-b612f3c), use

```sh
out=bench/results/challenge/b612f3c
python bench/challenge.py "$out" b612f3c check
python bench/challenge.py "$out" b612f3c check --require-latency
python bench/challenge.py "$out" b612f3c check --require-compute-screen
```

The first command verifies consistency and reports measured misses.
The second also requires four passing warm process medians and one
passing continuous median per target. It exits with an error for Zen 4
in this archive. Initial results, p95 and individual windows are separate
diagnostics. The third command independently checks the same five medians per
target against the [compute screening limits](results.md#five-device-challenge-at-b612f3c).
Combine both flags to report both sets of misses in one invocation.
Comparisons use unrounded limits and allow equality. All five targets
miss the compute screen in this archive.

For CUDA, HIP, Metal and Apple CPU the fastest matching product probe
in this archive supplies a lower bound on throughput. The displayed
continuous ratio is therefore a **lower bound** on the actual ratio.
Zen 4 uses the [conditional eight-core peak](results.md#a-conditional-ceiling-for-zen-4)
of 1,314.56 GFLOP/s. A result inside either limit remains
`unconfirmed`. A zero exit status for this screen alone cannot certify
1.5× or authorize a release. Missing compact schedule fields invalidate
the challenge archive even if all processes omit the same fields.

Each device runs one initial 120-call process. Zen 4 then runs three
additional 120-call warmup processes. Each GPU runs its default product
probe. The Apple probe measures both CPU and Metal before each target.
Four fresh 120-call processes follow, then one 7,680-call process without
an intervening cooldown. Each process records setup and first-call
timing separately and discards three warmup calls before measuring.
CUDA and HIP complete the packed, tiled and wide probes, then repeat
all four product modes. Running the continuous phase after these short
scores changes the starting conditions relative to an isolated long run.

## Audit recorded timings

Run `python tests/latency_reports.py` to check the committed FP32 archives for
all five devices. The kernel workflow also runs this audit. To print a Markdown
comparison from individual runner outputs or grouped archives use

```sh
python bench/report.py bench/results/m3-max-metal-*.json
python bench/report.py --require-target bench/results/m3-max-metal-a7f1868.json
```

The report checks the frozen digests, sample count, dispatch trace, winner and
latency verdict. It recomputes the median and nearest-rank p95 from each series.
The optional gate fails if any included series misses its target, including
controls. These are consistency checks on recorded evidence. Device execution
and numerical reference comparisons occur in the benchmark itself.

## Continuous scoring

Use `--continuous` on any of the five challenge devices to look for
slowdowns within a single specialized process. Keep the frozen model and
reference, use a Release build without instrumentation and hold device
settings fixed. On Zen 4 record the affinity and use one thread per
physical core. For example, on a machine where CPUs 0–7 map to eight cores,

```sh
taskset -c 0-7 python bench/latency.py zen4-cpu build model.gguf reference64.bin \
    --revision "$(git rev-parse --short=7 HEAD)" --mode specialized --continuous > long.json
python bench/report.py --continuous long.json
```

The runner records the first call separately, warms up three times, then
collects 7,680 synchronous scores without restarting. The report checks
the workload, execution trace, 64-cost comparison summary and sample
statistics. It prints the whole-process median and nearest-rank p95,
followed by eight chronological medians of 960 calls each. Retain the
whole process even if later windows slow down. A window boundary has
no synchronization effect beyond that of the individual calls.

These measurements are separate from both the 120-call challenge
and paired 1,920-call diagnostics. The CLI rejects combinations with
`--challenge`, `--require-target` or `--sustained`. Record power and
clocks separately before drawing conclusions about a slowdown's cause.

## Align CUDA clocks with scores

On a single NVIDIA GPU under Linux, build the shared library and
`jepa-bench` in Release mode. Run the diagnostic from a checkout with
the timeline option. For example, with one permitted compositor, run

```sh
python bench/cuda_clocks.py build-cuda model.gguf reference64.bin \
    --revision 5791053 --compiler 'GCC 16.2.1 + NVCC 13.5.79' \
    --cuda-clients /usr/bin/kwin_wayland > clocks.json
```

Supply the actual runtime revision and compiler. With no allowed clients
omit the final option. The runner checks clients before and after each
process and requires a single GPU. These checks cannot rule out transient
activity. The separate Python process queries NVML for SM and memory
clocks, sleeping 5 ms between queries. Each reading contains the query
start and end in monotonic nanoseconds followed by the two clocks in MHz.

`latency.py --sustained --timeline` retains the existing start timestamp
of each of 1,920 synchronous calls. The benchmark stores it after the
timed interval and prints the array after the loop. The runner assumes
Linux libstdc++ steady time and Python monotonic time share the same
epoch. Each 240-call window includes only queries wholly inside its
first start and final completion, with at least three queries required.
The window medians describe host-observed telemetry. Drivers can return
cached values, and polling can perturb frequency and timing. These
diagnostics are excluded from challenge and paired latency results.

## Pair two Linux GPU builds

The optional [CUDA client check](#check-cuda-clients) also applies to
sustained pairs. Add `--isolated` to collect eight short processes in
AB BA BA AB order before the first product probe. The two extra files
use the suffix `-isolated-REV.json` and record `product_interleaved`
as false. They use the same binaries, sample count and warmup as the
interleaved phase. No GPU clock or power settings are changed. Isolation
here only describes the order of benchmark processes.

Use Python 3.11 or newer. Build both revisions with the same compiler,
GPU architecture, Release options, shared libraries, tests and benchmark
tools. Keep the two build directories separate. Provide the exact revision
and compiler versions for your builds. For example, to repeat the
[CUDA frame experiment](results.md#parallel-cuda-frame-projections), run
the following from a checkout containing the paired runner.

```sh
python bench/gpu_pair.py 4090-laptop model.gguf reference64.bin frames-out \
    --name frames --compiler 'GCC 16.2.1 + NVCC 13.5' \
    --before 6c1f09e build-before --after 0c03bd3 build-after
python bench/report.py --require-target frames-out/4090-laptop-*.json
python bench/compute_gap.py frames-out/cuda-products-frames-0c03bd3.json \
    frames-out/4090-laptop-frames-0c03bd3.json
```

For [MLP prefetch](results.md#cuda-mlp-weight-prefetch), use
`--name mlpprefetch --before 1e1a9b9 build-before --after a9686cc build-after`
with `--sustained`, the actual compiler string and the CUDA client check.
The runner launches product probes before each short pair. To reproduce
the separate `mlpisolated` series, launch only
`python bench/latency.py 4090-laptop BUILD model.gguf reference64.bin --mode specialized --revision REV`
in AB BA BA AB order, with the matching build first in `LD_LIBRARY_PATH`.
Check clients around each process and record the post-process SM clock
and temperature. Group the eight runs by revision, preserving one-based
order and marking `product_interleaved` false.

For HIP, select `z1-extreme` and supply the matching builds and compiler
versions. On CUDA the runner expects one GPU visible to `nvidia-smi`
for clock attribution. The output directory must be new.

Add `--sustained` to the paired command to collect a separate diagnostic
after the normal 120-call processes. It runs 1,920 synchronized calls in
each of 16 processes. The second group of eight swaps the two builds
in the first group's order. Inspect these archives with
`python bench/report.py --sustained frames-out/sustained/*.json`.
This reader requires the full dispatch and latency records from the
paired runner. Earlier standalone diagnostics have fewer fields and use
their original checks in `tests/latency_reports.py`. Neither diagnostic
format counts towards the challenge.

The runner requires an identical benchmark executable and different
runtime libraries. It checks which library each process loads. It runs
A B, B A, B A, A B, with one round of the default, packed and tiled
products before each pair. The two wide probes run after all eight scores.
The product executable comes from B. Each build then runs its own kernel
profile against FP64 references. Five JSON files retain both score series,
both profiles and the product samples. The runner preserves missed medians
so the report can show failures. Digests detect repeated or changing
artifacts. They cannot establish which source revision produced a binary.

## Resident trajectories

Set `JEPA_ROLLOUT_MODE=resident` before context creation to return a complete
LeWM, Token WM or V-JEPA 2-AC trajectory with one ggml execution.
This path accepts full histories and
2–16 predictions with depth × horizon at most 128. It returns the original
history followed by each predicted state. It reuses a separate graph across
calls of the same horizon and fetches the entire sequence once. This path
does not fuse all layers into a single persistent kernel. A one-step request
uses the original graph. The default `step` handles partial histories and
unbounded horizons. `JEPA_SCORE_MODE` remains independent.

Use `ctest -R trajectory_` with a shared parity build to check full histories
against generated PyTorch fixtures and changing inputs against the step path.
CPU and Metal tests cover LeWM, joint and factorized Token WM and both RoPE
layouts of V-JEPA 2-AC. The patch-state tests use generated weights. Check
trained-model accuracy and workspace size before enabling this on larger
patch grids. The rollout graph is independent of the fixed-shape scorer.

## Check the five-device challenge

Use the [single-revision series](results.md#five-device-latency-challenge)
to audit the complete matrix from the repository root.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-af4dd10.json bench/results/z1-extreme-af4dd10.json \
    bench/results/m3-max-metal-af4dd10.json bench/results/m3-max-cpu-af4dd10.json \
    bench/results/zen4-cpu-af4dd10.json --initial bench/results/*-initial-af4dd10.json
```

The command requires one archive per target and four distinct specialized
process series in each archive. It checks revision agreement, presence of
binary digests, workload hashes, dispatch, samples and summary values.
The optional `--initial` takes five corresponding archives in any order.
Each must contain one separate process with matching build metadata and
kernel schedule. The report prints its median separately. A repeated
sample series anywhere in the matrix fails the audit.
A single warm median over budget fails the command. The first call and p95
remain separate diagnostics. This audit cannot verify the provenance of
the supplied revision or reproduce the recorded hardware conditions.

## Check compute-gap evidence

From the repository root, recompute the necessary thresholds for the M3 Max
FP32 score runs with

```sh
python bench/compute_gap.py bench/results/apple-products-bias-3343764.json \
    bench/results/m3-max-cpu-bias-3343764.json bench/results/m3-max-metal-bias-3343764.json
```

The script pairs records by revision, compiler and platform. It checks the
product and score samples before estimating the smallest possible ratio
under the measured throughput constraint. It can report `excluded` or
`inconclusive`. See the [derivation](results.md#checking-the-compute-only-15-claim).

Use `--also-product` to include additional measurements of the same probe
executable on the same machine. The primary product archive must still
match the score revision. The additional archives must match the product
binary digest, compiler, device, platform and driver. Check the physical
machine independently because the archive identifies the model only.
The highest verified rate per backend gives the tightest necessary threshold.

```sh
python bench/compute_gap.py bench/results/apple-products-norm64-5a88aa6.json \
    bench/results/m3-max-cpu-norm64-5a88aa6.json \
    --also-product bench/results/apple-products-queue-9239b8a.json
```

For the Linux GPU builds, run `jepa-gpu-product` with no arguments, then
with `--packed` and `--tiled`. These paths use a BLAS transpose, a weight
transposed once before timing, and the predictor's FP32 tile respectively.
Each uses the same FP32 inputs, 1024 × 1024 shape, four warmup calls,
120 timed synchronous products and 32 FP64 reference dots per call.
Input changes, buffer poisoning and readback are outside product timing.
Full score timing includes the transfers required by the API.

For a stronger throughput check, run `jepa-gpu-product --wide` twice
after the score measurements. The 1024 × 1024 inputs, checks and timing
boundary stay the same. Each 256-thread block computes a 128 × 128 FP32
tile using 8 × 8 accumulators per thread and a reduction depth of 16.
This tile is for the independent product. The predictor uses smaller
tiles to expose enough parallelism on its 64-row and 192-row matrices.
The [wide product comparison](results.md#wide-gpu-product) includes
all four product variants. The earlier series below used three.

```sh
python bench/compute_gap.py bench/results/cuda-products-beadd36.json \
    bench/results/4090-laptop-beadd36.json
python bench/compute_gap.py bench/results/hip-products-beadd36.json \
    bench/results/z1-extreme-beadd36.json
python bench/bound.py model.gguf 64 8 --specialized avx512 --peak-gflops 1314.56 \
    --median-ms 2.56056100 --packed-gelu
```

## Compare with v1.0.0

Run both versions against the same frozen profile. The original CLI lacks
the raw sample output and changed-input check. From a checkout at `fb1604b`,
prepare a separate baseline tree with the same benchmark source and one
diagnostic at graph construction. The staging script checks the original
rollout file's digest before editing the export.

```sh
baseline=$(mktemp -d)
git archive 4904593 | tar -xf - -C "$baseline"
python bench/stage_v1.py "$baseline"
cmake -S "$baseline" -B "$baseline/build" -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=ON -DJEPA_TESTS=OFF -DGGML_METAL=ON
cmake --build "$baseline/build" --target jepa-bench
python bench/latency.py m3-max-metal "$baseline/build" model.gguf reference64.bin \
  --mode auto --revision 4904593
```

Build the current source with matching ggml options and the specialized
scorer enabled. Use a fresh process for every run. Compare the v1 default
(A), the current default (B) and the opt-in specialized path (C). The two
sessions use A B C C B A and C B A A B C. Each process contributes the
median of all 120 warm calls. The comparison divides the median of the
four baseline medians by the corresponding median for each current path.

For the RTX 4090 Laptop use `-DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON`
and `-DCMAKE_CUDA_ARCHITECTURES=89` on both builds with
`NVIDIA_TF32_OVERRIDE=0`. Add `-DJEPA_GPU_SCORE=ON` to the candidate.
Check the cached flags before collecting the 12 processes. The comparison
rejects differing graph settings or accelerator architectures.

Each archived series entry has a unique process order within the device
comparison. The records also include the common harness digest, compiler
and library digests. Audit the [published runs](results.md#direct-comparison-with-v100)
with

```sh
python bench/compare_v1.py bench/results/m3-max-metal-4904593.json \
  bench/results/m3-max-metal-fb1604b.json
python tests/latency_reports.py
```
