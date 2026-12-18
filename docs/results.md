# Measurements

These runs separate candidate scoring, full trajectory prediction and closed-loop control.
Only candidate scoring uses the [dense work bound](performance.md). The 1.5× median target
was reached for one Zen 4 worker in the [checked series](#checked-zen-4-series). The
eight-worker run had lower absolute latency but missed its own theoretical target.

## PyTorch eager comparison on Apple M3 Max

Both Python callers start with the same FP32 arrays in host memory and
return all 64 costs to the host. Each candidate uses three 64-dimensional
states, two past actions and eight proposed actions. Each timing includes
action assembly, eight predictions, final squared distance and any device
transfers. It excludes loading, image encoding and planner iterations.

| Device | CleanJepa with PyTorch eager, median / p95 (ms) | jepa.cpp 2.0, median / p95 (ms) | Median speedup |
| --- | ---: | ---: | ---: |
| [CPU, four threads](https://github.com/mizorewww/jepa.cpp/blob/v2.0.0/bench/results/torch/cpu.json) | 19.193 / 21.352 | 2.182 / 2.548 | 8.80× |
| [GPU, MPS vs Metal](https://github.com/mizorewww/jepa.cpp/blob/v2.0.0/bench/results/torch/mps.json) | 10.446 / 12.513 | 0.744 / 0.904 | 14.04× |

The baseline uses [CleanJepa rollout](https://github.com/HappyFox001/CleanJepa/blob/0f7dcd41e4de893f7196eb0c48f1dec02eb383e0/cleanjepa/models/jepa.py)
in PyTorch 2.15.0 inference mode. It materializes the trajectory before
scoring the final state. The specialized jepa.cpp scorer computes the
costs directly. This comparison covers the same scoring task with those
two implementations. It does not measure compiled PyTorch, CUDA, ROCm,
image encoders or end-to-end control.

The [runner](https://github.com/mizorewww/jepa.cpp/blob/v2.0.0/bench/compare_torch.py)
uses the 30-epoch Toy Square LeWM checkpoint, Python 3.12.13 and macOS
27.2.1. Build with `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF
-DGGML_METAL=ON -DJEPA_METAL_SCORE=ON -DJEPA_APPLE_SCORE=ON`. Install
the linked CleanJepa revision and supply its pretrained directory and
matching FP32 GGUF and reference. The two implementations alternate in
ABBA order twice per device in a single process. Each block records its
first call, warms up three more times and measures 120 calls. Speedup
divides the two pooled medians over 480 calls each. All costs were
checked after each call. The maximum absolute difference from the frozen
reference was below 0.000084 and both chose candidate 26.

```sh
export JEPA_SCORE_MODE=specialized JEPA_TRACE_DISPATCH=1
export PYTORCH_MPS_FAST_MATH=0 PYTORCH_ENABLE_MPS_FALLBACK=0
for device in cpu mps; do
    python bench/compare_torch.py pretrained model.gguf reference64.bin \
        build/libjepa.dylib "$device" > "$device.json"
done
```

## Five-device challenge at b612f3c

All five initial process medians and all 20 warm process medians
met their latency targets. Four continuous medians passed. Zen 4
exceeded 2.60 ms in the final six 960-call windows. Its first two
windows took 2.289 and 2.287 ms. The last six ranged from 2.676 to
2.698 ms. CUDA passed all eight windows and its initial process with
the [combined attention kernel](#cuda-attention-output-fusion).

The [raw archive](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/b612f3c)
covers synchronous strict FP32 scoring on the 30-epoch Toy Square LeWM
model, S64 H3 K8 D64. Each short process timed 120 calls. Warm columns
give the median of four process statistics. Continuous columns use all
7,680 calls. Latencies and screening limits are in ms.

| Target | Initial | Warm median / p95 | Continuous median / p95 | 1.5× screen | Continuous ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | 0.346429 | 0.280286 / 0.280601 | 0.299807 / 0.305257 | 0.116828 | ≥ 3.849 |
| Z1 Extreme ROCm | 1.488576 | 1.496709 / 3.051005 | 1.614020 / 1.634758 | 1.429925 | ≥ 1.693 |
| M3 Max Metal | 0.796188 | 0.769813 / 0.933813 | 0.765480 / 0.860833 | 0.638966 | ≥ 1.797 |
| M3 Max CPU, 4 workers | 1.542771 | 1.535875 / 1.600313 | 1.531792 / 1.599250 | 1.444873 | ≥ 1.590 |
| Zen 4 CPU, 8 workers | 2.312523 | 2.297442 / 2.346180 | 2.681554 / 2.725475 | 1.830211 | 2.198 conditional |

All five missed the [compute screen](performance.md#reproduce-the-five-device-challenge).
The first four ratios use the fastest matching matrix product in this
campaign. They give lower bounds on the dense compute ratio. Zen 4
uses the [conditional CPU ceiling](#a-conditional-ceiling-for-zen-4).
The NVIDIA, AMD and Metal schedules now count eight visible attention
pairs per step. The x86 runtime library is byte-identical to the
previous challenge. Linux used one updated benchmark executable
across the three builds. No power profile or clock setting changed.

## Zen 4 MLP contraction length

Keeping partial sums in registers for 256 hidden channels reduced
aggregate user cycles in all eight pairs, yet **increased sustained
latency in all eight**. Revision `940bce4` restored the 64-channel
loop. Revision `a3db8b2` had grouped four 64-channel expansions in
the existing KV scratch area, keeping FP32 accumulation order and the
same 2,310,144-byte allocation. Two-model replay matched across 56
score and plan arrays at 1, 2, 4 and 8 workers.

The [paired CPU experiment](performance.md#paired-cpu-measurements)
used the 30-epoch LeWM Toy Square synchronous strict FP32 score at
S64 H3 K8 D64. Both builds selected candidate 26 with maximum absolute
cost error 6.104 × 10⁻⁵ rounded up. Values are pooled median / p95 in ms.

| Phase | Calls per build | [64 channels](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-contraction-b7b7314.json) | [256 channels](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-contraction-a3db8b2.json) | 256-channel median wins |
| --- | ---: | ---: | ---: | ---: |
| Short | 960 | 2.683050 / 2.758079 | 2.711843 / 2.754833 | 2/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-contraction.json) | 15,360 | 2.725712 / 2.776791 | 2.743681 / 2.795567 | 0/8 |

In separate counter processes the median team total fell from
[57,574,713.5](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-contraction-b7b7314.json)
to [57,089,459](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-contraction-a3db8b2.json)
user cycles. Median user cycles per running ns also fell from 2.67108
to 2.64788. Counters cannot establish why the wall times changed.

The [isolated MLP profiles](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/x86-mlp-contraction.json)
used CPU 0 and `test-projection --profile` in ABBA order, 20 warmups
and 201 samples per shape per process. The historical harness aligned
the weights only. Median time fell from 29.785 to 28.894 µs for eight
rows and from 88.496 to 86.392 µs for 24 rows. Both builds passed the
FP64 reference check. Run the following after 4,800 control calls on
CPUs 0–7 with a shared benchmark executable and GCC 16.2.1.

```sh
taskset -c 0-7 python bench/cpu_pair.py zen4-cpu model.gguf reference64.bin cpu-out \
    --before b7b7314 build-before --after a3db8b2 build-after \
    --name contraction --compiler 'GCC 16.2.1' --team-cycles
```

## Zen 4 cycles during continuous scoring

The first three windows of [run A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cycles/zen4-cpu-bdc2f07-a.json)
took 2.284–2.298 ms. Window four took 2.701 ms. Mean user cycles per
worker changed by less than 0.1% between the first and fourth windows.
Over the same interval, the ratio of user cycles to event running
nanoseconds fell from 3.164 to 2.687. Longer on-CPU time accounts for
most of the slowdown. The counters alone cannot identify a power limit.

The [cycle diagnostic](performance.md#linux-cpu-team-cycles) used
strict FP32 synchronous scoring on the same trained LeWM model, S64
H3 K8 D64, eight workers on CPUs 0–7 and the same runtime library as
the [five-device challenge](#five-device-challenge-at-b612f3c).
Each process recorded 7,680 calls. All selected candidate 26 with
maximum absolute cost error 6.104 × 10⁻⁵ rounded up. Counter reads
make these runs ineligible for the latency gate.

| Process | Median / p95 (ms) | Mean cycles per worker | Busiest worker cycles | User cycles / running ns |
| --- | ---: | ---: | ---: | ---: |
| [Original executable](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cycles/zen4-cpu-d20ed88.json) | 2.667151 / 2.780096 | 7,190,179 | 7,218,283 | 2.74590 |
| A | 2.688306 / 2.772070 | 7,182,884 | 7,191,805 | 2.69156 |
| [B, immediately after A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cycles/zen4-cpu-bdc2f07-b.json) | 2.752375 / 2.851488 | 7,198,268 | 7,237,834 | 2.67044 |

The original executable rejected two subsequent attempts due to invalid
counters. A diagnostic rebuild recorded a preliminary 2.679749 / 2.745873 ms
and rejected its repeat when worker 2's running time failed to advance at
zero-based sample 5904. No partial trace was used. A and B used that
same rebuilt executable at `bdc2f07` with more specific error reporting.

All eight windows in B exceeded 2.60 ms. At B's median rate, even a
fully scheduled worker has about 6.943 million user cycles in 2.60 ms.
That is 3.54% below the measured mean-worker statistic and 4.07% below
the busiest-worker statistic. These are estimates at a fixed observed
rate. Actual scheduling gaps leave less time to compute.

## CUDA attention output fusion

At `b612f3c`, each CUDA attention head [projects its mixed values](performance.md#gpu-workspace-lifetimes)
before leaving the block. On the RTX 4090 Laptop, all four isolated
120-call processes met the 0.35 ms target. The pooled median dropped
2.73% in isolation, 2.82% after matrix products and 1.19% in sustained
scoring. Every pair favored the new median.

These are strict FP32 synchronous scores of the 30-epoch Toy Square
LeWM model at S64 H3 K8 D64. Values show pooled median / p95 in ms.
The [paired runner](performance.md#pair-two-linux-gpu-builds) used
`--name headout --before ad9a1ff build-before --after b612f3c build-after`
and `--isolated --sustained` with the client check, GCC 16.2.1,
NVCC 13.5.79 and driver 620.85.02.

| Phase | Calls per build | ad9a1ff | b612f3c | Wins |
| --- | ---: | ---: | ---: | ---: |
| Isolated short | 480 | [0.355842 / 0.356362](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-headout-isolated-ad9a1ff.json) | [0.346144 / 0.347286](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-headout-isolated-b612f3c.json) | 4/4 |
| Short with preceding products | 480 | [0.288446 / 0.288857](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-headout-ad9a1ff.json) | [0.280301 / 0.280752](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-headout-b612f3c.json) | 4/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-headout.json) | 15,360 | 0.308563 / 0.313282 | 0.304896 / 0.305217 | 8/8 |

One isolated candidate process had a p95 of 0.362734 ms. The target
applies to medians. Both builds reported 1815 MHz after each isolated
process and 2340 MHz after each interleaved short process. The readings
can [lag the work](#cuda-score-and-clock-transitions).

CUPTI concurrent kernel traces counted 99 launches per score before
and 83 after. Excluding five weight packing launches, each trace
covered 126 sequences including initialization, checks and warmups.
Fusion eliminates one logical write and read of the mixed values,
`2 × 8 × (192 + 64) × 256 × 4 = 4,194,304` bytes per score. Actual
DRAM traffic depends on caches. Per-block shared memory rises from
12 KiB to 32 KiB for full history and 30 KiB for the last frame.

[Earlier events](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-headout-ad9a1ff.json)
time attention and output separately. The [new events](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-headout-b612f3c.json)
time the combined kernel. Each cell gives median / p95 in µs from
120 samples of 32 launches. Separate percentiles cannot be added
to obtain a combined percentile.

| Rows | Earlier attention | Earlier output | Combined |
| ---: | ---: | ---: | ---: |
| 192 | 3.516 / 3.680 | 1.568 / 1.600 | 4.864 / 4.896 |
| 64 | 3.072 / 3.072 | 1.472 / 1.504 | 4.192 / 4.416 |

The independent FP64 test checks all 16 projection slices, including
guard regions and changed inputs. Maximum absolute error across the
suite was 0.00001522 or less. Compute Sanitizer reported zero memory,
synchronization and race errors for the combined kernel. CUDA and
ROCm each matched 14 FP32 arrays byte for byte and passed history and
device planning on both models. Maximum absolute score error was
0.00008392334. The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-headout-b612f3c.json)
still excludes 1.5× the dense compute bound. The necessary threshold
was at most 0.117010 ms for 1,620,918,784 useful FLOPs.

## CUDA single-warp reductions

At `3442300`, the CUDA compiler sees a 32-thread launch bound for
`condition` and `finish`. Both already used one warp per block. The
SM 89 build allocates 72–80 registers per thread across these kernels,
up from 39–40, with zero local bytes in both builds. The FP32 sum
order, kernel count and memory layout are unchanged. CUDA and ROCm
each reproduced all 14 score and planner arrays byte for byte on the
30-epoch Toy Square model and the score64 fixture.

On the RTX 4090 Laptop, synchronous strict FP32 S64 H3 K8 D64 scores
used driver 620.85.02, GCC 16.2.1 and NVCC 13.5.79. Cells show pooled
median / p95 in ms. Wins compare process medians. The maximum absolute
error was 0.00008392334.

| Phase | Calls per build | 674b98b | 3442300 | Wins |
| --- | ---: | ---: | ---: | ---: |
| Isolated short | 480 | [0.362294 / 0.362554](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rowbound-isolated-674b98b.json) | [0.355761 / 0.356232](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rowbound-isolated-3442300.json) | 4/4 |
| Short with preceding products | 480 | [0.290891 / 0.304947](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rowbound-674b98b.json) | [0.288427 / 0.291502](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rowbound-3442300.json) | 4/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-rowbound.json) | 15,360 | 0.313152 / 0.314945 | 0.312050 / 0.313312 | 8/8 |

Median reductions were 1.80%, 0.85% and 0.35%, respectively. The
isolated median missed the 0.35 ms target by 5.761 µs. Post-process
SM readings were 1815, 2340 and 2325 MHz respectively in both builds.
The [matrix product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-rowbound-3442300.json)
and 1,620,918,784 useful FLOPs give a necessary latency of at most
0.117056 ms for 1.5×. Even the fastest interleaved process was at
least 3.69× the dense compute bound.

Use the [paired runner](performance.md#pair-two-linux-gpu-builds)
with `--name rowbound --before 674b98b build-before --after 3442300 build-after`,
`--isolated --sustained` and the CUDA client check. The standalone
projection test binary was identical across revisions. The changed
kernels run inside the complete score.

For the separate [device trace](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-rows-3442300.json),
enable CUPTI concurrent kernel activity around `jepa-bench` and run
AB BA BA AB without product probes. Sort events by start timestamp.
Exclude five packing launches and six 99-kernel sequences for graph
setup, first score, candidate permutation and three warmups. For each
of the remaining 120 calls, retain 41 durations in nanoseconds.
Each of eight steps contributes the following five rows in order.
The final cost reduction completes the sample. Each table cell shows
the median / p95 of per-call sums in µs across 480 calls.

| Kernel and rows | 674b98b | 3442300 |
| --- | ---: | ---: |
| History and conditioning, 192 | 20.639 / 20.704 | 19.168 / 19.265 |
| First attention residual, 192 | 18.080 / 18.176 | 17.248 / 17.376 |
| First MLP residual, 192 | 20.959 / 21.025 | 21.055 / 21.121 |
| Last attention residual, 64 | 16.287 / 16.352 | 14.690 / 14.783 |
| Last MLP residual, 64 | 15.841 / 15.905 | 14.112 / 14.176 |
| Final cost, 64 | 1.792 / 1.824 | 1.600 / 1.601 |
| All 41 launches | 93.585 / 93.761 | 87.873 / 88.096 |

The first MLP residual regressed slightly. The overall device median
fell by 5.712 µs. Tracing adds overhead, so only uninstrumented runs
enter the end-to-end comparison above.

## CUDA MLP weight prefetch

On the RTX 4090 Laptop, `a9686cc` overlaps the next packed weight copy
with the current FP32 product in [both MLP projections](performance.md#gpu-workspace-lifetimes).
The SM 89 build uses 81 registers per thread, down from 91. Both builds
use 17,408 shared bytes per block and zero local bytes. The HIP path
is unchanged. The synchronous fallback passed the same projection
suite using compute 75 PTX compiled on the 4090. Older hardware remains
untested.

The [paired runner](performance.md#pair-two-linux-gpu-builds) used the
30-epoch Toy Square LeWM model, strict FP32 S64 H3 K8 D64, driver
620.85.02, GCC 16.2.1 and NVCC 13.5.79. Each cell shows pooled median /
p95 in ms. Wins compare adjacent process medians. Each short process
made 120 calls. Each sustained process made 1,920.

| Synchronous scoring | Calls per build | 1e1a9b9 | a9686cc | Wins |
| --- | ---: | ---: | ---: | ---: |
| Isolated short | 480 | [0.364929 / 0.367113](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpisolated-1e1a9b9.json) | [0.362164 / 0.362524](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpisolated-a9686cc.json) | 4/4 |
| Short with preceding products | 480 | [0.296641 / 0.296942](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpprefetch-1e1a9b9.json) | [0.290891 / 0.307441](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpprefetch-a9686cc.json) | 4/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-mlpprefetch.json) | 15,360 | 0.316469 / 0.321177 | 0.313282 / 0.315326 | 8/8 |

The median fell 0.76% in isolation, 1.94% with preceding products
and 1.01% in sustained scoring. The isolated runs still missed 0.35 ms.
Short p95 rose with preceding products. Post-process SM readings were
1815 MHz in isolation and 2340 MHz with preceding products. These
[readings can lag](#cuda-score-and-clock-transitions). Compare builds
within a row.

The [old](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-mlpprefetch-1e1a9b9.json)
and [new](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-mlpprefetch-a9686cc.json)
isolated MLP events used 120 samples of 32 launches. Values are median /
p95 in µs. The 96-row median and the two largest p95s regressed.

| Rows | 1e1a9b9 | a9686cc |
| ---: | ---: | ---: |
| 64 | 3.712 / 3.742 | 3.615 / 3.616 |
| 96 | 5.503 / 5.504 | 5.728 / 5.728 |
| 160 | 7.360 / 7.392 | 7.264 / 8.384 |
| 192 | 7.488 / 7.520 | 7.392 / 7.680 |

The maximum absolute score error was 0.00008392334. Both projection
suites reported 0.00001522 or less. Score and planner replay reproduced
14 arrays byte for byte over two models. Compute Sanitizer reported
no memory errors, synchronization errors or race hazards for `fused_ffn`.
The [independent product measurements](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-mlpprefetch-a9686cc.json)
and 1,620,918,784 useful FLOPs imply a necessary latency of at most
0.117151 ms for 1.5×. Even the fastest short process took at least
3.72× the dense compute bound.

## CUDA score and clock transitions

On the RTX 4090 Laptop, five processes scored the frozen 30-epoch Toy
Square model at strict FP32 S64 H3 K8 D64. Each process ran 1,920
synchronous calls using the `5791053` library and the timestamp-enabled
benchmark from `c02d14a`. The [raw archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-clocks-5791053.json)
includes the pilot and all four repeats. The maximum absolute error
was 0.00008392334. The system remained in balanced mode with driver
620.85.02. No clocks were locked.

The [clock diagnostic](performance.md#align-cuda-clocks-with-scores)
groups consecutive scores into eight windows of 240 calls. The last
two columns give the first window number where the median crosses
each threshold, counting from one.

| Process | Median ms | p95 ms | Score below 0.35 ms | Reported SM above 1815 MHz |
| --- | ---: | ---: | ---: | ---: |
| Pilot | 0.313084 | 0.363649 | 4 | 6 |
| 1 | 0.313165 | 0.364410 | 4 | 6 |
| 2 | 0.313075 | 0.363398 | 2 | 5 |
| 3 | 0.313255 | 0.364330 | 4 | 7 |
| 4 | 0.313144 | 0.364210 | 3 | 6 |

All five first windows took 0.363–0.365 ms per score at the median.
The pilot first reported 210 MHz, while the repeats reported 1815 MHz.
The final windows took 0.312–0.314 ms with reported SM medians of
2175–2190 MHz. The reported frequency transition followed the latency
transition by two or three windows. Polling NVML cannot establish the
actual clock at each launch or prove what caused the change. These
long diagnostics do not qualify for the 120-call challenge.

## Fixed Metal attention pipelines

At `6a25d4a`, separate Metal attention has full-history and last-frame
entry points. Both use 128 lanes per output row. The host selects the
pipeline instead of encoding a scalar argument. The fused FP32 path is
unchanged. The M3 Max replay matched all 63 FP32 arrays byte for byte
across four comparisons. Separate, fused and persistent scoring each
covered two models. A fourth comparison covered F16, Q8_0 and Q4_0
weights. Only strict FP32 scores enter the timings below.

The [paired runs](performance.md#paired-cpu-measurements) used synchronous
S64 H3 K8 D64 scoring on the 30-epoch Toy Square model. The first pair
of builds forced separate QKV for diagnosis. The second used automatic
selection and ran fused QKV. Compare revisions within each row. Cells
show pooled median / p95 in ms, with 960 short or 15,360 sustained calls
per build. Wins count lower process medians across eight pairs.

| Path | Phase | 2675926 | 6a25d4a | Wins |
| --- | --- | ---: | ---: | ---: |
| Forced split | Short | 0.819355 / 0.973125 | 0.821230 / 0.960459 | 4/8 |
| Forced split | [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-splitfixed.json) | 0.757834 / 0.885375 | 0.771105 / 0.888750 | 6/8 |
| Automatic | Short | 0.706500 / 0.857958 | 0.706688 / 0.878458 | 5/8 |
| Automatic | [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-fusedcontrol.json) | 0.707166 / 0.801542 | 0.706250 / 0.797292 | 7/8 |

Maximum absolute error was 0.00008392334 throughout. The separate
path's sustained pooled median rose 1.75% despite winning six pairs.
The automatic median moved by less than 0.2% in both phases. These
runs establish no end-to-end speedup.

Run `test-metal-projection --profile` in AB BA BA AB order for the
[baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-2675926.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-6a25d4a.json).
Each process measured 120 samples of 32 dispatches after four warmups.
Cells show the median of four process medians / median of four p95s in µs.
The unchanged fused controls also varied. Compare only within this session.

| Kernel | Output rows | 2675926 | 6a25d4a |
| --- | ---: | ---: | ---: |
| Separate attention | 192 | 7.3698 / 7.4082 | 6.6325 / 6.6621 |
| Separate attention | 64 | 6.3590 / 6.3919 | 5.4769 / 5.5130 |
| Fused QKV and attention | 192 | 8.4076 / 16.4505 | 7.4368 / 16.4336 |
| Fused QKV and attention | 64 | 5.0615 / 5.7767 | 5.3678 / 5.7904 |

## Metal causal mask

At `e6939b9`, the middle query uses two visible keys and values in the
split and fused Metal kernels. The split kernel also copies the first
value directly. The persistent rollout shares the split attention code.
A correctness-only pass replaces the entire third frame with NaNs
and compares both earlier frames with an independent FP64 reference.
The old split kernel failed. Both kernels passed after the change.
Specialized and persistent scoring each reproduced 14 FP32 arrays byte
for byte in the two-model score and planner replay.

On M3 Max, [paired measurements](performance.md#paired-cpu-measurements)
used the trained 30-epoch Toy Square model with synchronous FP32 S64 H3 K8 D64
scoring and fused attention. Each cell shows pooled median / p95 in ms.
Wins compare process medians. Maximum absolute error was 0.00008392334
for both builds.

| Phase | Calls per build | [90f4368](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-visible-90f4368.json) | [e6939b9](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-visible-e6939b9.json) | Wins |
| --- | ---: | ---: | ---: | ---: |
| Short | 960 | 0.790896 / 0.932250 | 0.785584 / 0.935625 | 5/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-visible.json) | 15,360 | 0.779146 / 0.860834 | 0.776917 / 0.862000 | 4/8 |

The sustained pairs split evenly and p95 increased in both phases.
These data do not establish a speedup. The change prevents future values
from affecting earlier frames.

For the [old](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-90f4368.json)
and [new](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-e6939b9.json)
kernel profiles, run `test-metal-projection --profile` in AB BA BA AB
order. Each process times 120 samples of 32 dispatches after four
warmups. Median process medians in µs show a regression for separate
attention. Only the fused kernels ran in the full score above.

| Kernel | Output rows | Old | New |
| --- | ---: | ---: | ---: |
| Fused QKV and attention | 192 | 5.6865 | 5.6670 |
| Fused QKV and attention | 64 | 5.4059 | 5.3073 |
| Separate attention | 192 | 2.8799 | 3.0986 |
| Separate attention | 64 | 2.3096 | 2.7480 |

## GPU causal mask

At `5791053` the specialized CUDA and HIP attention kernels stop both reductions
at the last visible frame. In `test-gpu-projection`, the middle query sees
two equal logits and values 1 and 3. The third key and value contain NaNs.
The previous implementation failed on both devices. With the fix, every
output channel equals 2 on the RTX 4090 Laptop and Z1 Extreme. Both
projection suites reported maximum absolute error 0.00001522. CUDA
Compute Sanitizer reported zero errors in memcheck and synccheck for
the middle-query test and fused attention.

Against the previous runtime, `tests/cpu_replay.py --device CUDA0` and
`--device ROCm0` each reproduced 14 FP32 arrays byte for byte across the
30-epoch Toy Square LeWM model and the score64 fixture. Each model
contributes ten score batches in one array and six resident plans
covering CEM and MPPI at 1, 3 and 32 iterations. History and device
planning checks passed on both models. On the frozen 64-candidate input,
both runtime traces reported eight pairs. Maximum absolute score errors
were 0.00008392334 on CUDA and 0.000061035156 on HIP. The [work count](performance.md#reproduce-the-dense-scoring-count)
decreased. Concurrent load prevented a clean latency comparison.

## Interleaved NEON conditioning

On M3 Max, processing four channels across four rows before moving to
the next channels reduced sustained median score time by 0.39%. The
reduction order, worker schedule and 3,465,216-byte workspace stayed
unchanged. Scores and four iterations of CEM and MPPI matched the old
build byte for byte across 98 output arrays from two models and seven
thread counts.

The [paired CPU protocol](performance.md#paired-cpu-measurements) used four
threads and synchronous FP32 LeWM 30-epoch Toy Square S64 H3 K8 D64 scores.
The table pools calls per build in ms. Wins count pairs with a lower
process median for the new build. Both builds had maximum absolute
error 0.000068664551 against the reference.

| Run | Calls per build | [f22e34f](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-affine4-f22e34f.json) median / p95 | [3456db2](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-affine4-3456db2.json) median / p95 | Wins |
| --- | ---: | ---: | ---: | ---: |
| Short | 960 | 1.538437 / 1.613625 | 1.530105 / 1.597750 | 7/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-affine4.json) | 15,360 | 1.539459 / 1.613833 | 1.533396 / 1.599667 | 8/8 |

In isolation, the median of four process medians for
`jepa-kernel-bench` case `condition_mod4` fell from 0.46 to 0.40 µs
for 16 rows, 0.58 to 0.50 for 18, 1.00 to 0.88 for 33 and 1.38 to
1.21 for 48. This kernel accounts for only part of a full score.

The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-affine4-3456db2.json)
puts necessary thresholds for the 1.5× goal at 1.445530 ms on CPU
and 0.629824 ms on Metal. All eight new CPU process medians and all
four [Metal controls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-affine4-3456db2.json)
exceeded those thresholds. Passing this screen alone would still leave
the theoretical target unverified.

## Five-device challenge at a5e7eed

All 20 warm process medians and four of five continuous medians met
their absolute targets. Zen 4 with eight workers exceeded 2.60 ms in
the last six windows. CUDA missed its 0.35 ms target in the initial
process and first window. Its continuous p95 also exceeded 0.35 ms.
ROCm warm p95 exceeded 2.70 ms. No target met the 1.5× compute goal.

The [raw archive](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/a5e7eed)
covers the same synchronous 30-epoch Toy Square LeWM FP32 S64 H3 K8 D64
workload as the [earlier run](#five-device-challenge-at-0d417fb).
All medians and p95 values are in ms. Initial uses one 120-call process.
Warm uses the median of each statistic across four 120-call processes.
Continuous uses all 7,680 calls in one process. The [audit commands](performance.md#reproduce-the-five-device-challenge)
check raw samples, dispatch and all absolute and compute verdicts.

| Target | Initial | Warm median / p95 | Continuous median / p95 | 1.5× screen (ms) | Continuous ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/challenge/a5e7eed/cuda/4090-laptop-continuous.json) | 0.362893 | 0.291938 / 0.296154 | 0.313151 / 0.362432 | 0.117160 | ≥ 4.009 |
| [ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/challenge/a5e7eed/hip/z1-extreme-continuous.json) | 1.506197 | 1.503880 / 3.056250 | 1.625028 / 1.644709 | 1.435268 | ≥ 1.698 |
| [Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/challenge/a5e7eed/apple/m3-max-metal-continuous.json) | 0.793229 | 0.781448 / 0.870167 | 0.775625 / 0.858250 | 0.639763 | ≥ 1.819 |
| [M3 Max CPU](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/challenge/a5e7eed/apple/m3-max-cpu-continuous.json) | 1.539916 | 1.543604 / 1.613125 | 1.538271 / 1.606583 | 1.447874 | ≥ 1.594 |
| [Zen 4 CPU](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/challenge/a5e7eed/cpu/zen4-cpu-continuous.json) | 2.275798 | 2.286603 / 2.313508 | 2.694584 / 2.738596 | 1.830211 | 2.208 conditional |

The ratios use [the same calculation](#compute-gap-in-the-same-run)
with product rates from this archive and the conditional Zen 4 peak.
Probe-based ratios are lower bounds. For the impact of individual
changes, see the paired [CUDA](#cuda-mlp-shared-memory) and
[CPU](#aligned-cpu-activations) measurements below.

## CUDA MLP shared memory

At `a5e7eed` the CUDA expansion borrows the first half of the
[GELU tile](performance.md#gpu-workspace-lifetimes) for its two input
stages. Removing weight padding saves another 512 bytes. On SM 89,
`cuobjdump --dump-resource-usage` reports **17,408 bytes per block**
instead of 22,528, a 22.7% reduction. Both builds use 91 registers per
thread with zero local bytes. Global workspace and FP32 reduction order
are unchanged.

The [control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-mlpscratch-80a7995.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-mlpscratch-a5e7eed.json)
use 120 event samples of 32 launches per shape. The table gives median
microseconds per fused expansion, GELU and contraction launch.

| Rows | 64 | 96 | 160 | 192 |
| --- | ---: | ---: | ---: | ---: |
| Control | 3.744 | 5.760 | 7.488 | 7.552 |
| Shared tile | 3.712 | 5.472 | 7.360 | 7.456 |

On the RTX 4090 Laptop, synchronous Toy Square 30-epoch LeWM scoring
used strict FP32 S64 H3 K8 D64 with TF32 disabled. Each build contributes
480 short and 15,360 sustained calls. Times are pooled median / p95
in ms. Wins compare paired process medians.

| Phase | Control | Shared tile | Wins |
| --- | ---: | ---: | ---: |
| Short | [0.296630 / 0.297050](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpscratch-80a7995.json) | [0.292161 / 0.296419](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlpscratch-a5e7eed.json) | 4/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-mlpscratch.json) | 0.315405 / 0.320444 | 0.313581 / 0.316156 | 8/8 |

Compute Sanitizer racecheck, synccheck and memcheck reported zero
errors for `fused_ffn` in the projection suite. Maximum projection error
against the FP64 oracle was 0.00001522. Across two models, 14 FP32
arrays matched byte for byte, including CEM and MPPI at one and four
iterations. The HIP library retained its control SHA-256 digest.
Repeat the [paired GPU protocol](performance.md#pair-two-linux-gpu-builds)
with `--name mlpscratch --before 80a7995 build-before --after a5e7eed build-after --sustained`.

## Aligned CPU activations

At `da8a10b` each scorer makes one FP32 activation allocation with
64-byte aligned worker slices.
The old implementation allocated six arrays per worker. The logical
payload stays at 3,465,216 bytes on four Apple workers and 2,310,144
bytes on eight Zen 4 workers. The new allocation reserves 60 additional
bytes for alignment. The worker descriptors and packed weights are
separate. Allocation happens during setup, outside the timed score.

On the trained 30-epoch Toy Square model, the paired runs use strict FP32
S64 H3 K8 D64 synchronous scoring. Each build contributes 960 short and
15,360 sustained calls. Cells show pooled median / p95 in ms. Wins count
pairs in which the new process median was lower.

| Device and phase | Control | Aligned | Wins |
| --- | ---: | ---: | ---: |
| M3 Max short | [1.549750 / 1.650125](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-arena-85836f8.json) | [1.544104 / 1.627834](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-arena-da8a10b.json) | 5/8 |
| [M3 Max sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-arena.json) | 1.544834 / 1.615541 | 1.537375 / 1.606500 | 8/8 |
| Zen 4 short | [2.690860 / 2.792568](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-arena-85836f8.json) | [2.673866 / 2.723221](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-arena-da8a10b.json) | 5/8 |
| [Zen 4 sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-arena.json) | 2.735298 / 4.372603 | 2.721624 / 4.214632 | 7/8 |

The pooled sustained medians fell by 0.48% on Apple and 0.50% on Zen 4.
The last Zen 4 pair slowed to 2.855497 ms aligned and 4.358443 ms
control. A concurrent Python process was visible during the subsequent
counter phase. All samples remain in the archives. The median sum of
worker cycles per call changed from [58.305 million](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-arena-85836f8.json)
to [58.139 million](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-arena-da8a10b.json). Treat the small
Zen 4 difference cautiously. The eight-worker median remains above
2.60 ms and these runs do not establish a 1.5× compute result.

The control libraries and executables match the [five-device
archive](#five-device-challenge-at-0d417fb) by SHA-256. The Apple
compiler label was corrected using the CMake build record and the
system compiler version. The collector initially picked up Homebrew
Clang from PATH. Timing samples are unchanged.

Repeat the [paired CPU protocol](performance.md#paired-cpu-measurements)
with `--name arena --before 85836f8 build-before --after da8a10b build-after`.
On Zen 4 use CPUs 0–7, warm up with 4,800 control calls and add
`--team-cycles` for the separate counter phase.

## GPU attention output storage

At `f08fbdc`, mixed attention values occupy [unused MLP projection
slices](performance.md#gpu-workspace-lifetimes). The output projection
reads them while writing its partial sums into a disjoint range.
This removes a separate 192 × 256 FP32 array. HIP needs 192 × 64 floats
back for conditioning. Neither backend adds a copy or a kernel launch.

| Private workspace per scorer | Control `871a0c7` | Shared storage `f08fbdc` | Saving |
| --- | ---: | ---: | ---: |
| CUDA | 3,724,688 bytes | 3,528,080 bytes | 192 KiB |
| HIP | 2,889,104 bytes | 2,741,648 bytes | 144 KiB |

These are requested device bytes, excluding model weights, packed
panels and driver overhead. The context test checked all eight native
allocations per backend across creation, concurrent use and teardown.
On each backend, two models produced 14 FP32 arrays identical to the
control, including iterative CEM and MPPI results.

The control libraries match the [five-device run](#five-device-challenge-at-0d417fb)
by SHA-256. The strict FP32 workload is the same trained 30-epoch LeWM
Toy Square S64 H3 K8 D64 score. Values below are pooled synchronous
median / p95 in ms. Each build contributes 480 short and 15,360
sustained calls per backend. Wins compare paired process medians.

| Device and phase | Control | Shared storage | Wins |
| --- | ---: | ---: | ---: |
| CUDA short | [0.296582 / 0.297003](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mixedspace-871a0c7.json) | [0.296743 / 0.313102](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mixedspace-f08fbdc.json) | 0/4 |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-mixedspace.json) | 0.314996 / 0.320767 | 0.314816 / 0.320637 | 4/8 |
| HIP short | [1.647015 / 3.645253](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-mixedspace-871a0c7.json) | [1.664438 / 3.647918](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-mixedspace-f08fbdc.json) | 2/4 |
| [HIP sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-mixedspace.json) | 1.624954 / 1.646445 | 1.629342 / 1.655050 | 1/8 |

The memory saving comes with some latency regressions. CUDA sustained
median fell 0.06% while short p95 rose 5.42%. HIP sustained median rose
0.27% and short median rose 1.06%. The reference cost error stayed
within 8.392334 × 10⁻⁵ on CUDA and 6.1035156 × 10⁻⁵ on HIP.

The HIP product probe in this run was slower than earlier runs. With
the stronger [matching product evidence](performance.md#check-compute-gap-evidence),
the necessary ceilings for the 1.5× compute goal remain 0.116774 ms on
CUDA and 1.401178 ms on HIP. Both sustained medians exceed those limits.
Reproduce with the [GPU pair runner](performance.md#gpu-weight-reuse)
and `--name mixedspace --before 871a0c7 OLD --after f08fbdc NEW --sustained`.

## Five-device challenge at 0d417fb

All 20 warm process medians passed. Four of five continuous medians
passed. Zen 4 crossed 2.60 ms during the third 960-call window and
remained above it. CUDA missed the initial median target and the
first continuous window. ROCm short-run p95 exceeded 2.70 ms.

The [challenge archive](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb)
uses one scoring revision, LeWM trained for 30 epochs on Toy Square,
strict FP32, S64 H3 K8 D64. Timing includes synchronization, input
transfers and all 64 returned costs. Every process selected candidate
26. Maximum absolute cost error was 8.392334 × 10⁻⁵. See the
[collection order and checks](performance.md#reproduce-the-five-device-challenge).

All times are ms. The first column of measurements is the median of
120 timed calls in the initial process. Warm columns take the median
of each statistic across four new processes. Continuous statistics
cover all 7,680 calls. Windows count passing medians out of eight.

| Device | Initial | Warm median / p95 | Continuous median / p95 | Windows | Goal |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CUDA](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb/cuda) | 0.365550 | 0.296718 / 0.301837 | 0.313148 / 0.363250 | 7/8 | 0.35 |
| [ROCm](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb/hip) | 1.481555 | 1.488014 / 3.045618 | 1.607678 / 1.627094 | 8/8 | 2.70 |
| [Metal](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb/apple) | 0.750042 | 0.704583 / 0.899854 | 0.737625 / 0.857958 | 8/8 | 1.50 |
| [M3 Max CPU, four workers](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb/apple) | 1.543000 | 1.545177 / 1.614146 | 1.541458 / 1.609333 | 8/8 | 2.70 |
| [Zen 4 CPU, eight workers](https://github.com/mizorewww/jepa.cpp/tree/main/bench/results/challenge/0d417fb/cpu) | 2.302312 | 2.299502 / 2.342166 | 2.691666 / 2.733543 | 2/8 | 2.60 |

### Compute gap in the same run

The [independent product probes](performance.md#check-compute-gap-evidence)
give **necessary** latency ceilings. A measured product rate is a lower
bound on possible throughput. The dense work divided by that rate is
therefore an upper bound on the compute floor. Faster probes can tighten
these limits. For Zen 4 the calculation instead uses the
[conditional eight-core peak](#a-conditional-ceiling-for-zen-4)
and [1,603,948,544 dense FLOPs](performance.md#native-scorer-work-counts).

| Device | Necessary latency for 1.5× (ms) | Continuous median / compute floor |
| --- | ---: | ---: |
| CUDA | 0.117511 | ≥ 3.997× |
| ROCm | 1.418905 | ≥ 1.699× |
| Metal | 0.599514 | ≥ 1.845× |
| M3 Max CPU | 1.445693 | ≥ 1.599× |
| Zen 4 CPU | 1.830211 | 2.206× conditional |

None of these five continuous runs meets the 1.5× dense compute goal.
The separate single-worker Zen 4 result uses a different worker count.

## Zen 4 compact attention

At `fc2e48f`, the AVX-512 scorer widens two groups of eight FP32
channels to double, accumulates 16 independent lanes and preserves the
original reduction tree. Each causal row uses a fixed loop over two or
three keys. Zero logit differences contribute exactly one. Probabilities
and the value mix stay in FP32.

Against `8f5fc4d`, the sustained median dropped 0.98%. All eight
process pairs improved, but all eight new process medians still exceeded
2.60 ms. Short p95 rose 0.19%. The [paired CPU protocol](performance.md#paired-cpu-measurements)
used 4,800 control calls before timing the 30-epoch LeWM Toy Square
strict FP32 S64 H3 K8 D64 score on eight workers. Values are pooled
synchronous median / p95 in ms.

| Phase | Calls per build | Previous | Vector reduction | Wins |
| --- | ---: | ---: | ---: | ---: |
| Short | 960 | [2.722297 / 2.774150](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-dot64-8f5fc4d.json) | [2.689782 / 2.779319](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-dot64-fc2e48f.json) | 7/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-dot64.json) | 15,360 | 2.762938 / 2.806450 | 2.735997 / 2.789999 | 8/8 |

In separate instrumented runs, median aggregate user cycles fell from
58,168,808 to 57,697,396.5. The median per-call maximum worker count
fell from 7,291,868.5 to 7,226,374.5 cycles. At an assumed 2.70 GHz,
2.60 ms allows 7,020,000 cycles per worker including scheduling overhead.
Both builds had maximum absolute reference cost error 6.1035156 × 10⁻⁵.
All 56 FP32 replay arrays matched bit for bit across two models and
1, 2, 4 and 8 workers.

The [isolated kernel](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/x86-attention-dot64.json)
uses eight groups with disjoint Q, KV and output. Each cell shows pooled
median / p95 in µs. Each process warms up 32 times and times 120 batches
of 32 calls per shape. All six output fingerprints matched across ABBA
processes. Projection, normalization and the MLP are excluded here.

| Output | Shared frames | Previous | Vector reduction |
| --- | ---: | ---: | ---: |
| Full | 2 | 1.659 / 1.767 | 1.085 / 1.093 |
| Full | 1 | 2.645 / 2.734 | 1.650 / 1.697 |
| Full | 0 | 2.721 / 2.793 | 1.702 / 1.770 |
| Last | 2 | 1.542 / 1.583 | 0.994 / 1.004 |
| Last | 1 | 1.538 / 1.545 | 0.997 / 1.006 |
| Last | 0 | 1.513 / 1.519 | 0.996 / 1.001 |

Use source roots for the two revisions and the probe from `fff5fb0`
or later on an AVX-512F and FMA host.

```sh
probe=bench/kernels/compact_attention.cpp
g++ -std=c++17 -O3 -fPIC -mavx512f -mfma "$probe" -I"$OLD" -DJEPA_BASELINE_ATTENTION -o old-att
g++ -std=c++17 -O3 -fPIC -mavx512f -mfma "$probe" -I"$NEW" -o new-att
for exe in old-att new-att new-att old-att; do taskset -c 0 "./$exe"; done
taskset -c 0-7 python bench/cpu_pair.py zen4-cpu "$MODEL" "$REFERENCE" out \
    --name dot64 --before 8f5fc4d build-before --after fc2e48f build-after \
    --compiler 'GCC 16.2.1' --team-cycles
python bench/report.py --worker-ghz 2.7 out/zen4-cpu-cycles-*.json
python bench/report.py --sustained out/sustained/*.json
```

## GPU action fusion

At `8479b72`, [one grid](performance.md#gpu-workspace-lifetimes) replaces
three launches for action encoding. Against `e2b2d75`, sustained median
latency fell 1.25% on CUDA and 0.17% on HIP. CUDA short-run p95 increased
2.41%. The small HIP gain may vary with device clocks and system load.

The workload is the 30-epoch LeWM Toy Square model, S64 H3 K8 D64,
strict FP32 with TF32 disabled. Cells show pooled synchronous full-score
median / p95 in ms. Each build contributed 480 short calls and 15,360
sustained calls per backend. Wins compare paired process medians.

| Device and phase | Split | Fused | Wins |
| --- | ---: | ---: | ---: |
| CUDA short | [0.296657 / 0.299944](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-actfusion-e2b2d75.json) | [0.296667 / 0.307186](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-actfusion-8479b72.json) | 2/4 |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-actfusion.json) | 0.321203 / 0.321604 | 0.317175 / 0.321513 | 8/8 |
| HIP short | [1.527067 / 3.137570](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-actfusion-e2b2d75.json) | [1.486696 / 3.066457](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-actfusion-8479b72.json) | 4/4 |
| [HIP sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-actfusion.json) | 1.624905 / 1.644797 | 1.622200 / 1.644717 | 7/8 |

Both sustained medians beat the absolute goals of 0.35 and 2.70 ms.
The independent product probes set necessary ceilings for the 1.5×
compute target of 0.117095 ms on CUDA and 1.415105 ms on HIP. Both
devices miss that stricter target.

Isolated action encoding used 120 device events per series, each
averaging 32 graph repetitions. In forward and reverse order, the
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-actfusion-8479b72.json)
split medians were 6.176 and 6.142 µs versus 4.512 µs for both fused runs.
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-actfusion-8479b72.json)
split medians varied from 22.461 to 13.040 µs, with fused medians of
12.450 and 11.973 µs. Each backend matched the split outputs exactly,
with maximum absolute error 1.21 × 10⁻⁶ against FP64.

Across two models, all 14 FP32 arrays per device matched the previous
build bit for bit, including iterative CEM and MPPI. Maximum reference
score errors were 8.392334 × 10⁻⁵ on CUDA and 6.1035156 × 10⁻⁵ on HIP.
Reproduce with the [GPU pair runner](performance.md#gpu-weight-reuse),
`--name actfusion --before e2b2d75 OLD --after 8479b72 NEW --sustained`.

## HIP conditioning workspace

At `e334259`, the HIP scorer [reuses attention storage](performance.md#gpu-workspace-lifetimes)
for the 192 × 64 conditioned FP32 values. The requested private device
workspace per context fell from 2,938,256 to 2,889,104 bytes, saving 48 KiB.
CUDA still requests 3,724,688 bytes. Neither number includes shared
weights or driver overhead. The context test checks the size for all
eight native scorers across creation, concurrent use and teardown.

The control at `062f019` uses the same model and reference, trained LeWM
30-epoch Toy Square S64 H3 K8 D64 with strict FP32 and TF32 disabled.
Each cell shows pooled synchronous median / p95 in ms. Wins count paired
process medians. Each build contributes 480 short and 15,360 sustained calls.

| Device and phase | Control | Reuse build | Wins |
| --- | ---: | ---: | ---: |
| HIP short | [1.487545 / 3.072514](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-condspace-062f019.json) | [1.484023 / 3.068628](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-condspace-e334259.json) | 3/4 |
| [HIP sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-condspace.json) | 1.642858 / 1.668633 | 1.637246 / 1.669085 | 7/8 |
| CUDA short | [0.296764 / 0.297225](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-condspace-062f019.json) | [0.296785 / 0.300011](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-condspace-e334259.json) | 2/4 |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-condspace.json) | 0.316692 / 0.321491 | 0.318886 / 0.321541 | 2/8 |

HIP sustained median latency fell 0.34% while p95 rose slightly.
CUDA sustained median latency rose 0.69%. Both CUDA libraries produced
the same digest across 9,392 instruction lines extracted with
`cuobjdump -sass libjepa.so | grep -E '/\*[[:xdigit:]]+\*/' | sha256sum`.
The small latency changes do not establish a general speedup. Both
sustained medians meet the absolute targets and exceed the necessary
1.5× compute ceilings of 1.401178 ms for HIP and 0.116774 ms for CUDA.

Each backend matched the previous implementation bit for bit over
14 FP32 arrays from two models, covering scores and iterative CEM and
MPPI. Maximum reference cost errors were 6.1035156 × 10⁻⁵ on HIP and
8.392334 × 10⁻⁵ on CUDA. Reproduce with the [GPU pair runner](performance.md#gpu-weight-reuse)
using `--name condspace --before 062f019 build-before --after e334259 build-after --sustained`.

## HIP prefix tile size

At `bd84800` one 32-thread wave processes 16 rows for the first
block's first two MLP windows on HIP. All other windows and CUDA use
32-row tiles. The trained LeWM 30-epoch Toy Square FP32 S64 H3 K8 D64
workload still has 1,621,443,072 useful dense FLOPs. Reducing the
executed rows from 96 and 160 to 80 and 144 saves 32 × 2 × 2 × 64 × 2048
= 16,777,216 padding FLOPs. The [bound](performance.md) excludes them.

The [control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-prefix16-062f019.json) and
[candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-prefix16-bd84800.json) kernel event medians
fell from 32.718 to 31.499 µs and 52.830 to 47.918 µs for those windows.
However, all four short and eight sustained HIP pairs had higher
synchronous medians. The reason for the discrepancy remains unresolved.
Commit `a430890` restored the original 32-row tiles.

| Archive | Control median / p95 ms | Candidate median / p95 ms |
| --- | ---: | ---: |
| HIP short | [1.480234 / 3.064712](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-prefix16-062f019.json) | [1.497241 / 3.052519](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-prefix16-bd84800.json) |
| [HIP sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-prefix16.json) | 1.638395 / 1.659570 | 1.652968 / 1.678013 |
| CUDA short | [0.296728 / 0.297164](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-prefix16-062f019.json) | [0.296743 / 0.304988](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-prefix16-bd84800.json) |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-prefix16.json) | 0.313284 / 0.316590 | 0.313323 / 0.317472 |

Use [gpu_pair.py](performance.md#gpu-weight-reuse) with
`--name prefix16 --before 062f019 build-before --after bd84800 build-after --sustained`.
Each build contributed 480 short and 15,360 sustained calls per device.
Maximum absolute cost error was 6.11 × 10⁻⁵ on HIP and 8.40 × 10⁻⁵ on
CUDA (rounded up). Two-model replay matched across all 14 FP32 arrays
per backend, including iterative CEM and MPPI.

## Zen 4 MLP reduction loop

Removing the two-way unroll request in `a9272e4` reduced the GCC 16.2.1
AVX-512 scorer object's `size` text field from 98,059 to 91,877 bytes.
The smaller loop lost seven of eight pairs in each latency phase.
Revision `9fa2b13` restored the original loop from `c9e6ab2`.

The [paired CPU protocol](performance.md#paired-cpu-measurements)
ran after 4,800 control calls on the trained 30-epoch LeWM Toy Square
FP32 S64 H3 K8 D64 workload. Times are pooled median / p95 in ms.

| Phase | Calls per build | Two-way unroll | Compiler default |
| --- | ---: | ---: | ---: |
| Short | 960 | [2.695562 / 2.763522](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-compactloop-c9e6ab2.json) | [2.728375 / 2.777278](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-compactloop-a9272e4.json) |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-compactloop.json) | 15,360 | 2.757554 / 2.813589 | 2.769165 / 2.812276 |

The [control counters](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-compactloop-c9e6ab2.json)
and [candidate counters](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-compactloop-a9272e4.json)
were collected in separate processes after wall timing. The median
aggregate user cycles fell from 58,138,773.5 to 58,131,458, while the
median busiest worker rose from 7,277,407 to 7,283,647. Both builds
selected candidate 26 with maximum absolute cost error 6.1035156 × 10⁻⁵.
Two-model replay matched across 56 FP32 arrays at 1, 2, 4 and 8 workers.

```sh
taskset -c 0-7 python bench/cpu_pair.py zen4-cpu "$MODEL" "$REFERENCE" out \
    --name compactloop --before c9e6ab2 build-before --after a9272e4 build-after \
    --compiler 'GCC 16.2.1' --team-cycles
python bench/report.py --worker-ghz 2.7 out/zen4-cpu-cycles-*.json
python bench/report.py --sustained out/sustained/*.json
```

As a separate kernel check, run `taskset -c 0 build/test-projection --profile`
in AB BA order. The two 24-row MLP process medians rose from 87.367 and
87.287 µs to 87.778 and 87.788 µs. The eight-row medians fell from
29.055 and 29.186 µs to 28.996 and 29.156 µs. All four profiles passed
the FP64 comparison with maximum absolute error 3.77254214 × 10⁻⁶.

## Final history shift on CPU

The scorer reads costs directly from the last prediction. Skipping
the final history update in `2d5de98` avoided copying 64 × 3 × 64 FP32
values (48 KiB of logical writes per score). Neither device showed a
consistent speedup. All eight sustained Apple pairs slowed down, so
`8170e49` restored the loop from `f4a7906`.

The [paired CPU protocol](performance.md#paired-cpu-measurements)
used `--name finalshift --before f4a7906 build-before --after 2d5de98 build-after`
on the strict FP32 30-epoch Toy Square LeWM workload, S64 H3 K8 D64.
Each cell shows pooled median / p95 milliseconds. The last column counts
pairs with a lower candidate median out of eight.

| Device | Calls per build | Control | Skip last shift | Wins |
| --- | ---: | ---: | ---: | ---: |
| M3 Max, four workers | 960 | [1.557396 / 1.654042](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-finalshift-f4a7906.json) | [1.565021 / 1.650208](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-finalshift-2d5de98.json) | 2 |
| [M3 Max sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-finalshift.json) | 15,360 | 1.551000 / 1.635792 | 1.564750 / 1.649375 | 0 |
| Zen 4, eight workers | 960 | [2.313829 / 2.344447](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-finalshift-f4a7906.json) | [2.311752 / 2.348968](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-finalshift-2d5de98.json) | 4 |
| [Zen 4 sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-finalshift.json) | 15,360 | 2.747816 / 2.794457 | 2.747980 / 2.793590 | 4 |

Two-model FP32 replay matched bit for bit across 98 Apple and 56 Zen 4
arrays, including scores, CEM and MPPI. Maximum absolute score error on
the trained reference was 6.87 × 10⁻⁵ on Apple and 6.11 × 10⁻⁵ on Zen 4
(rounded up). The sustained Zen 4 median exceeded 2.60 ms in both builds.

## GPU weight reuse

The [shared weights](performance.md#gpu-weight-reuse) in `0b1afd0`
reduce the cost of adding a context to a live model. The control is
`9354ef1`. Both builds score the same trained LeWM 30-epoch Toy Square
FP32 S64 H3 K8 D64 workload with TF32 disabled.

Each Python process keeps one warmed context alive. Each row pools
64 additional constructors, 64 first scores and 480 warm calls per
build across AB BA BA AB. Times are separate medians in milliseconds,
before → after. Each candidate process logged one upload and one pack,
then 17 reuses of each.

| Archive | Constructor | First score | Warm score |
| --- | ---: | ---: | ---: |
| [4090 Laptop](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-contexts-0b1afd0.json) | 2.557136 → 0.013199 | 1.067339 → 1.022957 | 0.358575 → 0.354367 |
| [4090 repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-contexts-repeat-0b1afd0.json) | 2.542589 → 0.013124 | 0.917073 → 0.882659 | 0.315741 → 0.316407 |
| [Z1 Extreme](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-contexts-0b1afd0.json) | 2.927062 → 0.030942 | 9.271428 → 8.638072 | 1.563413 → 1.553514 |
| [Z1 repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-contexts-repeat-0b1afd0.json) | 2.978772 → 0.034142 | 9.260248 → 8.663825 | 1.570375 → 1.551320 |

The first context still pays for setup. Its first CUDA score rose from
2.986 to 3.044 ms and from 2.874 to 2.980 ms. Each additional live
specialized context avoids a 5,790,720-byte upload plus 3,538,944 bytes
of CUDA panels or 3,145,728 bytes of HIP panels. These allocation sizes
exclude driver overhead. Private workspaces use 3,724,688 and 2,938,256
bytes respectively.

Native synchronous scores below show median / p95 in milliseconds.
Each build ran 480 short and 15,360 sustained calls per device. The
HIP builds used the same benchmark executable after a relink changed
its digest. All 12 paired medians per device improved, although the
short CUDA p95 rose and short HIP p95 remained above 2.70 ms.

| Device | Short control | Short shared | Sustained control | Sustained shared |
| --- | ---: | ---: | ---: | ---: |
| [4090 Laptop](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-panels.json) | [0.297187 / 0.298298](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-panels-9354ef1.json) | [0.296651 / 0.299802](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-panels-0b1afd0.json) | 0.316412 / 0.321501 | 0.313778 / 0.321352 |
| [Z1 Extreme](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-panels.json) | [1.495692 / 3.074227](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-panels-9354ef1.json) | [1.479112 / 3.052017](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-panels-0b1afd0.json) | 1.638145 / 1.661217 | 1.623027 / 1.648423 |

Both sustained medians meet the absolute challenges. The matched
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-panels-0b1afd0.json) and
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-panels-0b1afd0.json) product probes together
with earlier compatible probes put necessary ceilings for the 1.5×
dense compute target at 0.116774 and 1.401178 ms. Both medians exceed
these ceilings.

## CPU weight reuse

At `fad7768`, a second active context for the same loaded model can
[reuse packed CPU matrices](performance.md#cpu-weight-reuse). The control
at `56abf1e` packed each context independently. Every run used the same
trained LeWM 30-epoch Toy Square FP32 S64 H3 K8 D64 workload. On the new
build each process logged one creation and 17 reuses. All eight pairs
per device improved the median first score of an additional context.

Each comparison used AB BA BA AB in separate processes. Each row pools
64 first scores and 480 warm scores per build. Numbers are median / p95
in milliseconds, measured at the Python API. The warm column includes
binding overhead and is separate from the native challenge.

| Device and archive | First score before | First score after | Warm before | Warm after |
| --- | ---: | ---: | ---: | ---: |
| [M3 Max, 4 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-cpu-contexts-fad7768.json) | 1.945 / 2.473 | 1.538 / 1.742 | 1.571 / 1.679 | 1.580 / 1.667 |
| [M3 Max repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-cpu-contexts-repeat-fad7768.json) | 1.911 / 2.302 | 1.512 / 1.798 | 1.555 / 1.689 | 1.575 / 1.672 |
| [Zen 4, 8 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/x86-contexts-fad7768.json) | 7.245 / 8.080 | 3.298 / 4.832 | 2.301 / 2.348 | 2.312 / 2.339 |
| [Zen 4 repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/x86-contexts-repeat-fad7768.json) | 7.112 / 8.352 | 3.541 / 4.866 | 2.310 / 2.352 | 2.319 / 2.363 |

The first context still pays the packing cost. Its median changed from
2.647 to 3.031 ms on Apple and 13.239 to 13.787 ms on Zen 4. In the
repeat these changed from 2.307 to 2.293 ms and 14.619 to 14.049 ms.
Warm medians rose 0.38–1.23% across the four comparisons. The main
benefits are reduced startup time for additional contexts and one
3,883,520-byte matrix payload per loaded model with active CPU scorers.

Maximum absolute error was 6.866456 × 10⁻⁵ on Apple and 6.103516 × 10⁻⁵
on Zen 4. A separate two-model replay matched the previous scores and
iterative plans bit for bit across 98 FP32 arrays on Apple and 56 on Zen 4.

## Zen 4 GELU coordinates

At `4fee84b`, the [AVX-512 GELU lookup](performance.md#audit-the-avx-512-activation-cost-separately)
uses a directed FP32 addition to form the index and interval center.
The projection test checks every nonnegative FP32 encoding through 12
against the previous index and coordinate calculation. A separate GCC
16.2.1 comparison of both activation functions on the Z1 Extreme found
zero output bit differences over all 2³² input patterns. Two models also
matched across 56 FP32 arrays for scores and iterative CEM and MPPI plans
at 1, 2, 4 and 8 workers. Maximum absolute cost error against the trained
reference was 6.1035156 × 10⁻⁵.

The [control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-coordinate-0aad63b.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-coordinate-4fee84b.json)
used eight workers on CPUs 0–7, identical benchmark executables and the
strict FP32 LeWM 30-epoch Toy Square S64 H3 K8 D64 workload. A separate
4,800-call control run preceded eight short pairs, then eight sustained
pairs. Each phase used AB BA BA AB followed by the inverse. Times pool
all calls per build in milliseconds. Wins compare paired process medians.

| Calls per build | 0aad63b median | 4fee84b median | 0aad63b p95 | 4fee84b p95 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 × 120 | 2.737699 | 2.731587 | 2.787573 | 2.782914 | 3/8 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-coordinate.json) | 2.785295 | 2.774023 | 3.340831 | 3.252260 | 5/8 |

Sustained median latency fell 0.40%. All short and sustained processes
missed the 2.60 ms target. Both builds slowed late in the sustained
sequence, with the final four process medians ranging from 2.948 to
3.332 ms. Treat the small timing difference cautiously.

Separate [worker counters](performance.md#linux-cpu-team-cycles) with
the same short process order show a 0.37% reduction in median aggregate
user cycles. All eight pairs improved on this metric. The
[control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-coordinate-0aad63b.json)
used 58,451,000 total and 7,335,310 busiest-worker cycles per call,
compared with 58,233,345.5 total and 7,323,923 busiest-worker cycles for
the [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cycles-coordinate-4fee84b.json).
The [conditional 1.5× dense limit](#shared-kv-on-zen-4) remains 1.830211 ms.

In a separate [7,680-call diagnostic](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-power-coordinate-4fee84b.json),
the new build measured 2.821538 ms median and 3.155421 ms p95. With the
balanced profile on AC power, only the first two windows met 2.60 ms.
The [sampling protocol](performance.md#zen-4-power-diagnostic) trims
100 ms from each end of each window for the sensor medians.

| Calls | Median ms | GHz | PPT (W) | Tctl (°C) |
| --- | ---: | ---: | ---: | ---: |
| 1–960 | 2.3254 | 3.169 | 16.78 | 65.6 |
| 961–1,920 | 2.4957 | 2.954 | 21.89 | 70.3 |
| 1,921–2,880 | 2.6494 | 2.774 | 21.30 | 71.2 |
| 2,881–3,840 | 2.7749 | 2.654 | 20.23 | 71.6 |
| 3,841–4,800 | 2.8607 | 2.575 | 19.20 | 71.6 |
| 4,801–5,760 | 2.9734 | 2.475 | 18.30 | 71.6 |
| 5,761–6,720 | 3.0474 | 2.415 | 17.70 | 71.6 |
| 6,721–7,680 | 3.1386 | 2.346 | 17.14 | 71.4 |

## GPU conditioning

The [workspace contract](performance.md#gpu-workspace-lifetimes) lets the
GPU compiler assume four arrays are disjoint. The baseline binaries match
the [continuous runs](#continuous-scoring-on-five-devices) by SHA-256.
Both builds use strict FP32 on LeWM 30 epochs, Toy Square S64 H3 K8 D64.
The graph, arithmetic order and workspace size are unchanged.

Each short result pools four processes of 120 synchronous scores per build.
Each sustained result pools eight processes of 1,920 scores per build.
Wins count pairs with a lower process median for the new build. All times
are in milliseconds.

| Device and sample | 20609f2 median | 6f9e418 median | 20609f2 p95 | 6f9e418 p95 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| CUDA short | [0.300669](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-disjoint-20609f2.json) | [0.297603](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-disjoint-6f9e418.json) | 0.317491 | 0.300899 | 4/4 |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-disjoint.json) | 0.322940 | 0.322180 | 0.325224 | 0.323171 | 8/8 |
| ROCm short | [2.459304](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-disjoint-20609f2.json) | [2.527691](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-disjoint-6f9e418.json) | 3.662801 | 3.653734 | 3/4 |
| [ROCm sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-disjoint.json) | 2.727794 | 2.707416 | 2.900114 | 2.879676 | 6/8 |

Two other processes each used about one CPU core during the ROCm run.
The APU was on AC power with the balanced profile. Its GPU clock read
800 MHz in one spot check and 970 MHz in another. Under this load, the
pooled short median **increased 2.78%** despite three individual wins.
The sustained median fell 0.75%, but only two of eight new processes met
2.70 ms, up from one. These results do not establish a speedup on an idle APU.

CUDA median latency fell 1.02% in short runs and 0.24% in sustained runs.
A separate synthetic diagnostic found a tradeoff. CUDA history conditioning
rose from 2.720 to 2.848 µs. Attention residual conditioning fell from 2.560
to 2.464 µs, the first MLP residual from 2.752 to 2.640 µs and the final
residual from 2.112 to 1.952 µs. On HIP the corresponding medians changed
from 8.830 to 8.498, 8.980 to 8.772, 10.234 to 10.232 and 6.714 to 6.505 µs.
These are medians of two process medians per build, each using 120 device
event samples of 32 repeated launches on synthetic buffers. The archived
projection profiles exercise unchanged kernels and serve as controls.

On each backend, a separate replay with the trained model and a second
fixture matched all 14 FP32 arrays bit for bit across builds, including
CEM and MPPI at 1, 3 and 32 iterations. The maximum absolute score error
against the reference was 8.392334 × 10⁻⁵.

The [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-disjoint-6f9e418.json)
and [HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-disjoint-6f9e418.json)
product runs together with [earlier matching probes](#five-device-grouped-hip-recheck)
still exclude 1.5× the dense compute floor. Even the necessary limits of
0.116774 ms on CUDA and 1.401178 ms on HIP are below the short medians.

### ROCm repeat after background work ended

Once the two CPU jobs had exited, the Z1 Extreme repeated the same
comparison on AC power with the balanced profile. Both library digests,
the benchmark executable, model and reference match the loaded run.
Every process met the 2.70 ms median budget. The short-run p95 still
exceeded 3 ms on both builds.

| Sample | 20609f2 median | 6f9e418 median | 20609f2 p95 | 6f9e418 p95 | Wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | [1.519086](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-quiet-20609f2.json) | [1.585220](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-quiet-6f9e418.json) | 3.186862 | 3.597683 | 3/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-quiet.json) | 2.145188 | 2.146394 | 2.207490 | 2.196168 | 4/8 |

The new build's short process medians were 1.498, 1.962, 1.518 and
1.503 ms. Pooling all 480 calls raised the median 4.35% relative to the
baseline. Over 15,360 calls per build, median latency rose 0.06% and p95
fell 0.51%. The data show no consistent HIP speedup from the pointer
annotations. The two load conditions were measured at different times,
so the gap between them cannot be attributed to CPU contention alone.

The [repeat product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-quiet-6f9e418.json)
gives a necessary limit of 1.435086 ms. The earlier matching executable
still tightens it to 1.401178 ms. Even the fastest new process missed
that threshold. Maximum absolute score error was 6.1035156 × 10⁻⁵.

## Continuous scoring on five devices

One specialized process per device at `20609f2` ran 7,680 synchronous
FP32 scores on LeWM 30 epochs, Toy Square S64 H3 K8 D64. These
[continuous diagnostics](performance.md#continuous-scoring) exclude
the first call and three warmups. Each window below covers 960 consecutive
calls in that same process. The [short-run gate](#five-device-grouped-hip-recheck)
uses independent 120-call processes and a different revision.

| Device | First call (ms) | Median (ms) | p95 (ms) | Median budget (ms) | Windows within budget |
| --- | ---: | ---: | ---: | ---: | ---: |
| [RTX 4090 Laptop CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/continuous/4090-laptop-20609f2.json) | 3.006 | 0.321206 | 0.373517 | 0.35 | 7/8 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/continuous/z1-extreme-20609f2.json) | 13.757 | 1.642992 | 1.659743 | 2.70 | 8/8 |
| [M3 Max Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/continuous/m3-max-metal-20609f2.json) | 5.934 | 0.738875 | 2.195166 | 1.50 | 8/8 |
| [M3 Max CPU, four workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/continuous/m3-max-cpu-20609f2.json) | 2.414 | 1.555500 | 1.637333 | 2.70 | 8/8 |
| [Zen 4 CPU, eight workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/continuous/zen4-cpu-20609f2.json) | 6.542 | 2.704322 | 2.748683 | 2.60 | 3/8 |

The first CUDA window missed 0.35 ms, then every subsequent window
passed. Metal p95 exceeded the median budget. Zen 4 exceeded 2.60 ms
in each of the last five windows and across the entire process.
ROCm stayed within budget as its window medians rose from 1.514 to
1.651 ms. These timings alone do not identify the cause of a change.
See the separate [Zen 4 power traces](#zen-4-power-and-clocks).

| Calls | CUDA | ROCm | Metal | Apple CPU | Zen 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1–960 | 0.373 | 1.514 | 0.740 | 1.555 | 2.314 |
| 961–1,920 | 0.316 | 1.636 | 0.743 | 1.556 | 2.311 |
| 1,921–2,880 | 0.316 | 1.641 | 0.743 | 1.556 | 2.310 |
| 2,881–3,840 | 0.323 | 1.642 | 0.738 | 1.554 | 2.706 |
| 3,841–4,800 | 0.321 | 1.644 | 0.724 | 1.556 | 2.724 |
| 4,801–5,760 | 0.320 | 1.646 | 0.738 | 1.556 | 2.711 |
| 5,761–6,720 | 0.321 | 1.648 | 0.742 | 1.553 | 2.719 |
| 6,721–7,680 | 0.322 | 1.651 | 0.742 | 1.557 | 2.724 |

Apple CPU preceded Metal. Linux ran Zen 4 on CPUs 0–7, then CUDA,
then ROCm under the balanced profile. Each process verified 64 costs
and selected candidate 26. Maximum absolute error was 8.392334 × 10⁻⁵.
The ROCm library matches the [bias preload experiment](#four-channel-hip-mlp-bias-loads)
by digest. CUDA rebuilt the common GPU source. The CPU and Metal library
digests match the earlier short-run gate.

```sh
python bench/report.py --continuous bench/results/continuous/*-20609f2.json
```

## Five-device grouped HIP recheck

At `6e4afa2`, **20 of 20 warm medians passed** the absolute
[five-device test](#five-device-recheck). Each of the 25 processes
including the five initial diagnostics verified 64 costs and selected
candidate 26. The largest absolute error was 8.392334 × 10⁻⁵.
The workload was the trained 30-epoch LeWM Toy Square model, synchronous
FP32 S64 H3 K8 D64. Each process timed 120 calls after the first call
and three warmups. Warm columns show the median of each statistic
over four processes. The separate initial column also reports a process
median, with first-call latency in the linked files.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.373086](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-6e4afa2.json) | [0.299430](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-6e4afa2.json) | 0.299988 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.512952](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-6e4afa2.json) | [1.518181](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-6e4afa2.json) | 3.063198 | 2.70 | 4/4 |
| M3 Max Metal | [0.747208](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-6e4afa2.json) | [0.730771](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-6e4afa2.json) | 2.314958 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.554750](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-6e4afa2.json) | [1.565656](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-6e4afa2.json) | 1.646312 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.317287](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-6e4afa2.json) | [2.317776](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-6e4afa2.json) | 2.340978 | 2.60 | 4/4 |

On Linux the order was Zen 4, CUDA, ROCm. Zen 4 used CPUs 0–7, one
thread per core, and 360 additional scores between the initial and
warm measurements. The GPU paths ran their product probe between
phases. Apple CPU preceded Metal, each with an Apple product probe
between phases. CUDA missed the initial budget. Metal and ROCm p95
exceeded their median targets. This gate measures short runs.

All 20 warm processes missed the independent 1.5× test. Same-revision
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-6e4afa2.json),
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-6e4afa2.json) and
[Apple](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-6e4afa2.json) product measurements give
necessary median limits of 0.117101 ms on CUDA, 1.428673 ms on ROCm,
0.617479 ms on Metal and 1.467798 ms on Apple CPU.
The [conditional Zen 4 limit](#shared-kv-on-zen-4) is 1.830211 ms.
These throughput witnesses can exclude the goal but cannot certify it.

The [grouped HIP](#grouped-hip-mlp-blocks) and
[NEON cutoff](#direct-neon-gelu-cutoff) experiments used these same
HIP and Apple libraries by digest. Earlier runs of identical product
executables tighten the limits further. The last column is the reduction
required from the warm median to reach each necessary limit.
A faster product probe could increase the required reduction again.

| Device | Strongest necessary limit (ms) | Required reduction |
| --- | ---: | ---: |
| CUDA | [0.116774](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-74e0afe.json) | 61.00% |
| ROCm | [1.401178](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-short4-390cb5b.json) | 7.71% |
| Metal | [0.562641](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-bias-3343764.json) | 23.01% |
| Apple CPU | [1.223196](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-bias-3343764.json) | 21.87% |
| Zen 4 CPU | [1.830211](#shared-kv-on-zen-4) | 21.04% |

Use [compute_gap.py](performance.md#check-compute-gap-evidence) with the
matching product and score files above and pass the earlier probe as
`--also-product`. Zen 4 uses the conditional clock calculation instead.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-6e4afa2.json bench/results/z1-extreme-6e4afa2.json \
    bench/results/m3-max-metal-6e4afa2.json bench/results/m3-max-cpu-6e4afa2.json \
    bench/results/zen4-cpu-6e4afa2.json --initial bench/results/*-initial-6e4afa2.json
```

## Four-channel HIP MLP bias loads

In `0d2256f`, each HIP lane reads the four adjacent bias values of
its MLP tile before the first GELU. The source uses scalar accesses so
the bias only needs float alignment. The projection test also offsets
the bias by one float on the untimed pass. On gfx1103, AMD clang emitted
one 128-bit global load in place of four 32-bit loads. The reported
VGPR count increased from 210 to 212 with no private scratch allocation.
Forcing lower register counts in exploratory builds slowed scoring.

The [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-bias4-6e4afa2.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-bias4-0d2256f.json)
share the same executable, FP32 LeWM 30-epoch S64 H3 K8 D64 workload,
dispatch schedule and workspace. Each row pools all synchronous calls
per build. Wins count adjacent pairs with a lower process median.

| Calls per build | Baseline median / p95 (ms) | Preloaded median / p95 (ms) | Median reduction | Wins |
| --- | ---: | ---: | ---: | ---: |
| 4 × 120 | 1.514123 / 3.067476 | 1.507405 / 3.065462 | 0.44% | 4/4 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-bias4.json) | 1.665600 / 1.687569 | 1.654884 / 1.676888 | 0.64% | 8/8 |

The short p95 still exceeded 2.70 ms. The maximum absolute cost error
was 6.1035156 × 10⁻⁵ across all 64 candidates and winner 26 was unchanged.
HIP and CUDA each reproduced 14 FP32 score and planning arrays bit for
bit on the trained model and the independent fixture.

Isolated MLP timings average 32 launches per sample over 120 samples.
The 64-row median regressed slightly and the two largest shapes had
higher p95 despite lower medians.

| Rows | [Baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-bias4-6e4afa2.json) median / p95 (µs) | [Preloaded](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-bias4-0d2256f.json) median / p95 (µs) |
| --- | ---: | ---: |
| 64 | 29.8752 / 73.6355 | 29.9297 / 71.4453 |
| 96 | 32.9828 / 85.8557 | 32.9790 / 85.1356 |
| 160 | 53.3632 / 100.5663 | 51.1942 / 100.6365 |
| 192 | 60.7454 / 114.6258 | 58.5908 / 115.7366 |

The [matched throughput probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-bias4-0d2256f.json)
excludes 1.5× for all four candidate processes at 1.428442 ms.
The [earlier identical probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-short4-390cb5b.json)
tightens the necessary limit to 1.401178 ms.
Use the [paired runner](performance.md#pair-two-linux-gpu-builds) with
`--name bias4 --before 6e4afa2 build-before --after 0d2256f build-after --sustained`.

## Grouped HIP MLP blocks

Revision `005e8b1` changes the [block mapping](performance.md#experimental-gpu-scorer)
on the Z1 Extreme. Eight consecutive block indices now access the same
32-row tile and different weight partitions. The scheduler determines
physical execution order. No cross-block synchronization is required.

The [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-grouped-fb44f73.json) matches the
[five-device HIP recheck](#five-device-hip-recheck) by library and executable
digest. The [grouped build](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-grouped-005e8b1.json) adds
`hip_mlp_split_group=8` to the trace and retains 6,083,984 private bytes.
Both builds scored the trained LeWM FP32 S64 H3 K8 D64 workload.
Each row pools synchronous calls per build. Wins count adjacent pairs
with a lower process median.

| Calls per build | Baseline median / p95 (ms) | Grouped median / p95 (ms) | Median reduction | Wins |
| --- | ---: | ---: | ---: | ---: |
| 4 × 120 | 1.526385 / 3.197432 | 1.521260 / 3.068369 | 0.34% | 3/4 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-grouped.json) | 1.700506 / 1.748205 | 1.661193 / 1.682773 | 2.31% | 8/8 |

Sustained p95 fell 3.74%. The short-run p95 still exceeded 2.70 ms.
Every process checked 64 costs and selected candidate 26 with maximum
absolute error 6.1035156 × 10⁻⁵. Two-model FP32 replays of scores, CEM
and MPPI matched all 14 arrays per backend on HIP and CUDA.

Isolated MLP events show a different pattern. Median time rose at
three of four shapes. Each of 120 samples averages 32 launches.
The timing data alone cannot establish the cause of the sustained gain.

| Rows | [Baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-grouped-fb44f73.json) median / p95 (µs) | [Grouped](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-grouped-005e8b1.json) median / p95 (µs) |
| ---: | ---: | ---: |
| 64 | 30.0709 / 73.8974 | 30.1017 / 73.3476 |
| 96 | 33.3896 / 87.1088 | 33.2262 / 86.2809 |
| 160 | 53.1336 / 101.4132 | 53.3672 / 102.5415 |
| 192 | 60.4499 / 118.5767 | 61.0748 / 115.7702 |

All four grouped short medians missed the necessary 1.448411 ms
limit from the [matched probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-grouped-005e8b1.json).
An [earlier measurement](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-short4-390cb5b.json)
with the same product executable tightens this to 1.401178 ms.
Reproduce the [paired run](performance.md#pair-two-linux-gpu-builds)
with `--name grouped --before fb44f73 build-before --after 005e8b1 build-after --sustained`.

## Direct NEON GELU cutoff

At `cf34818` the M3 Max CPU compares the absolute value of the biased
input against six with the NEON absolute comparison instruction
(`FACGT` with reversed operands). The mask can execute in parallel
with the absolute value used by the polynomial. The Horner chain,
three squares and final fused subtraction retain their FP32 order.

The [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-facgt-3343764.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-facgt-cf34818.json)
used the [paired CPU protocol](performance.md#paired-cpu-measurements)
on LeWM 30 epochs, FP32 S64 H3 K8 D64, four workers. Each row pools all
synchronous calls per build. Wins count lower medians in adjacent pairs.

| Calls per build | Baseline median / p95 (ms) | Direct median / p95 (ms) | Median reduction | Wins |
| --- | ---: | ---: | ---: | ---: |
| 8 × 120 | 1.562833 / 1.656583 | 1.557334 / 1.640083 | 0.35% | 7/8 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-facgt.json) | 1.556875 / 1.642625 | 1.552791 / 1.637250 | 0.26% | 6/8 |

These are small changes. Both versions checked all 64 costs, selected
candidate 26 and had a maximum absolute error of 6.8664551 × 10⁻⁵.
The two-model CPU replay matched all 98 arrays bit for bit.

The isolated `jepa-kernel-bench` broadcast GELU measurements used
AB BA BA AB order, 20 warmups and 201 samples per process. The table
reports the median of each statistic across four processes per build.
The 36-row case regressed. This shape occurs once per worker per score.

| Rows × 2,048 | Baseline median / p95 (µs) | Direct median / p95 (µs) |
| ---: | ---: | ---: |
| 16 | 11.810 / 14.565 | 11.520 / 14.270 |
| 20 | 14.645 / 17.270 | 14.620 / 17.875 |
| 36 | 26.580 / 31.525 | 26.810 / 32.205 |
| 48 | 35.335 / 41.980 | 35.105 / 40.190 |

The [matched product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-facgt-cf34818.json)
excludes 1.5× for all eight short CPU processes at 1.451436 ms and
all four [Metal controls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-facgt-cf34818.json)
at 0.578811 ms. The same probe executable previously achieved
higher throughput. Including that measurement tightens the necessary
limits to 1.223196 ms and 0.562641 ms respectively.

```sh
python bench/cpu_pair.py m3-max-cpu model.gguf reference64.bin cpu-out \
    --name facgt --before 3343764 build-before --after cf34818 build-after \
    --compiler 'Apple clang 21.0.0 (clang-2100.5.3.3)'
python bench/compute_gap.py bench/results/apple-products-facgt-cf34818.json \
    bench/results/m3-max-cpu-facgt-cf34818.json bench/results/m3-max-metal-facgt-cf34818.json \
    --also-product bench/results/apple-products-bias-3343764.json
```

## Shared Apple projection bias loop

At `3343764` the CPU scorer uses one strided FP32 loop for dense rows,
the key/value slice of every frame and the last query of each candidate.
A separate test checks unaligned storage and untouched query slots.
The loop keeps Clang from duplicating vector code and alias checks
across the 16 and 20 row MLPs. With Apple clang 21.0.0 in Release mode,
`size` reported 75,108 → 50,236 bytes of `__TEXT` in
`CMakeFiles/jepa.dir/kernels/cpu/apple.cpp.o`. The shared library
shrank from 342,864 to 326,224 bytes. These sizes depend on the build.
The four-worker private workspace stayed at 3,465,216 bytes.

The [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-bias-dfa36c1.json) matches the earlier
[five-device run](#five-device-hip-recheck) by library and executable
digest. The [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-bias-3343764.json) used the same
benchmark, FP32 LeWM S64 H3 K8 D64 inputs and dispatch. Pooling calls
per build gives the following results. Wins compare adjacent process medians.

| Calls per build | Baseline median / p95 (ms) | Shared loop median / p95 (ms) | Wins |
| --- | ---: | ---: | ---: |
| 8 × 120 | 1.573688 / 1.668542 | 1.567562 / 1.654625 | 5/8 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-bias.json) | 1.561792 / 1.651875 | 1.562750 / 1.648958 | 4/8 |

The short median fell 0.39% and the sustained median rose 0.06%.
The benefit is smaller code. There was no consistent speedup.
All scores selected candidate 26 and the maximum CPU error was
6.8664551 × 10⁻⁵. Two models, seven worker counts and score,
CEM and MPPI replays gave 98 bitwise identical arrays.

In two ABBA-ordered runs per build of `test-apple-mlp --profile`,
the 16-row median increased from 23.791–23.875 to 25.291–25.875 µs.
The 48-row median increased from 56.875–57.041 to 57.375–58.292 µs.
The largest absolute error across all four shapes was 5.628 × 10⁻⁶.

The fastest of four [product probes](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-bias-3343764.json)
reached 1,974 GFLOP/s on four workers. This tightens the necessary
1.5× limit to 1.223196 ms. All eight CPU short medians missed it.
The [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-bias-3343764.json) also missed
its 0.562641 ms limit with a median of process medians of 0.738895 ms.
The throughput probes vary across runs, so do not attribute these
changes in the limits to the bias loop.

Repeat the [paired CPU protocol](performance.md#paired-cpu-measurements)
with `--name bias --before dfa36c1 build-before --after 3343764 build-after`.

## Five-device HIP recheck

At `fb44f73`, **20 of 20 warm medians passed** the absolute
[five-device test](#five-device-recheck). Each of the 25 processes
including the five initial diagnostics verified 64 costs and selected
candidate 26. The largest absolute error was 8.392334 × 10⁻⁵.
The workload was the trained 30-epoch LeWM Toy Square model, synchronous
FP32 S64 H3 K8 D64. Each process timed 120 calls after the first call
and three warmups. Warm columns show the median of each statistic
over four processes. The separate initial column also reports a process
median, with first-call latency in the linked files.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.373433](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-fb44f73.json) | [0.298988](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-fb44f73.json) | 0.306310 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.551314](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-fb44f73.json) | [1.553249](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-fb44f73.json) | 3.092313 | 2.70 | 4/4 |
| M3 Max Metal | [0.743062](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-fb44f73.json) | [0.738271](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fb44f73.json) | 2.252416 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.570146](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-fb44f73.json) | [1.565343](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fb44f73.json) | 1.666583 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.314820](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-fb44f73.json) | [2.330675](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-fb44f73.json) | 2.365799 | 2.60 | 4/4 |

On Linux the order was Zen 4, CUDA, ROCm. Zen 4 used CPUs 0–7, one
thread per core, and 360 additional scores between the initial and
warm measurements. The GPU paths ran their product probe between
phases. Apple CPU preceded Metal, each with an Apple product probe
between phases. CUDA missed the initial budget. Metal and ROCm p95
exceeded their median targets. This gate measures short runs.

All 20 warm processes missed the independent 1.5× test. Same-revision
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-fb44f73.json),
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-fb44f73.json) and
[Apple](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-fb44f73.json) product measurements give
necessary median limits of 0.117681 ms on CUDA, 1.417712 ms on ROCm,
0.628362 ms on Metal and 1.446467 ms on Apple CPU.
The [conditional Zen 4 limit](#shared-kv-on-zen-4) is 1.830211 ms.
These throughput witnesses can exclude the goal but cannot certify it.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-fb44f73.json bench/results/z1-extreme-fb44f73.json \
    bench/results/m3-max-metal-fb44f73.json bench/results/m3-max-cpu-fb44f73.json \
    bench/results/zen4-cpu-fb44f73.json --initial bench/results/*-initial-fb44f73.json
```

## HIP direct MLP weights

On the Z1 Extreme, each thread now reads a vector of weights directly
and reuses it across eight rows. Only activations use shared memory.
The [kernel](performance.md) retains the FP32
accumulation order, GELU and 16 partitions. The private workspace
remains 6,083,984 bytes.

The same executable alternated the [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-direct-74e0afe.json)
and [direct loads](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-direct-fb44f73.json) on the trained
LeWM FP32 S64 H3 K8 D64 workload. Each row pools synchronous scores
per build. Wins count pairs with a lower process median.

| Calls per build | Baseline median / p95 (ms) | Direct median / p95 (ms) | Median reduction | Wins |
| --- | ---: | ---: | ---: | ---: |
| 4 × 120 | 1.594862 / 3.243214 | 1.530076 / 3.198563 | 4.06% | 4/4 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-direct.json) | 1.822349 / 1.852454 | 1.696697 / 1.751071 | 6.90% | 8/8 |

All 64 costs were checked, with maximum absolute error 6.103516 × 10⁻⁵
and winner 26. All four short direct medians exceeded the 1.427437 ms
necessary limit from the [paired product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-direct-fb44f73.json).

Device events isolate the MLP. Each of 120 samples averages 32 launches.
The 192-row median fell 21.96%. The full score includes the other kernels,
transfers and synchronization.

| Rows | [Baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-direct-74e0afe.json) median / p95 (µs) | [Direct](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-direct-fb44f73.json) median / p95 (µs) |
| ---: | ---: | ---: |
| 64 | 32.3369 / 83.9119 | 29.8920 / 73.8981 |
| 96 | 34.8107 / 92.3229 | 32.8793 / 85.3326 |
| 160 | 59.7103 / 111.1554 | 52.8585 / 101.2581 |
| 192 | 76.7919 / 120.3588 | 59.9282 / 115.1019 |

## Five-device workspace recheck

At `74e0afe`, **20 of 20 warm medians passed** the absolute
[five-device test](#five-device-recheck). Each of the 25 processes
including the five initial diagnostics verified 64 costs and selected
candidate 26. The largest absolute error was 8.392334 × 10⁻⁵.
The workload was the trained 30-epoch LeWM Toy Square model, synchronous
FP32 S64 H3 K8 D64. Each process timed 120 calls after the first call
and three warmups. Warm columns show the median of each statistic
over four processes. The separate initial column also reports a process
median, with first-call latency in the linked files.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.373310](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-74e0afe.json) | [0.298920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-74e0afe.json) | 0.300376 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.588843](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-74e0afe.json) | [1.590594](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-74e0afe.json) | 3.231529 | 2.70 | 4/4 |
| M3 Max Metal | [0.739958](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-74e0afe.json) | [0.742469](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-74e0afe.json) | 2.951146 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.572917](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-74e0afe.json) | [1.570625](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-74e0afe.json) | 1.651813 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.328399](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-74e0afe.json) | [2.326429](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-74e0afe.json) | 2.367192 | 2.60 | 4/4 |

On Linux the order was Zen 4, CUDA, ROCm. Zen 4 used CPUs 0–7, one
thread per core, and 360 additional scores between the initial and
warm measurements. The GPU paths ran their product probe between
phases. Apple CPU preceded Metal, each with an Apple product probe
between phases. CUDA missed the initial budget. Metal and ROCm p95
exceeded their median targets. This gate measures short runs.

All 20 warm processes missed the independent 1.5× test. Same-revision
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-74e0afe.json),
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-74e0afe.json) and
[Apple](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-74e0afe.json) product measurements give
necessary median limits of 0.116774 ms on CUDA, 1.436061 ms on ROCm,
0.619768 ms on Metal and 1.470845 ms on Apple CPU.
The [conditional Zen 4 limit](#shared-kv-on-zen-4) is 1.830211 ms.
These throughput witnesses can exclude the goal but cannot certify it.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-74e0afe.json bench/results/z1-extreme-74e0afe.json \
    bench/results/m3-max-metal-74e0afe.json bench/results/m3-max-cpu-74e0afe.json \
    bench/results/zen4-cpu-74e0afe.json --initial bench/results/*-initial-74e0afe.json
```

## Zen 4 power and clocks

The [short run](#five-device-workspace-recheck) passed on Zen 4.
Two separate continuous runs of 7,680 calls on the same library
exceeded 2.60 ms. Both used AC power, the balanced firmware profile,
the powersave governor and balance_performance EPP. Neither changed
the machine policy. The [first run](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-power-74e0afe.json)
had median / p95 of 2.722653 / 2.766384 ms and the
[repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-power-repeat-74e0afe.json)
had 2.735176 / 2.826815 ms. Both selected candidate 26.

Each cell gives first / repeat medians from the
[window protocol](performance.md#zen-4-power-diagnostic).

| Calls | Score (ms) | Frequency (GHz) | PPT (W) | Tctl (°C) |
| --- | ---: | ---: | ---: | ---: |
| 1–960 | 2.335 / 2.325 | 3.169 / 3.193 | 16.52 / 16.99 | 41.4 / 42.1 |
| 961–1,920 | 2.333 / 2.355 | 3.169 / 3.219 | 23.72 / 23.79 | 49.1 / 49.8 |
| 1,921–2,880 | 2.332 / 2.352 | 3.174 / 3.228 | 24.80 / 24.81 | 53.4 / 53.8 |
| 2,881–3,840 | 2.724 / 2.738 | 2.715 / 2.775 | 22.88 / 22.68 | 55.4 / 55.8 |
| 3,841–4,800 | 2.747 / 2.761 | 2.695 / 2.755 | 20.35 / 20.32 | 55.5 / 56.0 |
| 4,801–5,760 | 2.733 / 2.762 | 2.715 / 2.755 | 20.04 / 20.04 | 56.9 / 57.5 |
| 5,761–6,720 | 2.743 / 2.766 | 2.699 / 2.755 | 20.01 / 20.01 | 58.4 / 59.0 |
| 6,721–7,680 | 2.728 / 2.760 | 2.715 / 2.755 | 20.00 / 20.00 | 59.9 / 60.5 |

In both runs the fourth window crossed the latency budget as
frequency declined. Average PPT settled near 20 W as Tctl continued
to rise. These observations agree with the earlier [worker cycle
measurements](#zen-4-worker-running-time). They do not identify
which firmware limit or scheduling decision changed the clock.

## Metal private workspace

At `1fa29f5` the [Metal scorer](performance.md#metal-private-buffers)
reuses the two temporary action tiles on every path. The table counts
requested private buffer bytes per context, excluding shared weights,
command buffers, inputs and planning data. It does not measure RSS.

| M3 Max path | Before (KiB) | After (KiB) | Saved (KiB) |
| --- | ---: | ---: | ---: |
| FP32 fused attention | 2,952 | 2,688 | 264 |
| FP32 persistent rollout | 3,528 | 3,264 | 264 |
| Packed F16, Q8_0 or Q4_0 | 5,064 | 4,032 | 1,032 |

For the 30-epoch LeWM Toy Square FP32 S64 H3 K8 D64 synchronous score,
each build ran four 120-call processes in AB BA BA AB order and four
more with reversed order. Values are pooled median / p95 in ms.
Each linked archive includes the first call and all steady-state samples.

| Mode and revision | Forward | Reverse | Combined |
| --- | ---: | ---: | ---: |
| Specialized `6e6ecf7` | [0.711521 / 1.746666](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-workspace-6e6ecf7.json) | [0.748625 / 1.897000](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-workspacerev-6e6ecf7.json) | 0.725000 / 1.835708 |
| Specialized `1fa29f5` | [0.706896 / 2.045334](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-workspace-1fa29f5.json) | [0.742063 / 2.221333](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-workspacerev-1fa29f5.json) | 0.715000 / 2.136500 |
| Persistent `6e6ecf7` | [1.434458 / 2.776125](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-persistent-workspace-6e6ecf7.json) | [1.469667 / 3.001416](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-persistent-workspacerev-6e6ecf7.json) | 1.456646 / 2.913542 |
| Persistent `1fa29f5` | [1.435479 / 2.914500](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-persistent-workspace-1fa29f5.json) | [1.462063 / 2.860583](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-persistent-workspacerev-1fa29f5.json) | 1.450854 / 2.909708 |

The specialized median fell 1.38% while **p95 rose 16.39%**.
Both orders showed the tail regression. Persistent p95 moved in
opposite directions between orders. This change saves memory.
The measurements do not establish an improvement in tail latency
or attainment of the 1.5× bound.

Both builds selected candidate 26. Maximum absolute error across the
64 costs was 8.392334 × 10⁻⁵ for specialized and 9.9182129 × 10⁻⁵ for
persistent. Both modes reproduced all 14 FP32 score and resident plan
arrays bit for bit on the trained and generated models. Separate test
builds forced direct encoding, split attention and both together.
Each matched the specialized baseline. The packed fixture reproduced
all 21 arrays across three formats. Decoding each packed model
independently gave zero maximum cost difference on the packed score test.

To replay with the two release libraries, run the following for each
mode. Use only specialized mode for packed models.

```sh
for mode in specialized persistent
do
    python tests/cpu_replay.py --device MTL0 --mode "$mode" \
        before/libjepa.dylib after/libjepa.dylib trained.gguf build/sample/score64/model.gguf
done
```

## Rejected NEON GELU fit

The [direct tail experiment](https://github.com/mizorewww/jepa.cpp/commit/b78fa04)
saved two FP32 operations per activation by evaluating a degree-eight
polynomial in the input magnitude and folding the half factor into its
coefficients. It changed the first planned action after repeated updates.
Commit `02e6d0a` restored the original kernel. **These timings do not
describe the current implementation.**

The active interval test against FP64 erfc improved from 2.439 × 10⁻⁷ to
2.433 × 10⁻⁷ peak error and from 6.360 × 10⁻⁸ to 6.103 × 10⁻⁸ RMS.
Across four processes per build in AB BA AB BA order, the median of
the broadcast GELU kernel medians fell from 11.73 to 10.73 µs for 16
rows and 35.13 to 31.90 µs for 48. The corresponding medians of p95
fell from 14.67 to 13.52 µs and 41.84 to 37.06 µs.

The [CPU protocol](performance.md#paired-cpu-measurements) used Apple
M3 Max, four workers and the trained LeWM 30-epoch Toy Square model,
synchronous FP32 S64 H3 K8 D64. Pooled median / p95 in ms follow.

| Build | 8 × 120 calls | [8 × 1,920 calls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-tail.json) |
| --- | ---: | ---: |
| [Baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-tail-e584d11.json) | 1.568709 / 1.666250 | 1.560334 / 1.644959 |
| [Rejected fit](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-tail-b78fa04.json) | 1.516438 / 1.609334 | 1.515667 / 1.595875 |

Both builds selected candidate 26 with maximum absolute error
6.8664551 × 10⁻⁵ across the 64 reference costs. All eight short
candidate runs missed the [necessary product threshold](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-tail-b78fa04.json)
of 1.451929 ms for 1.5×. The [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-tail-b78fa04.json)
used the same candidate library.

Replay used the trained and generated score models, all seven Apple
worker counts and seed 12. The winner was stable for all 140 score
inputs across these configurations. The maximum absolute cost difference
between builds was 9.918213 × 10⁻⁵. **50 of 98 arrays differed.**
The table shows the maximum absolute difference in the first action
over both models and all worker counts.

| Iterations | CEM | MPPI |
| ---: | ---: | ---: |
| 1 | 0 | 0.00006360 |
| 3 | 0 | 0.00006193 |
| 32 | 0.010819 | 5.442801 |

The largest MPPI difference occurred on the trained model. The CEM
difference occurred on the fixture. This comparison measures replay
stability. It does not establish which plan has better control quality.
To reproduce, build `e584d11` and `b78fa04` with Apple scoring enabled
and run the following from `0d56b7c` or later. Expect a nonzero exit.
Replacing the second library with the restored build gives 98 bitwise
matches.

```sh
python tests/cpu_replay.py before/libjepa.dylib candidate/libjepa.dylib \
    trained.gguf build/sample/score64/model.gguf
```

## CPU projection storage

The [native CPU allocation](performance.md#cpu-projection-storage)
dropped by **96 KiB per context**. Two [64, 3, 64] FP32 arrays now
share storage with attention and MLP temporaries. The requested payload
fell from 3,563,520 to 3,465,216 bytes on four Apple workers and
from 2,408,448 to 2,310,144 bytes on eight Zen 4 workers. Each test
also checks the footprint independently from the dimensions.

The [paired runner](performance.md#paired-cpu-measurements) used
the same executable for both revisions on each machine. Each build ran
8 × 120 short calls followed by 8 × 1,920 sustained calls, alternating
builds in both phases. Zen 4 used logical CPUs 0–7. The table gives
pooled median / p95 in ms for the synchronous 30-epoch LeWM Toy Square
FP32 S64 H3 K8 D64 score.

| Device and sample set | Original (58be583) | Reused (5ab3f21) | Faster pairs for 5ab3f21 |
| --- | ---: | ---: | ---: |
| M3 Max CPU, short | [1.559125 / 1.657000](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-scratch-58be583.json) | [1.563354 / 1.658750](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-scratch-5ab3f21.json) | 3/8 |
| [M3 Max CPU, sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-scratch.json) | 1.557125 / 1.643417 | 1.557042 / 1.648333 | 3/8 |
| Zen 4 CPU, short | [2.324428 / 2.374479](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-scratch-58be583.json) | [2.328565 / 2.360313](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-scratch-5ab3f21.json) | 2/8 |
| [Zen 4 CPU, sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-scratch.json) | 2.742173 / 2.789827 | 2.750292 / 2.794705 | 1/8 |

Short medians increased 0.27% on Apple and 0.18% on Zen 4. Sustained
Apple median changed by less than 0.01% and Zen 4 rose 0.30%. Both
builds passed every short median budget and missed all eight sustained
Zen 4 budgets. The [Apple product control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-scratch-5ab3f21.json)
excludes 1.5× in all eight new short processes, with a necessary ceiling
of 1.466720 ms. Zen 4 missed its [conditional threshold](#shared-kv-on-zen-4)
of 1.830211 ms. A separate [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-scratch-5ab3f21.json)
used the same Apple library.

All processes verified all 64 costs and chose candidate 26. Maximum
absolute errors were 0.00006867 on Apple and 0.00006104 on Zen 4.
Score and planner replays were bitwise identical across the two builds
on both the trained model and the fixture. This covered 98 Apple and
56 Zen 4 FP32 arrays, including CEM and MPPI with 1, 3 and 32 iterations.
Address and undefined behavior checks covered the native scoring kernels
at all supported worker counts and the compact attention aliasing tests.

## Five-device recheck after GPU projection changes

At `93c8da1`, 18 of 20 warm processes passed the absolute median
budgets in the [five-device protocol](#five-device-recheck). The
[CUDA attention](#cuda-attention-channel-vectors) and
[HIP output](#hip-attention-output-projection) libraries match their
paired experiments by SHA-256. Apple CPU, Metal and Zen 4 match the
[shared KV round](#five-device-recheck-with-shared-kv). All 25 processes
verified 64 costs and selected candidate 26 with maximum absolute
error below 0.000084.

Each initial process measured 120 calls after its first call and
three warmups. Warm columns give the median of each statistic across
four additional processes per device. The initial process is diagnostic.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Budget (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.372688](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-93c8da1.json) | [0.299689](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-93c8da1.json) | 0.306855 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.581910](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-93c8da1.json) | [1.586058](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-93c8da1.json) | 3.225928 | 2.70 | 4/4 |
| M3 Max Metal | [0.748584](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-93c8da1.json) | [0.734740](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-93c8da1.json) | 2.296771 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.570979](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-93c8da1.json) | [1.562396](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-93c8da1.json) | 1.656521 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.307955](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-93c8da1.json) | [2.630267](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-93c8da1.json) | 2.748835 | 2.60 | 2/4 |

CUDA exceeded its budget in the initial process. Zen 4 warm medians
rose from 2.315093 through 2.574807 and 2.685727 to 2.707583 ms.
The last two misses fail the challenge. The ROCm and Metal p95
values also exceed the median budgets, which do not gate p95.

For 1.5×, the same revision's [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-93c8da1.json),
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-93c8da1.json) and
[Apple](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-93c8da1.json) product controls require
at most 0.117207 ms on CUDA, 1.419081 ms on HIP, 0.597791 ms on
Metal and 1.455726 ms on Apple CPU. These are necessary conditions
derived from measured throughput. The [conditional Zen 4 threshold](#shared-kv-on-zen-4)
is 1.830211 ms. All 20 warm processes missed these criteria.

The audit exits with status 1 for the two Zen 4 misses.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-93c8da1.json bench/results/z1-extreme-93c8da1.json \
    bench/results/m3-max-metal-93c8da1.json bench/results/m3-max-cpu-93c8da1.json \
    bench/results/zen4-cpu-93c8da1.json --initial bench/results/*-initial-93c8da1.json
```

## CUDA attention channel vectors

On the RTX 4090 Laptop the fused attention kernel keeps each group
of four input channels together from global memory through the shared
tile. The SM 89 build uses 48 registers per thread, up from 40.
Both layouts use 12 KiB of shared memory per block and zero local
memory according to `cuobjdump --dump-resource-usage`. The first
six warps now write one vector each per lane in place of four scalar
stores. The FP32 multiplication and addition order is unchanged.

| Attention rows | [Transposed median / p95 in µs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-vectors-7d36438.json) | [Contiguous median / p95 in µs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-vectors-b8a150e.json) |
| --- | ---: | ---: |
| 192 | 3.424 / 3.456 | 3.360 / 3.360 |
| 64 | 3.232 / 3.264 | 3.072 / 3.072 |

Each event profile contains 120 samples of 32 launches per shape.
CUDA Compute Sanitizer reported no memory errors on the scorer and
no shared memory hazards on the fused attention projection tests.

| Synchronous scores, pooled median / p95 in ms | [7d36438](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-vectors-7d36438.json) | [b8a150e](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-vectors-b8a150e.json) | Faster pairs for b8a150e |
| --- | ---: | ---: | ---: |
| Short, 4 × 120 calls per build | 0.303173 / 0.305468 | 0.299807 / 0.316238 | 4/4 |
| [Sustained, 8 × 1,920 calls per build](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-vectors.json) | 0.324283 / 0.328842 | 0.323201 / 0.324984 | 7/8 |

The paired scorer ran the 30-epoch Toy Square LeWM S64 H3 K8 D64
workload with TF32 disabled. Every process checked all 64 costs and
selected candidate 26. Maximum absolute error was 0.00008393. The
short median fell 1.11% but short p95 increased 3.53%. Sustained
median and p95 fell 0.33% and 1.17%. All process medians passed
0.35 ms. The [product controls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-vectors-b8a150e.json)
exclude 1.5× for all four short processes with contiguous inputs.
The necessary threshold was at most 0.117241 ms.

```sh
python bench/gpu_pair.py 4090-laptop model.gguf reference64.bin vectors-run \
    --name vectors --compiler 'GCC 16.2.1 + NVCC 13.5' \
    --before 7d36438 build-before --after b8a150e build-after --sustained
python bench/report.py --require-target vectors-run/4090-laptop-*.json
python bench/report.py --sustained vectors-run/sustained/*.json
python bench/compute_gap.py vectors-run/cuda-products-vectors-b8a150e.json \
    vectors-run/4090-laptop-vectors-b8a150e.json
```

## HIP attention output projection

On the Z1 Extreme, [the new HIP tile](performance.md#gpu-workspace-lifetimes)
halves the number of shared memory loading stages in each attention output
split. It keeps the same eight FP32 splits, reduction order and 6,083,984
bytes of workspace. Both builds checked the same LeWM 30-epoch Toy Square
S64 H3 K8 D64 workload with an identical benchmark executable.

| Device events, median / p95 in µs | [d566507](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-output-d566507.json) | [61bc682](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-output-61bc682.json) |
| --- | ---: | ---: |
| 64 rows | 5.024 / 5.092 | 5.120 / 5.249 |
| 192 rows | 7.508 / 7.871 | 6.840 / 6.907 |

Each entry uses 120 event samples of 32 launches. The 192-row median
fell 8.9% while the 64-row median rose 1.9%. The largest absolute
error across the independent kernel checks was 0.00001522 for both builds.

| Synchronous scores, pooled median / p95 in ms | [d566507](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-output-d566507.json) | [61bc682](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-output-61bc682.json) | Faster pairs for 61bc682 |
| --- | ---: | ---: | ---: |
| Short, 4 × 120 calls per build | 1.728075 / 3.256727 | 1.592932 / 3.245506 | 4/4 |
| [Sustained, 8 × 1,920 calls per build](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-output.json) | 1.824929 / 1.853407 | 1.818478 / 1.862785 | 7/8 |

The short baseline had process medians of 1.617, 1.768, 1.612 and
1.612 ms. The pooled median includes the slower process and is sensitive
to the distribution of short calls. The sustained median fell only 0.35%
and sustained p95 increased 0.51%. The last pair favored the baseline.
All processes verified 64 costs, selected candidate 26 and reported
maximum absolute error 0.00006104. The absolute median target passed.
The [product measurements](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-output-61bc682.json)
exclude 1.5× for each of the four new short processes. Meeting that
criterion would require at most 1.432432 ms under this control.

```sh
python bench/gpu_pair.py z1-extreme model.gguf reference64.bin output-run \
    --name output --compiler 'GCC 16.2.1 + HIP 7.17.0, AMD clang 24.0.0git' \
    --before d566507 build-before --after 61bc682 build-after --sustained
python bench/report.py --require-target output-run/z1-extreme-*.json
python bench/report.py --sustained output-run/sustained/*.json
python bench/compute_gap.py output-run/hip-products-output-61bc682.json \
    output-run/z1-extreme-output-61bc682.json
```

## CUDA and HIP workspace reuse

The specialized scorer [reuses temporary arrays](performance.md#gpu-workspace-lifetimes)
within each context. CUDA workspace fell from 7,542,160 to 7,263,632 bytes
(272 KiB saved). HIP fell from 6,952,336 to 6,083,984 bytes (848 KiB saved).
These figures exclude weights, pinned host buffers and driver allocations.

The table uses synchronous LeWM 30-epoch Toy Square FP32 S64 H3 K8 D64
scores with TF32 disabled on CUDA. Each cell gives pooled median / p95
in ms. Short runs have 4 × 120 samples per build and sustained runs have
8 × 1,920. All processes chose candidate 26. Maximum absolute error
against the 64 reference costs stayed at 0.00008393 on CUDA and
0.00006104 on HIP.

| Device and sample set | Original (96e5e51) | Reused (fc4920b) |
| --- | ---: | ---: |
| RTX 4090 Laptop, short | [0.300114 / 0.313168](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-scratch-96e5e51.json) | [0.303896 / 0.316474](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-scratch-fc4920b.json) |
| [RTX 4090 Laptop, sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-scratch.json) | 0.321874 / 0.324589 | 0.322095 / 0.324830 |
| Z1 Extreme, short | [1.677203 / 3.278844](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-scratch-96e5e51.json) | [1.645469 / 3.260890](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-scratch-fc4920b.json) |
| [Z1 Extreme, sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-scratch.json) | 1.878182 / 1.905505 | 1.834872 / 1.865457 |

CUDA median latency increased by 1.26% short and 0.07% sustained.
HIP median latency fell by 1.89% short and 2.31% sustained. The HIP
short p95 still exceeded 3 ms. The absolute median budgets passed
in every process. The [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-scratch-fc4920b.json)
and [HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-scratch-fc4920b.json) product controls
exclude 1.5× in all short processes of the updated build. Necessary
latencies were at most 0.117050 and 1.439195 ms respectively.

To reproduce, use the [paired runner](performance.md) with
`--name scratch --before 96e5e51 build-before --after fc4920b build-after --sustained`.

## CUDA MLP double buffering

We compared [53779c7](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-stages-53779c7.json) with
[84e6300](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-stages-84e6300.json) on the RTX 4090 Laptop
using the FP32 LeWM 30-epoch S64 H3 K8 D64 workload. TF32 was disabled.
The SM 89 fused MLP went from 15 to 8 block barriers in the compiled
code. Shared memory rose from 15,872 to 22,528 bytes per block.
Registers per thread rose from 79 to 92. Neither kernel used local
memory according to `cuobjdump --dump-resource-usage`.

| Fused MLP rows | [Single slot (µs)](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-stages-53779c7.json) | [Two slots (µs)](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-stages-84e6300.json) |
| ---: | ---: | ---: |
| 64 | 3.869 | 3.712 |
| 96 | 5.632 | 5.535 |
| 160 | 7.581 | 7.488 |
| 192 | 7.7725 | 7.552 |

Kernel medians use 120 GPU event samples of 32 launches each.
Compute Sanitizer racecheck and synccheck reported no hazards or errors
on `fused_ffn` in `test-gpu-projection`. The projection suite's maximum
absolute error against the FP64 oracle was 0.00001522. All 14 FP32
score, CEM and MPPI arrays matched bit for bit across two models.
The HIP build retained the single slot and its library SHA-256 matched
the [earlier HIP binary](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-7bb4c7c.json).

| Synchronous score, ms | Median before | Median after | p95 before | p95 after | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 0.304895 | 0.300116 | 0.306999 | 0.305105 | 4/4 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-stages.json) | 0.323189 | 0.321446 | 0.329691 | 0.324091 | 8/8 |

Short scores pool 480 samples per version in AB BA BA AB order.
Sustained scores repeat the sequence in reverse assignment for
15,360 samples per version. Median latency fell 1.57% on short runs
and 0.54% on sustained runs. The median of the four individual short
p95 values rose from 0.305121 to 0.312695 ms even though the pooled
p95 improved. Every process verified all 64 costs, selected candidate
26 and had maximum absolute error 0.00008393. The unchanged work count
and [product controls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-stages-84e6300.json) rule
out 1.5× for all four short processes (necessary ceiling 0.117081 ms).

```sh
python bench/gpu_pair.py 4090-laptop model.gguf reference64.bin stages-out \
    --name stages --compiler "GCC 16.2.1 + NVCC 13.5" \
    --before 53779c7 build-before --after 84e6300 build-after
```

## Shared action history on M3 Max

The `act16` experiment compares `ef4c1d4` with `b7cf673` on the frozen
30-epoch LeWM workload (FP32, S64 H3 K8 D64). All runs checked 64 costs
and selected candidate 26. The new tile saves 392 KiB per context across
two 64-channel buffers and two 384-channel modulation buffers. It leaves
the 102-command schedule intact.

| Synchronous score, ms | Before | Shared history |
| --- | ---: | ---: |
| Metal, first order | 0.7264 | 0.7338 |
| Metal, reversed order | 0.7163 | 0.7170 |
| Metal, sustained median | 0.7298 | 0.7314 |
| Metal, sustained p95 | 2.8649 | 2.5803 |
| Persistent Metal | 1.4721 | 1.4724 |
| CPU control, four workers | 1.5877 | 1.5955 |

Short rows use the median of four process medians per revision, 120
calls each. Sustained rows pool four processes of 1,920 calls per
revision. Across both short orders the median process p95 increased
from 2.6650 to 2.7148 ms. The sustained p95 improvement did not repeat
in short runs. Isolated preparation, action and modulation medians fell
from 1.947, 3.698 and 6.155 µs to 1.783, 3.602 and 5.851 µs. The
memory saving is measurable, with no demonstrated full-score speedup.

The independent FP32 product rate and [useful work](performance.md)
give a necessary threshold of at most 0.6112 ms for the 1.5× goal.
All eight short Metal medians miss it. A higher peak would tighten it.

```sh
python bench/compute_gap.py bench/results/apple-products-act16-b7cf673.json \
    bench/results/m3-max-metal-act16-b7cf673.json
```

## Zen 4 worker running time

The [paired run at 567dfa3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-team-567dfa3.json)
repeated the [worker cycle protocol](#zen-4-worker-cycles) with
[per-task event running time](performance.md#linux-cpu-team-cycles).
The runtime library digest was unchanged. Each phase used eight ordinary
and eight instrumented processes with 120 warm scores per process.
The same workload ran for 4,800 calls between phases. All calls chose
candidate 26 with maximum absolute error 0.00006104 across the 64 costs.

| Phase | Ordinary median / p95 (ms) | Ordinary passes | Instrumented median / p95 (ms) | Mean cycles per worker | Mean running ms per worker | User cycles per running ns |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Before | 2.315278 / 2.355793 | 8/8 | 2.320577 / 2.395306 | 7,301,906 | 2.302580 | 3.17089 |
| After | 2.706877 / 2.777478 | 0/8 | 2.708421 / 2.833743 | 7,308,071 | 2.678841 | 2.72780 |

Worker columns give medians of the per-call averages over eight tasks.
For the last column each call contributes total user cycles divided by
total event running time. Average cycles per worker rose only 0.08%,
while the running time grew by 0.376 ms. Most of the extra elapsed
time therefore accrued while tasks were on CPU. This is consistent with
a lower sustained clock. The counters alone cannot identify a thermal
or power limit. At the later observed rate an ideal 2.60 ms window
allows about 7.09 million user cycles per worker before synchronization
and scheduling gaps. Instrumented processes are excluded from the
[latency challenge](#five-device-latency-challenge).

## Zen 4 worker cycles

The [cycle archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-team-db75d9e.json)
at `db75d9e` uses the same library digest as the [shared KV scorer](#shared-kv-on-zen-4).
Eight workers ran on CPUs 0–7, one logical CPU per core. We used the
FP32 LeWM 30-epoch S64 H3 K8 D64 profile and checked all 64 costs and
winner 26. Maximum absolute error was 0.00006104.

For each phase we ran ordinary (A) and [instrumented](performance.md#linux-cpu-team-cycles)
(B) processes in order AB BA BA AB followed by BA AB AB BA.
Each cell aggregates 960 warm calls across eight processes. A separate
4,800-call run of the same workload separated the phases.

| Phase | Mode | Median ms | p95 ms | Median total cycles | Median busiest worker cycles |
| --- | --- | ---: | ---: | ---: | ---: |
| Before | Ordinary | 2.326860 | 2.352427 | — | — |
| Before | Counters | 2.328247 | 2.396799 | 58,421,353 | 7,326,873.5 |
| After | Ordinary | 2.716537 | 2.761966 | — | — |
| After | Counters | 2.715661 | 2.824362 | 58,432,673 | 7,327,370 |

The [dense schedule](performance.md#native-scorer-work-counts) uses
1,603,948,544 FLOPs. At [32 FP32 FLOPs per core cycle](#a-conditional-ceiling-for-zen-4),
the minimum aggregate work is 50,123,392 core cycles, or 6,265,424
per equal shard. After sustained load the observed ratios were **1.166×**
for total user cycles and **1.169×** for the busiest worker. Aggregate
cycles rose 0.02% while ordinary median wall time rose 16.75%.
This pattern is consistent with the earlier [clock observation](#zen-4-frequency-during-continuous-scoring).
The experiment did not track instantaneous frequencies or power limits.

At the measured 7,327,370 cycles, a worker would need about 2.82 GHz
to finish in 2.60 ms even without descheduling. The ordinary sustained
median missed both 2.60 ms and the conditional 1.830211 ms wall-time
threshold. The cycle ratios do not establish either latency target.

## Five-device recheck with shared KV

At `7bb4c7c` all five targets repeated the [same protocol](#five-device-recheck-with-shared-history).
Replace `a6d8b52` with `7bb4c7c` in the audit command below.
Each process verified the 64 FP32 costs and selected candidate 26.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.378584](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-7bb4c7c.json) | [0.304928](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-7bb4c7c.json) | 0.305159 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.652058](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-7bb4c7c.json) | [1.667204](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-7bb4c7c.json) | 3.252045 | 2.70 | 4/4 |
| M3 Max Metal | [0.741437](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-7bb4c7c.json) | [0.724604](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-7bb4c7c.json) | 2.310147 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.555854](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-7bb4c7c.json) | [1.562948](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-7bb4c7c.json) | 1.645167 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.335492](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-7bb4c7c.json) | [2.694713](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-7bb4c7c.json) | 2.752617 | 2.60 | 0/4 |

Zen 4 missed the warm gate four times despite passing in its initial
process. Its library digest matches the [paired comparison](#shared-kv-on-zen-4).
Only that comparison controls for run order and affinity. The two
five-device rounds cannot isolate the kernel's effect.

The matched product probes on
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-7bb4c7c.json),
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-7bb4c7c.json)
and [Apple silicon](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-7bb4c7c.json)
give necessary ceilings of 0.116899 ms on CUDA, 1.423521 ms on ROCm,
0.603574 ms on Metal and 1.480011 ms on Apple CPU. Each warm process
missed its corresponding 1.5× threshold, including Zen 4 under its
conditional 1.830211 ms budget.

## Shared KV on Zen 4

At [883c6c0](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-kvshare-883c6c0.json) each AVX-512 worker
shares the first two K/V rows at step zero and the first row at step
one. At step zero the middle query and its attention result are also
common to all eight candidates. The [control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-kvshare-49b510e.json)
at `49b510e` has the same split attention interface with sharing disabled.

We ran both libraries on the Z1 Extreme with the same benchmark executable,
eight workers on logical CPUs 0–7, FP32 LeWM 30 epochs, S64 H3 K8 D64.
After a 4,800-call control warmup, the order was AB BA BA AB and its
inverse. Each visit used separate 120-call and 1,920-call processes.
The table pools warm samples across eight visits per build.

| Synchronous score, ms | Median before | Median after | p95 before | p95 after | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 2.763381 | 2.736931 | 2.842678 | 2.790802 | 7/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-kvshare.json) | 2.799688 | 2.759885 | 2.857217 | 2.797514 | 8/8 |

The sustained median fell 1.42%. Every process selected candidate 26
and checked 64 costs with maximum absolute error 0.00006104. Two-model
score, CEM and MPPI replay matched bit for bit across 56 FP32 arrays.
All eight short medians exceeded the 2.60 ms target. The
[reduced work count](performance.md#native-scorer-work-counts) and
the [conditional eight-core peak](#a-conditional-ceiling-for-zen-4)
give a 1.220141 ms compute bound and 1.830211 ms at 1.5×.

## Five-device recheck with shared history

We repeated the [earlier protocol](#five-device-recheck) at `a6d8b52`
with the same FP32 LeWM 30-epoch S64 H3 K8 D64 model and inputs.
All 25 processes checked 64 costs and chose candidate 26. Initial
medians exclude the first call. Each warm column reports the median
of that statistic across four new 120-call processes.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) | Warm passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.378693](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-a6d8b52.json) | [0.304885](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-a6d8b52.json) | 0.312783 | 0.35 | 4/4 |
| Z1 Extreme ROCm | [1.642516](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-a6d8b52.json) | [1.642464](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-a6d8b52.json) | 3.244358 | 2.70 | 4/4 |
| M3 Max Metal | [0.734374](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-a6d8b52.json) | [0.732240](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-a6d8b52.json) | 2.491146 | 1.50 | 4/4 |
| M3 Max CPU, 4 workers | [1.574458](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-a6d8b52.json) | [1.568614](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-a6d8b52.json) | 1.659375 | 2.70 | 4/4 |
| Zen 4 CPU, 8 workers | [2.354129](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-a6d8b52.json) | [2.592807](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-a6d8b52.json) | 2.775346 | 2.60 | 2/4 |

The warm gate failed. Zen 4 recorded 2.361488, 2.434176, 2.751437 and
2.759548 ms. Its aggregate median hides the last two misses. The separate
initial CUDA miss does not enter the warm gate. To reproduce the audit,
run the following from the repository root. Exit status 1 reports the
two warm misses.

```sh
python bench/report.py --challenge \
    bench/results/4090-laptop-a6d8b52.json bench/results/z1-extreme-a6d8b52.json \
    bench/results/m3-max-metal-a6d8b52.json bench/results/m3-max-cpu-a6d8b52.json \
    bench/results/zen4-cpu-a6d8b52.json --initial bench/results/*-initial-a6d8b52.json
```

We also collected two complete product rounds on
[Apple silicon](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-a6d8b52.json),
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-a6d8b52.json) and
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-a6d8b52.json).
Using only these same-revision probes, the necessary ceilings for
1.5× were 1.464727 ms on Apple CPU, 0.579968 ms on Metal, 0.116788 ms
on CUDA and 1.417577 ms on ROCm. All four warm processes on each
device exceeded its ceiling. On Zen 4, the [conditional peak](#a-conditional-ceiling-for-zen-4)
of 1,314.56 GFLOP/s and 1,627,918,336 useful FLOPs give a compute
bound of 1.238375 ms and a 1.5× budget of 1.857563 ms.

### Zen 4 frequency during continuous scoring

A separate [7,680-call diagnostic](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-clocks-a6d8b52.json)
used the same CPU library, eight workers and all 16 logical CPUs.
We sampled Linux `scaling_cur_freq` and `k10temp` about every 80 ms
starting at launch. For each pair of SMT siblings we kept the higher
reported frequency. The table takes the median across cores and samples
after trimming 100 ms at both ends of each window to allow for setup.
These readings approximate operating frequency. They do not identify
the cause of a change.

| Calls | Median score (ms) | Median MHz |
| --- | ---: | ---: |
| 1–960 | 2.365288 | 3,192 |
| 961–1,920 | 2.359252 | 3,193 |
| 1,921–2,880 | 2.357799 | 3,193 |
| 2,881–3,840 | 2.760405 | 2,735 |
| 3,841–4,800 | 2.771855 | 2,715 |
| 4,801–5,760 | 2.783057 | 2,714 |
| 5,761–6,720 | 2.773484 | 2,715 |
| 6,721–7,680 | 2.771811 | 2,715 |

The full median was 2.757529 ms and p95 was 2.812655 ms. The final
window would need a 6.2% latency reduction to meet the 2.60 ms budget
at the observed frequency.

## Five-device recheck

At `af4dd10`, each target ran a separate initial process and then
four processes after additional warmup. All used the frozen 30-epoch
LeWM Toy Square model, 64 candidates, three history states, eight
actions and 64 channels in FP32. Every call synchronously returns
all 64 costs. Each process recorded its first call separately,
warmed up three times and measured 120 calls. The initial median
therefore excludes the first call. Warm columns summarize each
statistic by its median across the four subsequent processes.

| Device | Initial median (ms) | Warm median (ms) | Warm p95 (ms) | Target (ms) |
| --- | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.379556](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-initial-af4dd10.json) | [0.305985](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-af4dd10.json) | 0.314110 | 0.35 |
| Z1 Extreme ROCm | [1.629045](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-initial-af4dd10.json) | [1.643950](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-af4dd10.json) | 3.259192 | 2.70 |
| M3 Max Metal | [0.812354](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-initial-af4dd10.json) | [0.842865](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-af4dd10.json) | 2.897354 | 1.50 |
| M3 Max CPU, 4 workers | [1.608479](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-initial-af4dd10.json) | [1.575542](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-af4dd10.json) | 1.680022 | 2.70 |
| Zen 4 CPU, 8 workers | [2.519951](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-initial-af4dd10.json) | [2.521982](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-af4dd10.json) | 3.255906 | 2.60 |

On Apple silicon the product probe ran between the initial process
and the four warm processes for each target. Each Linux GPU ran the
default product at that point. The packed, tiled and wide measurements
and a second full product round followed the score series. Zen 4 ran
a 360-call score warmup with all 16 logical CPUs available to eight
workers. This is a separate series from the earlier pinned runs.

All 20 warm medians passed. The initial CUDA process exceeded its
target. ROCm, Metal and Zen 4 showed substantial tail latency.
The [Apple](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-af4dd10.json),
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-af4dd10.json)
and [HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-af4dd10.json)
probes from this revision alone require medians at or below 1.189367 ms
on Apple CPU, 0.624582 ms on Metal, 0.117978 ms on CUDA and 1.432039 ms
on HIP for 1.5×. The [conditional Zen 4 target](#compact-zen-4-queries)
is 1.977993 ms. None of the five medians met these thresholds.

```sh
python bench/report.py --challenge bench/results/{4090-laptop,z1-extreme,m3-max-cpu,m3-max-metal,zen4-cpu}-af4dd10.json
```

## Fused Metal attention

On M3 Max, `2bc3961` projects Q, K and V and computes causal attention
in one dispatch per block. Each threadgroup covers one head and eight
candidates. Sixteen SIMD groups project 32 channels apiece, writing a
16 KiB tile shared across one barrier. The first frame copies V directly.
The second block consumes only the final query. The context transposes
each FP32 head once at load time. It avoids the 576 KiB global QKV buffer.

The [before](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-dbceb29.json)
and [after](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-2bc3961.json)
kernel measurements cover four processes per build in AB BA BA AB order.
Each entry is a median of process statistics in microseconds per dispatch.
The separate kernels use synthetic inputs and are timed individually.

| Block | Separate projection median | Separate attention median | Fused median | Fused p95 |
| --- | ---: | ---: | ---: | ---: |
| All three frames | 4.785 | 2.464 | 4.572 | 5.726 |
| Final frame | 4.500 | 1.995 | 3.958 | 5.233 |

The fused reference projects the original output-major weights in FP64
before computing the causal softmax. Maximum absolute error was
7.030 × 10⁻⁷. The two-model replay matched all 14 Metal score and
resident planning arrays bit for bit. Separate local test builds forced
direct command encoding and the original split path. Both matched the
same baseline on both models.

### Complete FP32 scores

Each process measured 120 warm calls with the frozen LeWM workload.
The combined columns take the median of eight process statistics.
All 64 costs were checked. The winner stayed at 26 and maximum absolute
error was 0.00008392334.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| A · `dbceb29` | [0.773115](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fuse16-dbceb29.json) | [0.785594](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fuse16rev-dbceb29.json) | 0.773250 | 2.317521 |
| B · `2bc3961` | [0.724833](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fuse16-2bc3961.json) | [0.726635](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fuse16rev-2bc3961.json) | 0.726521 | 2.387459 |

All eight pairs improved in median. Combined median fell 6.04% while
combined p95 rose 3.02%. Median first call fell from 6.971 to 6.039 ms,
but maximum first call rose from 9.672 to 90.431 ms. All four
[sustained pairs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-fuse16.json)
improved in median. Pooling 7,680 calls per build gave medians of
0.784250 and 0.726209 ms and p95 of 2.100792 and 1.628375 ms.

The trace records 16 fused dispatches, 19 fixed products and 102 commands.
The [revised work count](performance.md#native-scorer-work-counts) is
1,634,893,824 useful FLOPs. The [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-fuse16rev-dbceb29.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-fuse16-2bc3961.json)
product runs reached 4,256.51 GFLOP/s at best, requiring at most
0.576139 ms for 1.5×. The earlier [4,323.31 GFLOP/s observation](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-prod6-9f2a81f.json)
would imply 0.567236 ms for the same work. That executable has a different
digest and is kept separate. Neither necessary condition is satisfied.

## Fixed Metal projection shapes

At `9f2a81f`, six FP32 products use Metal function constants to fix the
row count, both channel dimensions and the reduction schedule. The
trace `metal fixed_products=35` counts three action and modulation
products plus four projections per step over eight steps. Total recorded
commands remain 118. Packed weights, other shapes and the persistent
schedule retain their previous paths.

### Matched kernel measurements

The [first baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-3474a37.json)
and [first candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-9f2a81f.json)
ran projections in different orders. Full QKV moved from third to first
and its median rose from 6.050 to 6.890 µs. We therefore ran both paths
in the same executable with identical fixtures and kernel order at
`a7ec07a`. The [generic](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-generic-a7ec07a.json)
and [fixed](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-fixed-a7ec07a.json)
runs followed AB BA BA AB. Values are medians of four process statistics
in microseconds per dispatch on M3 Max.

| Product | Rows | Generic median | Fixed median | Generic p95 | Fixed p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| QKV | 192 | 5.635 | 4.798 | 7.063 | 6.041 |
| Final query and all K/V | 192 | 5.285 | 4.633 | 6.446 | 5.747 |
| Attention output | 192 | 4.466 | 3.861 | 5.761 | 5.070 |
| Attention output | 64 | 2.998 | 2.607 | 4.231 | 3.348 |
| Action | 640 | 4.508 | 3.699 | 5.702 | 4.825 |
| Modulation | 640 | 7.559 | 6.253 | 9.201 | 7.740 |

All six products stayed within 1.126 × 10⁻⁶ of the FP64 reference.
The 16-part terminal cost check is separate from these products.

### Synchronous scoring

Both campaigns used identical executables and the same pair of runtime
libraries. A is `3474a37`, B is `9f2a81f`. Each short campaign used
eight process pairs with 120 warm calls per process. Each sustained
campaign used four pairs with 1,920 warm calls per process. The second
campaign reversed which build started first. The repeat followed mixed
results in the first campaign. Both are included below.

| Campaign | A short median (ms) | B short median (ms) | A sustained median (ms) | B sustained median (ms) |
| --- | ---: | ---: | ---: | ---: |
| [First](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-prod6.json) | 0.786282 | 0.788885 | 0.787542 | 0.778104 |
| [Reverse](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-prod6b.json) | 0.802292 | 0.793229 | 0.800813 | 0.788479 |
| Combined | 0.791282 | 0.789709 | 0.795292 | 0.783958 |

B won 11 of 16 short pairs and 6 of 8 sustained pairs. The median of
short process medians fell 0.20%, with the median of p95 values rising
from 1.600125 to 1.637042 ms. The pooled median across 15,360 sustained
calls per build fell 1.43%, while pooled p95 rose from 2.231667 to
2.238875 ms. The maximum first call across both campaigns rose from
10.132 to 70.514 ms. These measurements support a small steady-state
gain with a startup cost and no demonstrated tail improvement.

All runs verified 64 costs with candidate 26 best and maximum absolute
error 0.00008392334. Two-model replay matched all 14 Metal arrays
bit for bit, including resident CEM and MPPI. The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-prod6-9f2a81f.json)
reached 4,323.31 GFLOP/s. For 1,653,243,904 useful FLOPs this tightens
the necessary 1.5× threshold to 0.573603 ms. All score medians exceeded it.

## Specialized Metal conditioning

At `95f5db8` five pipelines handle history, attention residuals and MLP
residuals. The two residual types each have a full-history and a last-frame
variant. The compiler knows the layer and the number of partial sums. The
step and shared prefix remain dynamic. The trace reports
`metal condition_pipelines=5` and 118 recorded commands.

### Complete score

M3 Max ran the frozen LeWM FP32 profile with all 64 costs synchronized.
Each process measured 120 warm calls. The two orders give eight pairs.
The combined columns show medians of the eight process statistics per build.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| A · `b74dac5` | [0.825812](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-cond5-b74dac5.json) | [0.819157](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-cond5rev-b74dac5.json) | 0.819157 | 2.545750 |
| B · `95f5db8` | [0.789115](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-cond5-95f5db8.json) | [0.797011](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-cond5rev-95f5db8.json) | 0.792677 | 1.902979 |

All eight warm medians improved. The combined median fell 3.23%.
The short-run p95 still exceeded the 1.50 ms median target. The median
first call rose from 5.013 to 6.698 ms, with maxima of 16.191 and
75.561 ms. These first calls include pipeline creation. The comparison
does not isolate compiler or system cache effects.

All four [sustained pairs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-cond5.json)
also improved in median. Pooling 7,680 calls per version gave medians
of 0.818833 and 0.797542 ms and p95 of 1.438792 and 1.139042 ms.
Candidate 26 won throughout with maximum absolute error 0.00008392334.
Ten changed score inputs and resident CEM and MPPI at 1, 3 and 32 iterations
produced byte-identical arrays on the trained and fixture models. Repeat
with the replay tool from `a5a7129`.

```sh
python tests/cpu_replay.py --device MTL0 before/libjepa.dylib after/libjepa.dylib trained.gguf fixture.gguf
```

The [before](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-cond5rev-b74dac5.json)
and [after](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-cond5-95f5db8.json)
runs of the same product binary reached 4,259.15 GFLOP/s at best.
At 1,653,243,904 useful FLOPs, a median at or below 0.582244 ms is
necessary for 1.5×. Every measured median exceeds this threshold.

### Individual dispatches

The [generic](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-b74dac5.json)
and [specialized](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-95f5db8.json)
archives each contain four processes with 21 cases. Entries are medians
of process statistics in microseconds per dispatch. The kernel runs were
collected separately for each build. The complete scores above used
interleaved processes.

| Operation | Rows | Parts | A median | B median | A p95 | B p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Initial history | 192 | 16 | 2.521 | 1.881 | 3.349 | 2.661 |
| History rotation | 192 | 16 | 3.301 | 2.683 | 4.315 | 3.548 |
| Attention residual | 192 | 4 | 2.882 | 2.084 | 3.980 | 2.787 |
| Attention residual | 64 | 8 | 2.928 | 2.245 | 4.199 | 2.988 |
| MLP residual, two shared frames | 192 | 16 | 3.531 | 2.883 | 4.702 | 3.878 |
| MLP residual, one shared frame | 192 | 16 | 3.582 | 2.869 | 4.652 | 3.350 |
| MLP residual | 192 | 16 | 3.531 | 2.886 | 4.673 | 3.896 |
| MLP residual | 64 | 16 | 3.419 | 2.617 | 4.475 | 3.404 |

The largest absolute error across these eight cases was 8.345 × 10⁻⁷
against FP64. Initial history uses the same 16-part configuration as
rotation but reads no previous prediction. See the
[profiling protocol](development/index.md#time-metal-kernels) for
in-place buffers and the later terminal cost test.

## Metal kernel timings

The [raw M3 Max archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-kernels-ed03d1a.json)
contains four independent runs of the [Metal profiler](development/index.md#time-metal-kernels)
at `ed03d1a`. Each column summarizes the four process statistics by
their median. Units are microseconds per dispatch, measured in a serial
batch of 32 on resident FP32 fixtures. The synthetic fixtures exercise
the shapes used by the specialized scorer. This 12-case archive
predates the separate `prepare` case added at `de9a1a0`.

| Operation | Rows | Parts | Median (µs) | p95 (µs) |
| --- | ---: | ---: | ---: | ---: |
| Action projection | 640 | 1 | 5.281 | 5.640 |
| Modulation projection | 640 | 1 | 8.506 | 9.004 |
| Full QKV | 192 | 1 | 5.993 | 6.917 |
| Final query plus all K/V | 192 | 1 | 5.497 | 6.278 |
| Causal attention | 192 | 1 | 2.916 | 4.865 |
| Last-frame attention | 64 | 1 | 1.925 | 2.613 |
| Attention output projection | 192 | 4 | 4.663 | 5.648 |
| Attention output projection | 64 | 8 | 3.033 | 3.983 |
| Fused MLP | 192 | 16 | 15.089 | 18.597 |
| Fused MLP | 136 | 16 | 13.243 | 15.498 |
| Fused MLP | 80 | 16 | 8.810 | 9.592 |
| Fused MLP | 64 | 16 | 8.564 | 9.540 |

Across the measured cases the largest absolute error against FP64 was
3.489 × 10⁻⁶. The two attention checks reached at most 3.378 × 10⁻⁷.
The final-query test fills the unused Q rows with NaNs to detect
an accidental dependency on those rows. These isolated measurements
omit normalization, residual updates, command submission and readback.
Do not sum them to predict end-to-end latency.

## GPU duration check

This repeat used the exact `3647a67` libraries, benchmark executables,
model and reference from the [shared action experiment](#shared-gpu-action-tile).
Each GPU ran four cycles, each with a 120-call process followed by a
1,920-call process. CUDA ran first with TF32 disabled. Each call scored
all 64 candidates synchronously. The table lists process medians in
execution order. Aggregate columns pool the warm calls per row.

| Device and calls per process | 1 (ms) | 2 (ms) | 3 (ms) | 4 (ms) | Pooled median (ms) | Pooled p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CUDA 120](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-duration-3647a67.json) | 0.379823 | 0.305489 | 0.305669 | 0.305695 | 0.305765 | 0.380113 |
| [CUDA 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-duration-3647a67.json) | 0.321247 | 0.321097 | 0.321126 | 0.321037 | 0.321166 | 0.379391 |
| [ROCm 120](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-duration-3647a67.json) | 1.613580 | 1.621234 | 1.626974 | 1.631683 | 1.624909 | 3.253088 |
| [ROCm 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-duration-3647a67.json) | 1.616409 | 1.769475 | 1.810459 | 1.819786 | 1.792848 | 1.842893 |

The first CUDA short process missed 0.35 ms. Its post-process SM clock
was 1,815 MHz, compared with 2,340 MHz after each subsequent process.
Every ROCm median met 2.70 ms. Sustained medians rose over the four
cycles. The AMD clock file reported 800 MHz after each process. These
snapshots cannot establish the in-flight clocks or explain latency changes.
Median first calls in the short runs were 2.747 ms on CUDA and 15.376 ms
on ROCm. All runs selected candidate 26. Maximum absolute errors were
0.00008392334 and 0.000061035156 respectively.

### Fresh CUDA and HIP builds

We repeated the four cycles above after rebuilding both runtimes from
`390cb5b`. Both use the same specialized GPU sources as `3647a67`.
The CUDA build disabled `GGML_CUDA_GRAPHS`. The specialized scorer
captures its own graph. HIP build flags matched the archived build.
On each GPU, both models reproduced all 14 FP32 score and resident
CEM and MPPI arrays bit for bit across builds.

| Device and calls per process | Median 1 | Median 2 | Median 3 | Median 4 | Pooled median (ms) | Pooled p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [CUDA 120](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-duration-390cb5b.json) | 0.379002 | 0.304951 | 0.305015 | 0.304940 | 0.305081 | 0.379578 |
| [CUDA 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-duration-390cb5b.json) | 0.322222 | 0.321321 | 0.321311 | 0.321400 | 0.321381 | 0.378946 |
| [ROCm 120](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-duration-390cb5b.json) | 1.970612 | 1.994085 | 2.020453 | 2.073706 | 2.010485 | 3.284225 |
| [ROCm 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-duration-390cb5b.json) | 2.149245 | 2.286722 | 2.400266 | 2.417753 | 2.331990 | 2.482963 |

The first short CUDA process again missed 0.35 ms. All ROCm medians
were under 2.70 ms, but the pooled sustained median rose 30.1% across
sessions. We then [alternated the two HIP builds](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-rebuild-390cb5b.json)
in AB BA BA AB order with 1,920 calls per process. Each runtime used
its own benchmark executable. The rebuild was slower in all four pairs.
Pooled median rose 0.85% from 1.905979 to 1.922233 ms and p95 rose
from 2.034058 to 2.090783 ms. Both builds slowed over time. These
observations leave the larger between-session change unexplained.
Every run selected candidate 26. Maximum absolute errors remained
0.00008392334 on CUDA and 0.000061035156 on ROCm.

### Consecutive short runs and prior GPU work

A separate session reused the exact `390cb5b` executables and libraries.
We ran four short ROCm processes, then four short CUDA processes.
Finally we ran four CUDA cycles, each with 1,920 calls followed by
120 calls in a fresh process. The usual first call and three warmups
are excluded throughout. Rows pool the four processes in each group.

| Backend and archive | Calls | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| ROCm `short4` | 480 | 1.612927 | 3.466741 |
| CUDA `short4` | 480 | 0.379365 | 0.379896 |
| CUDA `sustained/after1920` | 7,680 | 0.322169 | 0.333099 |
| CUDA `after1920` | 480 | 0.305508 | 0.320445 |

All four consecutive CUDA short medians exceeded 0.35 ms. All four
sustained and subsequent short medians met it. The SM clock read
2,340 MHz after each long process. We did not measure in-flight clocks.
This comparison uses the same code throughout and cannot establish a
kernel speedup. Every process returned candidate 26 and checked all
64 costs. Maximum absolute errors were 0.00008392334 on CUDA and
0.000061035156 on ROCm.

Independent FP32 products from the same builds put the necessary
1.5× thresholds at most at 0.117622 ms for CUDA and 1.401178 ms for
ROCm. Even the fastest process medians exceed these thresholds.

```sh
python bench/compute_gap.py bench/results/cuda-products-short4-390cb5b.json \
    bench/results/4090-laptop-after1920-390cb5b.json
python bench/compute_gap.py bench/results/hip-products-short4-390cb5b.json \
    bench/results/z1-extreme-short4-390cb5b.json
```

## Scheduling both GPU modulation products together

At `d5d8d5d` each predictor block has a separate modulation launch.
At `6c0cd7a` a single grid uses its third dimension to select the
block's weights and output. Each plane still multiplies 544 rows of
64 FP32 inputs by a 64 × 384 matrix. The two versions share the
benchmark executable and have identical useful and executed FLOP counts.

The [paired runner](performance.md#pair-two-linux-gpu-builds) recorded
four 120-call processes per build under the label `mod2`. Longer runs
used the same A B, B A, B A, A B order and then its inverse. Each build
contributed 15,360 sustained calls per device. Rows pool all samples
within a phase. Every call was synchronous. Each process verified all
64 costs and chose candidate 26.

| Backend and phase | Two grids median (ms) | One grid median (ms) | Two grids p95 (ms) | One grid p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| CUDA short | 0.305172 | 0.304957 | 0.321328 | 0.321177 |
| [CUDA sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-mod2.json) | 0.322380 | 0.321688 | 0.329482 | 0.370549 |
| ROCm short | 1.718491 | 1.753666 | 3.308963 | 3.287594 |
| [ROCm sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-mod2.json) | 1.899742 | 1.914571 | 1.976686 | 1.958081 |

The CUDA candidate won seven of eight sustained pairs. The pooled
median fell 0.21%. The first candidate process of the reversed order
had a 0.382541 ms p95. All other candidate processes had p95 below
0.330 ms. The pooled p95 rose 12.5%. All post-process SM readings
were 2,340 MHz. They do not establish clocks during those calls.

On ROCm, both sustained orders slowed down. The pooled median rose
0.78% and the candidate won three of eight pairs. Maximum absolute
cost errors stayed at 0.00008392334 on CUDA and 0.000061035156 on
ROCm. Both devices reproduced the 14 FP32 score and resident planner
arrays across two models bit for bit.

The candidate's device events measured 5.376 µs on CUDA and 41.800 µs
on ROCm for both planes together. A single plane measured 3.872 and
23.404 µs respectively. The separate probes do not time two back-to-back
launches. CUDA keeps the single grid for its lower sustained median. HIP keeps
the two separate launches, which won five of eight sustained pairs.

These timings compare whole builds. Extracting the common tile helper
also changed code generation for other projections, so the data cannot
isolate the cost of a single launch. We retained the original HIP entry
point. On the final rebuild the gfx1103 device text section matched the
baseline byte for byte. The CUDA device image matched the candidate.
Independent FP32 probes put the necessary 1.5× latency thresholds
at most at 0.116504 ms on CUDA and 1.421019 ms on ROCm.

```sh
python bench/gpu_pair.py 4090-laptop model.gguf reference64.bin cuda-out \
    --name mod2 --compiler 'GCC 16.2.1 + NVCC 13.5' \
    --before d5d8d5d build-cuda-a --after 6c0cd7a build-cuda-b
python bench/gpu_pair.py z1-extreme model.gguf reference64.bin hip-out \
    --name mod2 --compiler 'GCC 16.2.1 + HIP 7.17.0, AMD clang 24.0.0git' \
    --before d5d8d5d build-hip-a --after 6c0cd7a build-hip-b
```

## Shared GPU action tile

At `3647a67`, CUDA and HIP pack both history actions into
[one projection tile](performance.md#native-scorer-work-counts).
We compared the previous scorer at `96e4c4f` with this layout using
the same trained FP32 model and harness as the five-device recheck.
Each device ran AB BA BA AB with product probes before each pair.
The table takes the median of each statistic across four processes
per build, each with 120 synchronous scores after warmup.

| Device and revision | Median (ms) | p95 (ms) | First score (ms) |
| --- | ---: | ---: | ---: |
| [CUDA A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-actions-96e4c4f.json) | 0.306113 | 0.314028 | 2.707256 |
| [CUDA B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-actions-3647a67.json) | 0.305680 | 0.313863 | 2.773000 |
| [HIP A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-actions-96e4c4f.json) | 1.661579 | 3.262860 | 14.971356 |
| [HIP B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-actions-3647a67.json) | 1.654689 | 3.222975 | 14.947494 |

B won all four warm pairs on each GPU. The median changes were small
(0.14% CUDA, 0.41% HIP). CUDA first-score latency rose. HIP remains
sensitive to device conditions, with both medians above the earlier
five-device recheck. Every run returned candidate 26 with maximum
absolute cost error at most 0.000083924.

Device events show an isolated regression. The action projection
rose from 2.784 to 3.232 µs on CUDA and 6.891 to 8.745 µs on HIP.
The modulation projection, invoked twice, fell from 4.832 to
3.808 µs on CUDA and 26.974 to 22.433 µs on HIP. The event probes
use repeated graph launches with their own fixtures. Their times
cannot be summed to predict a complete score.

A separate AB BA BA AB run measured 1,920 scores per process.
Across 7,680 samples per build,
[CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-actions.json)
fell from 0.323731 to 0.323240 ms and
[HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-actions.json)
from 1.870061 to 1.854076 ms. HIP lost the first sustained pair.
The paired [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-actions-3647a67.json)
and [HIP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-actions-3647a67.json)
product probes require at most 0.117193 and 1.421970 ms respectively
for 1.5×. Neither scorer reached that threshold.

## Double-buffered HIP QKV

On Z1 Extreme, `bd34b3c` overlaps weight and input loads with FP32
arithmetic in the [compact QKV kernel](performance.md#native-scorer-work-counts).
The 64-candidate workload and summation order are unchanged.
The frozen LeWM profile used AB BA BA AB order with product probes
before each pair. The table summarizes each process statistic by
its median across four processes of 120 warm synchronous scores.

| Revision | Median (ms) | p95 (ms) | First score (ms) |
| --- | ---: | ---: | ---: |
| [A · single panel](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-pipeline-a684302.json) | 1.700169 | 3.267202 | 15.143850 |
| [B · two panels](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-pipeline-bd34b3c.json) | 1.667334 | 3.237077 | 14.988934 |

All four paired medians improved, with a combined reduction of 1.93%.
The p95 still exceeds 2.70 ms. All four [sustained pairs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-pipeline.json)
also improved. Pooling 7,680 scores per revision gave medians of
1.931033 and 1.896635 ms and p95 of 1.957688 and 1.924305 ms.
All runs verified all 64 costs with maximum absolute error 0.000061035156
and selected candidate 26. The [paired product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-pipeline-bd34b3c.json)
requires at most 1.429750 ms for 1.5×. All four candidate medians exceed it.

The [balanced profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-order-pipeline.json)
used all six orders per process in AB BA order. Each cell below is the
median of twelve device event medians for the 192-row projection.

| Projection | A (µs) | B (µs) |
| --- | ---: | ---: |
| All queries, unchanged control | 15.511 | 15.345 |
| Skip first query | 11.961 | 10.937 |
| Skip first two queries | 11.429 | 10.388 |

The [full A profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-pipeline-a684302.json)
and [full B profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-pipeline-bd34b3c.json)
show a regression from 18.377 to 20.145 µs for the single-skip case
immediately after the wide product. The two-skip case improved from
13.658 to 13.143 µs in that order.

## Full-frame HIP QKV tiles

On Z1 Extreme, `28f138e` doubles each compact QKV tile dimension
from 32 to 64 and keeps 64 threads per block. The eight-step FP32
score retains three queries and the same effective work count.
The comparison used `bench/gpu_pair.py` with the frozen 30-epoch
checkpoint. Each pair followed three product probes. The order
was AB BA BA AB, with four processes per revision and 120 warm
synchronous scores per process.

| Revision | Median (ms) | p95 (ms) | First score (ms) |
| --- | ---: | ---: | ---: |
| [A, 32 × 32](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-frame64-d00d34d.json) | 1.732467 | 3.284165 | 15.395269 |
| [B, 64 × 64](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-frame64-28f138e.json) | 1.695354 | 3.274555 | 15.125715 |

Each column reports the median of the process statistic. All four
paired medians improved. Median latency fell 2.14%. All 64 costs
passed verification with maximum absolute error 0.000061035156.
Candidate 26 won throughout. The [sustained runs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-frame64.json)
also improved in four of four pairs. Pooling 7,680 scores per revision
gave medians of 1.949961 and 1.913244 ms and p95 of 1.978054 and
1.945172 ms.

The [balanced projection comparison](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-order-frame64.json)
ran A B B A. Each process tested all six kernel orders with identical
inputs. The table gives the median of twelve event medians per variant.

| 192-row projection | A (µs) | B (µs) |
| --- | ---: | ---: |
| All queries, unchanged control | 14.328 | 15.487 |
| Skip first query | 15.089 | 11.822 |
| Skip first two queries | 14.527 | 11.483 |

The [full A profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-frame64-d00d34d.json) and
[full B profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-frame64-28f138e.json) still show
a single-skip regression from 19.188 to 21.285 µs directly after
the wide product. The balanced profile removes that predecessor.
Both measurements are retained because kernel order affects timings.

The [matched products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-frame64-28f138e.json)
and the [previous identical probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-queries-95b8716.json)
still require at most 1.446652 ms for 1.5×. The complete scores
remain above that threshold.

## Compact HIP queries

On the Z1 Extreme, `95b8716` skips the first query in block one and
the first two in block two. Entire query tiles return before loading
weights. The key and value layout stays unchanged. The first causal
output copies its sole visible value. Tests check that skipped
query slots retain a NaN sentinel and compare the other entries
against FP64 products.

| FP32 score process series | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| [Six queries](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-queries-c196d26.json) | 1.761427 | 3.310267 |
| [Three queries](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-queries-95b8716.json) | 1.715763 | 3.306922 |
| [Three queries after idle](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-idle-95b8716.json) | 1.719469 | 3.314903 |

The first comparison failed the executable digest check. We repeated
the entire series with one `jepa-bench` executable and two verified
libraries. Only the matched series appears here. It follows the
[CUDA query protocol](#compact-cuda-queries). All four paired medians
improved. The median of process medians fell 2.59%. All calls selected
candidate 26 with maximum absolute error 0.000061035156.

The [isolated event series](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-queries-95b8716.json)
showed a regression. The 192-row QKV projection took 15.100 µs
with all queries, 25.665 µs skipping one and 15.100 µs skipping two.
The compact tests ran after the wide product, so the measurements
cannot isolate the effect of retiring tiles from clock changes.
Only complete synchronous scores support the reported speedup.

The [balanced follow-up](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-order-9d612cf.json)
at `9d612cf` isolated the three projections on identical inputs
in all six orders. The median of six event medians was 14.915 µs
for all queries, 15.298 µs skipping one and 14.753 µs skipping two.
The single-skip regression persisted at 2.57%. The initial full
projection took 22.747 µs. The archive retains that measurement.
Maximum absolute error against FP64 was below 0.000001.

With 1,634,893,824 useful FLOPs, the matched
[product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-queries-95b8716.json) requires at most
1.446652 ms for 1.5×. All four warmed medians exceed that threshold.

## Compact CUDA queries

On the RTX 4090 Laptop, `c196d26` projects three queries across the two
blocks. Each block still uses every key and value. The first frame
copies its own value. CUDA launches 512 and 448 threads respectively
instead of 576 in each block. This change only affects CUDA.

| FP32 score process series | Median (ms) | p95 (ms) |
| --- | ---: | ---: |
| [Six queries](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-queries-e323592.json) | 0.312989 | 0.313293 |
| [Three queries](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-queries-c196d26.json) | 0.305894 | 0.306498 |
| [Three queries after idle](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-idle-c196d26.json) | 0.379209 | 0.380992 |

All four paired medians improved in AB BA BA AB order. The median of
the four process medians fell 2.27%. Each pair followed the independent
[product probes](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-queries-c196d26.json).
The idle series paused three seconds before each process and omitted
the probes. All four idle runs exceeded 0.35 ms. The table reports
medians of process statistics over 120 warm calls. The winner remained
26 with maximum absolute error 0.00008392334.

[Attention event medians](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-queries-c196d26.json)
were 3.424 µs for 192 outputs and 3.259 µs for 64. Against a full CPU
graph, the GPU passed `tests/gpu_history.py` on both trained and
fixture weights, including candidate edits at tile boundaries. The
[updated work count](performance.md#native-scorer-work-counts) and
20,799.09 GFLOP/s product result require at most 0.117906 ms for
the 1.5× criterion. Even the warm series exceeds that threshold.

## CUDA and HIP history reuse

Revision `e323592` packs the shared rows of the first block's MLP
into one 32-row tile. Both GPUs improved in four of four paired
process medians with independent product probes before each pair.
The table shows the median of process medians and the median of
process p95 values, in milliseconds. Each process used the frozen
120-call FP32 profile. The order was AB BA BA AB with A at `e3682f6`.

| Device | A median / p95 | B median / p95 | B after idle, median / p95 |
| --- | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.314522 / 0.337700](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-history-e3682f6.json) | [0.313055 / 0.313383](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-history-e323592.json) | [0.386911 / 0.387234](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-idle-e323592.json) |
| Z1 Extreme ROCm | [1.835315 / 3.370905](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-history-e3682f6.json) | [1.798668 / 3.329462](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-history-e323592.json) | [1.727522 / 3.368508](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-idle-e323592.json) |

The paired median improvement was 0.47% on CUDA and 2.00% on ROCm.
The last column uses the same candidate libraries with a three-second
pause before each of four processes and no product probes. **CUDA
missed 0.35 ms in all four idle runs.** ROCm cleared the median budget
throughout, with p95 above 3 ms. Every call selected candidate 26.
Maximum absolute score errors against the reference remained 0.00008392334
on CUDA and 0.000061035156 on ROCm.

A separate C API comparison used eight random input sets, perturbing
one candidate at a time at ten positions including tile boundaries.
All scores matched the previous build bit for bit on each device.
Host and resident CEM and MPPI actions also matched their respective
baselines at 1, 3 and 32 iterations.

| Device events, median µs | 96 rows | 160 rows | 192 rows |
| --- | ---: | ---: | ---: |
| [CUDA fused MLP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-history-e323592.json) | 7.136 | 9.582 | 9.823 |
| [HIP fused MLP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-history-e323592.json) | 37.933 | 60.113 | 76.424 |

The event harness at `c0ee562` checks each split against an independent
reference. The [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-history-e323592.json)
and [HIP products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-history-e323592.json) imply necessary
latencies of at most 0.122000 and 1.495090 ms, respectively, for the
1.5× criterion using the [useful work count](performance.md#native-scorer-work-counts).
Neither device met that criterion.

## Linux after idle and sustained work

Revision `e3682f6` passed the 64-cost check and selected candidate 26 in
every process. **CUDA missed its 0.35 ms budget in all four short runs.**
Zen 4 missed 2.60 ms in three runs immediately after the ROCm workload.
All four ROCm medians met 2.70 ms, although each p95 exceeded that value.

| Device in test order | 120 calls, median / p95 (ms) | 1,920 calls, median / p95 (ms) |
| --- | ---: | ---: |
| RTX 4090 Laptop CUDA | [0.392753 / 0.395185](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-sequence-e3682f6.json) | [0.333700 / 0.394925](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/4090-laptop-sequence-e3682f6.json) |
| Z1 Extreme ROCm | [1.780419 / 3.364296](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-sequence-e3682f6.json) | [1.996088 / 2.032765](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/z1-extreme-sequence-e3682f6.json) |
| Zen 4 CPU, 8 workers | [2.963312 / 3.003597](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-sequence-e3682f6.json) | [2.967826 / 3.009196](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-sequence-e3682f6.json) |

Run the [frozen profile](performance.md#check-the-five-device-challenge)
with specialized FP32 scoring four times per device, then repeat the same
`jepa-bench` command with 1,920 iterations four times before moving to the
next device. The short column takes the median of each process statistic.
The long column pools all 7,680 samples per device and is diagnostic only.

We used default CPU affinity and skipped the product probes. Before each
short CUDA process we waited three seconds and sampled the SM clock
(210, 300, 450 and 300 MHz in order). TF32 was disabled. After a separate
pause of at least 45 seconds, the [CPU repeat](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-rest-e3682f6.json)
passed four times with a median of 2.520748 ms and median p95 of 2.800886 ms.
The different start conditions limit comparison with earlier campaigns.
These runs do not isolate the effect of clocks, affinity or temperature.

## Five-device latency challenge

At [`beadd36`](https://github.com/mizorewww/jepa.cpp/tree/beadd36), all
20 process medians passed the [frozen latency budgets](performance.md#check-the-five-device-challenge).
Each process timed 120 synchronous FP32 calls after warmup. Each call scored
64 eight-step sequences from a three-frame history using the 30-epoch
Toy Square LeWM. Timing includes transfers and reading back all 64 costs.
Image encoding and outer planning are excluded. All runs selected candidate 26.

| Device and samples | Median of four medians (ms) | p95 range (ms) | Median budget (ms) | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| [RTX 4090 Laptop CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-beadd36.json) | 0.323956 | 0.324–0.339 | 0.35 | 0.00008392334 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-beadd36.json) | 1.939833 | 3.445–3.473 | 2.70 | 0.00006104 |
| [M3 Max Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-beadd36.json) | 0.980219 | 1.119–1.563 | 1.50 | 0.00008392334 |
| [M3 Max CPU, 4 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-beadd36.json) | 2.142594 | 2.226–2.478 | 2.70 | 0.00006104 |
| [Zen 4 CPU, 8 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-beadd36.json) | 2.560561 | 2.571–2.614 | 2.60 | 0.00006104 |

The Linux builds ran four CPU processes under `taskset -c 0-7`, then CUDA
and ROCm. Each GPU ran two rounds of independent FP32 products followed
by two score processes per round. Each Apple round ran the products,
CPU, Metal, Metal and CPU. CUDA used `NVIDIA_TF32_OVERRIDE=0`.
All five targets used the opt-in specialized path. All four Metal
processes replayed 125 commands per score. Their first calls took
4.434–6.298 ms. The two slowest Metal p95 values exceeded 1.50 ms.
The CUDA clock read 2340 MHz after each process.

The separate [compute audit](performance.md#check-compute-gap-evidence)
gives necessary thresholds for reaching 1.5× the dense compute floor.
Independent product rates only give a lower limit on peak throughput.
The [Zen 4 ceiling](#compact-zen-4-queries) instead uses the conditional
architectural peak of 1,314.56 GFLOP/s.

| Evidence | Required median (ms) | Result for 1.5× |
| --- | ---: | --- |
| [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-beadd36.json) | ≤ 0.128889 | Excluded |
| [ROCm products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-beadd36.json) | ≤ 2.555063 | Inconclusive |
| [Metal products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-beadd36.json) | ≤ 0.722952 | Excluded |
| [Apple CPU products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-beadd36.json) | ≤ 1.606114 | Excluded |
| Zen 4 CPU, 1,733,459,968 dense FLOPs | ≤ 1.977993 | Missed at 1.942× |

These thresholds use the product rounds from this run. The separate
[Metal replay comparison](#metal-command-replay) measured a higher product
rate and gives a tighter necessary threshold of 0.658184 ms. Neither
measurement supports a 1.5× result on Metal. A later
[wide GPU product](#wide-gpu-product) rules out the 1.5× goal on ROCm too.

For the earlier `f9e32bd` measurements, see the
[previous five-device report](https://github.com/mizorewww/jepa.cpp/blob/beadd36/docs/results.md#five-device-latency-challenge).
It predates [CPU workspace reuse](#cpu-workspace-reuse),
[split Metal projections](#metal-output-projections) and
[Metal command replay](#metal-command-replay).

### Earlier five-device run

At [`08890c9`](https://github.com/mizorewww/jepa.cpp/tree/08890c9), all
20 process medians passed the [frozen latency budgets](performance.md#check-the-five-device-challenge).
The earlier run followed the same process order. Use the
[paired GPU measurements](#shared-cuda-and-hip-mlp) to isolate the
effect of the MLP changes.

| Device and samples | Median of four medians (ms) | p95 range (ms) | Median budget (ms) | Maximum absolute error |
| --- | ---: | ---: | ---: | ---: |
| [RTX 4090 Laptop CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-08890c9.json) | 0.344333 | 0.344–0.361 | 0.35 | 0.00008393 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-08890c9.json) | 2.288392 | 3.677–3.754 | 2.70 | 0.00006104 |
| [M3 Max Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-08890c9.json) | 1.048844 | 1.546–1.663 | 1.50 | 0.00009919 |
| [M3 Max CPU, 4 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-08890c9.json) | 2.110938 | 2.202–2.230 | 2.70 | 0.00006104 |
| [Zen 4 CPU, 8 workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-08890c9.json) | 2.553509 | 2.589–2.616 | 2.60 | 0.00006104 |

| Evidence | Required median (ms) | Result for 1.5× |
| --- | ---: | --- |
| [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-08890c9.json) | ≤ 0.128622 | Excluded |
| [ROCm products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-08890c9.json) | ≤ 2.570621 | Inconclusive |
| [Metal products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-08890c9.json) | ≤ 0.707221 | Excluded |
| [Apple CPU products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-08890c9.json) | ≤ 1.464128 | Excluded |
| Zen 4 CPU, 1,733,459,968 dense FLOPs | ≤ 1.977993 | Missed at 1.936× |

## Persistent Metal tiles and causal attention

On M3 Max, `5ae508a` lowered the persistent scorer's median by 4.97%
relative to `d9d97f9`. All eight paired processes improved and all eight
candidate medians were below 1.50 ms. The slowest median was 1.498146 ms.
Every candidate p95 exceeded 1.50 ms. The [specialized scorer](#compact-metal-queries-and-fused-mlp)
remains faster on this device. Both schedules stay opt-in.

Both builds used the trained LeWM FP32 profile and 120 warm synchronous
scores per process. A is the baseline. B is the candidate. Each cell below
summarizes process medians or process p95 values by their median, in ms.

| Order | A median | B median | A p95 | B p95 |
| --- | ---: | ---: | ---: | ---: |
| AB BA BA AB | [1.582396](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causal-d9d97f9.json) | [1.480823](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causal-5ae508a.json) | 1.639438 | 1.552083 |
| BA AB AB BA | [1.553323](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causalrev-d9d97f9.json) | [1.477313](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causalrev-5ae508a.json) | 1.713250 | 1.554833 |
| Both orders | 1.558052 | 1.480594 | 1.674084 | 1.554833 |

All processes checked all 64 costs, returned candidate 26 and recorded
a maximum absolute error of 0.000099182129. The first candidate process
took 75.876 ms for its first score. The warm comparison excludes first
calls on both sides. The [CPU control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-causal-5ae508a.json)
ran with four workers.

An intermediate build changed the projection widths and dropped two
unused queries. Across [forward](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-ptiles-13f5093.json)
and [reverse](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-ptilesrev-13f5093.json) orders its median
was 1.512635 ms compared with 1.575083 ms for its paired baseline.
The final build also copies the first causal value directly and omits its
query. Each experiment has its own baseline measurements.

Separate [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causaltimed-d9d97f9.json) and
[candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-causaltimed-5ae508a.json) timing builds
measured GPU intervals of 1.321073 and 1.222354 ms. With
[three queries and nine pairs](performance.md#native-scorer-work-counts),
the [paired product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-causal-5ae508a.json) requires
a complete score at or below 0.668617 ms for 1.5×. The
[faster earlier product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-sums-fb58013.json) tightens
this to 0.607600 ms. Both exclude a 1.5× result.

## Metal queue residency

On M3 Max, `9239b8a` registers the indirect command list and its buffers
once per scoring context on macOS 15 or newer. The context requests
residency until destruction, including while idle. This can increase
memory pressure when many contexts coexist. Older systems and failed
set allocations retain per-encoder declarations. Direct submission and
persistent rollouts do not use this set.

Both revisions replay 118 commands per synchronous FP32 score. Every
process verified all 64 costs, selected candidate 26 and recorded a
maximum absolute error of 0.00008392334. The last two columns summarize
the median of each statistic over eight processes of 120 warm calls.

| Policy | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Encoder | [0.886292](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queue-957c09e.json) | [0.854458](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queuerev-957c09e.json) | 0.876302 | 1.105751 |
| Queue | [0.861010](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queue-9239b8a.json) | [0.860323](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queuerev-9239b8a.json) | 0.860323 | 1.068583 |

Five of eight pairs improved. Separate instrumented runs measured
[15.34 µs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queuetimed-957c09e.json)
and [7.94 µs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queuetimed-9239b8a.json)
for encoding. Median GPU time changed from 0.607292 to 0.604719 ms.
In a separate [AB BA BA AB run](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-metal-queue.json) of 1,920 scores per process,
pooled median latency rose from 0.837855 to 0.843667 ms while pooled
p95 fell from 1.381458 to 1.157541 ms. These measurements show lower
encoding cost with mixed end-to-end results.

The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-queuetimed-9239b8a.json)
reached 4033.08 GFLOP/s. The useful work remains 1,653,243,904 FLOPs,
so 0.614882 ms is a necessary threshold for 1.5× on this evidence.
All eight candidate medians exceed it.

## Shared history in the Metal MLP

On M3 Max, `7531558` reduces first-block MLP work on the first two
steps of the trained LeWM FP32 profile. Both versions use 118 recorded
commands, return all 64 costs and select candidate 26. The largest
absolute error against the reference was 0.00008392334 in both versions.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `7f966cd` | [0.810406](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefix-7f966cd.json) | [0.834448](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefixrev-7f966cd.json) | 0.818083 | 1.368896 |
| `7531558` | [0.813094](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefix-7531558.json) | [0.804052](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefixrev-7531558.json) | 0.810490 | 1.366292 |

Each column reports the median of the corresponding per-process statistic
over four or eight processes with 120 warm scores each. Four of eight
pairs improved. The 0.93% aggregate reduction is too small to establish
a consistent wall-time gain. The first candidate process took 65.20 ms
on its first call. All other uninstrumented candidate first calls took
less than 6 ms. Separate command-buffer measurements put GPU time at
[0.606302 ms before](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefixtimed-7f966cd.json)
and [0.601250 ms after](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mtlprefixtimed-7531558.json).

The [useful count](performance.md#native-scorer-work-counts) falls by
5.65%. The [independent product runs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-mtlprefixtimed-7531558.json)
reached 3849.53 GFLOP/s on this revision. That observed rate gives a
necessary threshold of 0.644199 ms for 1.5×. All eight warm medians
miss it. A higher hardware ceiling would tighten the threshold further.

## Compact Metal queries and fused MLP

On M3 Max, compare `09710a3` with `d9d97f9` on the same trained LeWM
FP32 profile. Both use 118 recorded commands. The second block drops
two unused query projections and the fused MLP unrolls four tiles at a
time. Query pruning alone showed no consistent wall-time gain in
exploratory runs. The table measures the combined changes.

| Process order | Baseline median (ms) | Candidate median (ms) | Baseline p95 (ms) | Candidate p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| AB BA BA AB | [0.885188](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queries-09710a3.json) | [0.877532](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queries-d9d97f9.json) | 1.179167 | 1.114667 |
| BA AB AB BA | [0.889427](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queriesreverse-09710a3.json) | [0.852979](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queriesreverse-d9d97f9.json) | 1.174229 | 2.137709 |
| Both orders | 0.887208 | 0.865802 | 1.179167 | 1.184958 |

Each column reports the median of process statistics over 120 warm
synchronous scores per process. Six of eight pairs improved and the
combined median fell 2.41%. The reverse order had worse tail latency.
The first candidate process took 64.671 ms for its first score. The
warm comparison excludes first calls on both sides. All runs selected
candidate 26 with maximum absolute error 0.00008392334 across 64 costs.

Separate [baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queriestimed-09710a3.json)
and [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-queriestimed-d9d97f9.json)
timing builds measured GPU intervals of 0.623635 and 0.599510 ms.
The candidate still spent about 0.108 ms before GPU execution and
0.099 ms after it. Only complete API times count toward the goal.

The [paired products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-queries-d9d97f9.json)
give a necessary 1.5× threshold of 0.673856 ms for the
[reduced work](performance.md#native-scorer-work-counts).
Using the faster [earlier product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-sums-fb58013.json)
on this device at 4,280.739 GFLOP/s tightens it to 0.614030 ms.
Both exclude a 1.5× result. The [four-worker CPU control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-queries-d9d97f9.json)
used the same candidate library.

## Sharing Metal pipelines across models

We loaded the 30-epoch Toy Square model twice in each process. The first
model's context stayed alive while 16 fresh contexts of the second model
each scored a different rotation of the 64 plans. One more context ran
the warm series. Timing covered the synchronous Python score call,
including the binding overhead. Model loading and context construction
were outside the timer. The first score includes lazy Metal setup.

The [raw comparison](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-contexts-09710a3.json)
covers four A B, B A, B A, A B pairs per schedule on M3 Max. A used
`0d6daa2` and B used `09710a3`. Each table entry is a median across
four processes. The warm series includes 120 calls per process.

| Schedule | First model (ms) | Fresh second-model context (ms) | Warm median (ms) | Warm p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Specialized A | 5.090 | 2.665 | 0.897 | 1.200 |
| Specialized B | 5.844 | 2.407 | 0.900 | 1.418 |
| Persistent A | 4.519 | 2.977 | 1.577 | 1.891 |
| Persistent B | 5.069 | 2.657 | 1.575 | 1.742 |

First scores for later contexts improved by 9.69% and 10.75%
respectively, in three of four pairs per schedule. Every B process
reported one pipeline creation and 17 reuses. The first model was
slower in both comparisons and the specialized warm p95 rose. Warm
medians changed little. The [startup experiment](performance.md#metal-pipeline-reuse)
is separate from the C API latency challenge.

## Fixed Metal reductions

The recorded schedule sums four or eight partial projection outputs
and sixteen partial MLP outputs. Giving the compiler these loop lengths
keeps the original left-to-right FP32 additions. Other lengths use the
dynamic loop. Both builds replayed 118 commands with timing instrumentation
disabled. We ran four pairs in A B, B A, B A, A B order, each following
a CPU and GPU product round. Each process measured 120 warm calls.

| Library | Median of medians (ms) | p95 range (ms) | First call range (ms) |
| --- | ---: | ---: | ---: |
| [Dynamic · 79f8f23](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-sums-79f8f23.json) | 0.907156 | 1.050–2.314 | 4.106–6.397 |
| [Specialized · fb58013](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-sums-fb58013.json) | 0.854667 | 0.996–2.625 | 3.902–6.051 |

The warm median fell 5.79% and all four pairs improved. The last pair
had a worse p95. All processes selected candidate 26 with maximum
absolute cost error 0.00008392334. The original library also matches
the binary from the [Apple CPU layout comparison](#apple-mlp-layout).
The [CPU control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-sums-fb58013.json)
used the new library. A preliminary run inherited Metal API validation
and was excluded from both sides of this comparison.

The [independent products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-sums-fb58013.json)
tighten the necessary threshold for 1.5× the compute floor to 0.625788 ms.
That requires at least another 26.8% latency reduction. This threshold
supersedes the earlier 0.650358 ms limit for the same dense work.

## Metal command timings

### After the fixed reductions

The [paired traces at 90771d8](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-timing-90771d8.json)
include both sides of GPU execution. We ran four pairs in A B, B A,
B A, A B order on M3 Max, with 120 warm scores per process. Each
column below reports the median of the four process medians in ms.

| Schedule | Wall | Encode | Before GPU | GPU | After GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Recorded | 0.898271 | 0.015229 | 0.117313 | 0.632292 | 0.118896 |
| Persistent | 1.576323 | 0.009375 | 0.112136 | 1.320479 | 0.122135 |

For the recorded schedule, 20 of the 480 warm calls took longer than
1.50 ms. Grouping individual samples by wall time shows where these
calls differed most. Each entry below is a median in ms.

| Recorded calls | Count | Wall | Before GPU | GPU | After GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| At most 1.50 ms | 460 | 0.893229 | 0.117105 | 0.631250 | 0.118271 |
| Over 1.50 ms | 20 | 1.797354 | 0.800813 | 0.643792 | 0.123416 |

Most of the difference appeared between commit and GPU start. These
[timings](performance.md#metal-command-timing) cannot distinguish driver
work from scheduling or contention. The target applies to the warm
median of an uninstrumented run. This split only describes the tail.

### Before the fixed reductions

On M3 Max, the GPU interval accounts for most of the difference between
the recorded and persistent schedules. We ran four pairs in A B, B A,
B A, A B order on the same instrumented library. A replayed 118 commands
and B used the persistent rollout. Each process checked 64 costs and the
winning candidate on every warm call. All selected candidate 26.

| Schedule | Wall (ms) | Encode (ms) | Commit and wait (ms) | GPU (ms) | Wall minus GPU (ms) | Wall p95 range (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Recorded | 0.864188 | 0.007167 | 0.856573 | 0.661917 | 0.201907 | 0.964–1.633 |
| Persistent | 1.513282 | 0.007437 | 1.503334 | 1.303073 | 0.210104 | 1.559–1.690 |

These are [diagnostic runs](performance.md#metal-command-timing) with
timestamp collection enabled. Each column except the p95 range is the
median of four process medians, with 120 warm calls per process. GPU
time is included in commit and wait. We subtract GPU time from the
matching wall sample before aggregation. This remainder can include
queueing, synchronization, transfers and host work. It does not measure
CPU execution alone.

The recorded GPU interval by itself exceeds the earlier necessary
threshold of 0.650358 ms for the 1.5× compute goal. The
[raw archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-timing-58c4b92.json)
includes the first call, candidate permutation and three warmups in
each device trace. The maximum absolute cost errors were 0.00008392334
for recorded execution and 0.000099182129 for persistent execution.

## Four-row conditioning on Apple CPU

On M3 Max, four workers now process independent rows together in both
modulated normalization stages. Transposing the partial sums preserves
the order of FP32 additions within each row. Shared attention prefixes,
tails and the final unmodulated head keep the single-row path.

The frozen LeWM profile uses synchronous FP32 scoring of all 64 plans.
Each order below contains four pairs of processes with 120 warm scores
per process. Combined columns take the median of eight process statistics.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| A · `e85eea7` | [1.574729](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm4-e85eea7.json) | [1.577438](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm4rev-e85eea7.json) | 1.574729 | 1.682917 |
| B · `8b60251` | [1.561177](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm4-8b60251.json) | [1.566000](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm4rev-8b60251.json) | 1.563761 | 1.660854 |

All eight warm pairs improved, with a 0.70% reduction in combined median.
Median first-call latency rose from 2.303 to 2.391 ms. In the
[sustained run](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-norm4.json)
all four pairs improved. Pooling 7,680 calls per revision gave medians
of 1.584646 and 1.566146 ms and p95 of 1.680375 and 1.666917 ms.
Candidate 26 won throughout. Maximum absolute error was 0.000068664551.
The two-model replay below matched all 98 FP32 arrays bit for bit.

The Release `jepa-kernel-bench` at `997d8ce` checks the grouped output
against the single-row result, including the 18- and 33-row tails.
For 48 rows, median latency fell from 2.25 to 1.42 µs and p95 from
2.33 to 1.46 µs over 201 samples after 20 warmups. The full scorer
still performs 1,670,711,296 counted FLOPs. The
[observed 2,107.06 GFLOP/s](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-af4dd10.json)
requires at most 1.189367 ms for the 1.5× goal. This necessary condition
remains unmet.

## Shared action encoding on Apple CPU

On M3 Max, `4310037` shares the two history actions across each worker's
16 candidates. All 64 plans retain eight actions. Each process measured
120 synchronous FP32 scores after warmup on the frozen LeWM profile.
The table gives medians of process statistics across the two orders.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| A · `1d9933b` | [1.599083](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-past-1d9933b.json) | [1.604021](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-pastrev-1d9933b.json) | 1.600990 | 1.709605 |
| B · `4310037` | [1.591302](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-past-4310037.json) | [1.596979](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-pastrev-4310037.json) | 1.594833 | 1.690813 |

Seven of eight pairs improved. The combined median fell 0.38%.
The first baseline process took 11.125459 ms for its first score.
All four [sustained pairs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-past.json)
improved. Pooling 7,680 scores per revision gave medians of 1.604646
and 1.586355 ms and p95 of 1.698500 and 1.672250 ms.
Candidate 26 won throughout with maximum absolute error 0.000068664551.

The [smaller work count](performance.md#native-scorer-work-counts),
[paired probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-past-4310037.json)
and [earlier probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-queue-9239b8a.json)
require a median at or below 1.195911 ms for 1.5×. All eight candidate
medians exceed this threshold.

Scores and host plans matched bit for bit across both libraries on
the trained and fixture models with all seven Apple worker counts.
Each worker count used ten score inputs and CEM and MPPI at 1, 3 and
32 iterations with seed 12. To repeat the comparison, use

```sh
python tests/cpu_replay.py before/libjepa.dylib after/libjepa.dylib trained.gguf fixture.gguf
```

An experimental vector exponential for SiLU preserved candidate rankings
on these inputs but changed an unbounded 32-iteration MPPI action component
by 6.055683. The shared action path retains scalar FP32 exponential calls.

## Fused NEON GELU correction

Revision `dfb2cc4` rounds the final FP32 multiply and subtract once
and processes the 48-row tile in groups of four vectors. It preserves
the Horner order, cutoff and three squarings. On the four-worker M3 Max
LeWM profile all eight paired medians improved. Each process returned
64 costs synchronously for 120 warm scores. The table takes the median
of each process statistic.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `98c1bda` | [1.622719](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fms-98c1bda.json) | [1.625250](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fmsrev-98c1bda.json) | 1.623625 | 1.710959 |
| `dfb2cc4` | [1.598105](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fms-dfb2cc4.json) | [1.608969](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fmsrev-dfb2cc4.json) | 1.602667 | 1.695000 |

Median latency fell 1.29%. The slowest process p95 rose from 1.745500
to 1.859542 ms. In the [sustained runs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-fms.json)
all four pairs improved. Pooling 7,680 samples per revision gave medians
of 1.625459 and 1.591167 ms and p95 of 1.722625 and 1.682666 ms.
The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-fms-dfb2cc4.json) and the
[earlier queue probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-queue-9239b8a.json) still
require at most 1.205080 ms for the 1.5× criterion.

Candidate 26 won throughout. The maximum absolute cost error against
the fixed reference rose from 0.000061035156 to 0.000068664551.
A separate comparison with the previous library covered ten input
sets on each of the trained and fixture models at all seven worker
counts. Rankings agreed. With seed 12 and 1, 3 and 32 host planner
iterations, CEM outputs agreed exactly. The largest absolute change
in an MPPI action component was 0.000007317 (rounded up).

## NEON GELU cutoff

At `3391ed5` one mask zeros the magnitude at and beyond six before
evaluating the correction polynomial. This removes a separate clamp.
The final maximum still uses the original input. The polynomial and
FP32 evaluation order inside the cutoff are unchanged.

On M3 Max, all eight pairs improved on the four-worker LeWM profile.
The median of process medians fell from 1.647979 to 1.631354 ms
(1.01%). Median process p95 fell from 1.743229 to 1.739688 ms.
Each process measured 120 warm synchronous scores and checked all
64 costs. The maximum absolute error remained 0.000061035156 and
candidate 26 won throughout.

| Process order | Baseline median (ms) | Candidate median (ms) |
| --- | ---: | ---: |
| AB BA BA AB | [1.641208](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-cutoff-58dc182.json) | [1.625500](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-cutoff-3391ed5.json) |
| BA AB AB BA | [1.649667](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-cutoffrev-58dc182.json) | [1.635761](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-cutoffrev-3391ed5.json) |

The [sustained comparison](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-cutoff.json)
had mixed results. Two of four pairs improved. Across 7,680 scores per
revision, pooled median latency rose from 1.631896 to 1.633417 ms
while p95 fell from 1.744125 to 1.732792 ms. The
[matched product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-cutoff-3391ed5.json)
and the earlier queue experiment still require at most 1.205080 ms
for the 1.5× criterion.

## Interleaved NEON GELU

On M3 Max, `6f5429d` evaluates each polynomial coefficient across
independent vectors before advancing to the next coefficient. Groups
of four, five, three and six vectors cover 16, 20, 36 and 48 rows
respectively. The FP32 Horner order and the three squarings within
each lane stay unchanged. The fixed four-worker LeWM score returned
all 64 costs and selected candidate 26 with maximum absolute error
0.000061035156 in every process.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `ebae283` | [1.680802](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-chains-ebae283.json) | [1.676458](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-chainsrev-ebae283.json) | 1.680240 | 1.765833 |
| `6f5429d` | [1.642365](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-chains-6f5429d.json) | [1.635052](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-chainsrev-6f5429d.json) | 1.635646 | 1.715104 |

All eight paired medians improved. Each column takes the median of
the corresponding per-process statistic for 120 warm scores. Combined
median latency fell 2.65%. The slowest process p95 rose from 1.788958
to 2.300667 ms. A [separate sustained comparison](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-chains.json)
ran four processes of 1,920 scores per revision. Pooled median latency
fell from 1.685855 to 1.638521 ms and p95 from 1.767083 to 1.723417 ms.

The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-chains-6f5429d.json)
matches the executable from the queue experiment. The 1.5× necessary
threshold stays at 1.205080 ms when both measurements are included.

## NEON conditioning on Apple CPU

At `5a88aa6`, Apple silicon uses two four-lane FP32 vectors for the
eight independent accumulators in each normalization. The final reduction
keeps the original scalar order. Modulation and the learned affine
transform use vector multiply-adds. The four-worker prefix schedule and
dense work count remain unchanged.

| Revision | AB BA BA AB median (ms) | BA AB AB BA median (ms) | Combined median (ms) | Combined p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| `93193f5` | [1.739427](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm64-93193f5.json) | [1.739219](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm64rev-93193f5.json) | 1.739427 | 1.846105 |
| `5a88aa6` | [1.687656](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm64-5a88aa6.json) | [1.696323](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-norm64rev-5a88aa6.json) | 1.692323 | 1.791062 |

Each entry takes the median of the per-process statistic for 120 warm
scores. All eight pairs improved on M3 Max, reducing combined median
latency by 2.71%. The first candidate process took 13.63 ms on its
first score. All other first calls took less than 3.31 ms. All runs
chose candidate 26 and verified every cost with a maximum absolute
error of 0.000061035156. A separate four-worker comparison across the
trained and generated models matched 57,344 costs bit for bit.
A [sustained comparison](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-norm64.json)
of 7,680 scores per revision reduced pooled median latency from
1.731667 to 1.668375 ms.

The [product probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-norm64-5a88aa6.json)
reached 1667.13 GFLOP/s. The necessary 1.5× threshold on this evidence
is 1.514745 ms. The [same executable in the queue experiment](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-queue-9239b8a.json)
reached 2095.53 GFLOP/s with four workers on the same machine. This
tightens the necessary threshold to 1.205080 ms. Every candidate median
exceeds both. The [audit command](performance.md#check-compute-gap-evidence)
checks that the product executables have matching SHA-256 digests.

## Shared history on Apple CPU

On M3 Max with four workers, reusing causal history reduced the warm
median by 2.59% and the median p95 by 2.09%. Both measures improved in
all eight pairs. A is `6d73e1e`, B is `b2ffec8`. Each process measured
120 synchronous FP32 scores after warmup on the trained LeWM profile.
The cells report medians of process statistics in ms.

| Order | A median | B median | A p95 | B p95 |
| --- | ---: | ---: | ---: | ---: |
| AB BA BA AB | [1.774750](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-prefix-6d73e1e.json) | [1.724625](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-prefix-b2ffec8.json) | 1.863562 | 1.808021 |
| BA AB AB BA | [1.779313](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-prefixrev-6d73e1e.json) | [1.741865](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-prefixrev-b2ffec8.json) | 1.869001 | 1.832896 |
| Combined | 1.778927 | 1.732906 | 1.863562 | 1.824646 |

The median first score fell from 2.6076 to 2.5136 ms. All processes
selected candidate 26 with maximum absolute error 0.00006104 across
64 costs. A separate comparison on the trained and generated models
matched all 57,344 scores bit for bit across 896 calls, including candidate
permutations and edits at worker boundaries.

The [reduced work count](performance.md#native-scorer-work-counts)
excludes SIMD padding. The [paired product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-prefix-b2ffec8.json)
requires a median of at most 1.512294 ms for 1.5×. The
[faster earlier product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-08890c9.json) tightens this
to 1.381015 ms. Both exclude a 1.5× result. The
[Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-prefix-b2ffec8.json) used the same binary.

## Final row attention on Apple CPU

On M3 Max with four workers, the second predictor block now computes only
the last attention output and stores it in place for projection. Both
versions use the same full QKV matrices, keys, values and dot-product order.
The [work count](performance.md#native-scorer-work-counts) falls by two
attention pairs per step and candidate.

Each process ran 120 warm synchronous scores on the trained LeWM FP32
profile. A is `5ae508a` and B is `6d73e1e`. Each column summarizes the
corresponding process statistics by their median, in ms.

| Order | A median | B median | A p95 | B p95 |
| --- | ---: | ---: | ---: | ---: |
| AB BA BA AB | [1.794000](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastrow-5ae508a.json) | [1.774344](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastrow-6d73e1e.json) | 1.878980 | 1.862813 |
| BA AB AB BA | [1.797396](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastrowrev-5ae508a.json) | [1.780667](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastrowrev-6d73e1e.json) | 1.876688 | 1.860000 |
| Combined | 1.794000 | 1.774344 | 1.878980 | 1.862709 |

Six of eight pairs improved. The combined median fell 1.10% and the
median p95 fell 0.87%. The median first call rose from 2.5514 to 2.5918 ms.
All processes selected candidate 26 with maximum absolute error 0.00006104
across the 64 costs. Separate tests with the trained and generated models
matched the previous library bit for bit for ten scoring cases and both
CEM and MPPI at 1, 3 and 32 iterations for each worker count dividing 64.

The [paired products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-lastrow-6d73e1e.json) give
a necessary threshold of 1.600781 ms for 1.5×. The
[faster earlier product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-08890c9.json) tightens this
to 1.463268 ms. Both exclude a 1.5× result. The
[Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-lastrow-6d73e1e.json) used the same library.

## Apple MLP layout

The four-worker CPU scorer writes each of the 2,048 hidden channels
contiguously across 16 candidates or 48 history rows. The expansion
produces this order directly. The second projection reads it directly.
Each worker broadcasts one bias per channel in the NEON activation loop.
Neither the FP32 matrix sizes nor the private workspace size changed.

We repeated the [NEON comparison](#neon-activation-on-m3-max) with the
same NEON library as the baseline. Each entry covers four processes of
120 warm synchronous scores. All processes selected candidate 26 with
maximum absolute cost error 0.00006104.

| Hidden layout | Warm median (ms) | p95 range (ms) | First call range (ms) |
| --- | ---: | ---: | ---: |
| [Row-major · 8a68712](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-channels-8a68712.json) | 2.082583 | 2.166–2.590 | 2.721–3.021 |
| [Channel-major · 61fb40e](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-channels-61fb40e.json) | 1.783427 | 1.877–1.904 | 2.531–2.884 |

Both median and p95 fell in all four pairs. The median of medians fell
14.36%. One first call was slower. In a separate check, all 64 costs
matched bit for bit across both libraries on ten input cases per model
and worker count. We used trained and synthetic weights with 1, 2, 4,
8, 16, 32 and 64 workers. Only four workers use the new layout.

The [product rounds](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-channels-61fb40e.json)
in this comparison require at most 1.516646 ms to reach 1.5× the compute
floor. The [earlier CPU products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-08890c9.json)
give a tighter necessary threshold of 1.464128 ms. That requires at least
another 17.9% reduction in warm latency. The [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-channels-61fb40e.json)
used the candidate library and replayed 118 commands per score.

## NEON activation on M3 Max

We compared two four-worker Accelerate builds in A B, B A, B A, A B
order. Each pair followed independent CPU and Metal product measurements.
Each process timed 120 warm synchronous scores on the same 30-epoch
Toy Square model. All eight processes selected candidate 26 and the
maximum absolute cost error was 0.00006104.

| Bias and GELU | Warm median (ms) | p95 range (ms) | First call range (ms) |
| --- | ---: | ---: | ---: |
| [Portable · f0a92e3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-neon-f0a92e3.json) | 2.138771 | 2.210–2.238 | 2.803–3.016 |
| [NEON · 8a68712](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-neon-8a68712.json) | 2.084490 | 2.168–2.191 | 2.860–3.270 |

The median of process medians fell 2.54%. All four warm medians and
p95 values improved in paired comparisons. The slowest first call
increased. The [single-worker test](development/index.md#time-a-cpu-kernel)
showed little difference in isolation. For 16 rows it took 13.83 µs
with the portable loop and 13.92 µs with NEON. For 48 rows it took
40.96 and 40.75 µs respectively. The 2.54% result applies to full scoring.

The [product measurements](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-neon-8a68712.json)
require a median of at most 1.600371 ms for the 1.5× compute goal.
Even the fastest process took at least 1.9499× the compute floor.
The [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-neon-8a68712.json)
used the same library as the NEON run and replayed 118 commands per score.

## Metal weight layout and history

We ran two separate A B, B A, B A, A B comparisons on M3 Max.
Each pair followed an independent CPU and Metal product round.
Every score process checked all 64 costs and selected candidate 26.
Each table entry summarizes four processes of 120 warm calls apiece.
The first call includes pipeline creation. All first calls and all
warm samples are in the linked reports.

| Change and library | Commands | Warm median (ms) | p95 range (ms) | First call range (ms) |
| --- | ---: | ---: | ---: | ---: |
| [Original expansion · 107029e](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mlppack-107029e.json) | 125 | 0.961406 | 1.102–3.711 | 5.740–10.137 |
| [Tiled expansion · d7a2347](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-mlppack-d7a2347.json) | 125 | 0.912927 | 1.495–3.991 | 4.221–70.433 |
| [Shift history · d7a2347](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-ring-d7a2347.json) | 125 | 0.919990 | 1.091–1.461 | 4.018–6.470 |
| [Rotate history · f0a92e3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-ring-f0a92e3.json) | 118 | 0.904781 | 1.134–1.341 | 6.113–63.473 |

The first change puts each 8 × 8 expansion tile in contiguous storage.
The median of process medians fell 5.0%, with three of four pairs faster.
The slowest p95 increased. The second experiment reused the exact same
intermediate library and [rotated the history slots](performance.md#metal-scorer).
The median fell 1.7% but only two of four pairs improved. The reduction
in command count is reproducible. The timings give weaker evidence for
a latency improvement. Neither comparison establishes a cold-start gain.

The maximum absolute cost error was 0.00008392334. The Metal MLP test
checked all 16 partial products against FP64 at 64 and 192 rows using
two inputs each. Maximum absolute error was below 0.00000349. With
Metal validation enabled, the original and final builds returned identical
FP32 score and plan bytes for trained and synthetic inputs, both execution
modes and both CEM and MPPI at 1, 3 and 32 iterations.

The [layout products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-mlppack-d7a2347.json)
give a necessary median of at most 0.650358 ms for the 1.5× compute goal.
The [history products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-ring-f0a92e3.json)
give 0.687851 ms in the second experiment. Neither series reaches the goal.
Separate CPU controls used each new build after the respective Metal comparison.

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/m3-max-metal-mlppack-*.json \
    bench/results/m3-max-metal-ring-*.json
python bench/compute_gap.py bench/results/apple-products-ring-f0a92e3.json \
    bench/results/m3-max-metal-ring-f0a92e3.json
```

## Zen 4 projections without padding

The eight-worker scorer now processes exactly 66 action rows per worker
and 10 and 17 output rows for the two shared prefixes. This removes
the [remaining 8,531,968 padding FLOPs](performance.md#eight-worker-avx-512-prefix-reuse).
All 56 arrays in the two-model score and planner replay matched bit
for bit. The useful FP32 work and conditional time bound are unchanged.

The table reports medians of four process statistics in microseconds
from `taskset -c 0 build/test-projection --profile` on the Z1 Extreme.
Each pair uses the same inputs, bias and packed weights. All cases
passed the FP64 comparison and matched the padded controls.

| Projection | Rows | Padded median | Exact median | Padded p95 | Exact p95 |
| --- | --- | ---: | ---: | ---: | ---: |
| Action input | 72 → 66 | 0.411 | 0.226 | 0.416 | 0.231 |
| Action output | 72 → 66 | 3.757 | 3.477 | 3.778 | 3.487 |
| Modulation | 72 → 66 | 22.552 | 20.764 | 22.613 | 20.804 |
| Attention output, step 0 | 16 → 10 | 3.356 | 2.104 | 3.362 | 2.114 |
| Attention output, step 1 | 24 → 17 | 5.015 | 3.587 | 5.025 | 3.602 |

We compared [A at f36300e](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-exact-f36300e.json)
with [B at 2af37d0](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-exact-2af37d0.json)
using one executable pinned to CPUs 0–7. The first campaign followed
the [two-order protocol](#full-scores-on-eight-workers). High tail
latency prompted a repeat with the opposite starting build. Each
campaign contains eight 120-call and eight 1,920-call processes per
build. All samples are included in the pooled statistics below.

| Phase | A median (ms) | B median (ms) | A p95 (ms) | B p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Short | 2.799936 | 2.794185 | 2.875184 | 2.865296 |
| Short repeat | 3.024442 | 2.921412 | 5.742196 | 5.614831 |
| Sustained | 2.817477 | 2.814928 | 4.472515 | 4.542136 |
| Sustained repeat | 2.824554 | 2.810193 | 5.470692 | 5.402367 |
| [Sustained combined](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-exact.json) | 2.821440 | 2.811957 | 5.346843 | 5.287407 |

B won 14 of 16 short pairs and 10 of 16 sustained pairs. It won only
three of the first eight sustained pairs. The combined sustained median
fell 0.34%. Both builds reached process medians above 5 ms during the
repeat. Other CPU activity was visible immediately afterwards. The
size of any end-to-end improvement remains uncertain. The pooled
median missed 2.60 ms. Each process verified 64 costs, with candidate
26 best and maximum absolute error 0.00006104.

### Consecutive Zen 4 runs

The `zen4-cpu-short4-2af37d0` recheck used the same B executable,
library, schedule and CPU affinity as above. Four consecutive 120-call
processes gave a pooled median of 2.365988 ms and p95 of 2.426449 ms.
All four medians met the 2.60 ms target. The next four processes ran
1,920 calls each. Their medians were 2.358563, 2.362992, 2.754500
and 2.763421 ms in order. The pooled sustained median of 2.738931 ms
missed the target, with a p95 of 2.780217 ms. We did not sample clocks
during these runs. Both groups missed the conditional 1.857563 ms
threshold for 1.5× the eight-worker compute bound.

A [separate 7,680-call run](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-clocks-2af37d0.json)
sampled `scaling_cur_freq` for CPUs 0–7 and `k10temp` every 100 ms
from CPU 15. Its median was 2.765145 ms and p95 was 2.815984 ms.
The first three 960-call windows stayed near 3.18 GHz and the last
five near 2.71 GHz. Grouping those windows after inspection gives
2.364425 and 2.782312 ms medians. Multiplying each by the corresponding
group median frequency gives approximately 7.55 and 7.54 million
cycles per worker. This estimate uses sampled frequencies and elapsed
time. It cannot establish why frequency changed. The diagnostic left
the power and clock settings unchanged.

## Zen 4 exact MLP rows

On the Z1 Extreme, [A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-mlp5-968e1e8.json)
used 12 and 18 rows for the first two MLPs.
[B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-mlp5-f36300e.json)
used 10 and 17. Five-row panels remove 12,582,912 padded FLOPs per
score. The [useful work bound](performance.md#eight-worker-avx-512-prefix-reuse)
stays the same. All 56 arrays matched bit for bit across builds in the
two-model FP32 score and plan replay.

Four runs of `taskset -c 0 build/test-projection --profile` on the
candidate measured both panel sizes and the old padded shapes. Each
entry below is the median of four process statistics in microseconds.

| Rows | Median | p95 |
| ---: | ---: | ---: |
| 12 | 43.777 | 46.197 |
| 10 | 36.719 | 38.723 |
| 18 | 65.854 | 68.379 |
| 17 | 61.911 | 64.411 |

We used the same executable and CPUs 0–7 in the
[two-order protocol](#full-scores-on-eight-workers) below. These are
pooled synchronous timings for the frozen 64-candidate workload.

| Calls per build | A median (ms) | B median (ms) | A p95 (ms) | B p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| 8 × 120 | 2.812875 | 2.790797 | 2.862889 | 2.834867 |
| [8 × 1,920](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-mlp5.json) | 2.819600 | 2.787635 | 2.868682 | 2.986511 |

B won all eight pairs at each duration. Its sustained median fell
1.13% and its pooled p95 rose 4.11%. One B process had a p95 of
4.317 ms. Neither build reached 2.60 ms in this campaign. All processes
verified 64 costs with best candidate 26 and maximum absolute error
0.00006104.

## Zen 4 four-row conditioning

At `968e1e8` each AVX-512 worker processes four rows of 64 channels
together for normalization and modulation. Transposing the eight partial
sums keeps the original addition order within each row. The first two
windows retain shared prefix reuse. A tail of one or two rows uses the
single-row implementation. The full scorer matched all 56 FP32 arrays
from `390cb5b` across two models, four worker counts, scores and plans.

On the Z1 Extreme, one native GCC 16.2.1 run of
`taskset -c 0 build/jepa-kernel-bench` gave these single-thread times in
microseconds after 20 warmups and 201 samples per case.

| Rows | Single median | Single p95 | Four-row median | Four-row p95 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.41 | 0.42 | 0.20 | 0.20 |
| 10 | 0.50 | 0.51 | 0.30 | 0.31 |
| 17 | 0.84 | 0.84 | 0.42 | 0.43 |
| 24 | 1.16 | 1.17 | 0.53 | 0.54 |

### Full scores on eight workers

We pinned the frozen FP32 workload to CPUs 0–7. The same executable
loaded [A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cond4-390cb5b.json)
and [B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-cond4-968e1e8.json)
in AB BA BA AB order for 120 calls per process, then in the same order
for 1,920 calls per process. We reversed the build order for a second
long series, then repeated the short tests in that reversed order.
Each process timed its first call separately and warmed up three times.

| Phase | A median (ms) | B median (ms) | A p95 (ms) | B p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Short before sustained | 2.396247 | 2.389793 | 2.442271 | 2.428636 |
| [Sustained, pooled](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-cond4.json) | 2.857367 | 2.848476 | 3.034504 | 2.892535 |
| Short after sustained | 2.875059 | 2.864056 | 2.906481 | 2.900775 |

Short rows report medians of four process statistics. B won six of
eight short pairs and five of eight sustained pairs. Over 15,360
sustained calls per build the median fell 0.31%. Two A processes
had p95 above 4 ms. The results do not establish a repeatable tail
improvement. Both builds exceeded 2.60 ms under sustained load.
All runs selected candidate 26 with maximum absolute error 0.00006104.
The dense work bound is unchanged.

## Zen 4 panel pairs

At `d44d971` the AVX-512 MLP reuses a broadcast across two packed
32-channel weight panels. This halves the number of input broadcasts
for each row. It preserves the dense work count, FP32 accumulation order
and GELU polynomial. All eight supported MLP row counts passed the
FP64 comparison. The largest error across the projection tests was
0.000003773.

On a Z1 Extreme with eight workers pinned to CPUs 0–7, the warm median
fell **2.57%** from 2.562271 to 2.496503 ms. All four pairs improved.
Each process scored 120 batches of the frozen workload. The largest
absolute cost error was 0.00006104. The [conditional Zen 4
ceiling](#compact-zen-4-queries) still gives a 1.318662 ms floor
and a 1.977993 ms target. The new median is 1.893× that floor.

| Library and samples | Four medians (ms) | p95 range (ms) | Passed |
| --- | --- | --- | --- |
| [A · beadd36](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-panels-beadd36.json) | 2.5717 / 2.5625 / 2.5621 / 2.5579 | 2.573–2.701 | 4/4 |
| [B · d44d971](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-panels-d44d971.json) | 2.4995 / 2.4935 / 2.5004 / 2.4907 | 2.521–2.546 | 4/4 |

### Sustained scoring on Zen 4

An initial 1,920-call run of B had a 2.4972 ms median and a 2.9388 ms
p95. We then ran two groups of four processes, each with 1,920 calls.
The first process in each group ran faster than later processes,
regardless of which version started. The [nine raw
traces](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-panels.json)
include the initial diagnostic. Each row below follows launch order.

| Group | First median (ms) | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: |
| A B B A | 2.5591 | 2.9191 | 2.9532 | 3.0288 |
| B A A B | 2.5286 | 3.0432 | 3.0399 | 2.9860 |

A [separate 7,680-call B run](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-clocks.json)
had a 2.9477 ms median and a 2.9852 ms p95. A sampler on CPU 15 read
Linux `scaling_cur_freq` for CPUs 0–7 and the `k10temp` temperature
sensor about every 100 ms. Across the first and last 960-call windows
the median reported frequency fell from 3,219 to 2,715 MHz while latency
rose from 2.4955 to 2.9741 ms. The clocks help explain the timing change.
They cannot identify the cause of the frequency drop or establish a
hardware ceiling. We left power and clock settings unchanged.

The sampler starts at process launch. We estimate the window boundaries
by summing call times and exclude 100 ms at each edge when aggregating
clock readings. The report tests print all eight windows. To reproduce
the warm score check and the sustained workload, use the same FP32 model
and reference as the [latency profile](performance.md#frozen-latency-profile).

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/zen4-cpu-panels-*.json
JEPA_SCORE_MODE=specialized JEPA_TRACE_DISPATCH=1 JEPA_BENCH_SAMPLES=1 \
  JEPA_BENCH_EXPECT_LIBRARY="$PWD/build/libjepa.so" LD_LIBRARY_PATH="$PWD/build" \
  taskset -c 0-7 build/jepa-bench model.gguf CPU 8 64 8 7680 reference64.bin
```

## Parallel CUDA frame projections

At `0c03bd3` the CUDA scorer projects all three frames of an attention head
in parallel. The block grew from 192 to 576 threads while keeping its
12 KiB shared tile and FP32 accumulation order. Both layers compute all
QKV products. The second layer mixes only the newest query as before.

On the RTX 4090 Laptop, the median of four warm process medians fell
**3.0%**, from 0.323978 to 0.314258 ms. All four pairs improved.
Each process scored 120 batches of 64 candidates, verified all costs and
chose candidate 26. The maximum absolute error was 0.00008392334.
All eight post-run SM clock samples read 2340 MHz.

| Revision and raw scores | Four medians (ms) | p95 range (ms) | First score range (ms) |
| --- | --- | --- | --- |
| [A · 6c1f09e](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-frames-6c1f09e.json) | 0.323853 / 0.323882 / 0.324073 / 0.324284 | 0.324–0.340 | 2.863–2.968 |
| [B · 0c03bd3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-frames-0c03bd3.json) | 0.314145 / 0.314215 / 0.314301 / 0.314521 | 0.315–0.338 | 2.721–2.945 |

The [A kernel profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-frames-6c1f09e.json)
and [B kernel profile](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-frames-0c03bd3.json)
show a drop from 4.384 to 3.678 µs for 192 output rows and 4.096 to
3.424 µs for 64. These are isolated device events. The table measures
synchronous host calls including transfers. The fastest
[FP32 product](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-frames-0c03bd3.json)
reached 20,782.88 GFLOP/s. The necessary median for the 1.5× compute
goal is at most 0.128896 ms. All four B medians exceed 3.65× the
estimated upper limit on the compute floor.

We also checked the [paired runner](performance.md#pair-two-linux-gpu-builds)
on the same HIP binaries as the [eight-row MLP comparison](#eight-row-hip-mlp).
The medians were [1.9258 ms for A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-verify-ecd0e95.json)
and [1.7919 ms for B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-verify-6c1f09e.json).
B's p95 ranged from 3.312 to 3.354 ms. Both medians shifted between
experiments with identical binaries. Compare A and B within each run.

## Eight-row HIP MLP

The [fused MLP](performance.md#experimental-gpu-scorer) computes the same
32 × 64 FP32 tile in both versions. On HIP, B (`6c1f09e`) assigns eight
rows to each of 64 threads where A (`ecd0e95`) used four rows and 128
threads. The compiled gfx1103 kernel uses 163 vector registers per thread,
up from 96. Both report zero spills. The CUDA control retains four rows.

Each device ran A B, B A, B A, A B. Each pair followed the original
three product probes. The two wide probes ran after the score processes.
We checked the loaded library, reused the same benchmark executable and
verified all 64 costs. Each process measured 120 synchronous calls and
selected candidate 26. An earlier build reused a stale HIP object. We
discarded that comparison and forced a rebuild before collecting these
samples. The archive test checks that A matches the original library
digest and that B has a different digest.

| Backend and samples | Four medians (ms) | p95 range (ms) | Maximum absolute error |
| --- | ---: | ---: | ---: |
| [HIP A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-rows-ecd0e95.json) | 1.9533 / 1.9509 / 1.9590 / 1.9660 | 3.465–3.480 | 0.00006104 |
| [HIP B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-rows-6c1f09e.json) | 1.8471 / 1.8526 / 1.8481 / 1.8650 | 3.333–3.390 | 0.00006104 |
| [CUDA A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rows-ecd0e95.json) | 0.3243 / 0.3247 / 0.3244 / 0.3264 | 0.325–0.341 | 0.00008393 |
| [CUDA B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-rows-6c1f09e.json) | 0.3241 / 0.3241 / 0.3244 / 0.3247 | 0.325–0.346 | 0.00008393 |

HIP latency fell 5.4% from 1.9561 to 1.8504 ms across process medians.
The [HIP event timings for A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-rows-ecd0e95.json)
and [B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-rows-6c1f09e.json)
show a smaller 64-row MLP improvement (33.77 to 32.70 µs) than at
192 rows (85.75 to 77.41 µs). CUDA medians differed by less than 0.1%.
All eight CUDA post-run clocks read 2340 MHz.

The [HIP products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-rows-6c1f09e.json)
reached 1,719.08 GFLOP/s. The necessary median for 1.5× is now at most
1.558292 ms. The [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-rows-6c1f09e.json)
give 0.129651 ms in this series. Both devices still miss the compute goal.

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/z1-extreme-rows-*.json \
    bench/results/4090-laptop-rows-*.json
python bench/compute_gap.py bench/results/hip-products-rows-6c1f09e.json \
    bench/results/z1-extreme-rows-6c1f09e.json
python bench/compute_gap.py bench/results/cuda-products-rows-6c1f09e.json \
    bench/results/4090-laptop-rows-6c1f09e.json
```

## Wide GPU product

At `ecd0e95`, we repeated the Linux GPU scoring protocol and then ran
two additional [FP32 product measurements](performance.md#check-compute-gap-evidence)
on each GPU. The new 128 × 128 tile reuses each block's inputs across more
outputs. The scoring kernels retained their original tile sizes. Each GPU
ran two rounds of ordinary BLAS, packed BLAS, the predictor tile and two
independent score processes before the additional products.

| Backend and samples | Best of three original probes (GFLOP/s) | Two wide runs (GFLOP/s) | Four score medians (ms) | p95 range (ms) |
| --- | ---: | ---: | ---: | ---: |
| [ROCm products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-ecd0e95.json) and [scores](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-ecd0e95.json) | 1,037.83 | 1,693.95 / 1,688.49 | 1.9490 / 1.9527 / 1.9486 / 1.9464 | 3.445–3.469 |
| [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-ecd0e95.json) and [scores](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-ecd0e95.json) | 20,705.09 | 16,031.03 / 16,040.68 | 0.3241 / 0.3240 / 0.3241 / 0.3242 | 0.325–0.346 |

On ROCm, the original probes gave a necessary median of at most
2.581181 ms. With 1,785,888,768 dense FLOPs and the faster product, the
threshold drops to 1.581410 ms. All four measured score medians exceed
the dense compute floor by **at least 1.846×**. The median of medians
was 1.948824 ms, so latency must fall by at least 18.9% to reach 1.5×.
The true peak may be higher, which would tighten this requirement.

On CUDA the fastest product remained packed BLAS. The necessary median
was 0.129380 ms in this series. All eight score processes passed the
absolute latency budgets, selected candidate 26 and kept maximum absolute
error below 0.000084. CUDA post-run clocks were 2340 MHz. Separate
FP64 tests of the wider tile on both devices checked every output on
two 256-row inputs. Maximum absolute error was below 0.000016.

```sh
python tests/latency_reports.py
python bench/compute_gap.py bench/results/hip-products-ecd0e95.json \
    bench/results/z1-extreme-ecd0e95.json
python bench/compute_gap.py bench/results/cuda-products-ecd0e95.json \
    bench/results/4090-laptop-ecd0e95.json
```

## Metal command replay

On M3 Max, [recording the score once](performance.md#metal-scorer)
reduced the median of process medians by 15.8%, from 1.1600 to 0.9769 ms.
We compared A (`9ee6603`, direct encoding) and B (`4d6c224`, indirect
commands) using the same executable in order A B, B A, B A, A B.
Each pair followed one round of [independent products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-icb-4d6c224.json).
Each process timed 120 synchronous FP32 scores. The four B processes
reported 125 recorded commands each. All eight selected candidate 26
and had maximum absolute error 0.00008393.

| Library and samples | Four medians (ms) | Four p95 values (ms) | First call range (ms) |
| --- | ---: | ---: | ---: |
| [A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-icb-9ee6603.json) | 1.1619 / 1.1582 / 1.1399 / 1.1662 | 1.326 / 1.471 / 1.783 / 1.644 | 3.693–6.127 |
| [B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-icb-4d6c224.json) | 0.9628 / 0.9841 / 0.9861 / 0.9696 | 1.180 / 1.491 / 1.179 / 1.196 | 4.287–6.752 |

Recording adds setup work on the first call. All four warm medians
improved. The second pair had a slightly higher p95 with B. The
independent product rate requires a median of at most 0.658184 ms
to reach the 1.5× compute target. Four [CPU control processes](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-icb-4d6c224.json)
ran afterwards with B and gave a median of 2.1487 ms.

We also compared A and B on the trained and synthetic models, changing
states, plans and goals between calls. FP32 cost arrays and CEM and MPPI
actions matched bit for bit in both resident and replay sampling modes
at 1, 3 and 32 iterations. The `persistent_inputs` test interleaves scoring
and planning on one context to detect stale inputs.

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/m3-max-*-icb-*.json
python bench/compute_gap.py bench/results/apple-products-icb-4d6c224.json \
    bench/results/m3-max-metal-icb-4d6c224.json bench/results/m3-max-cpu-icb-4d6c224.json
```

## Metal output projections

The [Metal scorer](performance.md#metal-scorer) used to launch 24 SIMD
groups for the first attention output projection and eight for the second.
Splitting the reduction raised these counts to 96 and 64 without allocating
a new buffer or adding a dispatch. The persistent schedule is unchanged.

On M3 Max, we compared A (`14b9bab`) and B (`9ee6603`) in order
A B, B A, B A, A B. Each pair followed a round of
[independent FP32 products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-split-9ee6603.json).
We used the same executable and checked which library each process
loaded. Each process measured 120 synchronous calls and chose candidate 26.

| Library and samples | Four medians (ms) | Four p95 values (ms) | Maximum absolute error |
| --- | ---: | ---: | ---: |
| [A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-split-14b9bab.json) | 1.2976 / 1.3158 / 1.3137 / 1.2946 | 1.432 / 1.507 / 1.430 / 2.059 | 0.00009919 |
| [B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-split-9ee6603.json) | 1.1524 / 1.0346 / 1.1230 / 1.1469 | 1.450 / 1.470 / 1.314 / 1.842 | 0.00008393 |

The median of process medians fell 13.1%, from 1.3057 to 1.1349 ms.
All four pairs improved. Both medians were slower than the earlier
[`f9e32bd` run](https://github.com/mizorewww/jepa.cpp/blob/beadd36/docs/results.md#five-device-latency-challenge). The measured gain
applies to this comparison only. The product rate still excludes the
1.5× compute goal, which would require at most 0.704570 ms here.
Four [CPU control processes](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-split-9ee6603.json)
ran afterwards with B and gave a median of 2.1525 ms.

Run `test-metal-projection` in a Metal test build to compare every partial
dot product against FP64 for both row counts and one, four or eight parts.
The test changes inputs and poisons the output before each pass. The
largest absolute error across the six shapes was 0.00000315 or less.

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/m3-max-*-split-*.json
python bench/compute_gap.py bench/results/apple-products-split-9ee6603.json \
    bench/results/m3-max-metal-split-9ee6603.json bench/results/m3-max-cpu-split-9ee6603.json
```

## Final queries on Apple CPU

In the second block, only the newest query contributes to the score.
On M3 Max with four workers, [45029b9](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastq-45029b9.json)
splits Q from K/V for the six dense steps. The first two compact
steps keep the combined product from [5ce226c](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-lastq-5ce226c.json).
The [work count](performance.md#native-scorer-work-counts) drops by
25,165,824 FLOPs. The saved products have to offset six extra SGEMM
calls per worker.

We repeated AB BA BA AB then BA AB AB BA on the synchronous FP32 LeWM
30-epoch S64 H3 K8 D64 profile. Each revision has 960 short samples and
15,360 sustained samples. Each process recorded its first call separately.

| Score, ms | Median before | Median after | p95 before | p95 after | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1.579875 | 1.567896 | 1.674292 | 1.658875 | 5/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-lastq.json) | 1.573000 | 1.562458 | 1.660458 | 1.647917 | 8/8 |

The sustained median fell 0.67%. All CPU processes verified 64 costs,
chose candidate 26 and had maximum absolute error 0.00006867.
The two-model score, CEM and MPPI replay matched across 98 FP32 arrays.

The [throughput probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-lastq-45029b9.json) reached
1,817.34 GFLOP/s on four CPU workers. This higher observed rate
tightens the necessary threshold for 1.5× to 1.328889 ms. All eight
CPU series missed it. The [Metal control](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-lastq-45029b9.json)
had a pooled median of 0.723500 ms over four 120-call runs. Each
series exceeded its own 0.653290 ms necessary threshold. Both backends
met their absolute median targets.

## Shared QKV on Apple CPU

On M3 Max, four CPU workers now [project the common history once per worker](performance.md#native-scorer-work-counts)
in both layers. We compared [982aea4](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-qkvshare-982aea4.json)
with [5ce226c](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-qkvshare-5ce226c.json) on FP32 LeWM
30 epochs, S64 H3 K8 D64. Each pair used separate processes with the
same benchmark binary and verified library hashes. We ran AB BA BA AB
and then BA AB AB BA. Each visit included 120 short and 1,920 sustained
calls, with first calls recorded separately.

| Score, ms | Median before | Median after | p95 before | p95 after | Faster pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Short | 1.585729 | 1.572521 | 1.673250 | 1.666875 | 6/8 |
| [Sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-qkvshare.json) | 1.583271 | 1.571792 | 1.673958 | 1.660500 | 7/8 |

The sustained median fell 0.73% while useful work fell 2.13%. Every
CPU process verified all 64 costs, chose candidate 26 and had maximum
absolute error 0.00006867. Across two models, all 98 FP32 arrays
from score, CEM and MPPI replay matched bit for bit.

The [same-build throughput probe](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-qkvshare-5ce226c.json)
puts a necessary ceiling of 1.496312 ms on a CPU score within 1.5×
of the compute bound. All eight short series exceeded it. A separate
[Metal check](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-qkvshare-5ce226c.json) with the same
library gave a pooled median of 0.729376 ms across four 120-call runs.
Metal met its 1.50 ms latency target but exceeded its 0.615779 ms
necessary ceiling in every series. These ceilings can exclude a result
from the 1.5× goal. Meeting one would still require a verified peak
to establish the ratio.

## CPU action workspace

We compared `436e065` with `83cc224` on the same FP32 LeWM scoring
profile. The [CPU scorer](performance.md#specialized-cpu-scorers) now
uses the attention and MLP buffers for the action encoder. Summing
FP32 vector sizes over all workers gives the payloads below. They
exclude immutable weights, allocator overhead and vector metadata.

| CPU | Before (KiB) | Reused (KiB) | Saved (KiB) |
| --- | ---: | ---: | ---: |
| M3 Max, four workers | 3,740 | 3,480 | 260 |
| Zen 4, eight workers | 2,616 | 2,352 | 264 |

The two eliminated buffers each held 64 floats per action row. With
130 rows per Apple worker the saving is 4 × 2 × 130 × 64 × 4 bytes.
With 66 rows per Zen 4 worker it is 8 × 2 × 66 × 64 × 4 bytes. The
number of products and their dimensions are unchanged.

The `actspace` series ran A B, B A, B A, A B and then the inverse.
Each visit used a fresh 120-call process followed by a fresh 1,920-call
process. Zen 4 processes ran on CPUs 0–7. Each row pools 960 short or
15,360 sustained calls per revision.

| CPU and phase | Before median (ms) | Reused median (ms) | Before p95 (ms) | Reused p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| M3 Max short | 1.590875 | 1.586208 | 1.681292 | 1.685833 |
| [M3 Max sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/m3-max-cpu-actspace.json) | 1.578542 | 1.582938 | 1.669833 | 1.671000 |
| Zen 4 short | 2.764942 | 2.755292 | 3.203845 | 3.062714 |
| [Zen 4 sustained](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-actspace.json) | 2.799165 | 2.798183 | 3.307207 | 3.170383 |

Each CPU won six of eight short pairs with reuse. The reused version
won only two of eight sustained pairs on Apple and three on Zen 4.
Apple's pooled sustained median rose 0.28%. Zen 4 missed the 2.60 ms
target on both pooled phases. The memory savings are the reason to
keep this change. Every run chose candidate 26. The maximum absolute
cost error was 0.00006867 on Apple and 0.00006104 on Zen 4.

Across two models, scores and iterative CEM and MPPI plans were bitwise
identical for all supported worker counts (98 Apple and 56 Zen 4 arrays).
The compact attention test checks overlapping and disjoint layouts
against each other and an independent FP64 reference. Reproduce with
`ctest -R short_attention` from the build directory and the following
commands from the checkout. Set the target and library paths for the CPU.

```sh
python tests/cpu_replay.py "$LIB_BEFORE" "$LIB_AFTER" model.gguf second-model.gguf
python bench/report.py bench/results/"$TARGET"-actspace-*.json
python tests/latency_reports.py
```

## CPU workspace reuse

The [specialized CPU scorers](performance.md#specialized-cpu-scorers)
now allocate 64 × 3 × 768 fewer FP32 elements per context. This saves
576 KiB of scratch capacity across all workers. The calculation excludes
allocator overhead and does not predict the change in peak resident memory.

We compared the original library A (`f9e32bd`) with B (`5975bbb`) in
order A B, B A, B A, A B on each CPU. Both variants used the same
executable and the five-device scoring profile. We checked the loaded
library in each process. All 16 processes selected candidate 26 with
maximum absolute error 0.00006104. Every median met its budget.

| CPU and samples | Median of four medians (ms) | p95 range (ms) |
| --- | ---: | ---: |
| [M3 Max A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-reuse-f9e32bd.json) | 2.147396 | 2.211–2.297 |
| [M3 Max B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-reuse-5975bbb.json) | 2.154573 | 2.223–2.281 |
| [Zen 4 A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-reuse-f9e32bd.json) | 2.562535 | 2.582–2.642 |
| [Zen 4 B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-reuse-5975bbb.json) | 2.564857 | 2.583–2.618 |

Median latency increased by 0.33% on M3 Max and 0.09% on Zen 4.
Both differences were smaller than the spread within each group.

```sh
python bench/report.py --require-target bench/results/*-reuse-*.json
```

## Fused CUDA attention

On the RTX 4090 Laptop, we compared the five-device baseline (A),
fused QKV and attention (B), and the same fusion with interleaved
MLP activations (C). All 24 processes used the same executable, model,
input and CUDA settings. Only the loaded library changed. Each process
timed 120 synchronous FP32 scores after the standard warmup. All chose
candidate 26 with a maximum absolute error of 0.00008393.

We ran A B C C B A and C B A A B C twice. In the first comparison each
six-process session began with one round of [independent products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-pair-84ecada.json).
Four medians exceeded 0.35 ms. The SM clock sampled immediately after
each of those processes was 1815 MHz, compared with 2340 MHz after the
other eight. These snapshots cannot establish the clocks during each call.

| Library | Four medians (ms) | Four p95 values (ms) | Passed |
| --- | ---: | ---: | ---: |
| [A · 08890c9](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-pair-08890c9.json) | 0.3456 / 0.4276 / 0.3457 / 0.3457 | 0.346 / 0.428 / 0.346 / 0.346 | 3/4 |
| [B · ea668b3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-pair-ea668b3.json) | 0.3375 / 0.4149 / 0.3375 / 0.4148 | 0.338 / 0.419 / 0.338 / 0.415 | 2/4 |
| [C · 84ecada](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-pair-84ecada.json) | 0.3292 / 0.3294 / 0.3292 / 0.4112 | 0.331 / 0.338 / 0.330 / 0.412 | 3/4 |

The second comparison ran a [product round before every process](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-warm-84ecada.json).
Each round used `jepa-gpu-product` with no arguments, then `--packed`
and `--tiled`. All 12 post-run clock samples were 2340 MHz. We did not
change clock or power settings. The median of process medians fell
from 0.346395 to 0.329555 ms, a 4.86% reduction.

| Library | Four medians (ms) | Four p95 values (ms) | Passed |
| --- | ---: | ---: | ---: |
| [A · 08890c9](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-warm-08890c9.json) | 0.3458 / 0.3459 / 0.3472 / 0.3469 | 0.377 / 0.365 / 0.366 / 0.347 | 4/4 |
| [B · ea668b3](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-warm-ea668b3.json) | 0.3375 / 0.3376 / 0.3391 / 0.3385 | 0.350 / 0.354 / 0.339 / 0.354 | 4/4 |
| [C · 84ecada](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-warm-84ecada.json) | 0.3295 / 0.3294 / 0.3296 / 0.3303 | 0.347 / 0.330 / 0.330 / 0.349 | 4/4 |

The [compute audit](performance.md#check-compute-gap-evidence) still rules
out the 1.5× goal. The second schedule requires at most 0.128980 ms.
Use these commands to check both schedules, including the misses.

```sh
python tests/latency_reports.py
for series in pair warm
do
    python bench/report.py bench/results/4090-laptop-"$series"-*.json
    python bench/compute_gap.py bench/results/cuda-products-"$series"-84ecada.json \
        bench/results/4090-laptop-"$series"-84ecada.json
done
```

## Shared CUDA and HIP MLP

We compared `84ecada` (A) with `f9e32bd` (B) on each GPU. B runs the
[fused MLP](performance.md#experimental-gpu-scorer) on both backends.
We used four pairs in order A B, B A, B A, A B. Each pair followed
one round of the three FP32 products. Every process used the same
120-call profile and selected candidate 26. The maximum absolute cost
error stayed at 0.00006104 on ROCm and 0.00008393 on CUDA.

| Backend and samples | Four medians (ms) | Four p95 values (ms) | Passed |
| --- | ---: | ---: | ---: |
| [ROCm A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-mlp-84ecada.json) | 2.2711 / 2.2878 / 2.2914 / 2.2981 | 3.685 / 3.745 / 3.752 / 3.723 | 4/4 |
| [ROCm B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-mlp-f9e32bd.json) | 1.9240 / 1.9370 / 1.9441 / 1.9495 | 3.468 / 3.469 / 3.464 / 3.469 | 4/4 |
| [CUDA A](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlp-84ecada.json) | 0.3296 / 0.3296 / 0.3296 / 0.3296 | 0.346 / 0.330 / 0.330 / 0.330 | 4/4 |
| [CUDA B](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-mlp-f9e32bd.json) | 0.3246 / 0.3245 / 0.3244 / 0.3244 | 0.342 / 0.325 / 0.341 / 0.325 | 4/4 |

Across process medians, ROCm latency fell 15.2% from 2.2896 to 1.9406 ms.
The earliest direct port took about 81 ms on the Z1 Extreme. Its compiled
kernel reported 457 vector register spills. Limiting unrolling and
accumulating two panels per block gave zero spills in the final build.
CUDA latency fell 1.6% from 0.3296 to 0.3244 ms. Its post-run clock
samples were all 2340 MHz.

The [device event benchmark](development/index.md#time-gpu-kernels)
ran after each GPU's eight score processes. It measures repeated launches
on fixed buffers. Summing these medians cannot predict full API latency.

| Backend and samples | Fused MLP, 64 rows (µs) | Fused MLP, 192 rows (µs) | FP64 check, maximum absolute error across kernels |
| --- | ---: | ---: | ---: |
| [ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-kernels-mlp-f9e32bd.json) | 33.355 | 85.337 | 0.000004132 |
| [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-kernels-mlp-f9e32bd.json) | 3.840 | 7.744 | 0.000002333 |

The [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-mlp-f9e32bd.json)
still exclude the 1.5× compute goal, which requires at most 0.129338 ms.
The [HIP products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-mlp-f9e32bd.json)
give a necessary threshold of 2.543493 ms. ROCm meets that condition
but its ratio to the theoretical floor remains unverified.

```sh
python tests/latency_reports.py
python bench/report.py --require-target bench/results/*-mlp-84ecada.json \
    bench/results/4090-laptop-mlp-f9e32bd.json bench/results/z1-extreme-mlp-f9e32bd.json
python bench/compute_gap.py bench/results/hip-products-mlp-f9e32bd.json \
    bench/results/z1-extreme-mlp-f9e32bd.json
python bench/compute_gap.py bench/results/cuda-products-mlp-f9e32bd.json \
    bench/results/4090-laptop-mlp-f9e32bd.json
```

## Candidate scoring

The workload is a trained FP32 LeWM with a three-frame history, 64 candidates, eight future
actions per candidate and a 64-dimensional latent state. The benchmark checks finite scores
and times one synchronous C call. It measures the first call separately, performs three more
warmups and records 40 calls. The model was trained for 30 epochs on Toy Square. Its GGUF
SHA-256 is `780b4c3a46af18797ee338819ebce7c89a1c3cb3036490fa0b2b19704457b14a`.

The native Release build used OpenMP core affinity on Linux. On Apple Silicon the CPU build
used Accelerate. Metal submitted the entire horizon as one graph. Every row below selected
candidate 26 at a cost of approximately 33.65274.

| Device | Revision | Workers | Load (ms) | First (ms) | Median (ms) | p95 (ms) | Peak RSS (KiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M3 Max CPU | `9a006ce` | 8 | 1.01 | 4.71 | 4.13 | 4.26 | 20,512 |
| M3 Max Metal | `9a006ce` | 8 | 45.03 | 13.22 | 5.07 | 5.62 | 116,336 |
| Ryzen Z1 Extreme | `9a006ce` | 8 | 2.98 | 9.43 | 5.69 | 5.81 | 20,168 |
| Ryzen Z1 Extreme | `103f41a` | 8 | 2.97 | 9.15 | 5.71 | 5.85 | 18,620 |

On Zen 4, packing FP32 weights into AVX-512 tiles gave 7.84 ms at `b3a6e9c`.
Fusing adaptive modulation and then short causal attention brought that to 5.69 ms.
Applying GELU in the final projection tile saved about 1.5 MiB of peak resident memory
with little change in latency. The remote host was shared during the CPU tests.

### A conditional ceiling for Zen 4

[AMD's Zen 4 architecture paper](https://www.amd.com/content/dam/amd/en/documents/epyc-business-docs/white-papers/221704010-B_en_4th-Gen-AMD-EPYC-Processor-Architecture---White-Paper_pdf.pdf#page=9)
describes the vector execution units. Each core can issue two 256-bit FP32 fused multiply-adds
per cycle. A 512-bit instruction uses both halves. The host reported a maximum clock of
5134.889 MHz. Round up to 5.135 GHz and allow every core to reach it at once.

```text
8 cores × 5.135 GHz × 2 units × 8 lanes × 2 FLOPs = 1,314.56 GFLOP/s
1,880,489,984 FLOPs / 1,314.56 GFLOP/s = 1.430509 ms
1.5 × 1.430509 ms = 2.145764 ms
5.711422 ms / 1.430509 ms = 3.993
```

The ratio uses the last row above. This optimistic bound allows ideal utilization with no stalls. Shared power limits,
synchronization, activation functions and memory traffic all affect observed latency.
The estimate applies only to this dense algorithm on this processor.

```sh
OMP_PROC_BIND=close OMP_PLACES=cores build/jepa-bench build/trained/model.gguf CPU 8 64 8 40
python bench/bound.py build/trained/model.gguf 64 8 --cpu --peak-gflops 1314.56 --median-ms 5.711422
```

### Single-worker comparison

An AVX-512 build at `9be7dcf` shares action projections between overlapping
windows when using one CPU worker. On the same Z1 Extreme it took 17.960 ms median
and 18.319 ms p95. The work falls to 1,784,840,192 FLOPs. Allowing one core
164.32 GFLOP/s gives a lower bound of 10.862 ms and a ratio of 1.65×. This run
remains slower in absolute time than the eight-worker configuration.

```sh
OMP_PROC_BIND=close OMP_PLACES=cores build/jepa-bench build/trained/model.gguf CPU 1 64 8 40
python bench/bound.py build/trained/model.gguf 64 8 --avx512-single --peak-gflops 164.32 --median-ms 17.960442
```

### Discrete and integrated GPUs

The Linux GPU comparison used an earlier, **one-epoch** checkpoint of the same architecture
at `f7e6cc8`. Its GGUF SHA-256 is
`df61ffe51550717e5062dca0460aea9c4bbb1328a1272f306c660dd3124c2966`.
The same input generator and 40-call protocol selected candidate 13 on all four backends.
The latency rows use one host thread. They have no verified device-specific lower bound.

| GPU | Backend | First call (ms) | Median (ms) | p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| RTX 4090 Laptop | CUDA | 76.12 | 2.46 | 2.50 |
| RTX 4090 Laptop | Vulkan | 178.37 | 3.80 | 6.34 |
| Z1 Extreme integrated graphics | ROCm | 177.36 | 9.41 | 21.29 |
| Z1 Extreme integrated graphics | Vulkan | 161.98 | 12.76 | 16.37 |

CUDA and Vulkan required the mixed precision check even with FP32 weights. For
`jepa-parity FIXTURES DEVICE --mixed`, each comparison must have relative L2 error at most
1% and the lowest-cost candidate must match. CPU, Metal and ROCm passed the elementwise
criterion on this checkpoint, with tolerance `1e-4 + 1e-4 × abs(reference)`.

## Toy Square control and quantization

Use the 30-epoch checkpoint. The numerical comparison uses CPU, four threads, seed 41,
64 candidates and eight steps. Trajectory error is relative L2 against the runtime's FP32
output. Pair agreement measures the fraction of candidate pairs ordered the same way.

The control experiment uses M3 Max Metal, 32 fixed tasks starting at seed 0, at most six
executed actions and a distance threshold of 0.1. Replan after every action with 64 samples,
three iterations and horizon three. CEM uses six elites. The action latency includes
observation encoding and planning. Report p95 over actual decisions, including retries.

| Weights | GGUF bytes | Trajectory error | Pair agreement | CEM solves | MPPI solves | CEM median / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 5,797,472 | 0 | 100% | 28/32 | 26/32 | 7.31 / 8.98 |
| FP16 | 2,932,064 | 0.000372 | 100% | 28/32 | 27/32 | 7.09 / 8.46 |
| Q8_0 | 1,598,304 | 0.015643 | 99.60% | 28/32 | 23/32 | 7.23 / 8.06 |
| Q4_0 | 883,552 | 0.208739 | 94.05% | 5/32 | 11/32 | 7.14 / 8.46 |

Q4_0 also changed the winning candidate in the numerical comparison. Start with FP32 or
FP16 for planning and evaluate smaller formats against your own goals. These single-seed
results do not establish that one planner is better across tasks.

### Reproduce the experiment

Use [CleanJepa at the reference revision](https://github.com/HappyFox001/CleanJepa/tree/0f7dcd41e4de893f7196eb0c48f1dec02eb383e0)
in a sibling directory and install its `wm` extra in the conversion environment.
Training may produce a different digest on another host. Keep each run's GGUF unchanged
when comparing devices.

```sh
OMP_NUM_THREADS=4 python ../CleanJepa/recipes/train_wm.py \
  --data CleanJepa/toy-square/toy.h5 --preset toy,lewm --epochs 30 \
  --num-workers 0 --save-dir build/training
bundle=build/training/pretrained
python bench/fixture.py "$bundle" build/trained
build/jepa-parity build/trained CPU
python bench/quantize.py "$bundle" build/quant --steps 8 --candidates 64
for planner in cem mppi; do
  for precision in f32 f16 q8_0 q4_0; do
    python bench/toy.py "$bundle" "build/quant/$precision.gguf" \
      --tasks 32 --threads 8 --device MTL0 --samples 64 --iterations 3 --planner "$planner"
  done
done
```

## Apple rollout comparisons

The optional Python implementations in `bench/apple.py` return all eight future states
for 64 sequences. They use the 30-epoch weights, ten warmups and 50 runs on M3 Max.
Relative L2 uses PyTorch as the reference. These are separate implementations of rollout.
The jepa.cpp C API uses ggml backends for execution.

| Implementation | Relative L2 | Median (ms) | p95 (ms) |
| --- | ---: | ---: | ---: |
| MLX GPU | 0.000001329 | 2.944 | 4.305 |
| Core ML ALL, FP32 | 0.000001034 | 7.833 | 9.389 |

Core ML chose its own compute units. This run cannot attribute execution to the Neural Engine.
The converter warned that the installed PyTorch version was outside its tested range.

```sh
python bench/apple.py "$bundle" --backend mlx --batch 64 --steps 8 --runs 50
python bench/apple.py "$bundle" --backend coreml --batch 64 --steps 8 --runs 50
```

## PushT control

The small exploratory dataset contains 6,144 steps in 128 episodes with absolute action
targets. On eight seeded tasks with a 50-action budget, both CEM and the random baseline
solved **0/8**. Mean peak coverage was 0.069 for CEM and 0.133 for random actions.
Median Metal decision time was 9.53 ms with p95 15.19 ms. A second run with 50 epochs and all other evaluation settings unchanged
reached 0.122 mean peak coverage and still solved 0/8. Its median and p95 were
9.89 ms and 14.23 ms. Neither run established useful control on PushT. The following run uses `gym-pusht==0.1.8`.

```sh
python bench/collect_pusht.py build/pt.h5
OMP_NUM_THREADS=4 python ../CleanJepa/recipes/train_wm.py --data build/pt.h5 \
  --preset toy,lewm --epochs 10 --num-workers 0 --img-size 32 --patch-size 8 \
  --save-dir build/pt-trained
python convert/convert_to_gguf.py build/pt-trained/pretrained build/pt.gguf
python bench/pusht.py build/pt-trained/pretrained build/pt.gguf --tasks 8 \
  --render-size 96 --budget 50 --device MTL0 --use-history --samples 64 \
  --iterations 3 --horizon 5 --receding-horizon 5
```

## Checked Zen 4 series

Revision [a37f206](https://github.com/mizorewww/jepa.cpp/commit/a37f206) specializes input
strides 64, 256 and 2,048. It also includes fused 64-channel normalization and a
piecewise GELU. The table uses the same 30-epoch GGUF, input seed and dense count
as the single-worker comparison. The CPU was a Ryzen Z1 Extreme running Linux
with GCC 16.2.1. Both Release builds selected the AVX-512 kernel at runtime.
Each process timed 50 warmed calls. The reported summary is the median of five
process medians. The p95 range shows variation across processes.

| GGML_NATIVE | Process medians (ms) | Summary (ms) | p95 range (ms) | Dense ratio |
| --- | --- | ---: | ---: | ---: |
| ON | 15.777, 15.800, 15.802, 15.852, 15.806 | 15.802 | 15.935–16.348 | 1.455× |
| OFF | 15.987, 16.002, 16.417, 15.972, 16.253 | 16.002 | 16.442–18.542 | 1.473× |

One core can perform at most 32 FP32 FLOPs per cycle under the assumptions above.
At 5.135 GHz that gives 164.32 GFLOP/s. Dividing 1,784,840,192 dense FLOPs by
that ceiling gives 10.861978 ms and a 1.5× threshold of 16.292967 ms. No GELU,
normalization or transfer cost was added to this lower bound. Both summary
medians met the threshold. One distribution process missed it. The threshold
does not apply to p95. Clock speed and other workloads can change the result.

In separate eight-worker checks, the native and distribution medians were
4.453 and 4.532 ms. The eight-worker bound of 1.430509 ms gives ratios of
3.113× and 3.168×. Other processors and GPU backends have no verified ratio.

The [process records](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-a37f206.tsv)
include cycle counts, latency, memory and cost errors. Every call selected candidate
26. Maximum absolute errors across 64 costs were 0.0000611 for the native build and
0.0000420 for the distribution build. Reference file SHA-256 was
`7f5556b385d3cf7894d2f1d4a489503d01ba0af6c88b0c03bde84590204d2d05`.

After [generating the trained fixture](#reproduce-the-experiment), run the following
for each build on a Linux CPU with user cycle counters enabled. Substitute the build
directory and measured median as needed.

```sh
python bench/score_reference.py build/training/pretrained 64 8 build/reference64.bin
for trial in 1 2 3 4 5; do
  JEPA_BENCH_CYCLES=1 OMP_NUM_THREADS=1 taskset -c 4 \
    build/jepa-bench build/trained/model.gguf CPU 1 64 8 50 build/reference64.bin
done
python bench/bound.py build/trained/model.gguf 64 8 --avx512-single \
  --peak-gflops 164.32 --median-ms 15.802081
```

## GPU regression checks

At `b3cdfc8`, four device paths each passed checks on the trained LeWM and four
generated fixtures covering 64-channel LeWM, V-JEPA 2, V-JEPA 2-AC and factorized
Token WM. ROCm used the strict elementwise tolerance. Maximum relative L2 errors
under the 1% mixed-precision criterion were 0.176% on CUDA, 0.0842% on AMD Vulkan
and 0.0712% on NVIDIA Vulkan. All checked candidate sets kept their PyTorch
winner. The machine was shared. These checks measure correctness only.

## Earlier Zen 4 repeated runs

At `c7c3e2f` five fresh processes each recorded 50 warmed calls using the 30-epoch
GGUF, 64 candidates and horizon eight. All ten processes selected candidate 26.
The table uses the median of the five process medians. The rightmost column applies
only to the [specific AVX-512 activation implementation](performance.md#audit-the-avx-512-activation-cost-separately).

| Workers | Five medians (ms) | Median (ms) | Dense ratio | Dense plus fixed GELU ratio |
| --- | --- | ---: | ---: | ---: |
| 1 | 17.847, 17.909, 17.802, 17.826, 17.872 | 17.847 | 1.643× | 1.478× |
| 8 | 5.581, 5.752, 5.734, 5.716, 5.701 | 5.716 | 3.996× | 3.613× |

These historical runs used the degree-19 polynomial at `c7c3e2f`. To reproduce the
fixed count below, run that revision of the script. The current kernel uses a
different polynomial. The historical single-worker fixed bound is 12.074 ms. The original dense bound
is 10.862 ms. Only the implementation-specific single-worker ratio falls within 1.5×.
The eight-worker configuration remains faster in absolute time.

```sh
python bench/bound.py build/trained/model.gguf 64 8 --avx512-single --packed-gelu \
  --peak-gflops 164.32 --median-ms 17.847393
python bench/bound.py build/trained/model.gguf 64 8 --cpu --packed-gelu \
  --peak-gflops 1314.56 --median-ms 5.716328
```


### Repeat with a PyTorch oracle

A later 40-call run used the [full cost check](performance.md#reproduce-the-dense-scoring-count)
against the trained bundle. Each call returned 64 finite costs in the expected order
and selected candidate 26. The table reports the largest absolute error across all calls.

| Device | Workers | Median (ms) | p95 (ms) | Max absolute error |
| --- | ---: | ---: | ---: | ---: |
| M3 Max CPU | 8 | 4.317 | 5.017 | 0.0000763 |
| M3 Max Metal | 8 | 4.491 | 5.447 | 0.0000649 |
| Ryzen Z1 Extreme | 1 | 19.687 | 20.211 | 0.0000611 |
| Ryzen Z1 Extreme | 8 | 5.833 | 6.076 | 0.0000611 |

The single-worker run exceeded the 18.112 ms fixed-implementation target. Performance
varies on this shared host. The earlier 1.478× result has not held across sessions.

## M3 Max four-worker scoring

On macOS 27.2.1, Apple clang 21.0.0, Release with Accelerate and
`JEPA_APPLE_SCORE=ON`, revision `ff59d7a` ran four consecutive series with
the [frozen profile](performance.md#frozen-latency-profile). Both paths used
the same degree-eight GELU tail approximation. The specialized path transposes
weights once and splits the candidates among four independent workers.

| Order | Mode | Median (ms) | p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | auto (ggml) | 3.760 | 4.431 |
| 2 | specialized | 2.386 | 2.498 |
| 3 | specialized | 2.382 | 2.523 |
| 4 | auto (ggml) | 3.895 | 4.445 |

All 120 timed calls in each series matched the FP32 reference and chose
candidate 26. The specialized path met the 2.70 ms median budget twice.
Its maximum absolute score error was 0.0000611 or less. The lower-bound
ratio remains unverified. Reproduce with `--mode auto` and `--mode specialized`.
[Raw samples and build flags](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-ff59d7a.json)
include both controls.

## Native Linux scoring paths

At `f069000`, the same [frozen profile](performance.md#frozen-latency-profile)
ran in step, auto, specialized, specialized, auto, step order on each GPU.
Each cell reports both series in chronological order. Graph replay was enabled
and TF32 disabled. The CPU control used eight workers. All series passed strict
score checks, including changed inputs. The winner was 26.

| Device and samples | Mode | Median (ms) | p95 (ms) |
| --- | --- | ---: | ---: |
| [RTX 4090 Laptop](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-f069000.json) | step | 2.130 / 1.780 | 2.135 / 1.783 |
| CUDA | auto | 1.326 / 1.327 | 1.329 / 1.333 |
| CUDA | specialized | 0.601 / 0.601 | 0.601 / 0.602 |
| [Z1 Extreme](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-f069000.json) | step | 8.113 / 8.600 | 8.438 / 9.203 |
| ROCm | auto | 7.447 / 8.014 | 8.608 / 8.421 |
| ROCm | specialized | 5.483 / 5.789 | 6.294 / 6.274 |
| [Zen 4](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-f069000.json) | auto | 3.356 / 3.591 | 3.617 / 3.866 |

These runs miss the respective latency targets of 0.35, 2.70 and 2.60 ms.
They measure batch scoring only. CUDA encoder parity remains a separate issue.
Build with GCC 16.2.1, Release, native CPU flags and BLAS off. For the GPU
builds enable `JEPA_GPU_SCORE` and ggml graphs for that device. CUDA used
SM 89 and toolkit 13.5.79. HIP used gfx1103 and HIP 7.17.0.

## M3 Max Metal scoring

At `b5f0c7f` the FP32 Metal scorer on macOS 27.2.1 passed two consecutive
120-call series below the 1.50 ms median target. The second p95 exceeded
1.50 ms. Both controls used ggml resident execution on the same GPU.
The maximum absolute score error across specialized calls was 0.0000992
or less and the winner was 26. The lower-bound ratio is unverified.

| Order | Mode | Median (ms) | p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | auto | 4.599 | 5.256 |
| 2 | specialized | 1.288 | 1.401 |
| 3 | specialized | 1.306 | 1.570 |
| 4 | auto | 4.974 | 5.273 |

Use the [frozen profile](performance.md#frozen-latency-profile) with
`m3-max-metal`, Apple clang 21, Release and `JEPA_METAL_SCORE=ON`.
[Raw observations and flags](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-b5f0c7f.json)
include first-call timing separately.

## Device planning on Metal

With `5249fcc` and the same 30-epoch model, both planners used the specialized
Metal scorer. Each row includes 32 Toy Square tasks per seed (0, 1, 2), six
control actions at most, 64 candidates, three optimization iterations and an
eight-step horizon. Planning latency excludes encoding.

| Method | Update location | Successes by seed | Total | Per-seed median range (ms) |
| --- | --- | --- | ---: | ---: |
| CEM | Host | 12, 13, 16 | 41/96 | 4.50–4.59 |
| CEM | Metal | 13, 13, 12 | 38/96 | 3.67–3.99 |
| MPPI | Host | 12, 3, 13 | 28/96 | 4.45–4.58 |
| MPPI | Metal | 10, 8, 11 | 29/96 | 3.75–4.00 |

Device updates reduced median planning time for every seed. The two samplers
use different random sequences. CEM solved three fewer tasks on Metal and
MPPI solved one more. These results do not establish equal task performance.
The earlier three-step results use a different horizon.

```sh
for seed in 0 1 2; do
  for planner in cem mppi; do
    for mode in host resident; do
      JEPA_SCORE_MODE=specialized JEPA_PLAN_MODE=$mode python bench/toy.py \
        "$bundle" build/trained/model.gguf --lib build/libjepa.dylib --device MTL0 \
        --tasks 32 --seed "$seed" --samples 64 --iterations 3 --horizon 8 \
        --planner "$planner"
    done
  done
done
```

[All 12 runs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-planning-5249fcc.json)
include per-task steps, configuration and latency percentiles.

### Matched Gaussian sampling

Repeating the same six method/seed combinations with
`JEPA_PLAN_MODE=replay` at `472157b` matched the host success counts
for every seed, 41/96 for CEM and 28/96 for MPPI. All 192 per-task step
counts matched. Mean final distances differed by less than 0.000007 per
series. The per-seed planning medians including host sampling ranged from
3.76 to 4.01 ms for CEM and 3.74 to 3.88 ms for MPPI. This control suggests
that the random stream matters for the preceding comparison.
[Replay samples](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-replay-472157b.json)
use the same task seeds and score model.

### Encoder regression on M3 Max

At `1ea3df7` the Release build with both Apple specializations enabled passed
elementwise comparisons on four trained checkpoints. These calls use the
portable ggml encoder. The specialized LeWM predictor does not accelerate
them. Each test used one seeded Gaussian input (41), eight CPU workers and
`rtol=atol=1e-4`. Entries show relative L2 error and maximum absolute error.

| Encoder | Input | CPU | Metal |
| --- | --- | --- | --- |
| I-JEPA ViT-H/14 | 224² | 1.43445e-5 / 6.29425e-5 | 1.41662e-6 / 6.19888e-6 |
| LeJEPA | 32² | 3.79372e-7 / 7.74860e-7 | 4.31701e-7 / 1.43051e-6 |
| V-JEPA ViT-L/16 | 16 × 224² | 1.35799e-6 / 8.58307e-6 | 8.16088e-6 / 2.75373e-5 |
| V-JEPA 2 ViT-L/16 | 64 × 256² | 3.15175e-6 / 3.55244e-5 | 2.69670e-7 / 3.21865e-6 |

Use `tests/ijepa.py SNAPSHOT MODEL CPU MTL0` with the Transformers snapshot for
I-JEPA. For the remaining rows use `bench/encoder.py BUNDLE MODEL MTL0 CPU`
with the corresponding CleanJepa bundles. Set `JEPA_LIB` to the shared library.
GGUF SHA-256 digests in table order follow.

```text
bb1ff9984850954f0569f6ca3951d9a2e60b96a851bf29e10765b3d7bdabf645
f689f6820ac5ebf7997b2ca717ce2bb8ef8b64caec584708e4361fe9886983b1
95ce67a148253351ff00584da3704f46b78fddd99c93c080072a610e8db42e98
652e61cac42edfd04532edf9a1a53aaeb93fa9b0ac3401b1ca191fa3c394fe3a
```

## Metal weight precision

At `9b7fe07`, M3 Max ran the specialized scorer with four GGUF encodings
of the same 30-epoch checkpoint. The first three error columns compare with
F32 on one seeded batch (41). Encoding and trajectory use the public ggml
paths. The final costs use specialized scoring. Top-1 reports agreement on
the winning candidate. Agreement compares all 2,016 pairs.

| Weights | Encoder L2 (rel.) | Trajectory L2 (rel.) | Cost L2 (rel.) | Top-1 | Agreement | CEM solved | MPPI solved |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| F32 | 0 | 0 | 0 | yes | 100% | 41/96 | 28/96 |
| F16 | 0.000467 | 0.000610 | 0.000073 | yes | 100% | 39/96 | 30/96 |
| Q8_0 | 0.008398 | 0.011418 | 0.000335 | yes | 99.65% | 32/96 | 32/96 |
| Q4_0 | 0.132927 | 0.197644 | 0.008334 | no | 94.44% | 18/96 | 23/96 |

Use `JEPA_SCORE_MODE=specialized python bench/quantize.py BUNDLE OUT --device MTL0 --threads 1 --steps 8 --candidates 64`.
For the [closed-loop runs](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/metal-precision-9b7fe07.json),
repeat the replay comparison above for each GGUF with seeds 0, 1 and 2.
The 24 runs cover 768 episodes. Per-run planning medians ranged from 3.63 to
3.78 ms for F32, 7.30 to 7.56 ms for F16 and 9.01 to 9.84 ms for Q8_0 and
Q4_0. Packed weights saved storage but decoding them inside each product
increased latency. Q4_0 also lost 23 CEM successes. A small cost error on
a single batch cannot establish closed-loop equivalence.

Two consecutive [strict FP32 series](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-9b7fe07.json)
on this revision took 1.536 and 1.401 ms median with p95 of 2.352 and 2.462 ms.
One missed the median gate. Both passed the cost and winner checks.

## Fused FP32 MLP on M3 Max

Two alternating pairs used the same benchmark executable, FP32 model and
Metal device with different shared libraries. Each series checked all 64
scores over 120 timed calls. The maximum absolute difference from the
reference was 0.0000992 or less and all runs selected candidate 26.

| Execution order | Library | Median (ms) | p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | [c7ee3f4](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-c7ee3f4.json) | 1.285 | 1.500 |
| 2 | [a7f1868](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-a7f1868.json) | 1.115 | 1.373 |
| 3 | a7f1868 | 1.248 | 1.452 |
| 4 | c7ee3f4 | 1.452 | 1.628 |

The FP32 change eliminates 48 dispatches per score and the 1.5 MiB hidden
buffer. Each SIMD group computes an 8 × 64 partial result for 128 hidden
channels, including GELU. The two adjacent pairs show a 13–14% decrease
in median time. Both fused runs passed the latency target. No claim about
the 1.5× theoretical bound follows from these measurements.

## CPU bias and activation pass

On M3 Max, separate Release builds of the four-worker specialized scorer
ran in the following order. Each series used the strict 120-call profile,
returned candidate 26 and had a maximum absolute error of 0.0000611 or less.

| Order | Revision | Median (ms) | p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | [322a19c](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-322a19c.json) | 2.332 | 2.519 |
| 2 | [c60b526](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-c60b526.json) | 2.298 | 2.435 |
| 3 | c60b526 | 2.290 | 2.411 |
| 4 | 322a19c | 2.293 | 2.451 |

Fusing the bias addition into GELU removed a pass over the hidden layer.
The median differences between adjacent pairs were only 0.034 and 0.003 ms.
All four runs met the 2.70 ms gate. The data do not establish a large speedup.

## Checking the compute-only 1.5× claim

Revision `d9745c4` ran two consecutive sequences on M3 Max. Each sequence
ran the CPU and Metal [FP32 products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-d9745c4.json)
followed by the CPU and Metal frozen scores. Each median uses 120 warm calls.
The machine was shared. The one-minute load average read 19.76 shortly after
the second sequence. It does not identify the cause of the timing variation.

| Path | Product GFLOP/s | Score median (ms) | p95 (ms) | Minimum ratio to dense compute bound |
| --- | ---: | ---: | ---: | ---: |
| [4 CPU workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-d9745c4.json) | 1609.78 / 1527.60 | 2.800 / 3.209 | 5.323 / 8.353 | 2.52× / 2.89× |
| [Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-d9745c4.json) | 2232.87 / 2427.41 | 1.180 / 1.206 | 1.413 / 1.349 | 1.60× / 1.63× |

Both CPU medians missed 2.70 ms. Both Metal medians met 1.50 ms. All four
series passed strict score checks. Neither path reached 1.5× the compute-only
bound in these runs. Ratios in the table are rounded down.

To reproduce the diagnostic, enable both Apple scorers and run
`build/jepa-apple-product`. The independent 1024² dense SGEMM uses four
single-threaded Accelerate partitions or the scorer's Metal product shader.
The program changes one input per call and checks 32 output entries against
FP64 dot products outside the timed interval. It counts 1024 multiplies and
1023 additions per output. It does not time the LeWM workload.

Let R be the larger measured product rate on that path and P its theoretical
FP32 ceiling, both in GFLOP/s. Any valid ceiling must allow P ≥ R. Therefore
the [dense schedule](performance.md#native-scorer-work-counts) with F FLOPs
and measured latency T in milliseconds has

```text
L_compute = F / (P × 10⁶) ≤ F / (R × 10⁶)
T / L_compute ≥ T × R × 10⁶ / F
```

Using both product measurements tightens the lower limit on P. It does not
estimate P. Even the optimistic necessary thresholds are at most 1.6632 ms
for four CPU workers and 1.1036 ms for Metal. Reaching these times alone
would not prove success. This check concerns the dense compute bound only.
A bound including memory traffic and dependencies needs independent evidence.

### Repeat after the Metal layout change

At `811ca50`, the fused MLP loads the output weights in transposed layout.
The last residual of the first block also prepares inputs for the next
attention. The CPU score implementation is unchanged from `d9745c4`.
Repeat the same protocol using both observed
[product rates](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-811ca50.json).

| Path | Product GFLOP/s | Score median (ms) | p95 (ms) | Minimum ratio to dense compute bound |
| --- | ---: | ---: | ---: | ---: |
| [4 CPU workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-811ca50.json) | 1718.24 / 1595.00 | 3.432 / 3.127 | 7.479 / 8.286 | 3.30× / 3.01× |
| [Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-811ca50.json) | 3747.32 / 3906.75 | 1.155 / 1.133 | 2.546 / 1.221 | 2.52× / 2.47× |

All costs passed and the winner remained 26. The CPU missed the latency
budget under shared load. Metal met the median budget with a large p95
variation. Faster products tighten the necessary thresholds to at most
1.5582 ms for CPU and 0.6857 ms for Metal under the same dense schedule.
These limits supersede the earlier, weaker ones for the same hardware.

### Same code at lower system load

At `31ea969`, the runtime and benchmark binaries were built from the same
sources as `811ca50`. The one-minute load average was 8.32 at both ends
of the run. With the same measurement order and
[product checks](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/apple-products-31ea969.json),
all four medians passed their device targets. All series selected candidate
26 and matched the FP32 oracle. These results show variation across runs.
They do not establish that system load alone caused the difference.

| Path | Product GFLOP/s | Score median (ms) | p95 (ms) | Minimum ratio to dense compute bound |
| --- | ---: | ---: | ---: | ---: |
| [4 CPU workers](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-31ea969.json) | 1671.79 / 1671.71 | 2.261 / 2.262 | 2.335 / 2.366 | 2.11× / 2.11× |
| [Metal](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-31ea969.json) | 2464.75 / 4082.29 | 1.236 / 1.268 | 1.379 / 1.424 | 2.82× / 2.89× |

These ratios use only the products from this repeat. Across both revisions,
the strongest necessary thresholds are at most 1.5582 ms on four CPU workers
and 0.6563 ms on Metal. The [gap checker](performance.md#check-compute-gap-evidence)
recomputes each revision separately.

### Persistent Metal rollout

At `5b6f392`, the M3 Max ran the frozen FP32 profile in the order shown.
Each row [records 120 synchronous scores](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-5b6f392.json)
after warmup. Every run matched all 64 reference costs within 0.000100
absolute error and selected candidate 26.

| Schedule | Median (ms) | p95 (ms) | Median ≤ 1.50 ms |
| --- | ---: | ---: | --- |
| Specialized | 1.066 | 1.791 | Yes |
| Persistent | 1.650 | 1.960 | No |
| Persistent | 1.653 | 1.842 | No |
| Specialized | 1.048 | 1.227 | Yes |

The [persistent kernel](performance.md) keeps each group on the same eight
candidates for all eight steps. That limits the prediction loop to eight
independent threadgroups. The existing specialized scorer launches more
groups per matrix product and was faster in both comparisons. Both paths
remain opt-in. Neither reached the earlier 0.6563 ms necessary threshold.

### Four-worker normalization

Apple Clang emitted scalar loads and stores for a loop that indexed
accumulators with a remainder. At `d7173be` eight lanes are explicit and
the outer loop stays rolled. The M3 Max now uses vector FP32 adds while
retaining the original summation order. The work count is unchanged.

Both sessions used the same executable and alternated the shared libraries
in the order baseline, candidate, candidate, baseline. The archives include
the library hashes. Each entry is one process with 120 warm calls. The
second session followed a break for local training.

| Revision | Session | Medians (ms) | p95 (ms) | Medians ≤ 2.70 ms |
| --- | --- | ---: | ---: | ---: |
| [Baseline](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-5b6f392.json) | 1 | 2.962 / 2.829 | 5.127 / 5.575 | 0/2 |
| [Vectorized](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-d7173be.json) | 1 | 2.988 / 2.582 | 4.938 / 4.621 | 1/2 |
| Baseline | 2 | 2.267 / 2.252 | 3.109 / 2.379 | 2/2 |
| Vectorized | 2 | 2.043 / 2.138 | 3.291 / 2.262 | 2/2 |

All eight runs returned candidate 26 with maximum absolute error 0.0000611
or less. The improvement in the second session did not hold across every
comparison in the first. Even the shortest median exceeded the earlier
1.5582 ms necessary threshold.

### CUDA, ROCm and eight-worker Zen 4 verification

At `bfec1ae` each Linux Release build passed nine CTests. The native
scorers and ggml then ran the same trained FP32 score. Each GPU used
step, auto, specialized, specialized, auto, step. CPU omitted the forced
step runs. The trace confirmed eight graph steps for GPU auto and one
for CPU auto. Every series chose candidate 26 with maximum absolute error
below 0.000092. None met its median target. The eight-worker AVX-512
scorer had higher p95 latency than ggml on this machine.

| Device | Auto medians (ms) | Specialized medians (ms) | Specialized p95 (ms) |
| --- | ---: | ---: | ---: |
| [RTX 4090 Laptop](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-bfec1ae.json) | 1.325 / 1.326 | 0.601 / 0.601 | 0.601 / 0.601 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-bfec1ae.json) | 7.397 / 7.772 | 5.341 / 5.379 | 6.287 / 6.281 |
| [Z1 Extreme CPU](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-bfec1ae.json) | 3.050 / 3.538 | 3.000 / 3.159 | 5.053 / 4.899 |

The separate [planning check](https://github.com/mizorewww/jepa.cpp/blob/main/tests/device_plan.py)
used the same trained weights, three iterations and deterministic inputs.
Resident mode was compared against NumPy updates using the public scorer.
Replay was checked against host planning with matching draws. All 16
coordinates passed with absolute and relative tolerances of 0.0001.
Repeating a resident plan with the same seed gave identical actions.

| Maximum absolute action error | Resident CEM | Resident MPPI | Replay CEM | Replay MPPI |
| --- | ---: | ---: | ---: | ---: |
| CUDA 13.5 | 1.20e-7 | 1.99e-6 | 5.97e-8 | 6.26e-7 |
| HIP 7.17 | 1.27e-7 | 2.95e-6 | 5.97e-8 | 1.19e-6 |

The CEM column covers one, eight and 64 elites. The figures round up.
The score latency above excludes planning and model loading.

### Tiled CUDA and HIP projections

The same machine and protocol as [the previous series](#cuda-rocm-and-eight-worker-zen-4-verification)
ran `7ef2ba1` with the [tiled kernels](performance.md#experimental-gpu-scorer).
All 12 runs passed the 64-cost FP32 check and selected candidate 26.
The table compares the specialized scorer against the eight-step ggml
graph from the same build. The speedup divides the mean of the two ggml
medians by the mean of the two specialized medians.

| Device | ggml medians (ms) | Tiled medians (ms) | Tiled p95 (ms) | Speedup | Tiled medians within budget |
| --- | ---: | ---: | ---: | ---: | ---: |
| [RTX 4090 Laptop CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-7ef2ba1.json) | 1.348 / 1.329 | 0.514 / 0.514 | 0.518 / 0.519 | 2.60× | 0/2 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-7ef2ba1.json) | 7.466 / 7.935 | 2.439 / 2.381 | 3.936 / 3.959 | 3.20× | 2/2 |

The maximum absolute errors for the tiled paths were 8.40e-5 on CUDA and
6.87e-5 on ROCm, rounded up. Both also passed a second, generated model
with a different winner (11). The trained model passed resident and replay
CEM and MPPI with maximum absolute action error below 0.000003 on either
GPU. CUDA clocks varied between trials. ROCm met the 2.70 ms median target
but both p95 values exceeded it. The 0.35 ms CUDA target and both 1.5×
theoretical checks remain open.

### Zen 4 shared prefixes

On the Z1 Extreme, eight workers ran under `taskset -c 0-7` with the
frozen LeWM FP32 profile. `e620b4a` shares both history actions across
eight candidates per worker and packs the common frames into six-row
MLP panels. In AB BA BA AB order, all four pairs improved over 120
warm calls per process. Short-run columns are medians of four process
statistics. The [sustained columns](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/sustained/zen4-cpu-prefix.json)
pool 7,680 calls per build.

| Revision | Short median (ms) | Short p95 (ms) | Sustained median (ms) | Sustained p95 (ms) |
| --- | ---: | ---: | ---: | ---: |
| [A · ba7b43a](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-prefix-ba7b43a.json) | 2.508838 | 2.535258 | 2.960823 | 3.000046 |
| [B · e620b4a](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-prefix-e620b4a.json) | 2.405124 | 2.504209 | 2.825905 | 2.870845 |

Short median fell 4.13% and sustained median fell 4.56%. Only the short
runs met 2.60 ms on the new build. Three of four sustained pairs improved.
The first baseline process changed from 2.521 ms over its first 480 calls
to 2.883 ms over its last 480. No concurrent frequency samples were
recorded for this comparison. Median first call rose from 7.080 to
7.469 ms. All 64 costs passed with candidate 26 best and maximum absolute
error 0.000061035156. The [revised count](performance.md#eight-worker-avx-512-prefix-reuse)
requires 1.857563 ms or less under the conditional eight-core ceiling.
Neither run length reached it.

### Compact Zen 4 queries

On the Z1 Extreme, `97d7d8c` used 64-byte aligned weight panels and
[skipped three redundant queries](performance.md#native-scorer-work-counts).
Both paths ran under `taskset -c 0-7`, allowing one hardware thread per
physical core. The first session followed the build. The second reversed
the order after a break. The [archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-97d7d8c.json)
retains all eight processes, including the two slower specialized runs.
All chose 26 with maximum absolute error below 0.000062.

| Session | ggml medians (ms) | AVX-512 medians (ms) | AVX-512 p95 (ms) | Median ≤ 2.60 ms |
| --- | ---: | ---: | ---: | ---: |
| 1 | 3.198 / 3.518 | 3.055 / 3.058 | 3.075 / 3.088 | 0/2 |
| 2 | 3.037 / 3.053 | 2.588 / 2.584 | 2.610 / 2.600 | 2/2 |

The [eight-core ceiling](#a-conditional-ceiling-for-zen-4) of 1,314.56
GFLOP/s gives a new dense floor of 1.318662 ms. The 1.5× threshold is
1.977993 ms. Including the five GELU polynomial FMAs per hidden element
increases that threshold to 2.037817 ms. Neither was reached.

```sh
python bench/bound.py model.gguf 64 8 --specialized avx512 --packed-gelu \\
  --peak-gflops 1314.56 --median-ms 2.5835095
```

### GPU compute-gap checks

At `548b64e`, each device ran two rounds of ordinary BLAS, transposed
weights, the custom GPU tile and the full score in that order. The
[checker](performance.md#check-compute-gap-evidence) uses the highest
verified product rate to place a **lower** limit on the gap to peak.
The table reports the strongest constraint across all six products on
each device. No TF32 or reduced-precision products were used.

| Device | Product GFLOP/s | Score median (ms) | p95 (ms) | Minimum ratio | Necessary median for 1.5× (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CUDA products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-548b64e.json) and [scores](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-548b64e.json) | 20,759 | 0.514 / 0.514 | 0.514 / 0.514 | 5.973 / 5.973 | ≤ 0.1291 |
| [ROCm products](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-548b64e.json) and [scores](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-548b64e.json) | 1,056 | 2.355 / 2.365 | 3.962 / 3.929 | 1.393 / 1.399 | ≤ 2.5358 |

All four scores passed the oracle and kept candidate 26. The CUDA results
exclude a 1.5× claim even at the 0.35 ms challenge target. ROCm meets the
2.70 ms budget, but a true ceiling above the observed throughput would
tighten its 2.5358 ms threshold. The 1.5× claim remains unverified there.

### Closed-loop CUDA and ROCm planning

At `6a0da04`, the [planning archive](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/gpu-planning-6a0da04.json)
records 36 runs of 32 episodes each. Both GPUs used the trained FP32
Toy Square checkpoint and identical initial and goal positions from
CleanJepa. Seeds 0, 1 and 2 each used 64 samples, three iterations,
six elites for CEM, an eight-action horizon and a six-action budget.
The planner timings exclude image encoding and world simulation.

| Planner | Update | Successes per seed on each GPU | Total per GPU | CUDA plan medians (ms) | ROCm plan medians (ms) |
| --- | --- | --- | ---: | ---: | ---: |
| CEM | Host | 13, 12, 12 | 37/96 | 1.597–1.985 | 7.690–7.771 |
| CEM | Resident | 13, 13, 12 | 38/96 | 1.584–1.586 | 7.538–7.658 |
| CEM | Replay | 13, 12, 12 | 37/96 | 1.632–1.633 | 7.721–7.833 |
| MPPI | Host | 8, 12, 8 | 28/96 | 1.601–1.603 | 7.703–7.893 |
| MPPI | Resident | 10, 8, 11 | 29/96 | 1.584–1.584 | 7.652–7.680 |
| MPPI | Replay | 8, 12, 8 | 28/96 | 1.633–1.634 | 7.748–7.856 |

With matching draws, replay reproduced all 192 host task lengths per GPU
and every per-seed success count. A length of six can be a success or a
timeout. The archive does not resolve that distinction for individual tasks.
Resident sampling used a different random sequence. One additional success
per method does not establish a quality improvement.

To save the same positions, run the [Metal experiment](#device-planning-on-metal)
with `--save-cases "cases-$seed.json"` for each seed. At native resolution,
the saved cases let a NumPy-only host reproduce the same environment.
For example, after building with GPU scoring, run

```sh
export JEPA_LIB="$PWD/build/libjepa.so"
export JEPA_SCORE_MODE=specialized NVIDIA_TF32_OVERRIDE=0
for seed in 0 1 2; do
  for method in cem mppi; do
    for mode in host resident replay; do
      JEPA_PLAN_MODE=$mode python bench/toy.py "$bundle" model.gguf \
        --device CUDA0 --cases "cases-$seed.json" --seed "$seed" --tasks 32 \
        --planner "$method" --iterations 3 --samples 64 --horizon 8
    done
  done
done
```

Select `ROCm0` for the HIP build. The independent `test-gpu-projection`
executable also passed on both devices. Every partial dot, including
the fused bias and GELU where applicable, matched its FP64 reference
within 0.00000216 for two sets of inputs at 64 and 192 rows.

## Fused GPU scoring

At `5a16026`, the specialized path uses fused action preparation and
normalization, with backend-specific FP32 projection tiles. Both devices
ran the frozen 30-epoch LeWM workload in this order on the same build
and model, with 120 timed calls per run and all 64 costs checked.

1. Single-step ggml, default ggml, specialized.
2. Specialized, default ggml, single-step ggml.

| Device | Single-step median (ms) | Default median (ms) | Specialized median (ms) | Specialized p95 (ms) | Median target |
| --- | ---: | ---: | ---: | ---: | ---: |
| [CUDA ggml](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-ggml-5a16026.json) and [specialized](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-5a16026.json) | 1.785 / 1.777 | 1.327 / 1.327 | 0.411 / 0.412 | 0.412 / 0.424 | 0/2 |
| [ROCm ggml](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-ggml-5a16026.json) and [specialized](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-5a16026.json) | 8.301 / 8.447 | 7.777 / 7.623 | 2.323 / 2.328 | 3.771 / 3.751 | 2/2 |

The ratio of mean run medians against default ggml was 3.22× on CUDA
and 3.31× on ROCm. This CUDA revision needed about a 15% latency reduction
to reach 0.35 ms. ROCm passed the 2.70 ms median target with a longer tail.
Specialized first calls took 2.96–3.05 ms on CUDA and 16.21–16.33 ms on ROCm.
The largest absolute cost errors were 0.0000840 and 0.0000611 respectively.
Both chose candidate 26. The FP64 projection checks now include 640-row
action and modulation matrices. Both devices passed the three-iteration
CEM and MPPI update and replay tests.

Two rounds of each [independent product](performance.md#check-compute-gap-evidence)
give the following necessary conditions for the compute-only goal.

| Device | Highest observed GFLOP/s | Minimum ratio | Necessary median for 1.5× (ms) |
| --- | ---: | ---: | ---: |
| [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-5a16026.json) | 20,749 | 4.780 / 4.782 | ≤ 0.1291 |
| [ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-5a16026.json) | 1,042 | 1.356 / 1.359 | ≤ 2.5702 |

CUDA misses this necessary condition. ROCm remains inconclusive because
the hardware ceiling can be higher than the fastest observed product.

## Direct comparison with v1.0.0

The [paired protocol](performance.md#compare-with-v100) uses the same
score harness, FP32 inputs, model and 64 reference costs on both versions
of the runtime. The candidate is a development build at `fb1604b`.
All calls chose candidate 26. The table shows the median of four process
medians for each mode and speedup relative to v1.0.0.

| Device | v1.0.0 (ms) | Default (ms) | Specialized (ms) | Default speedup | Specialized speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTX 4090 Laptop CUDA [v1](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-4904593.json) · [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-fb1604b.json) | 1.786 | 1.329 | 0.412 | 1.34× | 4.34× |
| M3 Max CPU, 4 workers [v1](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-4904593.json) · [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-cpu-fb1604b.json) | 4.637 | 4.280 | 2.128 | 1.08× | 2.18× |
| M3 Max Metal [v1](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-4904593.json) · [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/m3-max-metal-fb1604b.json) | 4.943 | 4.929 | 1.130 | 1.00× | 4.37× |
| Zen 4 CPU, 8 workers [v1](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-4904593.json) · [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-fb1604b.json) | 3.064 | 3.056 | 2.587 | 1.00× | 1.18× |
| Z1 Extreme ROCm [v1](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-4904593.json) · [candidate](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-fb1604b.json) | 8.770 | 8.090 | 2.330 | 1.08× | 3.76× |

Both Apple devices passed their median targets in all four specialized
processes. Specialized p95 ranged from 2.226 to 2.758 ms on CPU and
1.418 to 2.781 ms on Metal. The Apple series supersedes the measurements
in `1f2cde5`. That incremental build reused an experimental CPU object.
Both versions here were rebuilt separately from Git exports and all 24
processes were repeated.

The Zen 4 processes used `taskset -c 0-7`. Three specialized medians
passed. The fourth was 2.600141 ms, above 2.60 ms before rounding.
Their p95 values ranged from 2.597 to 2.727 ms. All four ROCm medians
passed, with p95 between 3.787 and 3.799 ms. Both Z1 Extreme targets
used Release builds with native CPU flags and ggml BLAS disabled.

All four CUDA specialized medians missed 0.35 ms at `fb1604b`. Their p95
ranged from 0.420 to 0.429 ms. Both builds enabled ggml CUDA Graphs.
An earlier comparison had mismatched graph settings and was discarded.
The [subsequent CUDA optimization](#rolling-history-and-fused-mlp) was
measured separately.

## Rolling history and fused MLP

At `42ce6c4`, the next attention input updates the three-frame window
on both GPUs. CUDA also keeps GELU activations inside each thread block.
Each of four fresh processes measured 120 synchronous FP32 scores after
warmup. The runner verified the loaded library and all 64 costs. Each
run selected candidate 26. The table links to every warm sample.

| Device | First call range (ms) | Median (ms) | p95 (ms) | Max absolute cost error | Median target |
| --- | ---: | ---: | ---: | ---: | ---: |
| [RTX 4090 Laptop CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/4090-laptop-42ce6c4.json) | 2.908–3.006 | 0.345935 / 0.345940 / 0.346020 / 0.346060 | 0.362 / 0.362 / 0.363 / 0.366 | 0.00008393 | 4/4 |
| [Z1 Extreme ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/z1-extreme-42ce6c4.json) | 16.131–16.212 | 2.327 / 2.328 / 2.324 / 2.330 | 3.776 / 3.735 / 3.751 / 3.757 | 0.00006104 | 4/4 |

CUDA median latency fell by 15.9% from 0.411623 ms at `fb1604b` to
0.345980 ms across these runs. The p95 exceeded the challenge threshold
on both GPUs in every run. Only medians count toward this threshold.

Two rounds of each [FP32 product](performance.md#check-compute-gap-evidence)
ran alongside the score measurements, one round before each pair of processes.
These rates establish necessary conditions for the separate compute goal.

| Device | Highest observed GFLOP/s | Minimum ratio | Necessary median for 1.5× (ms) |
| --- | ---: | ---: | ---: |
| [CUDA](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/cuda-products-42ce6c4.json) | 20,708 | 4.011 / 4.011 / 4.012 / 4.013 | ≤ 0.12936 |
| [ROCm](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/hip-products-42ce6c4.json) | 1,041 | 1.357 / 1.358 / 1.355 / 1.359 | ≤ 2.57213 |

The CUDA result rules out 1.5× the compute bound. ROCm satisfies this
necessary condition. Its theoretical peak may exceed the observed rate,
so the ratio to the theoretical bound remains unverified.

## Tiled Zen 4 MLP

The AVX-512 scorer at `2a41668` processes 128 hidden channels at a time.
The scratch allocation shared with attention shrank from 1.5 MiB to
384 KiB across all eight workers. The dense work count is unchanged.
The [conditional compute target](#compact-zen-4-queries) remains 1.977993 ms.

Both versions used `taskset -c 0-7` and the same frozen profile. We ran
A B B A B A A B with a four-second pause before each process. Each process
returned all 64 costs and selected candidate 26 with a maximum absolute
error of 0.00006104. Median latency across processes fell by 1.1%.

| Version | Median (ms) | p95 (ms) | Median ≤ 2.60 ms |
| --- | ---: | ---: | ---: |
| [A · original MLP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-paired-c6e8aac.json) | 2.579 / 2.578 / 2.592 / 2.597 | 2.602 / 2.611 / 2.640 / 2.629 | 4/4 |
| [B · tiled MLP](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-paired-2a41668.json) | 2.563 / 2.554 / 2.558 / 2.558 | 2.581 / 2.599 / 2.591 / 2.588 | 4/4 |

After four seconds we repeated B in [eight fresh processes](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-sustained-2a41668.json)
with no deliberate pauses. All eight medians passed, ranging from 2.558 to
2.563 ms. Three p95 values exceeded 2.60 ms. In preliminary tuning after
repeated builds, some variants and the baseline exceeded 3 ms.

We also timed [1,920 consecutive calls](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/zen4-cpu-steady-2a41668.txt)
in a single process with the same executable, shared library and inputs.
Median latency was 2.561 ms and p95 was 2.584 ms. Of those calls, 68 took
more than 2.60 ms and the slowest took 4.979 ms. This separate stress
test is excluded from the 120-call profile counts.

```sh
JEPA_SCORE_MODE=specialized JEPA_TRACE_DISPATCH=1 JEPA_BENCH_SAMPLES=1 \
  JEPA_BENCH_EXPECT_LIBRARY="$PWD/build/libjepa.so" \
  taskset -c 0-7 build/jepa-bench model.gguf CPU 8 64 8 1920 reference64.bin
```
