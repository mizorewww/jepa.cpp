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
