# Benchmark changes

Use [the protocol](../docs/performance.md). Preserve versioned profiles.
Record the base and candidate revisions, model and input digests, hardware, driver,
compiler, build options and precision. Compare identical workloads. Keep the
first call, warm samples, median and p95. Synchronize at the measurement boundary.

A failed correctness test invalidates a speed claim. Report it. Do not select the
best repetitions after seeing the results. Derive bounds independently from the
algorithm and documented hardware ceilings. Keep empirical peaks separate.
