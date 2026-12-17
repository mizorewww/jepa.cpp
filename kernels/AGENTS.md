# Kernel changes

- Specify layout, strides, alignment, aliasing, ownership, workspace and supported
  shapes. Keep framework types in adapters.
- Guard ISA-specific code from a baseline translation unit. Check hardware and
  shape eligibility before launch. A failed launch must surface its error.
- Keep steady-state execution free of hidden transfers and device-wide barriers.
  Respect caller stream order and resource lifetime across graph replays.
- State the accumulation precision. Validate against an independent reference,
  including boundary shapes, changed inputs and unsupported layouts.
- Prove dispatch reached the kernel. Measure both kernel and complete API latency
  before enabling automatic selection. Document numerical drift and regressions.
