# Working on jepa.cpp

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the applicable nested instructions.
Check for an optional git-ignored `AGENTS.local.md` with local build and test paths.

- Keep C++17, ABI 1 and schema 1 compatible. Keep SDK types out of public headers.
- Model loading and graph construction live in `src/`. Select execution policies
  in `src/runtime/`. Keep standalone math in `kernels/`.
- Use the CPU and parity presets documented in the contribution guide. Test
  affected backends and report untested configurations. Exercise language
  bindings when their ABI or installation changes.
- Preserve user edits. Keep commits atomic, separate refactors from behavior
  changes and respect the user's instructions about publishing.
- Never edit fetched dependencies or commit private data, weights, hostnames
  or credentials. Keep local machine settings outside tracked files.
- Distinguish measured results, calculated bounds and roadmap targets.
