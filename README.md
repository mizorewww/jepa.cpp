# jepa.cpp

A lightweight C++ inference runtime for JEPA encoders and action-conditioned world models.

**Design stage.** The first target is a CPU program that loads one GGUF file and scores candidate
actions for Toy Square. The executable will run without Python, PyTorch or a network connection.

## What should one decision look like?

Given three observations, the two actions that connected them and a goal image, which candidate
action sequence ends closest to the goal?

1. Encode the observations and goal once.
2. Keep the observed actions fixed. Predict the future for each candidate in latent space.
3. Return a score per candidate. The application chooses an action and supplies the next observation.

This small task exercises the image encoder, action conditioning, temporal alignment and planning
cost together. Each result can be checked against the same weights and inputs in CleanJepa.

## Project boundaries

- **CleanJepa** trains the model and supplies the PyTorch reference.
- **The offline converter** packages a supported `cleanjepa/v2` bundle into GGUF.
- **libjepa** owns inference. A C interface exposes caller-owned buffers over a C++17 implementation.
- **ggml** provides tensor operations, graph execution and hardware backends.
- **Tools and examples** own file I/O, task-specific preprocessing and environment interaction.

This is an independent implementation. [llama.cpp](https://github.com/ggml-org/llama.cpp) is a
design reference for the library boundary, model loading and tools. The dependency is
[ggml](https://github.com/ggml-org/ggml).

See the [roadmap](ROADMAP.md) for the first model, data contract and acceptance tests.
