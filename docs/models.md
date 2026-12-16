# Model support and storage

A model file contains the tensors needed for one inference graph family. The converter
reads local CleanJepa v2 bundles. Run the example in the README first to generate small
fixtures. The examples below use the same directory layout.

| Family | State returned by the runtime | Tested weights |
| --- | --- | --- |
| I-JEPA | Mean of the normalized patch tokens | Meta ViT-H/14 IN1K and a small generated encoder |
| LeJEPA ViT | Normalized CLS vector | Trained PushT image encoder and a generated encoder |
| V-JEPA | Mean of space-time tubelets with absolute positions | Generated encoder |
| V-JEPA 2 | Mean of space-time tubelets with 3D RoPE | Generated encoder |
| LeWM | Projected CLS per frame | Trained Toy Square and generated models |
| Token WM | Flattened patch grid after spatial pooling | Generated joint and factorized predictors |
| V-JEPA 2-AC | Flattened frame tokens | Generated action-only models with both RoPE layouts |
| H-JEPA | One vector per time step at the selected level | Generated three-level hierarchy |

The video encoder uses the clip length and square grid recorded at conversion. An
action-conditioned video encoder repeats each still image over one tubelet. The converter
sums the corresponding kernel taps once. Register tokens, auxiliary heads and state
conditioning in AC are outside the current format. These tests establish numerical
compatibility for the listed configurations. They do not measure prediction quality
on other datasets.

## Convert a local checkpoint

```sh
python convert/convert_to_gguf.py build/sample/bundle build/lewm.gguf --type f16
python convert/convert_to_gguf.py build/sample/vjepa2/bundle build/video.gguf
build/jepa-cli encode build/video.gguf build/sample/vjepa2/pixels.bin build/clips.bin
```

For [Meta's I-JEPA ViT-H/14](https://huggingface.co/facebook/ijepa_vith14_1k),
save the snapshot's `config.json` and `model.safetensors` together. Keep the model's
terms with the checkpoint. The optional last command needs Transformers and loads
the snapshot locally.

```sh
python convert/ijepa.py SNAPSHOT build/ijepa-bundle
python convert/convert_to_gguf.py build/ijepa-bundle build/ijepa.gguf
python tests/ijepa.py SNAPSHOT build/ijepa.gguf CPU
```

The reference test used Transformers 4.57.3, revision
`f157467ea509bc356ff9f61fd3c0d840eec5e04e` of the snapshot and weight SHA-256
`ad6c1f6e318ace5633bea4496bc5c76248f6dc59c9a0d8a010cf31ed9dee2da8`.
On a single seeded FP32 input, pooled-state relative L2 error was 0.00001428 on
M3 Max CPU and 0.00000142 on Metal.

## Verify a trained encoder

`bench/encoder.py` compares a seeded normalized input with CleanJepa in evaluation mode,
then times the Python binding with the model already loaded. Pass one or more device names.

```sh
python bench/encoder.py build/sample/lejepa/bundle build/sample/lejepa/model.gguf CPU
```

For LeJEPA we also trained a two-block, 64-channel ViT for two epochs with SIGReg
on frames from the [PushT collection](results.md#pusht-control). The 32 × 32 input and
8 × 8 patches produce a 64-dimensional CLS vector. Relative L2 error against CleanJepa
was 3.79 × 10⁻⁷ on the M3 Max CPU and 4.32 × 10⁻⁷ on Metal. These errors measure
conversion fidelity. They do not measure feature quality.

## H-JEPA levels

Export each level separately. Level 1 accepts images and physical actions. Each
subsequent level consumes embeddings produced by its immediate predecessor.

```sh
python convert/convert_to_gguf.py build/sample/hjepa/bundle build/base.gguf --level 1
python convert/convert_to_gguf.py build/sample/hjepa/bundle build/upper.gguf --level 2
```

Use `jepa_embed_actions` on the lower level. Pass those embeddings to
`jepa_compress_actions` and the lower states to `jepa_compress_states` on the upper
level. For stride S and window W, chunk i starts at iS for states and iS+W−1 for
actions. Only complete windows are returned. The resulting macro-actions and states
can be used with the same rollout, score and plan calls. See
[the three-level test](https://github.com/mizorewww/jepa.cpp/blob/main/tests/hierarchy.py)
for a complete example.

## GGUF schema 1

`general.architecture` is `jepa`. All JEPA keys below use the `jepa.` prefix.
Integer metadata is unsigned 32-bit, including flags with values 0 or 1.

| Fields | Meaning |
| --- | --- |
| `version`, `dim`, `action_dim` | Schema 1, channel width per token and normalized action width. Zero action width means encoder only. |
| `image_size`, `patch_size`, `depth`, `heads`, `cls`, `norm_eps` | Image geometry, transformer, prefix and float32 normalization epsilon. Absent on upper levels. |
| `frames`, `tubelet`, `position` | Video geometry and either `absolute` or `rope`. Images default to one frame. |
| `history`, `pred_depth`, `pred_heads` | Context limit and predictor dimensions. |
| `predictor` | Omitted for CLS, `token` for patch AdaLN or `ac` for action tokens. |
| `activation`, `residual`, `identity` | Projector activation, residual prediction flag and identity projector flag. |
| `pool`, `factorized`, `normalize` | Token pooling and attention topology, or AC representation normalization. |
| `level`, `lower_dim`, `stride`, `window`, `state_encoder`, `sequence_depth`, `sequence_heads`, `final_norm` | Upper-level input, temporal compression and encoder variant. |
| `source.sha256`, `source.revision`, `precision`, `inputs` | Bundle weights digest, optional source revision, requested weight precision and input convention. |
| `frameskip`, `action.mean`, `action.std` | Optional input stride and normalization arrays supplied by the bundle. |

Tensor names follow the exported module hierarchy. Linear weights have contiguous input
channels. Patch kernels are flattened in channel, time, row, column order. BatchNorm is
folded into the preceding linear layer. Rotary tables store cosine and signed sine
coefficients for adjacent channel pairs. Only aligned linear matrices are eligible for
packed weights. Biases, normalization parameters and positional tensors stay FP32.

The public `jepa_config.dim` counts **all scalars in a state**. Divide by
`jepa_model_tokens` for channel width. AC costs use mean absolute error. Other predictors
use summed squared error. Query `jepa_model_cost` before comparing values across models.
