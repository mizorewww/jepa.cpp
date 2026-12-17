# Model support and storage

A model file contains the tensors needed for one inference graph family. The converter
reads local CleanJepa v2 bundles. Run the example in the README first to generate small
fixtures. The examples below use the same directory layout.

| Family | State returned by the runtime | Tested weights |
| --- | --- | --- |
| I-JEPA | Mean of the normalized patch tokens | Meta ViT-H/14 IN1K and a small generated encoder |
| LeJEPA ViT | Normalized CLS vector | Trained PushT image encoder and a generated encoder |
| V-JEPA | Mean of space-time tubelets with absolute positions | Meta ViT-L/16 and a generated encoder |
| V-JEPA 2 | Mean of space-time tubelets with 3D RoPE | Meta ViT-L/16 and a generated encoder |
| LeWM | Projected CLS per frame | Trained Toy Square and generated models |
| Token WM | Flattened patch grid after spatial pooling | Trained factorized predictor and generated joint and factorized predictors |
| V-JEPA 2-AC | Flattened frame tokens | Trained action-only predictor with a frozen ViT and generated models with both RoPE layouts |
| H-JEPA | One vector per time step at the selected level | Trained two-level and generated three-level hierarchies |

The video encoder uses the clip length and square grid recorded at conversion. An
action-conditioned video encoder repeats each still image over one tubelet. The converter
sums the corresponding kernel taps once. Register tokens, auxiliary heads and state
conditioning in AC are outside the current format. These tests establish numerical
compatibility for the listed configurations. They do not measure prediction quality
on other datasets.

## Trained world model checks

At `bfec1ae`, three small models each trained for one epoch on Toy Square
with CleanJepa `0f7dcd4` and PyTorch 2.15.0. The AC experiment froze the
ViT from the 30-epoch LeWM run. It is a CleanJepa training recipe, separate
from Meta's released video encoder weights. The [full results](https://github.com/mizorewww/jepa.cpp/blob/main/bench/results/worlds-bfec1ae.json)
include checkpoint hashes and all five cost pairs for each device and level.

On the M3 Max, `bench/check_world.py` compared GGUF execution to the original
checkpoint on fixed Gaussian inputs. Each test encoded frames, rolled out
all five eight-step trajectories from three initial frames, and scored the
same five candidates. The hierarchy also checked learned action embeddings,
state windows and macro-actions. Every value passed with both absolute and
relative tolerance set to 1e-4. The table shows maximum absolute errors
across CPU and Metal, rounded up. Cost scales vary by model.

| Model | Trajectory | Cost | Best candidate (zero-based) |
| --- | ---: | ---: | ---: |
| Token WM | 5.01e-6 | 1.71e-3 | 2 |
| V-JEPA 2-AC | 1.67e-6 | 7.16e-7 | 2 |
| H-JEPA level 1 | 7.63e-6 | 7.33e-4 | 2 |
| H-JEPA level 2 | 3.64e-6 | 1.15e-5 | 1 |

Run these commands from the jepa.cpp root with a local CleanJepa checkout
and the 30-epoch checkpoint. Each recipe uses the full Toy Square dataset.
The AC test reads the complete epoch checkpoint because the recipe's
pretrained bundle contains only the predictor.

```sh
data=CleanJepa/toy-square/toy.h5
python ../CleanJepa/recipes/train_wm.py --preset toy --rep patches --pool 2 --factorized \
  --data "$data" --epochs 1 --num-workers 0 --save-dir build/token
python ../CleanJepa/recipes/train_hjepa.py --preset toy --data "$data" \
  --epochs 1 --num-workers 0 --save-dir build/hjepa
python ../CleanJepa/recipes/train_vjepa2_ac.py --data "$data" --frameskip 1 --encoder vit \
  --encoder-ckpt build/trained/epoch_30.pt --pred-dim 64 --pred-depth 2 --pred-heads 4 \
  --epochs 1 --num-workers 0 --save-dir build/ac
export JEPA_LIB="$PWD/build/libjepa.dylib"
for name in token hjepa ac; do
  python bench/check_world.py "build/$name/epoch_01.pt" --devices CPU MTL0
done
```

These checks use the resident ggml trajectory and stepwise ggml scoring.
Use the separate [latency profile](performance.md) for the specialized LeWM
scorers.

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

## Import Meta video weights

Use the local [V-JEPA ViT-L/16 checkpoint](https://dl.fbaipublicfiles.com/jepa/vitl16/vitl16.pth.tar)
or [V-JEPA 2 ViT-L/16 checkpoint](https://dl.fbaipublicfiles.com/vjepa2/vitl.pt).
Both downloads are about 5 GB. Review the model terms before use. The importer extracts
the target encoder with PyTorch's weights-only loader. It does not import training state
or the masked prediction head.

```sh
python convert/vjepa.py vjepa-vitl16 vitl16.pth.tar build/v1
python convert/vjepa.py vjepa2-vitl16 vitl.pt build/v2
for model in v1 v2; do
  python convert/convert_to_gguf.py build/$model build/$model.gguf
  python bench/encoder.py build/$model build/$model.gguf CPU MTL0 --runs 3
done
```

The reference clips use one batch of RGB frames in `[B,3,T,H,W]` order at seed 41.
Both encoders return 1,024 channels after averaging the normalized token vectors.
The table reports relative L2 error against the same weights loaded through CleanJepa.

| Model | Clip | Tokens | M3 Max CPU | M3 Max Metal |
| --- | --- | ---: | ---: | ---: |
| V-JEPA | 16 × 224 × 224 | 1,568 | 1.34 × 10⁻⁶ | 8.16 × 10⁻⁶ |
| V-JEPA 2 | 64 × 256 × 256 | 8,192 | 2.93 × 10⁻⁶ | 2.70 × 10⁻⁷ |

On V-JEPA 2 the initial Metal flash kernel exceeded the elementwise tolerance at three
out of 1,024 channels. The runtime partitions rotary queries into at most eight groups
and evaluates every group against all keys in FP32. Peak absolute error fell from
0.000208 to 0.00000322. For a shorter fixed V-JEPA 2 grid, pass an even clip length
with `--frames` at import time and regenerate the GGUF.

The original checkpoint SHA-256 values are

- V-JEPA `0cd3bfce97d04891a31eac70d573ef94f423d858a6b0dc0b3ddf5f8d00b33fe4`
- V-JEPA 2 `5346856ec9df69487fe72a25bf2632aaa8112df33fb67708e3f7374edc1f7012`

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
