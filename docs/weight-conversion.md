# Weight conversion

NInfer's converter creates `.ninfer` artifacts from local weights and a Python recipe. A recipe
can reuse an official conversion, change selected layers or projections, combine sources, or call
your own conversion method. The artifact contains the resulting configuration, encoded weights,
logical bindings and frontend resources.

Ready-to-use artifacts, including Flash Next and GLM, are listed in the
[download table](../README.md#get-weights). Use this guide to create or customize weights.
Run the commands below from the repository root.

## Start with an official recipe

Source-weight conversion requires a Python 3.11 environment with PyTorch and NumPy. It uses CUDA
by default; `--device cpu` selects CPU conversion. The input paths below are placeholders for your
local checkpoint directories.

For Qwen3.6-27B floating-point source weights:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe qwen3_6_27b \
  --components text,vision,mtp \
  --resource chat_template.jinja=tools/chat_templates/qwen3_6.jinja \
  --proposal \
  --name qwen3.6-27b \
  --out models/qwen3_6_27b.ninfer
```

`--components` defaults to `text`. Include only the optional components you want to distribute.
`--proposal` adds the architecture's optimized proposal head. Qwen3.5-based models use the
repository's token ranking and default to a 131,072-row shortlist; Qwen4 (Qwen4-35B-A3B and Flash Next)
and GLM5Next keep the complete vocabulary and quantize an additional Q4 A16 head. The ordinary target output head is retained.

The built-in recipes are ordinary Python functions in
[`official_recipes.py`](../tools/convert/official_recipes.py):

| Recipe | Main representation choices | Additional source |
|---|---|---|
| `qwen3_6_27b` | Q4/Q5 projections, Q6 vocabulary weights | None |
| `qwen3_8_27b` | Q4/Q5 projections, Q8 vocabulary weights | None |
| `qwen3_6_35b_a3b` | Q4 experts, Q5/Q6 expert down, Q8 shared/projection weights | None |
| `qwen3_6_27b_nvfp4` | Imported NVFP4, selected BF16 projections, Q8 vocabulary weights | `quantized` |
| `qwen3_8_27b_nvfp4` | Imported NVFP4/FP8, FP8 embedding generated from BF16 | `quantized` |
| `qwen3_8_flash_next` | Q8 main projections, NVIDIA NVFP4 experts, block-FP8 MTP experts, NF4 PLE, BF16 auxiliary projections/Vision | `nvidia` |
| `qwen4_35b_a3b` / `qwen4_35b_a3b_a16` | Calibrated NVFP4 routed experts (`AllowA4` / `A16Only`), row-scaled FP8 linear/shared/vocabulary, NF4 PLE, Q4/Q5/Q6/Q8 Vision, Q4 full-vocab proposal head, optional Q8/BF16 DFlash2 | Optional DFlash2 companion (`--dflash-model`); offline W4A4 activation calibration via `qwen4_35b_a3b_a16` → calibrate |
| `qwen4_ngram_q8` / `qwen4_ngram_bf16` | Standalone Qwen4 / Flash Next n-gram table override in 4 KiB paged `q8_g32_fp16` (`row_paged_g32_4k_v1`) or lossless contiguous `bf16` (`contiguous_le_v1`) | None (`--components ngram_table`, reads only the source n-gram shards and hash controls) |
| `glm5next` | NVIDIA NVFP4 Main experts/dense MLP, Q8 KDA and MLA output/shared projections, block-FP8 MTP experts; BF16 Main head, embedding and Vision | None; NVIDIA checkpoint is the primary source |
| `glm5next_fp4_local` | Native multiplier NVFP4/CSF, MXFP8 and block-FP8 with FP32 scales; retained floating-point parameters | None; NVIDIA FP4 Local checkpoint is the primary source |
| `inkling2` | Native `nvfp4_mul` (layers 0–19) and `mxfp8` (layers 20–23) routed MoE experts; BF16/FP32 backbone, PE-Lang Vision and 3-layer DSpark | None (`mtp.safetensors` from `--model` or `--source dspark=PATH`) |

These names select conversion choices. Runtime execution is selected from the architecture,
configuration and actual bindings stored in the artifact. `--name` sets the public model name;
it does not select kernels.

For a Qwen3.8-27B NVFP4/FP8 artifact with DFlash2:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-27B \
  --recipe qwen3_8_27b_nvfp4 \
  --source quantized=/path/to/Qwen3.8-27B-NVFP4 \
  --source dflash2=/path/to/Qwen3.8-27B-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --resource chat_template.jinja=tools/chat_templates/qwen3_8.jinja \
  --proposal \
  --name qwen3.8-27b \
  --out models/qwen3_8_27b_nvfp4.ninfer
```

MTP and Vision use the main source. DFlash and DFlash2 use the corresponding named source, supplied
as `--source dflash=PATH` or `--source dflash2=PATH`. An artifact may contain several optional
components; the Engine loads only the ones selected at startup, including at most one speculative
backend. Component availability and startup selection are independent.

### Qwen3.8-Flash-Next

For Qwen3.8-Flash-Next, select the complete NVIDIA checkpoint for Main experts and MTP:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.8-Flash-Next/base-hf-bf16 \
  --recipe qwen3_8_flash_next \
  --source nvidia=/path/to/Qwen3.8-Flash-Next/nvidia-nvfp4 \
  --components text,vision,mtp \
  --proposal \
  --name qwen3.8-flash-next \
  --out out/qwen3_8_flash_next.ninfer
```

The Qwen4Exp adapter selects the dedicated
[`qwen3_8_flash_next.jinja`](../tools/chat_templates/qwen3_8_flash_next.jinja) by default;
`--resource chat_template.jinja=PATH` explicitly replaces it. The 27B template is independent.

The Qwen4Exp adapter and Engine support Text, Vision and native MTP. For this architecture,
`--proposal` converts an additional full-vocabulary Q4 head from the BF16 main head, with
`A16Only` activation policy. It does not read the ranking or use `--proposal-rows`.
Select it at startup with `--spec mtp --draft-tokens 3 --proposal-head optimized`.
The default `--proposal-head full` shares the main BF16 head and leaves the Q4 object unloaded.
DFlash/DFlash2 and indexed proposal execution are unsupported for Qwen4Exp.

The recipe keeps imported NVFP4/block-FP8 codes and calibration values. PLE is converted from the
BF16 source to NF4 with bounded batches. The complete recipe, including the optimized head,
is written as a multi-part artifact.
See the [Qwen4 architecture reference](maintainer/qwen4_exp-model.md) for its representation choices.

### Qwen4-35B-A3B

The unified Qwen4 adapter converts `Qwen/Qwen4-35B-A3B` directly from the BF16 Hugging Face
checkpoint into a single ~31.9 GiB v3 artifact containing Text, Vision, native 1-layer MTP, the
optimized full-vocabulary Q4 proposal head, and optionally the 5-layer causal sliding-window
DFlash2 companion (`RadixArk/Qwen4-35B-A3B-Dflash2`):

```bash
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B \
  --dflash-model /path/to/Qwen4-35B-A3B-Dflash2 \
  --recipe qwen4_35b_a3b_a16 \
  --components text,vision,mtp,dflash2 \
  --proposal \
  --name Qwen4-35B-A3B \
  --out models/qwen4_35b_a3b.ninfer
```

`qwen4_35b_a3b` marks the 40 Main + 1 MTP routed MoE expert banks (`nvfp4`, `g16_fp64_exhaustive_e4m3fn_v1`)
with `AllowA4` for Blackwell W4A4 execution once offline activation calibration objects are attached;
`qwen4_35b_a3b_a16` produces the same encoded weights with `A16Only` before calibration. Linear
projections, shared experts, token embedding, and the Main output head use row-scaled FP8
(`fp8_e4m3fn_row_bf16`); the 10M-row n-gram PLE table uses paged NF4 (`nf4_g16_e4m3fn`, ~10.7 GiB,
placed in Host RAM on RTX 5090 or Device memory on DGX Spark via `--ple-placement auto`); `--proposal` adds an extra full-vocabulary Q4 A16 draft head without modifying the FP8
Main head. When `--dflash-model` and `dflash2` are included, the 5-layer causal sliding-window draft
model is stored in mixed `q8_g32_fp16` (attention/MLP projections, ~410 MiB total) and BF16/FP32,
sharing the Main token embedding and FP8 output head (`--spec dflash2 --draft-tokens 7
--proposal-head full`). The adapter defaults to the maintained
[`qwen4.jinja`](../tools/chat_templates/qwen4.jinja) chat template. See the
[Qwen4 architecture reference](maintainer/qwen4_exp-model.md) for layout and placement details.

### Standalone n-gram table overrides (Qwen4 / Flash Next)

To export an optional higher-precision companion n-gram table (`NInferTableOverride`,
`override_kind = "ngram_table"`) without reading or re-encoding the backbone weights, pass
`--components ngram_table` with `qwen4_ngram_q8` or `qwen4_ngram_bf16`:

```bash
# Q8 (q8_g32_fp16 / row_paged_g32_4k_v1, 0.39% padding at W=128 and W=160)
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B \
  --recipe qwen4_ngram_q8 \
  --components ngram_table \
  --name Qwen4-35B-A3B-Ngram-Q8 \
  --out models/qwen4_35b_a3b.ngram-q8.ninfer

# Lossless BF16 (bf16 / contiguous_le_v1)
python3 -m tools.convert \
  --model /path/to/Qwen4-35B-A3B \
  --recipe qwen4_ngram_bf16 \
  --components ngram_table \
  --name Qwen4-35B-A3B-Ngram-BF16 \
  --out models/qwen4_35b_a3b.ngram-bf16.ninfer
```

Both recipes work for `Qwen4`, `Qwen4Moe` (`Qwen4-35B-A3B`), and `Qwen4Exp` (`Qwen3.8-Flash-Next`).
The companion artifact embeds the 280-byte `ple_hash_controls` for startup validation and replaces
only the static n-gram lookup table (leaving `key`/`value` projections, norms, and `conv1d` in the
base model untouched). Load it explicitly with `--ngram-table FILE` or `model.ngram_table` (and
per-node `distributed.nodes[].ngram_table` on multi-node deployments). Under the default smart file
splitting policy below, Qwen4-35B-A3B Q8 (21.85 GB) and BF16 (40.96 GB) remain single files, while
Flash Next Q8 (54.61 GB, 2 files) and BF16 (102.40 GB, 3 files) split cleanly within 50 GB per file.

### GLM-5.3-Flash

Choose the recipe matching the primary checkpoint. Both recipes preserve that source's configuration
and frontend resources, and can include Vision, MTP and a separate DFlash2 companion.

For the NVFP4 checkpoint with additional Q8 projections:

```bash
python3 -m tools.convert \
  --model /path/to/GLM-5.3-Flash-NVFP4 \
  --recipe glm5next \
  --components text,vision,mtp \
  --proposal \
  --name glm5.3-flash \
  --out out/glm5_3_flash.ninfer
```

The recipe imports Main NVFP4 experts and dense MLP weights, converts KDA Q/K/V/O, MLA O and
shared-expert projections to Q8, and converts MTP experts to block-FP8. Main head, embedding,
Vision and other BF16 parameters remain BF16; source FP32 KDA controls retain their precision.
`--proposal` adds a full-vocabulary Q4 A16 draft head without changing the BF16 Main head.
`--ranking` and `--proposal-rows` do not crop the GLM or Flash Next draft vocabulary.

GLM frontend resources come from the primary checkpoint; do not substitute a Qwen template.

For native FP4 Local, including a DFlash2 companion:

```bash
python3 -m tools.convert \
  --model /path/to/GLM-5.3-Flash-FP4-Local \
  --recipe glm5next_fp4_local \
  --source dflash2=/path/to/GLM-5.3-Flash-DFlash2 \
  --components text,vision,mtp,dflash2 \
  --proposal \
  --name glm5.3-flash \
  --out out/glm5_3_flash_fp4_local.ninfer
```

`glm5next_fp4_local` imports multiplier NVFP4, compressed CSF scale planes, MXFP8 and block-FP8
with FP32 scales in their source representations. CSF stays compressed through artifact storage,
rank slicing and GPU loading; the production kernels consume it directly. Main NVFP4 uses the
source activation multipliers with `AllowA4`; MXFP8 uses `AllowA8`. MTP expert weights retain
their source NVFP4 representation with `A16Only`.

Either recipe accepts `--source dflash2=PATH` with `dflash2` in `--components`. DFlash2's own
parameters retain the companion's original floating-point representation. Its embedding and full
head share the current primary model's bindings. `--proposal` derives the optional Q4 head from
that primary source head; choosing it changes the proposal head, not the DFlash2 decoder.

At runtime, choose `--spec mtp` or `--spec dflash2`; only the selected backend and proposal head are
loaded. `full` uses the artifact's Main head representation and `optimized` selects its Q4 head.
After conversion, keep the entry and every part together on both Sparks and use the
[GLM deployment example](../examples/configs/spark2-glm5_3-flash.toml).
The [GLM5Next reference](maintainer/glm5next-model.md) records the model's representation choices.

### Inkling-2-Mini

The `inkling2` recipe supports both non-looped (`Inkling2For*`) and looped (`Inkling2LoopFor*`)
checkpoints under the unified `Inkling2ForCausalLM` artifact schema, with optional `vision`
(PE-Lang ViT) and `dspark` (`mtp.safetensors`) components:

```bash
python3 -m tools.convert \
  --model /path/to/Inkling-2-Mini \
  --recipe inkling2 \
  --components text,vision,dspark \
  --name inkling2-mini \
  --out models/inkling2_mini.ninfer
```

When `dspark` is selected, the converter reads `mtp.safetensors` inside `--model` by default, or
from `--source dspark=PATH`. Native `nvfp4_mul` (layers 0–19) and `mxfp8` (layers 20–23) routed
MoE experts are imported directly without requantization, with `gate+up` deinterleaved into one
bank parent and `down` into a second parent. Vocabulary weights are zero-padded to a 64-row
alignment while keeping `unpadded_vocab_size` exact; DSpark shares `token_embedding`, `embed_norm`
and `output_head` with Text and pre-folds its Markov RNN unembed projection offline in FP64.

The base `inkling2` recipe emits `A16Only` for `nvfp4_mul` uses (because the upstream checkpoint
carries no activation multipliers) and `AllowA8` for `mxfp8` uses. The published
[Inkling-2-Mini artifact](https://huggingface.co/neroued/Inkling-2-Mini-NInfer) additionally
attaches offline `max`-calibrated FP32 `activation_input_multiplier` tensors (`per_expert_down`)
promoting layers 0–19 to `AllowA4` W4A4 execution on RTX 5090. `--proposal` is not used because
DSpark runs with `--proposal-head full`. Start from the
[Inkling-2-Mini deployment example](../examples/configs/rtx5090-inkling2-mini.toml); see the
[Inkling2 architecture reference](maintainer/inkling2-model.md) for representation details.

## Conversion resources

CUDA self-quantization compiles its encoder on first use and needs a CUDA toolkit, a C++ compiler
and Ninja. Use a CUDA-enabled PyTorch build for the selected GPU architecture. The same converter
runs on RTX 5090 and Spark; no inference service is needed.

Built-in methods size batches by row width to target about 16 MiB of working input or output,
with alignment where the encoding requires it. One reader prefetches the next source batch while
the current batch is converted and written. CUDA conversion performs grouped-integer and
row-FP8 quantization on the GPU; encoded imports retain their codes, stored scales and matrix scale
semantics. Native CSF import streams its compressed planes.

| Option | Default | Behavior |
|---|---:|---|
| `--rows-per-chunk` | Automatic | Override row batching; methods align rows to their encoding boundaries. |
| `--cpu-threads` | `1` | Set PyTorch CPU intra-op threads; the source reader is a separate worker. |
| `--source-cache-mib` | `2048` | Maximum FP32 source size retained on the conversion device for one multi-pass object. Larger objects stream both passes; `0` disables this cache. |

`stored_scale_mse` first finds the whole object's maximum, then selects stored scales/codes.
Its cache avoids rereading eligible objects between these passes. CUDA candidate pruning uses
conservative error bounds and retains the FP64 selection and tie rules defined in the
[stored-scale implementation](../tools/convert/quantization/stored_scale.py).
The conversion report records resource settings and per-object conversion times.

## Change part of a recipe

Save the following as `my_recipe.py`:

```python
from tools.convert.official_recipes import qwen3_6_27b


def configure(model, recipe, sources):
    qwen3_6_27b(model, recipe, sources)
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method="grouped_mse",
    )
```

Run it with the same source and component selection:

```bash
python3 -m tools.convert \
  --model /path/to/Qwen3.6-27B \
  --recipe my_recipe.py \
  --components text,vision,mtp \
  --proposal \
  --out models/my_qwen.ninfer
```

The default entry function is `configure`; `--recipe my_recipe.py:customize` selects another
function. Alternatively, use an official `--recipe` and put only the changes in an `--override`
file. Overrides run after the base recipe and optional proposal-head setup.

`model.parameters` maps logical names to their shape, source and mathematical inputs. To see the
available names for your selected components, a recipe can print them:

```python
for name, parameter in model.parameters.items():
    print(name, parameter.shape, parameter.inputs)
```

`recipe.assign` accepts one name, a list of names, or shell-style patterns such as
`text/layers/*/mlp/down`. A selector that matches nothing fails. Assignments run in Python order;
later assignments replace only the explicitly supplied choices. Changing `format` does not
automatically change `method`. Use `layout="auto"` to select the registered layout for the format
when overriding an earlier explicit layout choice.

The principal choices are:

| Argument | Meaning |
|---|---|
| `format` | Persistent numeric format |
| `layout` | Physical encoding; inferred from format unless explicitly set |
| `method` | Built-in method name or Python callable |
| `source` | Logical values or encoded rows from the selected source |
| `parameters` | JSON-serializable numerical parameters passed to the method |
| `rows=(begin, end)` | Override complete leading-axis rows in a half-open range |
| `activation_policy` | Permission for activation precision at the parameter's mathematical inputs |

For example, `rows=(0, 128)` can give the first 128 rows a different format. This creates multiple
physical parts when necessary. The container can represent that result; the intended Op must also
support consuming those parts. Current native projections generally require a contiguous parent
region, so arbitrary splits of one projection are not automatically executable.

## Formats, methods and activation precision

The converter currently writes these formats:

| Format | Built-in method for floating-point input | Import of already encoded input |
|---|---|---|
| `bf16`, `fp32`, `int32` | `cast_direct` | Direct words through the source reader |
| `q4_g64_fp16`, `q5_g64_fp16`, `q6_g64_fp16`, `q8_g32_fp16` | `grouped_mse` (`q8_g32_fp16` also supports `row_paged_g32_4k_v1` for n-gram tables) | Supply a custom method/source if needed |
| `fp8_e4m3fn_row_bf16` | `fp8_row_maxabs` | `import_encoded` |
| `fp8_e4m3fn_block128x128_bf16`, `fp8_e4m3fn_block128x128_fp32` | None | `import_encoded` |
| `nvfp4` | `stored_scale_mse` | `import_encoded` |
| `nvfp4_mul` | None | `import_encoded`, including native CSF planes |
| `mxfp8` | None | `import_encoded` |
| `nf4_g16_e4m3fn` | `stored_scale_mse` | Supply encoded words through `TensorOutput` |

`grouped_mse` stores one signed finite FP16 scale per group and signed integer codes (including
full two's-complement `[-128, 127]` codes for `q8_g32_fp16`), selecting the globally optimal
discrete FP16 scale per group under exact FP64 pairwise SSE with deterministic tie-breaking across
both CPU and CUDA extension paths. `fp8_row_maxabs` first
rounds input values to BF16, then produces E4M3FN codes and one BF16 multiplier per row.
`import_encoded` preserves compatible code and scale words. `nvfp4` uses a matrix divisor;
`nvfp4_mul` preserves a multiplier. MXFP8 has one UE8M0 multiplier per K32 group; block-FP8 preserves
the declared BF16 or FP32 scale words. Import does not dequantize and requantize the weights.
Rank-three divisor NVFP4 targets select `batched_block_scale_k16_m128x4_v1`; native multiplier
weights can also use `csf_32x2_v1`. Each bank matrix owns its scale domain. Block-FP8 uses
`block_scale_m128_k128_v1` for matrices and banks.

`stored_scale_mse` computes one FP32 divisor from the complete parent amax, then searches stored
E4M3FN scales per G16 group using FP64 reconstruction error. NF4 uses the fixed codebook;
NVFP4 uses E2M1. The method provides no activation calibration. ModelOpt import into `nvfp4`
converts FP32 global multipliers to stored reciprocals; native `nvfp4_mul` import keeps them as
multipliers. The recipe selects which numerical representation to preserve.

The exact numeric and packing rules are in [numeric formats](../tools/artifact/formats.py) and
[storage layouts](../src/core/weight_view.cpp). Source format names alone do not establish
compatibility: scale direction, granularity, code meaning and axis order must also match.

Activation permissions are independent of the stored weight format:

| Policy | Permitted activation paths |
|---|---|
| `A16Only` | A16 |
| `AllowA8` | A16, A8 |
| `AllowA4` | A16, A8, A4 |

They permit choices; they do not force a kernel to use the lowest precision. A fused operation that
shares one activation across several projections must respect the intersection of their
permissions. `recipe.use(parameter, input_name, ...)` can set one mathematical input independently;
the names are available in `parameter.inputs`.

An `nvfp4` A4 input requires a positive finite `activation_input_divisor`; `nvfp4_mul` uses
`activation_input_multiplier`. `import_encoded` obtains the appropriate value from the selected
source, or the recipe supplies it through `recipe.use(..., auxiliaries={...})`. Expert-indexed
calibration can reference a range in a shared auxiliary tensor. Shared weights retain separate
Use records; sharing weights does not share calibration implicitly.

## Fused parents and logical projections

The Qwen adapter exposes Q, K, gate and V separately, even when they came from fused source tensors.
It also supplies finite packing groups for attention, GDN, MLP and MoE. Compatible selections are
packed into a shared parent automatically by the built-in methods.

For the Dense groupwise recipe, attention Q/K form one Q4 parent and gate/V form one Q5 parent.
The native fused Op receives two weights. To use the supported single-parent FP8 form, an override
can assign all four projections together:

```python
def configure(model, recipe, sources):
    for layer, kind in enumerate(model.config["layer_types"]):
        if kind != "full_attention":
            continue
        prefix = f"text/layers/{layer}/attention/"
        recipe.assign(
            [prefix + role for role in ("query", "key", "gate", "value")],
            format="fp8_e4m3fn_row_bf16",
            layout="auto",
            method="fp8_row_maxabs",
            activation_policy="AllowA8",
        )
```

Use this file as `--override` after `qwen3_6_27b` or `qwen3_8_27b`. It leaves the other parameters
under that recipe. The adapter handles source Q/gate row order; the override works with logical
projections. Changing their representation can change numerical results and the physical kernels.

For explicit organization, `recipe.group([names...])` concatenates compatible selections in the
given order, `recipe.separate(names)` disables automatic grouping for those parameters, and
`recipe.share(parameter, target)` binds equal-shaped parameters to the same physical data.
Explicit groups must be disjoint and use unsplit selections with matching format, layout, method
and method parameters. NVFP4 parents also require a common matrix scale with the format's
multiplication or division semantics. Automatic grouping is limited to built-in methods;
custom methods can request explicit groups.

Grouping chooses storage. Model execution code chooses the supported fused implementation.
Loading can materialize declared rank slices while preserving represented values; execution consumes
those prepared views. Slicing and backing ownership are described in
[weights and loading](maintainer/weights-and-loading.md).

## Read another source

`--model` supplies the main config, default resources and the source named `base`. Add other
Safetensors sources with repeated `--source NAME=PATH`; they are opened when used. Single-file
Safetensors and indexed shards are supported. Additional tensor-only sources can omit model config;
sources carrying config are checked against the relevant model geometry.

To replace a logical parameter from another compatible checkpoint in a recipe:

```python
name = "text/layers/0/mlp/down"
recipe.assign(
    name,
    source=model.source(name, sources["alternate"]),
    format="q6_g64_fp16",
    method="grouped_mse",
)
```

Supply `--source alternate=/path/to/alternate-checkpoint`. `model.source` applies the architecture's
source-name and axis mapping, including Q/gate extraction. The built-in compressed-tensors reader
understands the implemented per-row FP8 and NVFP4 code/scale conventions. It can expose decoded
values for another quantizer or encoded rows for exact import.

For another file format or quantization convention, provide a `LogicalSource`. Its value reader
accepts flat C-order element bounds and returns exactly that range. For example, a recipe can read
a logical matrix from a NumPy file stored beside the recipe:

```python
from pathlib import Path
import numpy as np
import torch
from tools.convert.sources.logical import LogicalSource


def configure(model, recipe, sources):
    name = "text/layers/0/mlp/down"
    path = Path(__file__).with_name("mlp-down.npy")
    data = np.load(path, mmap_mode="r")
    if tuple(data.shape) != model.parameters[name].shape or not data.flags.c_contiguous:
        raise ValueError("mlp-down.npy must have the logical shape and C-order storage")

    def read_values(begin, end):
        values = data.reshape(-1)[begin:end].astype(np.float32, copy=True)
        return torch.from_numpy(values)

    source = LogicalSource(tuple(data.shape), str(path), read_values)
    recipe.assign(name, source=source, format="q6_g64_fp16", method="grouped_mse")
```

Use this as an override. The NumPy file must already follow the logical row/column order. For an
unfamiliar quantized source, its reader performs the corresponding decoding before returning
values. To preserve existing compatible encoded words, also provide `encoded_format` (a format
name or metadata-only resolver), `read_encoded` returning `EncodedRows`, and the format's required
weight-scale and activation-scale accessors. CSF sources additionally expose their native planes.
Their definitions are in
[`sources/logical.py`](../tools/convert/sources/logical.py).

For a logical bank spread across several physical parents, `recipe.parent(parts, shape=...,
format=..., method=..., order=...)` accepts `(parameter, begin, end, source)` fragments.
`begin/end` are C-order logical element bounds; the supplied `LogicalSource` covers that fragment.
Explicit parents must cover every affected parameter completely without overlap. This permits
one gate/up matrix per expert while retaining separate logical gate and up banks.

`recipe.place(selectors, order)` controls the physical ordering of ordinary parents; an explicit
parent's `order` takes precedence. Binding parts remain in logical order. Shared calibration uses
`recipe.auxiliary_tensor(name, AuxiliaryValue(...))` and an `AuxiliaryReference(name, element)`
passed to `recipe.use(..., auxiliaries=...)`, so several Uses can reference one FP32 element.
These functions are used directly by the Flash-Next recipe.

## Write a conversion method

A method receives a `PrepareRequest` and returns `request.job(produce=...)`. Preparation validates
the target and determines auxiliary values. The `produce` function reads bounded source regions
and writes values or codes/scales through `TensorOutput`; the writer owns placement and file I/O.

This example adds explicit clipping before the existing grouped quantizer. It demonstrates the
method interface; the clipping threshold is a numerical choice made by the recipe author.

```python
import math
import torch
from tools.artifact.formats import QuantFormat, get_format
from tools.convert.quantization.groupwise import quantize_matrix


def clipped_grouped(request):
    if len(request.target.shape) != 2 or not isinstance(
        get_format(request.target.format), QuantFormat
    ):
        raise ValueError("clipped_grouped requires a grouped-integer matrix")
    limit = float(request.parameters["clip"])
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("clip must be positive and finite")
    n, k = request.target.shape
    chunk = request.chunk_rows(k * 4)

    def produce(output):
        for begin, end, values in request.read_chunks(request.values, n * k, chunk * k):
            values = values.reshape((end - begin) // k, k)
            if not bool(torch.isfinite(values).all()):
                raise ValueError("source contains non-finite values")
            encoded = quantize_matrix(
                values.clamp(-limit, limit),
                request.target.format,
                device=request.device,
            )
            output.write_codes(begin // k, encoded.codes, encoded.scales)

    return request.job(produce=produce)


def configure(model, recipe, sources):
    recipe.assign(
        "text/layers/0/mlp/down",
        format="q6_g64_fp16",
        method=clipped_grouped,
        parameters={"clip": 1.0},
    )
```

Use this as an override. `request.values` traverses the prepared logical inputs in parent order,
including explicit groups. `output.write_codes` performs the registered packing and validates
codes/scales; the method should not duplicate that byte-layout logic. Direct output uses
`output.write_values`. Keep source blocks and temporary device tensors bounded to the method's
working set. `--rows-per-chunk` defaults to 512; custom methods own how they use it.
For an encoded bank, `output.write_codes(..., matrix=e)` writes rows within matrix e. NVFP4
checks divisor consistency within that matrix; block-FP8 writes complete 128-row scale blocks.

## Resources, files and inspection

### Attach an existing DFlash2 component

When both inputs are v3 artifacts with identical text configs and tokenizer bytes, a Linux
offline copy can add a donor's DFlash2 component to a target that does not yet contain one:

```bash
python3 -m tools.artifact.attach_dflash2 \
  --base models/my_target.ninfer --donor models/target_with_dflash2.ninfer \
  --out models/my_target_with_dflash2.ninfer
```

This preserves every encoded target object, existing binding, resource and proposal head. It
copies the donor's draft objects without requantization, remaps physical references while retaining
shared parents and logical ranges, and uses the base target's output-head activation policy and
auxiliaries. Existing output files are not overwritten. Every output object is read back and
checked against its source SHA-256; `<output>.attach.json` records the results. A successful copy
establishes byte preservation and structural compatibility, not draft acceptance or inference
quality for a different target checkpoint. Qualify the resulting artifact through the Engine.

### Conversion resources

Text includes `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` and
`generation_config.json`. Vision adds the processor resources used by that architecture. Resources come from
`--model`, except that Qwen4 defaults to [`qwen4.jinja`](../tools/chat_templates/qwen4.jinja) for
Qwen4-35B-A3B and [`qwen3_8_flash_next.jinja`](../tools/chat_templates/qwen3_8_flash_next.jinja)
for Flash Next. `--resource ROLE=PATH` replaces a selected resource:

```text
--resource chat_template.jinja=/path/to/chat_template.jinja
```

The official conversion examples select these maintained templates:

| Model | Template | Defaults |
|---|---|---|
| Qwen3.6 Dense/MoE | [qwen3_6.jinja](../tools/chat_templates/qwen3_6.jinja) | thinking on; closed-turn reasoning omitted |
| Qwen3.8 27B | [qwen3_8.jinja](../tools/chat_templates/qwen3_8.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |
| Qwen3.8 Flash Next | [qwen3_8_flash_next.jinja](../tools/chat_templates/qwen3_8_flash_next.jinja) | thinking on; effort `xhigh`; closed-turn reasoning retained |
| Qwen4-35B-A3B | [qwen4.jinja](../tools/chat_templates/qwen4.jinja) | thinking on; effort `high`; `preserve_thinking=true`; `off`/`low`/`high`/`xhigh` (`none`→`off`, `minimal`→`low`, `medium`→`high`, `max`→`xhigh`) |
| GLM-5.3-Flash | Primary checkpoint template | thinking enabled; effort and history defaults from that template |
| Inkling-2-Mini | Primary checkpoint template | thinking on; effort `high` (`0.9`); closed-turn reasoning retained |

The Flash Next template maps `minimal` to `low`, `high`/`max` to `xhigh`, and `none` to disabled
thinking. Final-assistant continuation preserves its content, including trailing whitespace.

Use your own Jinja file to change the artifact's default template. A startup
[`--chat-template FILE`](cli.md#text-input) overrides the stored template.
`generation_config.json` is preserved; sampling presets remain determined by the architecture
and explicit application/request settings.

By default, artifacts target 32,000,000,000 bytes per file (including framing) and merge a small
trailing part (`< 30%` of the 32 GB target) into the preceding file when the merged file stays
within 50,000,000,000 bytes. Artifacts within that limit remain one file; larger artifacts use an
entry such as `models/my_qwen.ninfer` plus `my_qwen.ninfer.part-0001`, `my_qwen.ninfer.part-0002`,
and so on in the same directory. Pass only the entry path to NInfer and keep all its recorded parts
together. Passing `--max-file-bytes` explicitly enforces that byte count as a strict per-file
ceiling without tail merging.

Conversion writes `models/my_qwen.ninfer.conversion.json` alongside the artifact, recording sources,
methods, formats, component configs, files and timing. Existing output files are not overwritten.
The report is useful for reproducing a recipe; the Engine reads the artifact itself.

```bash
python3 -m tools.artifact.inspect models/my_qwen.ninfer --objects --bindings
python3 -m tools.artifact.inspect models/my_qwen.ninfer --json
```

Inspection reads directory facts without running inference. Conversion rejects missing logical
coverage, invalid source geometry, unsupported encodings and invalid method output. Actual Op
support is checked by consumers during preparation, resource queries, warmup or execution. A
valid file may need additional Op support before its chosen combination can run. Exercise the
phases and optional components you intend to use through the normal [CLI](cli.md) or
[serving](serving.md) route.

## Upgrade an existing v2 artifact

The offline upgrade tool supports the official Qwen3.6/3.8-27B groupwise-int and NVFP4 artifacts,
and Qwen3.6-35B-A3B groupwise-int. Update your checkout to the current `master` and
[rebuild NInfer](../README.md#build), then run with Python 3.11:

```bash
python3 tools/upgrade_ninfer_v2_to_v3.py \
  models/qwen3_8_27b_nvfp4.ninfer \
  models/qwen3_8_27b_nvfp4.v3.ninfer
```

The output must use a new path. After upgrading, use it directly or rename it to replace the
original file. Stored weight values and formats are preserved. The upgrade also installs the
matching template from `tools/chat_templates/`. Published SHA-256 checksums apply only to
downloaded files.
