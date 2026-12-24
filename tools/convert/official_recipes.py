"""Official representation recipes built from the same public conversion functions."""

from __future__ import annotations

from .deepseek_v41 import deepseek_v41_f4f8, deepseek_v41_spark_exl3
from .methods import (
    AuxiliaryValue,
    cast_direct,
    import_encoded,
    quantize_fp4_g256,
    quantize_fp8_block,
    quantize_fp8_row,
    quantize_grouped,
    quantize_stored_scale,
)
from .proposal import add_official_proposal
from .recipe import AuxiliaryReference
from .sources.fp8_block import fp8_block_source
from .sources.logical import select_rows
from .sources.modelopt_nvfp4 import ModelOptNvfp4
from .sources.safetensors import tensor_source

Q4 = "q4_g64_fp16"
Q5 = "q5_g64_fp16"
Q6 = "q6_g64_fp16"
Q8 = "q8_g32_fp16"
FP8 = "fp8_e4m3fn_row_bf16"
FP8_BLOCK_FP32 = "fp8_e4m3fn_block128x128_fp32"


def _assign(recipe, name, format, *, source=None):
    method = quantize_grouped if format in (Q4, Q5, Q6, Q8) else cast_direct
    recipe.assign(name, format=format, method=method, source=source)


def _optional(model, recipe, *, drafts=True):
    for name, parameter in model.parameters.items():
        if not parameter.projection:
            continue
        if name.startswith("vision/"):
            if name == "vision/patch_embedding":
                format = Q6
            elif name.startswith("vision/merger/"):
                format = Q8
            elif name.endswith(
                ("/attention/query", "/attention/key", "/attention/value", "/mlp/fc1")
            ):
                format = Q4
            else:
                format = Q5
            _assign(recipe, name, format)
        elif drafts and name.startswith(("mtp/", "dflash/", "dflash2/")):
            if name.endswith(
                (
                    "/moe/router",
                    "/moe/shared_score",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8)
    for backend in ("dflash", "dflash2"):
        if not drafts or backend not in model.components:
            continue
        layers = model.components[backend]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{backend}/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)


def _dense_groupwise(model, recipe, vocabulary):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", vocabulary)
    _assign(recipe, "text/output_head", vocabulary)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        if name.endswith(
            (
                "/attention/query",
                "/attention/key",
                "/gdn/query",
                "/gdn/key",
                "/mlp/gate",
                "/mlp/up",
            )
        ):
            format = Q4
        else:
            format = Q5
        _assign(recipe, name, format)


def qwen3_6_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q6)


def qwen3_8_27b(model, recipe, sources):
    _dense_groupwise(model, recipe, Q8)


def qwen3_6_35b_a3b(model, recipe, sources):
    if "num_experts" not in model.config:
        raise ValueError("this official recipe requires Qwen3.5 MoE mathematics")
    _optional(model, recipe)
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q6)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        if name.endswith(
            (
                "/gdn/a_projection",
                "/gdn/b_projection",
                "/moe/router",
                "/moe/shared_score",
            )
        ):
            continue
        if "/moe/experts/" in name:
            layer = int(name.split("/")[2])
            format = (
                (Q6 if layer in (34, 38, 39) else Q5) if name.endswith("/down") else Q4
            )
        else:
            format = Q8
        _assign(recipe, name, format)


def qwen3_6_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    _assign(recipe, "text/token_embedding", Q8)
    _assign(recipe, "text/output_head", Q8)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/layers/") or not parameter.projection:
            continue
        layer = int(name.split("/")[2])
        if name.endswith(("/gdn/a_projection", "/gdn/b_projection")):
            recipe.separate(name)
            continue
        direct = (
            ("/attention/" in name and not name.endswith("/output") and layer < 24)
            or (name.endswith("/attention/output") and layer in (3, 7))
            or (name.endswith("/gdn/output") and layer == 4)
        )
        if direct:
            continue
        recipe.assign(
            name,
            format="nvfp4",
            method=import_encoded,
            source=model.source(name, quantized, "nvfp4"),
            activation_policy="AllowA4",
        )


def qwen3_8_27b_nvfp4(model, recipe, sources):
    if "num_experts" in model.config:
        raise ValueError("this official recipe requires Qwen3.5 Dense mathematics")
    _optional(model, recipe)
    quantized = sources["quantized"]
    recipe.assign("text/token_embedding", format=FP8, method=quantize_fp8_row)
    for name, parameter in model.parameters.items():
        if not name.startswith("text/") or name == "text/token_embedding":
            continue
        source = model.source(name, quantized)
        if not parameter.projection or name.endswith(
            ("/gdn/a_projection", "/gdn/b_projection")
        ):
            recipe.assign(name, source=source)
            continue
        layer = int(name.split("/")[2]) if name.startswith("text/layers/") else -1
        format = "nvfp4" if "/mlp/" in name and layer < 56 else FP8
        recipe.assign(
            name,
            format=format,
            method=import_encoded,
            source=model.source(name, quantized, format),
            activation_policy="AllowA4" if format == "nvfp4" else "AllowA8",
        )


def qwen3_8_flash_next(model, recipe, sources):
    """Qwen4 (Flash-Next): NVIDIA NVFP4/FP8 expert banks, Q8 projections and paged NF4 PLE."""
    recipe.provenance.update(
        mapping="qwen4_exp_v1",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        nvidia_mtp="preserve_e4m3fn_codes_bf16_block128x128_scales",
        quantize_stored_scale="g16_fp64_min_mse_e4m3fn",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    cfg = model.config
    if cfg.get("architectures") not in (
        ["Qwen4ExpForCausalLM"],
        ["Qwen4MoeForCausalLM"],
    ):
        raise ValueError("qwen3_8_flash_next requires Qwen4 mathematics")
    expected = {
        "hidden_size": 2560,
        "vocab_size": 248320,
        "num_hidden_layers": 48,
        "num_experts": 512,
        "moe_intermediate_size": 640,
        "shared_expert_intermediate_size": 640,
        "hc_count": 4,
        "hc_lowrank": 320,
        "num_attention_heads": 24,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_kv_heads": 1,
        "indexer_head_dim": 128,
        "ple_layer_ids": [1],
        "split_ngram_parts": 128,
        "ple_shard_shape": [2500012, 160],
        "ple_embed_dim": 2560,
        "layer_types": [
            "indexed_attention" if l % 4 == 3 else "linear_attention" for l in range(48)
        ],
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"qwen3_8_flash_next requires {key}={value!r}")
    recipe.place("text/*", (0,))
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    for name in model.parameters:
        if name.startswith("text/layers/") and name.endswith(
            (
                "/gdn/query",
                "/gdn/key",
                "/gdn/value",
                "/gdn/z",
                "/gdn/output",
                "/attention/query",
                "/attention/output_gate",
                "/attention/output",
            )
        ):
            _assign(recipe, name, Q8)

    h, intermediate, experts = 2560, 640, 512
    width = h * intermediate
    nvidia = ModelOptNvfp4(sources["nvidia"])
    controls = []
    covered = set()
    for layer in range(48):
        p = f"text/layers/{layer}/moe/experts/"
        layer_inputs = None
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}."
            refs = {}
            scalars = {}
            for role in ("gate", "up", "down"):
                source = prefix + role + "_proj"
                refs[role] = nvidia.matrix(
                    source, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(source)
                covered.update(
                    source + "." + field
                    for field in (
                        "weight",
                        "weight_scale",
                        "weight_scale_2",
                        "input_scale",
                    )
                )
            if scalars["gate"] != scalars["up"]:
                raise ValueError(f"{prefix}: gate/up multiplier words differ")
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(
                    f"{prefix}: activation multipliers differ within the layer"
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    expected_experts = {
        key
        for key in nvidia.store.weight_map
        if key.startswith("model.language_model.layers.") and ".mlp.experts." in key
    }
    if covered != expected_experts:
        raise ValueError("NVIDIA source must contain the complete main expert tensors")
    recipe.auxiliary_tensor(
        "expert_activation_divisors",
        AuxiliaryValue("fp32", (48, 2), b"".join(controls)),
    )
    for layer in range(48):
        for role in ("gate", "up", "down"):
            name = f"text/layers/{layer}/moe/experts/{role}"
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA4",
                auxiliaries={
                    "activation_input_divisor": AuxiliaryReference(
                        "expert_activation_divisors",
                        2 * layer + int(role == "down"),
                        2 * layer + int(role == "down") + 1,
                    )
                },
            )

    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        for name, parameter in model.parameters.items():
            if name.startswith("mtp/") and parameter.source_factory is not None:
                recipe.assign(name, source=model.source(name, nvidia.store))
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts = []
        down_parts = []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = fp8_block_source(
                    nvidia.store,
                    f"mtp.layers.0.mlp.experts.{expert}.{role}_proj",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for part, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                part,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=import_encoded,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name,
                model.parameters[name].inputs[0],
                activation_policy="AllowA8",
            )

    rows, k = cfg["ple_shard_shape"]
    for shard in range(cfg["split_ngram_parts"]):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard}.weight"
        source = tensor_source(sources["base"], name, (rows, k))
        recipe.parent(
            [
                (
                    "text/layers/1/ple/table",
                    shard * rows * k,
                    (shard + 1) * rows * k,
                    source,
                )
            ],
            shape=(rows, k),
            format="nf4_g16_e4m3fn",
            method=quantize_stored_scale,
            order=(4, shard),
        )


def _qwen4_35b_a3b(model, recipe, expert_policy):
    cfg = model.config
    if cfg.get("architectures") != ["Qwen4MoeForCausalLM"]:
        raise ValueError("qwen4_35b_a3b requires Qwen4MoE mathematics")
    recipe.provenance.update(
        mapping="qwen4_moe_v1",
        quantize_stored_scale="g16_fp64_min_mse_e4m3fn",
        nvfp4_matrix_divisor="per-expert RN_FP32(2688 / amax), 1 for a zero matrix",
        qsa_input_order="key_value_index_key_query_output_gate_index_query",
        q_gate_order="all_query_heads_then_all_gate_heads",
        convolution_order="tap_channel",
    )
    _optional(model, recipe, drafts=False)
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1,))
    if "mtp" in model.components:
        recipe.place("mtp/*", (2, 0))
    if "dflash2" in model.components:
        recipe.place("dflash2/*", (2, 3))
        for name, parameter in model.parameters.items():
            if not name.startswith("dflash2/"):
                continue
            if name in (
                "dflash2/candidate_selector/predecessor_codebook",
                "dflash2/candidate_selector/successor_codebook",
            ):
                _assign(recipe, name, Q8)
                continue
            if not parameter.projection:
                continue
            if name in ("dflash2/token_embedding", "dflash2/output_head") or name.endswith(
                (
                    "/attention/context_key",
                    "/attention/context_value",
                    "/attention_conv/kernel_projection",
                    "/mlp_conv/kernel_projection",
                    "/candidate_selector/hidden_projection",
                )
            ):
                continue
            _assign(recipe, name, Q8)
        for role in ("token_embedding", "output_head"):
            recipe.share("dflash2/" + role, "text/" + role)
        layers = model.components["dflash2"]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"dflash2/layers/{layer}/attention/"
            for role in ("key", "value"):
                recipe.share(prefix + "context_" + role, prefix + role)
    for name, parameter in model.parameters.items():
        if name in ("text/token_embedding", "text/output_head"):
            recipe.assign(name, format=FP8, method=quantize_fp8_row)
        elif (
            name.startswith(("text/", "mtp/"))
            and parameter.projection
            and (
                name.endswith(("_hc/down", "_hc/up", "/fc_embedding", "/fc_hidden"))
                or any(
                    part in name for part in ("/attention/", "/gdn/", "/moe/shared/")
                )
            )
            and not name.endswith(("/gdn/a_projection", "/gdn/b_projection"))
        ):
            recipe.assign(
                name, format=FP8, method=quantize_fp8_row, activation_policy="AllowA8"
            )
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    h, e, i = (
        cfg[key] for key in ("hidden_size", "num_experts", "moe_intermediate_size")
    )
    bank = dict(
        format="nvfp4",
        method=quantize_stored_scale,
        layout="batched_block_scale_k16_m128x4_v1",
    )
    for component in ("text", "mtp"):
        if component not in model.components:
            continue
        layers = model.components[component]["config"]["num_hidden_layers"]
        for layer in range(layers):
            prefix = f"{component}/layers/{layer}/moe/experts/"
            gate, up, down = (prefix + role for role in ("gate", "up", "down"))
            sources = {
                name: model.parameters[name].source.reshape((e * i, h))
                for name in (gate, up)
            }
            gate_up_parts = []
            for expert in range(e):
                begin, end = expert * i, (expert + 1) * i
                for name in (gate, up):
                    source = select_rows(sources[name], ((begin, end),))
                    gate_up_parts.append((name, begin * h, end * h, source))
            order = (3, layer) if component == "text" else (2, 1, layer)
            recipe.parent(gate_up_parts, shape=(e, 2 * i, h), order=(*order, 0), **bank)
            recipe.parent(
                [(down, 0, e * h * i, model.parameters[down].source)],
                shape=(e, h, i),
                order=(*order, 1),
                **bank,
            )
            recipe.assign((gate, up, down), activation_policy=expert_policy)

    rows, width = cfg["ple_shard_shape"]
    for layer in cfg["ple_layer_ids"]:
        name = f"text/layers/{layer}/ple/table"
        source = model.parameters[name].source
        for shard in range(cfg["split_ngram_parts"]):
            begin, end = shard * rows, (shard + 1) * rows
            recipe.parent(
                [
                    (
                        name,
                        begin * width,
                        end * width,
                        select_rows(source, ((begin, end),)),
                    )
                ],
                shape=(rows, width),
                format="nf4_g16_e4m3fn",
                method=quantize_stored_scale,
                layout="row_paged_g16_4k_v1",
                order=(4, layer, shard),
            )
    if "mtp" in model.components or "dflash2" in model.components:
        add_official_proposal(recipe)
        recipe.place("proposal/*", (2, 2))


def qwen4_35b_a3b(model, recipe, sources):
    """Qwen4-35B-A3B with calibrated A4 routed experts."""
    _qwen4_35b_a3b(model, recipe, "AllowA4")


def qwen4_35b_a3b_a16(model, recipe, sources):
    """Use the same expert weights with uncalibrated A16 activations."""
    _qwen4_35b_a3b(model, recipe, "A16Only")


def _qwen4_ngram_table(model, recipe, *, fmt, method, layout, precision_tag):
    cfg = model.config
    if (
        cfg.get("architectures") != ["NInferTableOverride"]
        or cfg.get("model_type") != "ninfer_table_override"
        or cfg.get("override_kind") != "ngram_table"
        or cfg.get("target_architecture")
        not in ("Qwen4ForCausalLM", "Qwen4MoeForCausalLM", "Qwen4ExpForCausalLM")
    ):
        raise ValueError(
            "qwen4_ngram_* recipes require --components ngram_table on a Qwen4 source"
        )
    recipe.provenance["table_precision"] = precision_tag
    rows, width = cfg["ple_shard_shape"]
    for layer in cfg["ple_layer_ids"]:
        name = f"text/layers/{layer}/ple/table"
        source = model.parameters[name].source
        for shard in range(cfg["split_ngram_parts"]):
            begin, end = shard * rows, (shard + 1) * rows
            recipe.parent(
                [
                    (
                        name,
                        begin * width,
                        end * width,
                        select_rows(source, ((begin, end),)),
                    )
                ],
                shape=(rows, width),
                format=fmt,
                method=method,
                layout=layout,
                order=(0, layer, shard),
            )


def qwen4_ngram_q8(model, recipe, sources):
    """Standalone Qwen4 n-gram table override in 4 KiB paged Q8_G32_FP16."""
    _qwen4_ngram_table(
        model,
        recipe,
        fmt="q8_g32_fp16",
        method=quantize_grouped,
        layout="row_paged_g32_4k_v1",
        precision_tag="q8",
    )


def qwen4_ngram_bf16(model, recipe, sources):
    """Standalone Qwen4 n-gram table override in lossless contiguous BF16."""
    _qwen4_ngram_table(
        model,
        recipe,
        fmt="bf16",
        method=cast_direct,
        layout="contiguous_le_v1",
        precision_tag="bf16",
    )


def _glm_dflash2(model, recipe):
    if "dflash2" not in model.components:
        return
    for role in ("token_embedding", "output_head"):
        recipe.share("dflash2/" + role, "text/" + role)
    recipe.place("dflash2/*", (2, 2))
    config = model.components["dflash2"]["config"]
    for layer in range(config["num_hidden_layers"]):
        prefix = f"dflash2/layers/{layer}/attention/"
        recipe.group(tuple(prefix + role for role in ("key", "value", "query")))
        for role in ("key", "value"):
            recipe.share(prefix + "context_" + role, prefix + role)


def glm5next(model, recipe, sources):
    """NVIDIA Main NVFP4, Q8 projections/shared FFN and block-FP8 MTP experts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next requires GLM5Next mathematics")
    cfg = model.config
    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    recipe.provenance.update(
        mapping="glm5next",
        nvidia_nvfp4="preserve_codes_scales; RN_FP32(1/multiplier) divisors",
        convolution_order="tap_then_qkv_channels",
        mla_prepare_order="latent_index_key_pool_gate_query_a_index_weight",
        mla_factor_order="head_channel_latent",
    )
    for name, parameter in model.parameters.items():
        if name.startswith("text/") and "/mlp/" in name and parameter.projection:
            recipe.assign(
                name, format="nvfp4", method=import_encoded, activation_policy="AllowA4"
            )
        elif name.startswith(("text/", "mtp/")) and (
            name.endswith(
                (
                    "/kda/query",
                    "/kda/key",
                    "/kda/value",
                    "/kda/output",
                    "/attention/output",
                )
            )
            or "/moe/shared/" in name
        ):
            _assign(recipe, name, Q8)
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component in ("vision", "mtp"):
        if component in model.components:
            recipe.place(component + "/*", (1 if component == "vision" else 2, 0))
    nvidia = ModelOptNvfp4(sources["base"])
    for layer, kind in enumerate(cfg["mlp_layer_types"]):
        if kind != "dense":
            continue
        prefix = f"model.language_model.layers.{layer}.mlp."
        if nvidia.scales(prefix + "gate_proj") != nvidia.scales(prefix + "up_proj"):
            raise ValueError(f"layer {layer}: dense gate/up multipliers differ")
    controls = []
    layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    width = h * intermediate
    for ordinal, layer in enumerate(layers):
        p = f"text/layers/{layer}/moe/experts/"
        gate_up_parts, down_parts = [], []
        layer_inputs = None
        for expert in range(experts):
            refs, scalars = {}, {}
            for role in ("gate", "up", "down"):
                prefix = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{role}_proj"
                refs[role] = nvidia.matrix(
                    prefix, (h, intermediate) if role == "down" else (intermediate, h)
                )
                scalars[role] = nvidia.scales(prefix)
            if scalars["gate"] != scalars["up"]:
                raise ValueError(
                    f"layer {layer} expert {expert}: gate/up multipliers differ"
                )
            input_words = (scalars["gate"][2], scalars["down"][2])
            if layer_inputs is None:
                layer_inputs = input_words
                controls.extend((scalars["gate"][3], scalars["down"][3]))
            elif layer_inputs != input_words:
                raise ValueError(f"layer {layer}: expert activation multipliers differ")
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4",
                method=import_encoded,
                layout="batched_block_scale_k16_m128x4_v1",
                order=(3, layer, order),
            )
    if layers:
        recipe.auxiliary_tensor(
            "expert_activation_divisors",
            AuxiliaryValue("fp32", (len(layers), 2), b"".join(controls)),
        )
        for ordinal, layer in enumerate(layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_divisor": AuxiliaryReference(
                            "expert_activation_divisors",
                            2 * ordinal + int(role == "down"),
                            2 * ordinal + int(role == "down") + 1,
                        )
                    },
                )
    if "mtp" in model.components:
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        p = "mtp/layers/0/moe/experts/"
        gate_up_parts, down_parts = [], []
        for expert in range(experts):
            refs = {}
            for role in ("gate", "up", "down"):
                refs[role] = tensor_source(
                    sources["base"],
                    f"model.language_model.layers.{cfg['num_hidden_layers']}.mlp.experts.{expert}.{role}_proj.weight",
                    (h, intermediate) if role == "down" else (intermediate, h),
                )
            first, last = expert * width, (expert + 1) * width
            gate_up_parts.extend(
                (p + role, first, last, refs[role]) for role in ("gate", "up")
            )
            down_parts.append((p + "down", first, last, refs["down"]))
        for parts, shape, order in (
            (gate_up_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format="fp8_e4m3fn_block128x128_bf16",
                method=quantize_fp8_block,
                order=(2, 1, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            recipe.use(
                name, model.parameters[name].inputs[0], activation_policy="AllowA8"
            )


def _glm_hf_experts(model, recipe, prefix, placement, *, perf):
    """Interleave complete gate/up matrices by expert, with a separate down bank."""
    cfg = model.config
    h, i, e = (
        cfg[k] for k in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    matrices = {}
    for role in ("gate", "up", "down"):
        source = model.parameters[prefix + role].source
        if source.encoding() != FP8_BLOCK_FP32 or len(source.matrix_sources) != e:
            raise ValueError(f"{prefix}{role}: expected HF block FP8 expert matrices")
        matrices[role] = source.matrix_sources
    for roles, shape, order in (
        (("gate", "up"), (e, 2 * i, h), 0),
        (("down",), (e, h, i), 1),
    ):
        parts = []
        for j in range(e):
            for role in roles:
                parts.append((prefix + role, j * i * h, (j + 1) * i * h, matrices[role][j]))
        recipe.parent(
            parts,
            shape=shape,
            format="fp4_e2m1_g256_fp32" if perf else FP8_BLOCK_FP32,
            method=quantize_fp4_g256 if perf else import_encoded,
            order=(*placement, order),
        )
    recipe.assign(prefix + "*", activation_policy="AllowA8")


def _glm5next_recipe(model, recipe, *, perf):
    cfg = model.config
    if cfg["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("expected GLM5Next mathematics")
    recipe.provenance.update(
        mapping="glm5next",
        source_representation="hf_fp8",
        default_proposal_format=FP8,
        convolution_order="tap_then_qkv_channels",
    )
    if perf:
        recipe.provenance.update(
            quantize_fp4_g256="lp3.0",
            quantize_fp8_row="src_block_zero_clip",
        )
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1,))
    _glm_dflash2(model, recipe)
    layers = [
        (f"text/layers/{i}/", attention, mlp, (3, i))
        for i, (attention, mlp) in enumerate(
            zip(cfg["layer_types"], cfg["mlp_layer_types"])
        )
    ]
    if "mtp" in model.components:
        recipe.place("mtp/*", (2, 0))
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)
        layers.append(("mtp/layers/0/", "deepseek_sparse_attention", "sparse", (2, 1)))
    projections = []
    for prefix, attention, mlp, placement in layers:
        if attention == "deepseek_sparse_attention":
            p = prefix + "attention/"
            recipe.group((p + "latent", p + "query_a"))
            recipe.group((p + "index_key", p + "pool_gate", p + "index_weight"))
            recipe.separate((p + "query_b", p + "index_query"))
            projections.extend(p + r for r in ("latent", "query_a", "query_b", "output"))
        elif perf:
            recipe.assign(
                tuple(prefix + "kda/" + r for r in ("query", "key", "value", "output")),
                format=FP8,
                method=quantize_fp8_row,
                activation_policy="AllowA8",
            )
        if mlp == "sparse":
            _glm_hf_experts(model, recipe, prefix + "moe/experts/", placement, perf=perf)
        ffn = prefix + ("moe/shared/" if mlp == "sparse" else "mlp/")
        projections.extend(ffn + r for r in ("gate", "up", "down"))

    for name in projections:
        if model.parameters[name].source.encoding() != FP8_BLOCK_FP32:
            raise ValueError(f"{name}: expected HF block FP8 with FP32 multipliers")
    recipe.assign(
        projections,
        format=FP8 if perf else FP8_BLOCK_FP32,
        method=quantize_fp8_row if perf else import_encoded,
        activation_policy="AllowA8",
    )

    if perf and ("mtp" in model.components or "dflash2" in model.components):
        add_official_proposal(recipe)
        recipe.place("proposal/*", (2, 3))


def glm5next_fp8_orig(model, recipe, sources):
    """Preserve HF block FP8 codes, FP32 multipliers and unquantized weights."""
    _glm5next_recipe(model, recipe, perf=False)


def glm5next_f4f8_perf(model, recipe, sources):
    """Fit routed experts to E2M1 G256 and use FP8 rows for large projections."""
    _glm5next_recipe(model, recipe, perf=True)


def glm5next_fp4_local(model, recipe, sources):
    """Preserve native FP4-Local encodings and their calibrated activation contracts."""
    if model.config["architectures"] != ["Glm5NextForCausalLM"]:
        raise ValueError("glm5next_fp4_local requires GLM5Next mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="glm5next",
        source_representation="modelopt_native",
        convolution_order="tap_then_qkv_channels",
    )
    for name, parameter in model.parameters.items():
        format = parameter.source.encoding()
        if format is None:
            continue
        if format not in ("nvfp4_mul", "mxfp8", "fp8_e4m3fn_block128x128_fp32"):
            raise ValueError(f"{name}: expected a native FP4-Local source")
        policy = "AllowA8" if format == "mxfp8" else "A16Only"
        if format == "nvfp4_mul" and name.startswith("text/"):
            policy = "AllowA4"
        recipe.assign(
            name, format=format, method=import_encoded, activation_policy=policy
        )
    recipe.place("text/*", (0,))
    _glm_dflash2(model, recipe)
    for component, order in (("vision", 1), ("mtp", 2)):
        if component in model.components:
            recipe.place(component + "/*", (order, 0))

    for layer, kind in enumerate(cfg["layer_types"]):
        if kind != "deepseek_sparse_attention":
            continue
        p = f"text/layers/{layer}/attention/"
        recipe.group(tuple(p + role for role in ("latent", "query_a")))
        recipe.group(
            tuple(p + role for role in ("index_key", "pool_gate", "index_weight"))
        )
        recipe.separate((p + "query_b", p + "index_query"))
    if "mtp" in model.components:
        p = "mtp/layers/0/attention/"
        recipe.group(
            tuple(
                p + role for role in ("latent", "index_key", "query_a", "index_weight")
            )
        )
        recipe.separate(p + "pool_gate")
        for role in ("token_embedding", "output_head"):
            recipe.share("mtp/" + role, "text/" + role)

    h, intermediate, experts = (
        cfg[key] for key in ("hidden_size", "moe_intermediate_size", "n_routed_experts")
    )
    main_layers = [
        layer for layer, kind in enumerate(cfg["mlp_layer_types"]) if kind == "sparse"
    ]
    layers = [
        (f"text/layers/{layer}/moe/experts/", (3, layer), True) for layer in main_layers
    ]
    if "mtp" in model.components:
        layers.append(("mtp/layers/0/moe/experts/", (2, 1), False))
    controls = []
    for p, placement, calibrated in layers:
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(
                f"{p}: native expert bank must retain individual matrix sources"
            )
        gu, down, inputs = [], [], [[], []]
        for expert in range(experts):
            first, last = expert * intermediate * h, (expert + 1) * intermediate * h
            gate, up = matrices["gate"][expert], matrices["up"][expert]
            if gate.weight_scale() != up.weight_scale():
                raise ValueError(f"{p}{expert}: gate/up weight multipliers differ")
            for role in ("gate", "up"):
                gu.append((p + role, first, last, matrices[role][expert]))
            down.append((p + "down", first, last, matrices["down"][expert]))
            if calibrated:
                value = matrices["down"][expert]
                if any(source.activation_scale is None for source in (gate, up, value)):
                    raise ValueError(
                        f"{p}{expert}: missing native activation multiplier"
                    )
                if gate.activation_scale() != up.activation_scale():
                    raise ValueError(
                        f"{p}{expert}: gate/up activation multipliers differ"
                    )
                inputs[0].append(gate.activation_scale())
                inputs[1].append(value.activation_scale())
        if calibrated:
            controls.extend(inputs[0] + inputs[1])
        for parts, shape, order in (
            (gu, (experts, 2 * intermediate, h), 0),
            (down, (experts, h, intermediate), 1),
        ):
            native = parts[0][3].native_planes
            layout = (
                native.layout
                if native is not None
                else "batched_block_scale_k16_m128x4_v1"
            )
            recipe.parent(
                parts,
                shape=shape,
                format="nvfp4_mul",
                method=import_encoded,
                layout=layout,
                order=(*placement, order),
            )
    if main_layers:
        recipe.auxiliary_tensor(
            "expert_activation_multipliers",
            AuxiliaryValue("fp32", (len(main_layers), 2, experts), b"".join(controls)),
        )
        for ordinal, layer in enumerate(main_layers):
            for role in ("gate", "up", "down"):
                name = f"text/layers/{layer}/moe/experts/{role}"
                begin = (2 * ordinal + int(role == "down")) * experts
                recipe.use(
                    name,
                    model.parameters[name].inputs[0],
                    activation_policy="AllowA4",
                    auxiliaries={
                        "activation_input_multiplier": AuxiliaryReference(
                            "expert_activation_multipliers", begin, begin + experts
                        )
                    },
                )


def inkling2(model, recipe, sources):
    """Preserve native Inkling-2 BF16/NVFP4_MUL/MXFP8 representations and layouts."""
    if model.config["architectures"] != ["Inkling2ForCausalLM"]:
        raise ValueError("inkling2 requires Inkling2 mathematics")
    cfg = model.config
    recipe.provenance.update(
        mapping="inkling2_v1",
        moe_w13_order="deinterleaved_gate_then_up",
        vocab_padding="truncated_64_aligned_zero_padded",
        dspark_fold="offline_fp64_unembed_hidden_out",
    )
    recipe.place("text/*", (0,))
    if "vision" in model.components:
        recipe.place("vision/*", (1, 0))
    if "dspark" in model.components:
        for role in ("token_embedding", "embed_norm", "output_head"):
            recipe.share("dspark/" + role, "text/" + role)
        recipe.place("dspark/*", (2, 0))

    h = cfg["hidden_size"]
    intermediate = cfg["intermediate_size"]
    experts = cfg["n_routed_experts"]
    width = h * intermediate
    for layer in range(cfg["num_hidden_layers"]):
        p = f"text/layers/{layer}/moe/experts/"
        gate_param = model.parameters[p + "gate"]
        fmt = gate_param.direct_format
        matrices = {
            role: model.parameters[p + role].source.matrix_sources
            for role in ("gate", "up", "down")
        }
        if any(len(values) != experts for values in matrices.values()):
            raise ValueError(f"{p}: expert bank must retain individual matrix sources")
        gu_parts, down_parts = [], []
        for expert in range(experts):
            first, last = expert * width, (expert + 1) * width
            for role in ("gate", "up"):
                gu_parts.append((p + role, first, last, matrices[role][expert]))
            down_parts.append((p + "down", first, last, matrices["down"][expert]))
        if fmt == "nvfp4_mul":
            method, layout, policy = (
                import_encoded,
                "batched_block_scale_k16_m128x4_v1",
                "A16Only",
            )
        elif fmt == "mxfp8":
            method, layout, policy = import_encoded, "row_group_scale_v1", "AllowA8"
        elif fmt == "bf16":
            method, layout, policy = cast_direct, "contiguous_le_v1", "A16Only"
        else:
            raise ValueError(f"{p}: unsupported expert format {fmt!r}")
        for parts, shape, order in (
            (gu_parts, (experts, 2 * intermediate, h), 0),
            (down_parts, (experts, h, intermediate), 1),
        ):
            recipe.parent(
                parts,
                shape=shape,
                format=fmt,
                method=method,
                layout=layout,
                order=(3, layer, order),
            )
        for role in ("gate", "up", "down"):
            name = p + role
            for input_name in model.parameters[name].inputs:
                recipe.use(name, input_name, activation_policy=policy)


RECIPES = {
    "deepseek_v41_spark_exl3": deepseek_v41_spark_exl3,
    "deepseek_v41_f4f8": deepseek_v41_f4f8,
    "glm5next": glm5next,
    "glm5next_fp8_orig": glm5next_fp8_orig,
    "glm5next_f4f8_perf": glm5next_f4f8_perf,
    "glm5next_fp4_local": glm5next_fp4_local,
    "inkling2": inkling2,
    "qwen3_6_27b": qwen3_6_27b,
    "qwen3_6_27b_nvfp4": qwen3_6_27b_nvfp4,
    "qwen3_8_27b": qwen3_8_27b,
    "qwen3_8_27b_nvfp4": qwen3_8_27b_nvfp4,
    "qwen3_6_35b_a3b": qwen3_6_35b_a3b,
    "qwen3_8_flash_next": qwen3_8_flash_next,
    "qwen4_35b_a3b": qwen4_35b_a3b,
    "qwen4_35b_a3b_a16": qwen4_35b_a3b_a16,
    "qwen4_ngram_q8": qwen4_ngram_q8,
    "qwen4_ngram_bf16": qwen4_ngram_bf16,
}
