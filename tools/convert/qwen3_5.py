"""Qwen3.5 architecture adapter: mathematical config, source axes, and packing groups.

Dense/MoE text, Vision, MTP, DFlash, and DFlash2 share this explicit mapping.
Official checkpoint names and quantization assignments live in official_recipes.
"""

from __future__ import annotations

from math import isqrt
from pathlib import Path
from typing import Mapping

from .config import expect_value, positive_float, positive_integer, rope_parameters
from .dflash import add_draft, draft_config
from .minicpm_tts import add_minicpm_tts, discover_voices, tts_config
from .model import Model, Parameter
from .qwen_resources import load_qwen_resources
from .sources.logical import (
    LogicalSource,
    array_source,
    pad_cols_source,
    pad_rows_source,
    select_rows,
    transpose_source,
)
from .sources.safetensors import SafetensorsSource, tensor_source
from .sources.compressed_tensors import matrix_source

_TEXT_ARCHITECTURES = {
    "Qwen3_5ForCausalLM": False,
    "Qwen3_5ForConditionalGeneration": False,
    "Qwen3_5MoeForCausalLM": True,
    "Qwen3_5MoeForConditionalGeneration": True,
}
_QWEN3_5_MOE_PADDED_VOCAB = 248320


def _is_minicpmo(source: dict) -> bool:
    return source.get("architectures") == ["MiniCPMO"]


def text_config(source: dict, *, mtp: bool) -> dict:
    architectures = source.get("architectures")
    if not isinstance(architectures, list) or len(architectures) != 1:
        raise ValueError(f"unsupported Qwen text architecture {architectures!r}")
    if architectures[0] == "MiniCPMO":
        text_model_type = source.get("text_model_type")
        if text_model_type == "qwen3_5_moe_text":
            moe = True
        elif text_model_type == "qwen3_5_text":
            moe = False
        else:
            raise ValueError(
                f"unsupported MiniCPMO text_model_type {text_model_type!r}"
            )
    elif architectures[0] in _TEXT_ARCHITECTURES:
        moe = _TEXT_ARCHITECTURES[architectures[0]]
    else:
        raise ValueError(f"unsupported Qwen text architecture {architectures!r}")
    raw = source.get("text_config", source)
    expect_value(raw, "hidden_act", "silu", "text")
    expect_value(raw, "attention_bias", False, "text")
    expect_value(raw, "attn_output_gate", True, "text")
    result = {
        "architectures": ["Qwen3_5MoeForCausalLM" if moe else "Qwen3_5ForCausalLM"],
        "model_type": "qwen3_5_moe_text" if moe else "qwen3_5_text",
    }
    for key in (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
    ):
        result[key] = positive_integer(raw.get(key), "text." + key)
    if (
        architectures[0] == "MiniCPMO"
        and moe
        and result["vocab_size"] < _QWEN3_5_MOE_PADDED_VOCAB
    ):
        result["vocab_size"] = _QWEN3_5_MOE_PADDED_VOCAB
    tied = raw.get("tie_word_embeddings", source.get("tie_word_embeddings", False))
    if type(tied) is not bool:
        raise ValueError("text.tie_word_embeddings must be boolean")
    result["tie_word_embeddings"] = tied
    result["rms_norm_eps"] = positive_float(
        raw.get("rms_norm_eps", 1e-6), "text.rms_norm_eps"
    )
    layers = raw.get("layer_types")
    if layers is None:
        interval = positive_integer(
            raw.get("full_attention_interval", 4), "full_attention_interval"
        )
        layers = [
            "full_attention" if (i + 1) % interval == 0 else "linear_attention"
            for i in range(result["num_hidden_layers"])
        ]
    if (
        not isinstance(layers, list)
        or len(layers) != result["num_hidden_layers"]
        or any(k not in ("full_attention", "linear_attention") for k in layers)
    ):
        raise ValueError("text.layer_types must describe every block")
    result["layer_types"] = list(layers)
    if "full_attention" in layers or mtp:
        for key in ("num_attention_heads", "num_key_value_heads", "head_dim"):
            result[key] = positive_integer(raw.get(key), "text." + key)
        if result["num_attention_heads"] % result["num_key_value_heads"]:
            raise ValueError("text attention heads must be divisible by KV heads")
        rope = rope_parameters(raw, "text")
        expect_value(rope, "mrope_interleaved", True, "text.rope_parameters")
        factor = positive_float(
            rope.get("partial_rotary_factor", raw.get("partial_rotary_factor", 0.25)),
            "partial_rotary_factor",
        )
        theta = positive_float(
            rope.get("rope_theta", raw.get("rope_theta", 10_000_000)), "rope_theta"
        )
        sections = rope.get("mrope_section")
        if (
            not isinstance(sections, list)
            or len(sections) != 3
            or any(type(v) is not int or v < 0 for v in sections)
        ):
            raise ValueError("mrope_section must contain three nonnegative integers")
        rotary = int(result["head_dim"] * factor)
        if factor > 1 or rotary <= 0 or rotary % 2 or sum(sections) != rotary // 2:
            raise ValueError("MRoPE sections and rotary width disagree")
        axes = [
            (
                1
                if r % 3 == 1 and r < 3 * sections[1]
                else 2 if r % 3 == 2 and r < 3 * sections[2] else 0
            )
            for r in range(rotary // 2)
        ]
        if [axes.count(i) for i in range(3)] != sections:
            raise ValueError("MRoPE sections exceed the interleaved axis ranges")
        result["rope_parameters"] = {
            "rope_theta": theta,
            "partial_rotary_factor": factor,
            "mrope_section": list(sections),
        }
    if "linear_attention" in layers:
        expect_value(raw, "mamba_ssm_dtype", "float32", "text")
        for key in (
            "linear_num_key_heads",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "linear_value_head_dim",
            "linear_conv_kernel_dim",
        ):
            result[key] = positive_integer(raw.get(key), "text." + key)
        if result["linear_num_value_heads"] % result["linear_num_key_heads"]:
            raise ValueError("linear value heads must be divisible by key heads")
    fields = (
        (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
        if moe
        else ("intermediate_size",)
    )
    for key in fields:
        result[key] = positive_integer(raw.get(key), "text." + key)
    if moe and result["num_experts_per_tok"] > result["num_experts"]:
        raise ValueError("selected experts exceed expert count")
    if mtp:
        expect_value(raw, "mtp_num_hidden_layers", 1, "text")
        expect_value(raw, "mtp_use_dedicated_embeddings", False, "text")
    return result


def vision_config(source: dict, text: dict) -> dict:
    raw = source.get("vision_config")
    if not isinstance(raw, dict):
        raise ValueError("Vision requires vision_config")
    if raw.get("model_type") == "minicpmv4_7_vision":
        expect_value(raw, "num_channels", 3, "vision")
        expect_value(raw, "hidden_act", "gelu_pytorch_tanh", "vision")
        expect_value(source, "downsample_mode", "16x", "vision")
        h = positive_integer(raw.get("hidden_size"), "vision.hidden_size")
        heads = positive_integer(
            raw.get("num_attention_heads"), "vision.num_attention_heads"
        )
        ps = positive_integer(raw.get("patch_size"), "vision.patch_size")
        image_size = positive_integer(raw.get("image_size"), "vision.image_size")
        depth = positive_integer(
            raw.get("num_hidden_layers"), "vision.num_hidden_layers"
        )
        intermediate = positive_integer(
            raw.get("intermediate_size"), "vision.intermediate_size"
        )
        win = raw.get("window_kernel_size", [2, 2])
        if (
            not isinstance(win, list)
            or len(win) != 2
            or win[0] != win[1]
            or type(win[0]) is not int
            or win[0] <= 0
        ):
            raise ValueError("vision.window_kernel_size must be a square positive pair")
        win_k = win[0]
        insert_layer_id = raw.get("insert_layer_id", source.get("insert_layer_id"))
        if type(insert_layer_id) is not int or not 0 <= insert_layer_id < depth:
            raise ValueError("vision.insert_layer_id must be within encoder depth")
        if image_size % ps != 0 or h % heads != 0:
            raise ValueError("MiniCPM Vision head or position grid geometry is invalid")
        side = image_size // ps
        positions = side * side
        win_inter = positive_integer(
            raw.get("window_intermediate_size", intermediate * win_k * win_k),
            "vision.window_intermediate_size",
        )
        raw_patch_width = 3 * ps * ps
        padded_patch_width = ((raw_patch_width + 63) // 64) * 64
        slice_cfg = source.get("slice_config") or {}
        scale_resolution = positive_integer(
            slice_cfg.get("scale_resolution", source.get("image_size", 448)),
            "slice_config.scale_resolution",
        )
        max_slice_nums = positive_integer(
            slice_cfg.get("max_slice_nums", 9), "slice_config.max_slice_nums"
        )
        use_image_id = source.get("use_image_id", True)
        if type(use_image_id) is not bool:
            raise ValueError("use_image_id must be boolean")
        return {
            "model_type": "minicpmv4_7_vision",
            "depth": depth,
            "hidden_size": h,
            "intermediate_size": intermediate,
            "num_heads": heads,
            "patch_size": ps,
            "num_position_embeddings": positions,
            "insert_layer_id": insert_layer_id,
            "window_kernel_size": win_k,
            "window_intermediate_size": win_inter,
            "spatial_merge_size": 2,
            "padded_patch_width": padded_patch_width,
            "scale_resolution": scale_resolution,
            "max_slice_nums": max_slice_nums,
            "use_image_id": use_image_id,
        }
    expect_value(raw, "in_channels", 3, "vision")
    expect_value(raw, "hidden_act", "gelu_pytorch_tanh", "vision")
    expect_value(raw, "deepstack_visual_indexes", [], "vision")
    expect_value(raw, "out_hidden_size", text["hidden_size"], "vision")
    result = {
        "model_type": (
            "qwen3_5_moe_vision" if "num_experts" in text else "qwen3_5_vision"
        )
    }
    for key in (
        "depth",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "patch_size",
        "temporal_patch_size",
        "spatial_merge_size",
        "num_position_embeddings",
    ):
        result[key] = positive_integer(raw.get(key), "vision." + key)
    h, heads = result["hidden_size"], result["num_heads"]
    positions = result["num_position_embeddings"]
    if h % heads or (h // heads) % 4 or isqrt(positions) ** 2 != positions:
        raise ValueError("Vision head or square position geometry is invalid")
    return result


def audio_config(source: dict, text: dict) -> dict:
    raw = source.get("audio_config")
    if not isinstance(raw, dict):
        raise ValueError("audio component requires audio_config")
    d_model = positive_integer(raw.get("d_model"), "audio.d_model")
    heads = positive_integer(
        raw.get("encoder_attention_heads"), "audio.encoder_attention_heads"
    )
    if d_model % heads != 0:
        raise ValueError("audio.d_model must be divisible by encoder_attention_heads")
    chunk_len = float(source.get("audio_chunk_length", 1.0))
    return {
        "model_type": "whisper_audio",
        "num_mel_bins": positive_integer(raw.get("num_mel_bins", 80), "audio.num_mel_bins"),
        "d_model": d_model,
        "encoder_layers": positive_integer(raw.get("encoder_layers"), "audio.encoder_layers"),
        "encoder_attention_heads": heads,
        "encoder_ffn_dim": positive_integer(raw.get("encoder_ffn_dim"), "audio.encoder_ffn_dim"),
        "max_source_positions": positive_integer(
            raw.get("max_source_positions", 1500), "audio.max_source_positions"
        ),
        "output_hidden_size": text["hidden_size"],
        "audio_pool_step": positive_integer(
            source.get("audio_pool_step", 5), "audio.audio_pool_step"
        ),
        "audio_chunk_length": chunk_len,
        "chunk_frames": int(round(chunk_len * 50.0)) if chunk_len > 0.0 else 0,
        "stream_input": bool(source.get("stream_input", True)),
        "layer_norm_eps": float(raw.get("layer_norm_eps", 1e-5)),
    }


def _has_model_config(source: SafetensorsSource) -> bool:
    return bool(
        source.config.keys()
        - {
            "quantization_config",
            "_name_or_path",
            "transformers_version",
            "torch_dtype",
            "dtype",
        }
    )


def _check_source_fields(name, actual, expected, fields):
    for field in sorted(fields):
        if actual.get(field) != expected.get(field):
            raise ValueError(
                f"{name}: additional source {field} differs; provide an explicit logical source"
            )


class _Builder:
    def __init__(self, model: Model):
        self.model = model

    def validate_source(self, selected, original, name):
        if selected is original or not _has_model_config(selected):
            return
        component = name.split("/", 1)[0]
        target = self.model.config
        if component in ("text", "mtp"):
            actual = text_config(selected.config, mtp=component == "mtp")
            expected = target
            fields = {"hidden_size"}
            if name.endswith(("token_embedding", "output_head")):
                fields.add("vocab_size")
            if name == "text/output_head":
                fields.add("tie_word_embeddings")
            if "/attention/" in name:
                fields.update(
                    ("num_attention_heads", "num_key_value_heads", "head_dim")
                )
            if "/gdn/" in name:
                fields.update(
                    (
                        "linear_num_key_heads",
                        "linear_key_head_dim",
                        "linear_num_value_heads",
                        "linear_value_head_dim",
                    )
                )
                if name.endswith("/convolution"):
                    fields.add("linear_conv_kernel_dim")
            if "/mlp/" in name:
                fields.add("intermediate_size")
            if "/moe/experts/" in name:
                fields.update(("num_experts", "moe_intermediate_size"))
            if "/moe/shared/" in name:
                fields.add("shared_expert_intermediate_size")
            if name.endswith("/moe/router"):
                fields.add("num_experts")
        elif component == "vision":
            actual = vision_config(selected.config, target)
            expected = self.model.components[component]["config"]
            fields = {"hidden_size", "model_type"}
            if "/attention/" in name:
                fields.add("num_heads")
            if "/mlp/" in name:
                fields.add("intermediate_size")
            if name == "vision/patch_embedding":
                fields.add("patch_size")
                if expected["model_type"] != "minicpmv4_7_vision":
                    fields.add("temporal_patch_size")
                else:
                    fields.add("padded_patch_width")
            if name.startswith("vision/merger/fc"):
                fields.add("spatial_merge_size")
            if name.startswith("vision/vit_merger/"):
                fields.update(("window_kernel_size", "window_intermediate_size"))
            if "position_embedding" in name:
                fields.add("num_position_embeddings")
        else:
            actual = draft_config(selected.config, target, component)
            expected = self.model.components[component]["config"]
            fields = set()
            if "/attention/" in name:
                fields.update(
                    ("num_attention_heads", "num_key_value_heads", "head_dim")
                )
            if "/mlp/" in name:
                fields.add("intermediate_size")
            draft_fields = set()
            if name.endswith("/feature_projection"):
                draft_fields.add("target_layer_ids")
            if "conv/" in name:
                draft_fields.add("conv_kernel_size")
                if name.endswith("/kernel_projection"):
                    draft_fields.add("conv_group_size")
            if "/candidate_selector/" in name:
                draft_fields.add("selector_rank")
            _check_source_fields(
                name, actual["dflash_config"], expected["dflash_config"], draft_fields
            )
        if "/layers/" in name:
            index = int(name.split("/layers/", 1)[1].split("/", 1)[0])
            if component == "vision":
                compatible = index < actual["depth"]
            elif component == "mtp":
                compatible = index == 0
            else:
                compatible = index < len(actual["layer_types"]) and (
                    actual["layer_types"][index] == expected["layer_types"][index]
                )
            if not compatible:
                raise ValueError(
                    f"{name}: additional source layer topology differs; provide an explicit logical source"
                )
        _check_source_fields(name, actual, expected, fields)

    def add(
        self,
        name,
        store,
        source_name,
        shape,
        *,
        inputs=(),
        direct="bf16",
        source_shape=None,
        offset=0,
        rows=None,
        transpose=None,
        pad_rows=None,
        pad_cols=None,
    ):
        shape = tuple(shape)
        original = shape if source_shape is None else tuple(source_shape)

        def factory(selected, format=None):
            self.validate_source(selected, store, name)
            selected_name = source_name
            if name.startswith("text/") and _has_model_config(selected):
                if _is_minicpmo(selected.config):
                    if not selected_name.startswith("llm."):
                        if selected_name.startswith("model.language_model."):
                            selected_name = "llm.model." + selected_name[len("model.language_model.") :]
                        elif selected_name.startswith("model."):
                            selected_name = "llm." + selected_name
                        elif selected_name == "lm_head.weight":
                            selected_name = "llm.lm_head.weight"
                elif _is_minicpmo(store.config):
                    if selected_name.startswith("llm.model."):
                        tail = selected_name[len("llm.model.") :]
                        selected_name = (
                            "model.language_model." + tail
                            if "text_config" in selected.config
                            else "model." + tail
                        )
                    elif selected_name == "llm.lm_head.weight":
                        selected_name = "lm_head.weight"
                elif "text_config" not in selected.config:
                    selected_name = selected_name.replace(
                        "model.language_model.", "model.", 1
                    )
                elif "text_config" not in store.config and selected_name.startswith(
                    "model."
                ):
                    selected_name = selected_name.replace(
                        "model.", "model.language_model.", 1
                    )
            if transpose is not None:
                if format is not None:
                    raise ValueError(f"{name}: transpose source requires value access")
                ref = tensor_source(selected, selected_name, original)
                return transpose_source(ref, transpose, shape)
            if pad_rows is not None or pad_cols is not None:
                if format is not None:
                    raise ValueError(f"{name}: padded source requires value access")
                flat_rows = original[0]
                flat_cols = 1
                for dim in original[1:]:
                    flat_cols *= dim
                ref = tensor_source(
                    selected,
                    selected_name,
                    (flat_rows, flat_cols),
                    offset=offset,
                    source_shape=original,
                )
                if rows is not None:
                    ref = select_rows(ref, rows)
                if pad_rows is not None:
                    ref = pad_rows_source(ref, pad_rows)
                if pad_cols is not None:
                    ref = pad_cols_source(ref, pad_cols)
                return ref
            if len(original) == 2 and offset == 0:
                ref = matrix_source(selected, selected_name, original, format)
                return select_rows(ref, rows) if rows is not None else ref
            if format is not None:
                raise ValueError(f"{name}: provide an explicit encoded source mapping")
            return tensor_source(
                selected, selected_name, shape, offset=offset, source_shape=original
            )

        self.model.add(
            Parameter(
                name,
                shape,
                factory(store),
                factory,
                tuple(inputs),
                direct,
                residency=name.split("/", 1)[0],
            )
        )

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))

    def attention(self, prefix, source_prefix, store, config):
        h, d = config["hidden_size"], config["head_dim"]
        q, k = config["num_attention_heads"] * d, config["num_key_value_heads"] * d
        for role, gate in (("query", False), ("gate", True)):
            ranges = tuple(
                (head * 2 * d + int(gate) * d, head * 2 * d + (int(gate) + 1) * d)
                for head in range(config["num_attention_heads"])
            )
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn.q_proj.weight",
                (q, h),
                source_shape=(2 * q, h),
                rows=ranges,
                inputs=(prefix + "mixer_input",),
            )
        for role, source in (("key", "k_proj"), ("value", "v_proj")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (k, h),
                inputs=(prefix + "mixer_input",),
            )
        for role, source in (("query_norm", "q_norm"), ("key_norm", "k_norm")):
            self.add(
                prefix + "attention/" + role,
                store,
                source_prefix + "self_attn." + source + ".weight",
                (d,),
            )
        self.add(
            prefix + "attention/output",
            store,
            source_prefix + "self_attn.o_proj.weight",
            (h, q),
            inputs=(prefix + "attention/gated_output",),
        )
        roles = [
            prefix + "attention/" + role for role in ("query", "key", "gate", "value")
        ]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])

    def gdn(self, prefix, source_prefix, store, config):
        h = config["hidden_size"]
        kg = config["linear_num_key_heads"] * config["linear_key_head_dim"]
        vg = config["linear_num_value_heads"] * config["linear_value_head_dim"]
        nv, dv, taps = (
            config["linear_num_value_heads"],
            config["linear_value_head_dim"],
            config["linear_conv_kernel_dim"],
        )
        channels = 2 * kg + vg
        source_prefix += "linear_attn."
        for role, field in (("a_log", "A_log"), ("dt_bias", "dt_bias")):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + field,
                (nv,),
                direct="fp32",
            )
        self.add(
            prefix + "gdn/convolution",
            store,
            source_prefix + "conv1d.weight",
            (taps, channels),
            source_shape=(channels, 1, taps),
            transpose=(2, 0, 1),
        )
        for role, field in (
            ("a_projection", "in_proj_a"),
            ("b_projection", "in_proj_b"),
        ):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + field + ".weight",
                (nv, h),
                inputs=(prefix + "mixer_input",),
            )
        for role, start, count in (
            ("query", 0, kg),
            ("key", kg, kg),
            ("value", 2 * kg, vg),
        ):
            self.add(
                prefix + "gdn/" + role,
                store,
                source_prefix + "in_proj_qkv.weight",
                (count, h),
                source_shape=(channels, h),
                rows=((start, start + count),),
                inputs=(prefix + "mixer_input",),
            )
        self.add(
            prefix + "gdn/z",
            store,
            source_prefix + "in_proj_z.weight",
            (vg, h),
            inputs=(prefix + "mixer_input",),
        )
        self.add(prefix + "gdn/norm", store, source_prefix + "norm.weight", (dv,))
        self.add(
            prefix + "gdn/output",
            store,
            source_prefix + "out_proj.weight",
            (h, vg),
            inputs=(prefix + "gdn/gated_output",),
        )
        roles = [prefix + "gdn/" + role for role in ("query", "key", "value", "z")]
        self.group(*roles)
        self.group(*roles[:2])
        self.group(*roles[2:])
        self.group(prefix + "gdn/a_projection", prefix + "gdn/b_projection")

    def dense(self, prefix, source_prefix, store, h, intermediate):
        stem_input = prefix + "ffn_input"
        for role in ("gate", "up"):
            self.add(
                prefix + "mlp/" + role,
                store,
                source_prefix + "mlp." + role + "_proj.weight",
                (intermediate, h),
                inputs=(stem_input,),
            )
        self.add(
            prefix + "mlp/down",
            store,
            source_prefix + "mlp.down_proj.weight",
            (h, intermediate),
            inputs=(prefix + "mlp/product",),
        )
        self.group(prefix + "mlp/gate", prefix + "mlp/up")

    def moe(self, prefix, source_prefix, store, config):
        h, e = config["hidden_size"], config["num_experts"]
        ir, shared = (
            config["moe_intermediate_size"],
            config["shared_expert_intermediate_size"],
        )
        sp, p = source_prefix + "mlp.", prefix + "moe/"
        self.add(
            p + "router",
            store,
            sp + "gate.weight",
            (e, h),
            inputs=(prefix + "ffn_input",),
        )
        self.add(
            p + "shared_score",
            store,
            sp + "shared_expert_gate.weight",
            (1, h),
            inputs=(prefix + "ffn_input",),
        )
        self.group(p + "router", p + "shared_score")
        gate_up, downs = [], []
        for expert in range(e):
            ep = p + f"experts/{expert}/"
            for role, half in (("gate", 0), ("up", 1)):
                self.add(
                    ep + role,
                    store,
                    sp + "experts.gate_up_proj",
                    (ir, h),
                    source_shape=(e, 2 * ir, h),
                    offset=(expert * 2 + half) * ir * h,
                    inputs=(prefix + "ffn_input",),
                )
                gate_up.append(ep + role)
            self.add(
                ep + "down",
                store,
                sp + "experts.down_proj",
                (h, ir),
                source_shape=(e, h, ir),
                offset=expert * h * ir,
                inputs=(ep + "product",),
            )
            downs.append(ep + "down")
        self.group(*gate_up)
        self.group(*downs)
        for role in ("gate", "up"):
            self.add(
                p + "shared/" + role,
                store,
                sp + "shared_expert." + role + "_proj.weight",
                (shared, h),
                inputs=(prefix + "ffn_input",),
            )
        self.add(
            p + "shared/down",
            store,
            sp + "shared_expert.down_proj.weight",
            (h, shared),
            inputs=(p + "shared/product",),
        )
        self.group(p + "shared/gate", p + "shared/up")

    def block(self, prefix, source_prefix, store, config, mixer):
        h = config["hidden_size"]
        self.add(
            prefix + "input_norm", store, source_prefix + "input_layernorm.weight", (h,)
        )
        if mixer == "full_attention":
            self.attention(prefix, source_prefix, store, config)
        else:
            self.gdn(prefix, source_prefix, store, config)
        self.add(
            prefix + "post_attention_norm",
            store,
            source_prefix + "post_attention_layernorm.weight",
            (h,),
        )
        if "num_experts" in config:
            self.moe(prefix, source_prefix, store, config)
        else:
            self.dense(prefix, source_prefix, store, h, config["intermediate_size"])

    def vision(self, store, config, output_width):
        h, intermediate = config["hidden_size"], config["intermediate_size"]
        ps, pt = config["patch_size"], config["temporal_patch_size"]
        self.add(
            "vision/patch_embedding",
            store,
            "model.visual.patch_embed.proj.weight",
            (h, 3 * pt * ps * ps),
            source_shape=(h, 3, pt, ps, ps),
            inputs=("vision/patch_input",),
        )
        self.add(
            "vision/patch_embedding_bias",
            store,
            "model.visual.patch_embed.proj.bias",
            (h,),
        )
        self.add(
            "vision/position_embedding",
            store,
            "model.visual.pos_embed.weight",
            (config["num_position_embeddings"], h),
        )
        for i in range(config["depth"]):
            p, sp = f"vision/layers/{i}/", f"model.visual.blocks.{i}."
            for role in ("norm1", "norm2"):
                for kind in ("weight", "bias"):
                    self.add(p + role + "_" + kind, store, sp + role + "." + kind, (h,))
            for number, role in enumerate(("query", "key", "value")):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "attn.qkv.weight",
                    (h, h),
                    source_shape=(3 * h, h),
                    rows=((number * h, (number + 1) * h),),
                    inputs=(p + "attention_input",),
                )
                self.add(
                    p + "attention/" + role + "_bias",
                    store,
                    sp + "attn.qkv.bias",
                    (h,),
                    source_shape=(3 * h,),
                    offset=number * h,
                )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(
                *(p + "attention/" + r + "_bias" for r in ("query", "key", "value"))
            )
            for role, field, dims, inputs in (
                (
                    "attention/output",
                    "attn.proj.weight",
                    (h, h),
                    (p + "attention_output",),
                ),
                ("attention/output_bias", "attn.proj.bias", (h,), ()),
                (
                    "mlp/fc1",
                    "mlp.linear_fc1.weight",
                    (intermediate, h),
                    (p + "mlp_input",),
                ),
                ("mlp/fc1_bias", "mlp.linear_fc1.bias", (intermediate,), ()),
                (
                    "mlp/fc2",
                    "mlp.linear_fc2.weight",
                    (h, intermediate),
                    (p + "mlp_activation",),
                ),
                ("mlp/fc2_bias", "mlp.linear_fc2.bias", (h,), ()),
            ):
                self.add(p + role, store, sp + field, dims, inputs=inputs)
        merger = config["spatial_merge_size"] ** 2 * h
        for role, field, dims, inputs in (
            ("norm_weight", "norm.weight", (h,), ()),
            ("norm_bias", "norm.bias", (h,), ()),
            ("fc1", "linear_fc1.weight", (merger, merger), ("vision/merger/input",)),
            ("fc1_bias", "linear_fc1.bias", (merger,), ()),
            (
                "fc2",
                "linear_fc2.weight",
                (output_width, merger),
                ("vision/merger/activation",),
            ),
            ("fc2_bias", "linear_fc2.bias", (output_width,), ()),
        ):
            self.add(
                "vision/merger/" + role,
                store,
                "model.visual.merger." + field,
                dims,
                inputs=inputs,
            )

    def minicpm_vision(self, store, config, output_width):
        h, intermediate = config["hidden_size"], config["intermediate_size"]
        ps = config["patch_size"]
        padded_k = config["padded_patch_width"]
        self.add(
            "vision/patch_embedding",
            store,
            "vpm.embeddings.patch_embedding.weight",
            (h, padded_k),
            source_shape=(h, 3, ps, ps),
            pad_cols=padded_k,
            inputs=("vision/patch_input",),
        )
        self.add(
            "vision/patch_embedding_bias",
            store,
            "vpm.embeddings.patch_embedding.bias",
            (h,),
        )
        self.add(
            "vision/position_embedding",
            store,
            "vpm.embeddings.position_embedding.weight",
            (config["num_position_embeddings"], h),
        )
        for i in range(config["depth"]):
            p, sp = f"vision/layers/{i}/", f"vpm.encoder.layers.{i}."
            for role, src in (("norm1", "layer_norm1"), ("norm2", "layer_norm2")):
                for kind in ("weight", "bias"):
                    self.add(p + role + "_" + kind, store, sp + src + "." + kind, (h,))
            for role, proj in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "self_attn." + proj + ".weight",
                    (h, h),
                    inputs=(p + "attention_input",),
                )
                self.add(
                    p + "attention/" + role + "_bias",
                    store,
                    sp + "self_attn." + proj + ".bias",
                    (h,),
                )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(
                *(p + "attention/" + r + "_bias" for r in ("query", "key", "value"))
            )
            for role, field, dims, inputs in (
                (
                    "attention/output",
                    "self_attn.out_proj.weight",
                    (h, h),
                    (p + "attention_output",),
                ),
                ("attention/output_bias", "self_attn.out_proj.bias", (h,), ()),
                ("mlp/fc1", "mlp.fc1.weight", (intermediate, h), (p + "mlp_input",)),
                ("mlp/fc1_bias", "mlp.fc1.bias", (intermediate,), ()),
                (
                    "mlp/fc2",
                    "mlp.fc2.weight",
                    (h, intermediate),
                    (p + "mlp_activation",),
                ),
                ("mlp/fc2_bias", "mlp.fc2.bias", (h,), ()),
            ):
                self.add(p + role, store, sp + field, dims, inputs=inputs)

        vp, vsp = "vision/vit_merger/", "vpm.vit_merger."
        win_hidden = config["window_kernel_size"] ** 2 * h
        win_inter = config["window_intermediate_size"]
        for kind in ("weight", "bias"):
            self.add(vp + "norm1_" + kind, store, vsp + "layer_norm1." + kind, (h,))
        for role, proj in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
            self.add(
                vp + "attention/" + role,
                store,
                vsp + "self_attn." + proj + ".weight",
                (h, h),
                inputs=(vp + "attention_input",),
            )
            self.add(
                vp + "attention/" + role + "_bias",
                store,
                vsp + "self_attn." + proj + ".bias",
                (h,),
            )
        self.group(*(vp + "attention/" + r for r in ("query", "key", "value")))
        self.group(*(vp + "attention/" + r + "_bias" for r in ("query", "key", "value")))
        for role, field, dims, inputs in (
            (
                "attention/output",
                "self_attn.out_proj.weight",
                (h, h),
                (vp + "attention_output",),
            ),
            ("attention/output_bias", "self_attn.out_proj.bias", (h,), ()),
            ("pre_norm_weight", "pre_norm.weight", (win_hidden,), ()),
            ("pre_norm_bias", "pre_norm.bias", (win_hidden,), ()),
            ("fc1", "linear_1.weight", (win_inter, win_hidden), (vp + "mlp_input",)),
            ("fc1_bias", "linear_1.bias", (win_inter,), ()),
            ("fc2", "linear_2.weight", (h, win_inter), (vp + "mlp_activation",)),
            ("fc2_bias", "linear_2.bias", (h,), ()),
        ):
            self.add(vp + role, store, vsp + field, dims, inputs=inputs)

        for kind in ("weight", "bias"):
            self.add(
                "vision/post_layernorm_" + kind,
                store,
                "vpm.post_layernorm." + kind,
                (h,),
            )

        merger = config["spatial_merge_size"] ** 2 * h
        for role, field, dims, inputs in (
            ("norm_weight", "pre_norm.weight", (merger,), ()),
            ("norm_bias", "pre_norm.bias", (merger,), ()),
            ("fc1", "linear_1.weight", (merger, merger), ("vision/merger/input",)),
            ("fc1_bias", "linear_1.bias", (merger,), ()),
            (
                "fc2",
                "linear_2.weight",
                (output_width, merger),
                ("vision/merger/activation",),
            ),
            ("fc2_bias", "linear_2.bias", (output_width,), ()),
        ):
            self.add(
                "vision/merger/" + role,
                store,
                "resampler.mlp.0." + field,
                dims,
                inputs=inputs,
            )

    def whisper_audio(self, store, config, output_width):
        import torch

        m = config["num_mel_bins"]
        h = config["d_model"]
        ffn = config["encoder_ffn_dim"]
        pos = config["max_source_positions"]
        self.add("audio/conv1/weight", store, "apm.conv1.weight", (h, m, 3))
        self.add("audio/conv1/bias", store, "apm.conv1.bias", (h,))
        self.add("audio/conv2/weight", store, "apm.conv2.weight", (h, h, 3))
        self.add("audio/conv2/bias", store, "apm.conv2.bias", (h,))
        self.add("audio/position_embedding", store, "apm.embed_positions.weight", (pos, h))

        zero_k_bias = array_source(torch.zeros((h,), dtype=torch.bfloat16), "audio/zero_key_bias")
        for i in range(config["encoder_layers"]):
            p, sp = f"audio/layers/{i}/", f"apm.layers.{i}."
            for role, field in (
                ("self_attn_norm_weight", "self_attn_layer_norm.weight"),
                ("self_attn_norm_bias", "self_attn_layer_norm.bias"),
                ("final_norm_weight", "final_layer_norm.weight"),
                ("final_norm_bias", "final_layer_norm.bias"),
            ):
                self.add(p + role, store, sp + field, (h,))
            for role, proj in (("query", "q_proj"), ("key", "k_proj"), ("value", "v_proj")):
                self.add(
                    p + "attention/" + role,
                    store,
                    sp + "self_attn." + proj + ".weight",
                    (h, h),
                    inputs=(p + "attention_input",),
                )
                if role == "key":
                    self.model.add(
                        Parameter(
                            p + "attention/key_bias",
                            (h,),
                            zero_k_bias,
                            direct_format="bf16",
                            residency="audio",
                        )
                    )
                else:
                    self.add(
                        p + "attention/" + role + "_bias",
                        store,
                        sp + "self_attn." + proj + ".bias",
                        (h,),
                    )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(*(p + "attention/" + r + "_bias" for r in ("query", "key", "value")))
            for role, field, dims, inputs in (
                (
                    "attention/output",
                    "self_attn.out_proj.weight",
                    (h, h),
                    (p + "attention_output",),
                ),
                ("attention/output_bias", "self_attn.out_proj.bias", (h,), ()),
                ("mlp/fc1", "fc1.weight", (ffn, h), (p + "mlp_input",)),
                ("mlp/fc1_bias", "fc1.bias", (ffn,), ()),
                ("mlp/fc2", "fc2.weight", (h, ffn), (p + "mlp_activation",)),
                ("mlp/fc2_bias", "fc2.bias", (h,), ()),
            ):
                self.add(p + role, store, sp + field, dims, inputs=inputs)

        for kind in ("weight", "bias"):
            self.add("audio/post_norm_" + kind, store, "apm.layer_norm." + kind, (h,))
        for role, field, dims, inputs in (
            ("linear1", "linear1.weight", (output_width, h), ("audio/projector/input",)),
            ("linear1_bias", "linear1.bias", (output_width,), ()),
            ("linear2", "linear2.weight", (output_width, output_width), ("audio/projector/activation",)),
            ("linear2_bias", "linear2.bias", (output_width,), ()),
        ):
            self.add(
                "audio/projector/" + role,
                store,
                "audio_projection_layer." + field,
                dims,
                inputs=inputs,
            )


def build_model(
    base: SafetensorsSource,
    *,
    components: tuple[str, ...] = ("text",),
    companions: Mapping[str, SafetensorsSource] | None = None,
    resource_overrides: Mapping[str, str | Path] | None = None,
    voice_overrides: Mapping[str, str | Path] | None = None,
) -> Model:
    selected = set(components)
    if "text" not in selected or selected - {
        "text",
        "vision",
        "audio",
        "tts",
        "mtp",
        "dflash",
        "dflash2",
    }:
        raise ValueError("select text and supported optional components")
    companions = {} if companions is None else companions
    minicpm = _is_minicpmo(base.config)
    raw_text = base.config.get("text_config", base.config)
    raw_vocab = positive_integer(raw_text.get("vocab_size"), "text.vocab_size")
    config = text_config(base.config, mtp="mtp" in selected)
    records = {"text": {"config": config}}
    if "vision" in selected:
        records["vision"] = {
            "config": vision_config(base.config, config),
            "target": "text",
        }
    if "audio" in selected:
        records["audio"] = {
            "config": audio_config(base.config, config),
            "target": "text",
        }
    voice_paths: dict[str, Path] = {}
    if "tts" in selected:
        voice_paths = discover_voices(
            base.root,
            {k: Path(v) for k, v in voice_overrides.items()} if voice_overrides else None,
        )
        records["tts"] = {
            "config": tts_config(base.config, config, list(voice_paths.keys())),
            "target": "text",
        }
    if "mtp" in selected:
        architecture = "Qwen3_5MoeMTP" if "num_experts" in config else "Qwen3_5MTP"
        records["mtp"] = {"config": {"architectures": [architecture]}, "target": "text"}
    for backend in ("dflash", "dflash2"):
        if backend in selected:
            if backend not in companions:
                raise ValueError(f"selected {backend} requires its source")
            records[backend] = {
                "config": draft_config(companions[backend].config, config, backend),
                "target": "text",
            }
    refs, resources, count, special = load_qwen_resources(
        base.root,
        vocab_size=raw_vocab,
        vision_config=records["vision"]["config"] if "vision" in selected else None,
        overrides=resource_overrides,
    )
    for component, resource_refs in refs.items():
        records[component]["resources"] = resource_refs
    model = Model(
        records, resources=resources, token_count=count, special_token_ids=special
    )
    builder = _Builder(model)
    h, r = config["hidden_size"], config["vocab_size"]
    if minicpm:
        text_prefix = "llm.model."
        head_source = (
            "llm.model.embed_tokens.weight"
            if config["tie_word_embeddings"]
            else "llm.lm_head.weight"
        )
    else:
        text_prefix = (
            "model.language_model." if "text_config" in base.config else "model."
        )
        head_source = (
            text_prefix + "embed_tokens.weight"
            if config["tie_word_embeddings"]
            else "lm_head.weight"
        )
    pad_vocab = r if raw_vocab != r else None
    builder.add(
        "text/token_embedding",
        base,
        text_prefix + "embed_tokens.weight",
        (r, h),
        source_shape=(raw_vocab, h),
        pad_rows=pad_vocab,
    )
    head_inputs = ("text/final_hidden",) + tuple(
        c + "/final_hidden" for c in ("mtp", "dflash", "dflash2") if c in selected
    )
    builder.add(
        "text/output_head",
        base,
        head_source,
        (r, h),
        source_shape=(raw_vocab, h),
        pad_rows=pad_vocab,
        inputs=head_inputs,
    )
    builder.add("text/final_norm", base, text_prefix + "norm.weight", (h,))
    for i, kind in enumerate(config["layer_types"]):
        builder.block(
            f"text/layers/{i}/", text_prefix + f"layers.{i}.", base, config, kind
        )
    if "mtp" in selected:
        builder.add(
            "mtp/input_projection",
            base,
            "mtp.fc.weight",
            (h, 2 * h),
            inputs=("mtp/stem_input",),
        )
        for role, field in (
            ("embedding_norm", "pre_fc_norm_embedding"),
            ("hidden_norm", "pre_fc_norm_hidden"),
            ("final_norm", "norm"),
        ):
            builder.add("mtp/" + role, base, "mtp." + field + ".weight", (h,))
        builder.block("mtp/layers/0/", "mtp.layers.0.", base, config, "full_attention")
    if "vision" in selected:
        if records["vision"]["config"].get("model_type") == "minicpmv4_7_vision":
            builder.minicpm_vision(base, records["vision"]["config"], h)
        else:
            builder.vision(base, records["vision"]["config"], h)
    if "audio" in selected:
        builder.whisper_audio(base, records["audio"]["config"], h)
    if "tts" in selected:
        add_minicpm_tts(model, base, records["tts"]["config"], voice_paths=voice_paths)
    for backend in ("dflash", "dflash2"):
        if backend in selected:
            if (
                backend == "dflash2"
                and records[backend]["config"]["dflash_config"]["selector_top_k"]
                > count
            ):
                raise ValueError("DFlash2 selector_top_k exceeds public token domain")
            add_draft(
                model,
                builder.add,
                companions[backend],
                records[backend]["config"],
                config,
                backend,
            )
    return model
