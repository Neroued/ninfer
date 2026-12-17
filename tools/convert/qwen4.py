"""Qwen4 architecture, checkpoint axes and logical parameter mapping."""

from __future__ import annotations

from copy import deepcopy
from math import prod, isfinite
from pathlib import Path

import torch

from . import dflash
from .model import Model, Parameter
from .qwen_resources import load_qwen_resources
from .sources.logical import LogicalSource, select_rows, transpose_source
from .sources.safetensors import SafetensorsSource, tensor_source

_VARIANTS = {
    "Qwen4": "qwen4",
    "Qwen4Moe": "qwen4_moe",
    "Qwen4Exp": "qwen4_exp",
}


def _positive(raw, key):
    value = raw.get(key)
    if type(value) is not int or value <= 0:
        raise ValueError(f"qwen4.{key}: expected positive integer")
    return value


def text_config(source):
    architectures = source.get("architectures")
    variant = next(
        (
            name
            for name in _VARIANTS
            if architectures
            in ([name + "ForConditionalGeneration"], [name + "ForCausalLM"])
        ),
        None,
    )
    if variant is None:
        raise ValueError("expected Qwen4 architecture")
    raw = source.get("text_config", source)
    keys = (
        "hidden_size",
        "vocab_size",
        "num_hidden_layers",
        "max_position_embeddings",
        "hc_count",
        "hc_lowrank",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
        "indexer_n_heads",
        "indexer_kv_heads",
        "indexer_head_dim",
        "indexer_compress_ratio",
        "indexer_budget",
    )
    if variant == "Qwen4":
        keys += ("intermediate_size",)
    else:
        keys += (
            "num_experts",
            "num_experts_per_tok",
            "moe_intermediate_size",
            "shared_expert_intermediate_size",
        )
    positions = raw.get("ple_layer_ids") or []
    if positions:
        keys += (
            "ple_embed_dim",
            "ngram_size",
            "heads_per_ngram",
            "split_ngram_parts",
            "ple_conv_kernel_size",
        )
    cfg = {key: _positive(raw, key) for key in keys}
    cfg.update(
        architectures=[variant + "ForCausalLM"],
        model_type=_VARIANTS[variant] + "_text",
    )
    for key, expected in (
        ("hidden_act", "silu"),
        ("tie_word_embeddings", False),
        ("attention_bias", False),
        ("mamba_ssm_dtype", "float32"),
    ):
        value = raw.get(key, expected)
        if value != expected:
            raise ValueError(f"qwen4.{key}: expected {expected!r}")
        cfg[key] = value
    gate = raw.get("output_gate_type")
    cfg["output_gate_type"] = cfg["hidden_act"] if gate is None else gate
    if cfg["output_gate_type"] not in ("sigmoid", "silu"):
        raise ValueError("unsupported Qwen4 output_gate_type")
    cfg["rms_norm_eps"] = float(raw.get("rms_norm_eps", 1e-6))
    if not isfinite(cfg["rms_norm_eps"]) or cfg["rms_norm_eps"] <= 0:
        raise ValueError("invalid norm epsilon")
    if variant != "Qwen4":
        cfg["norm_topk_prob"] = raw.get("norm_topk_prob", True)
        if cfg["norm_topk_prob"] is not True:
            raise ValueError("Qwen4 MoE requires norm_topk_prob")
    cfg["layer_types"] = [
        {
            "full_attention": "indexed_attention",
            "indexed_attention": "indexed_attention",
            "linear_attention": "linear_attention",
        }[x]
        for x in raw["layer_types"]
    ]
    if len(cfg["layer_types"]) != cfg["num_hidden_layers"]:
        raise ValueError("layer_types must cover every layer")
    cfg["ple_layer_ids"] = [x - 1 for x in positions]
    if len(set(cfg["ple_layer_ids"])) != len(cfg["ple_layer_ids"]) or any(
        x < 0 or x >= cfg["num_hidden_layers"] for x in cfg["ple_layer_ids"]
    ):
        raise ValueError("invalid PLE layer positions")
    if positions:
        cfg["ple_conv_dilation"] = cfg["ngram_size"]
        if raw.get("eos_token_id") is None:
            raise ValueError("PLE requires eos_token_id")
    if raw.get("eos_token_id") is not None:
        cfg["eos_token_id"] = raw["eos_token_id"]
    cfg["rope_parameters"] = deepcopy(raw["rope_parameters"])
    for key in (
        "image_token_id",
        "video_token_id",
        "vision_start_token_id",
        "vision_end_token_id",
    ):
        if key in source:
            cfg[key] = source[key]
    return cfg


def bank_source(store, name, shape, role):
    if role not in ("gate", "up", "down"):
        raise ValueError(f"unsupported expert bank role {role!r}")
    e, n, k = shape
    source_shape = (e, 2 * n, k) if role in ("gate", "up") else shape
    info = store.describe(name)
    if info.shape != source_shape or info.dtype != "BF16":
        raise ValueError(
            f"{name}: expected BF16 {source_shape}, got {info.dtype} {info.shape}"
        )
    if role == "down":
        return tensor_source(store, name, shape)
    width = n * k

    def read(begin, end):
        pieces = []
        while begin < end:
            expert, local = divmod(begin, width)
            stop = min(end, (expert + 1) * width)
            offset = (2 * expert + int(role == "up")) * width
            pieces.append(
                store.read_flat(name, offset + local, offset + local + stop - begin)
            )
            begin = stop
        if len(pieces) == 1:
            return pieces[0]
        return torch.cat(pieces) if pieces else torch.empty(0, dtype=torch.bfloat16)

    return LogicalSource(shape, f"{store.path}:{name}/{role}", read)


def _load_ple_table(base, cfg, p, s):
    ed = cfg["ple_embed_dim"]
    heads = (cfg["ngram_size"] - 1) * cfg["heads_per_ngram"]
    names = [
        s + f"ple.ple_embedding.ngram_embedding.shard_{j}.weight"
        for j in range(cfg["split_ngram_parts"])
    ]
    shard_shape = base.describe(names[0]).shape
    if len(shard_shape) != 2 or shard_shape[0] <= 0 or shard_shape[1] * heads != ed:
        raise ValueError(f"{names[0]}: invalid PLE shard shape {shard_shape}")
    for name in names:
        if (
            base.describe(name).shape != shard_shape
            or base.describe(name).dtype != "BF16"
        ):
            raise ValueError("inconsistent PLE shards")
    width = prod(shard_shape)

    def read(begin, end):
        chunks = []
        while begin < end:
            j, local = divmod(begin, width)
            stop = min(end, (j + 1) * width)
            chunks.append(base.read_flat(names[j], local, local + stop - begin))
            begin = stop
        return torch.cat(chunks) if chunks else torch.empty(0, dtype=torch.bfloat16)

    shape = (len(names) * shard_shape[0], shard_shape[1])
    consumed = set(names)
    parameter = Parameter(
        p + "ple/table", shape, LogicalSource(shape, "PLE shard bank", read)
    )
    controls = []
    for role, n in [
        ("layer_multipliers", cfg["ngram_size"]),
        ("ngram_heads_vocab_sizes", heads),
        ("ngram_heads_offsets", heads),
    ]:
        name = s + "ple.ple_embedding." + role
        info = base.describe(name)
        if info.dtype != "I64" or info.shape != (n,):
            raise ValueError(f"{name}: invalid hash control")
        controls.append(base.read_flat(name).view(torch.uint8).numpy().tobytes())
        consumed.add(name)
    return parameter, b"".join(controls), shard_shape, consumed


class Builder:
    def __init__(self, model, base, cfg):
        self.model, self.base, self.cfg = model, base, cfg
        self.consumed = set()

    def add(
        self,
        name,
        source,
        shape,
        *,
        inputs=(),
        direct="bf16",
        source_shape=None,
        offset=0,
        rows=None,
        transpose=None,
    ):
        shape = tuple(shape)
        original = tuple(source_shape or shape)

        def factory(store, format=None):
            if format not in (None, direct):
                raise ValueError(f"{name}: this source mapping requires {direct}")
            info = store.describe(source)
            if info.shape != original or info.dtype != "BF16":
                raise ValueError(
                    f"{source}: expected BF16 {original}, got {info.dtype} {info.shape}"
                )
            ref = tensor_source(
                store,
                source,
                shape if offset else original,
                offset=offset,
                source_shape=original,
            )
            if transpose is not None:
                ref = transpose_source(ref, transpose, shape)
            elif rows is not None:
                ref = select_rows(ref, tuple(rows))
            elif ref.shape != shape:
                ref = tensor_source(
                    store, source, shape, offset=offset, source_shape=original
                )
            return ref

        self.consumed.add(source)
        self.model.add(
            Parameter(
                name,
                shape,
                factory(self.base),
                source_factory=factory,
                inputs=tuple(inputs),
                direct_format=direct,
                residency=name.split("/")[0],
            )
        )

    def group(self, *names):
        self.model.packing_groups.append(tuple(names))

    def draft(self, store, config):
        consumed = set()

        def add(name, source, field, shape, *, inputs=()):
            shape = tuple(shape)

            def factory(selected, format=None):
                if format not in (None, "bf16"):
                    raise ValueError(f"{name}: DFlash2 source representation is bf16")
                info = selected.describe(field)
                if info.shape != shape or info.dtype != "BF16":
                    raise ValueError(
                        f"{field}: expected BF16 {shape}, got {info.dtype} {info.shape}"
                    )
                return tensor_source(selected, field, shape)

            consumed.add(field)
            self.model.add(
                Parameter(
                    name,
                    shape,
                    factory(source),
                    source_factory=factory,
                    inputs=tuple(inputs),
                    residency="dflash2",
                )
            )

        dflash.add_draft(self.model, add, store, config, self.cfg, "dflash2")
        if consumed != set(store.weight_map):
            raise ValueError(
                f"DFlash2 source coverage differs: missing {sorted(set(store.weight_map) - consumed)}, "
                f"extra {sorted(consumed - set(store.weight_map))}"
            )

    def hc(self, p, s, inject=True):
        h, c, r = (self.cfg[x] for x in ("hidden_size", "hc_count", "hc_lowrank"))
        self.add(p + "norm", s + "hc_norm.weight", (c * h,))
        self.add(
            p + "down",
            s + "input_mix_weight_down.weight",
            (r, c * h),
            inputs=(p + "normalized_streams",),
        )
        self.add(
            p + "up",
            s + "input_mix_weight_up.weight",
            (c * h, r),
            inputs=(p + "lowrank_activation",),
        )
        if inject:
            self.add(
                p + "inject",
                s + "block_inject_weight.weight",
                (c, c * h),
                inputs=(p + "normalized_streams",),
            )
            self.group(p + "down", p + "inject")

    def gdn(self, p, s):
        h = self.cfg["hidden_size"]
        nv = self.cfg["linear_num_value_heads"]
        dv = self.cfg["linear_value_head_dim"]
        q = self.cfg["linear_num_key_heads"] * self.cfg["linear_key_head_dim"]
        v = nv * dv
        c = 2 * q + v
        for role, a, b in [("query", 0, q), ("key", q, 2 * q), ("value", 2 * q, c)]:
            self.add(
                p + "gdn/" + role,
                s + "linear_attn.in_proj_qkv.weight",
                (b - a, h),
                source_shape=(c, h),
                rows=((a, b),),
                inputs=(p + "attention_input",),
            )
        for role, field, n in [
            ("z", "in_proj_z", v),
            ("a_projection", "in_proj_a", nv),
            ("b_projection", "in_proj_b", nv),
        ]:
            self.add(
                p + "gdn/" + role,
                s + "linear_attn." + field + ".weight",
                (n, h),
                inputs=(p + "attention_input",),
            )
        self.add(
            p + "gdn/output",
            s + "linear_attn.out_proj.weight",
            (h, v),
            inputs=(p + "gdn/gated_output",),
        )
        taps = self.cfg["linear_conv_kernel_dim"]
        self.add(
            p + "gdn/convolution",
            s + "linear_attn.conv1d.weight",
            (taps, c),
            source_shape=(c, 1, taps),
            transpose=(2, 0, 1),
        )
        for role, field in [("a_log", "A_log"), ("dt_bias", "dt_bias")]:
            self.add(
                p + "gdn/" + role, s + "linear_attn." + field, (nv,), direct="fp32"
            )
        self.add(p + "gdn/norm", s + "linear_attn.norm.weight", (dv,))
        self.group(*(p + "gdn/" + x for x in ("query", "key", "value", "z")))
        self.group(p + "gdn/a_projection", p + "gdn/b_projection")

    def qsa(self, p, s, mtp=False):
        h = self.cfg["hidden_size"]
        d = self.cfg["head_dim"]
        heads = self.cfg["num_attention_heads"]
        q = heads * d
        kv = self.cfg["num_key_value_heads"] * d
        for role, half in [("query", 0), ("output_gate", 1)]:
            self.add(
                p + "attention/" + role,
                s + "self_attn.q_proj.weight",
                (q, h),
                source_shape=(2 * q, h),
                rows=tuple(
                    (j * 2 * d + half * d, j * 2 * d + (half + 1) * d)
                    for j in range(heads)
                ),
                inputs=(p + "attention_input",),
            )
        for role in ("key", "value"):
            self.add(
                p + "attention/" + role,
                s + "self_attn." + role[0] + "_proj.weight",
                (kv, h),
                inputs=(p + "attention_input",),
            )
        iq = self.cfg["indexer_n_heads"] * self.cfg["indexer_head_dim"]
        ik = self.cfg["indexer_kv_heads"] * self.cfg["indexer_head_dim"]
        for role, a, b in [("index_query", 0, iq), ("index_key", iq, iq + ik)]:
            self.add(
                p + "attention/" + role,
                s + "self_attn.indexer.index_qk_proj.weight",
                (b - a, h),
                source_shape=(iq + ik, h),
                rows=((a, b),),
                inputs=(p + "attention_input",),
            )
        self.add(
            p + "attention/output",
            s + "self_attn.o_proj.weight",
            (h, q),
            inputs=(p + "attention/gated_output",),
        )
        for role, field, n in [
            ("query_norm", "q_norm", d),
            ("key_norm", "k_norm", d),
            ("index_query_norm", "indexer.q_layernorm", self.cfg["indexer_head_dim"]),
            ("index_key_norm", "indexer.k_layernorm", self.cfg["indexer_head_dim"]),
        ]:
            self.add(
                p + "attention/" + role, s + "self_attn." + field + ".weight", (n,)
            )

        def group_attention(*group):
            self.group(*(p + "attention/" + x for x in group))

        group_attention(
            "key", "value", "index_key", "query", "output_gate", "index_query"
        )
        if not mtp:
            # Mixed representations can still pack in the runtime's split order.
            group_attention("query", "output_gate")
            group_attention("key", "value", "index_query", "index_key")

    def feed_forward(self, p, s):
        if self.cfg["model_type"] != "qwen4_text":
            self.hc(p + "moe_hc/", s + "mlp_hyper_connection.")
            self.moe(p, s)
            return
        self.hc(p + "ffn_hc/", s + "mlp_hyper_connection.")
        hidden, width = self.cfg["hidden_size"], self.cfg["intermediate_size"]
        for role in ("gate", "up"):
            self.add(
                p + "ffn/" + role,
                s + "mlp." + role + "_proj.weight",
                (width, hidden),
                inputs=(p + "ffn_input",),
            )
        self.group(p + "ffn/gate", p + "ffn/up")
        self.add(
            p + "ffn/down",
            s + "mlp.down_proj.weight",
            (hidden, width),
            inputs=(p + "ffn/product",),
        )

    def moe(self, p, s):
        h, e, i, is_ = (
            self.cfg[x]
            for x in (
                "hidden_size",
                "num_experts",
                "moe_intermediate_size",
                "shared_expert_intermediate_size",
            )
        )
        for role, field, n in [
            ("router", "gate", e),
            ("shared_score", "shared_expert_gate", 1),
            ("shared/gate", "shared_expert.gate_proj", is_),
            ("shared/up", "shared_expert.up_proj", is_),
        ]:
            self.add(
                p + "moe/" + role,
                s + "mlp." + field + ".weight",
                (n, h),
                inputs=(p + "moe_input",),
            )
        control = (p + "moe/router", p + "moe/shared_score")
        shared = (p + "moe/shared/gate", p + "moe/shared/up")
        self.group(*control, *shared)
        self.group(*control)
        self.group(*shared)
        self.add(
            p + "moe/shared/down",
            s + "mlp.shared_expert.down_proj.weight",
            (h, is_),
            inputs=(p + "moe/shared/product",),
        )
        for role in ("gate", "up", "down"):
            shape = (e, h, i) if role == "down" else (e, i, h)
            source = (
                s + "mlp.experts." + ("down_proj" if role == "down" else "gate_up_proj")
            )
            self.consumed.add(source)
            ref = bank_source(self.base, source, shape, role)
            inp = p + "moe/experts/product" if role == "down" else p + "moe_input"
            name = p + "moe/experts/" + role
            self.model.add(
                Parameter(name, shape, ref, inputs=(inp,), residency=p.split("/")[0])
            )

    def ple(self, p, s):
        h, c, ed = (self.cfg[x] for x in ("hidden_size", "hc_count", "ple_embed_dim"))
        heads = (self.cfg["ngram_size"] - 1) * self.cfg["heads_per_ngram"]
        for role, n in [("key", h * c), ("value", h)]:
            self.add(
                p + "ple/" + role,
                s + "ple." + role + "_proj.weight",
                (n, ed),
                inputs=(p + "ple/embedding",),
            )
        self.group(p + "ple/key", p + "ple/value")
        for role in ("norm_key", "norm_query", "norm_conv"):
            self.add(p + "ple/" + role, s + "ple." + role + ".weight", (h * c,))
        taps = self.cfg["ple_conv_kernel_size"]
        self.add(
            p + "ple/convolution",
            s + "ple.conv1d.weight",
            (taps, h * c),
            source_shape=(h * c, 1, taps),
            transpose=(2, 0, 1),
        )
        parameter, controls, shard_shape, consumed = _load_ple_table(
            self.base, self.cfg, p, s
        )
        self.consumed.update(consumed)
        self.model.add(parameter)
        rid = "resource/text/ple_hash_controls"
        self.model.resources[rid] = controls
        self.model.components["text"]["resources"]["ple_hash_controls"] = rid
        self.cfg["ple_shard_shape"] = list(shard_shape)

    def vision(self, cfg):
        h = cfg["hidden_size"]
        i = cfg["intermediate_size"]
        k = cfg["in_channels"] * cfg["temporal_patch_size"] * cfg["patch_size"] ** 2
        self.add(
            "vision/patch_embedding",
            "model.visual.patch_embed.proj.weight",
            (h, k),
            source_shape=(
                h,
                cfg["in_channels"],
                cfg["temporal_patch_size"],
                cfg["patch_size"],
                cfg["patch_size"],
            ),
            inputs=("vision/patch_input",),
        )
        self.add(
            "vision/patch_embedding_bias", "model.visual.patch_embed.proj.bias", (h,)
        )
        self.add(
            "vision/position_embedding",
            "model.visual.pos_embed.weight",
            (cfg["num_position_embeddings"], h),
        )
        for layer in range(cfg["depth"]):
            p = f"vision/layers/{layer}/"
            s = f"model.visual.blocks.{layer}."
            for norm in ("norm1", "norm2"):
                for kind in ("weight", "bias"):
                    self.add(p + norm + "_" + kind, s + norm + "." + kind, (h,))
            for j, role in enumerate(("query", "key", "value")):
                self.add(
                    p + "attention/" + role,
                    s + "attn.qkv.weight",
                    (h, h),
                    source_shape=(3 * h, h),
                    rows=((j * h, (j + 1) * h),),
                    inputs=(p + "attention_input",),
                )
                self.add(
                    p + "attention/" + role + "_bias",
                    s + "attn.qkv.bias",
                    (h,),
                    source_shape=(3 * h,),
                    offset=j * h,
                )
            self.group(*(p + "attention/" + r for r in ("query", "key", "value")))
            self.group(
                *(p + "attention/" + r + "_bias" for r in ("query", "key", "value"))
            )
            for role, field, n, k, inp in [
                ("attention/output", "attn.proj", h, h, "attention_output"),
                ("mlp/fc1", "mlp.linear_fc1", i, h, "mlp_input"),
                ("mlp/fc2", "mlp.linear_fc2", h, i, "mlp_activation"),
            ]:
                self.add(p + role, s + field + ".weight", (n, k), inputs=(p + inp,))
                self.add(p + role + "_bias", s + field + ".bias", (n,))
        s = "model.visual.merger."
        p = "vision/merger/"
        m = h * cfg["spatial_merge_size"] ** 2
        for kind in ("weight", "bias"):
            self.add(p + "norm_" + kind, s + "norm." + kind, (h,))
        for role, n, k, inp in [
            ("fc1", m, m, "input"),
            ("fc2", self.cfg["hidden_size"], m, "activation"),
        ]:
            self.add(
                p + role, s + "linear_" + role + ".weight", (n, k), inputs=(p + inp,)
            )
            self.add(p + role + "_bias", s + "linear_" + role + ".bias", (n,))


def build_model(
    base, *, components=("text",), companions=None, resource_overrides=None
):
    selected = set(components)
    if "text" not in selected or selected - {"text", "vision", "mtp", "dflash2"}:
        raise ValueError("Qwen4 supports text, vision, mtp and dflash2 components")
    companions = companions or {}
    if "dflash2" in selected and "dflash2" not in companions:
        raise ValueError("selected dflash2 component requires --source dflash2=PATH")
    cfg = text_config(base.config)
    variant = cfg["architectures"][0].removesuffix("ForCausalLM")
    model_type = _VARIANTS[variant]
    records = {"text": {"config": cfg}}
    if "vision" in selected:
        v = deepcopy(base.config["vision_config"])
        v["model_type"] = model_type + "_vision"
        if (
            v.get("deepstack_visual_indexes", [])
            or v["out_hidden_size"] != cfg["hidden_size"]
        ):
            raise ValueError("unsupported Vision merger/deepstack configuration")
        records["vision"] = {"config": v, "target": "text"}
    if "mtp" in selected:
        raw = base.config.get("text_config", base.config)
        m = deepcopy(raw.get("mtp") or {})
        count = next(
            (
                cfg[key]
                for cfg, key in (
                    (raw, "num_mtp_layers"),
                    (raw, "mtp_num_hidden_layers"),
                    (m, "num_mtp_layers"),
                    (m, "mtp_num_hidden_layers"),
                    (m, "num_hidden_layers"),
                )
                if cfg.get(key) is not None
            ),
            None,
        )
        kinds = raw.get("mtp_layer_types")
        if kinds is None:
            kinds = m.get("mtp_layer_types", m.get("layer_types"))
        if kinds is None:
            kinds = ["indexed_attention"]
        if (
            count != 1
            or m.get(
                "mtp_use_hidden_state_from_layer",
                raw.get("mtp_use_hidden_state_from_layer"),
            )
            is not None
            or kinds not in (["indexed_attention"], ["full_attention"])
            or raw.get("mtp_use_dedicated_embeddings", False)
        ):
            raise ValueError("unsupported Qwen4 MTP structure")
        m = dict(
            architectures=[variant + "MTP"],
            model_type=model_type + "_mtp",
            num_hidden_layers=count,
            hybrid=m.get("hybrid", True),
            rope_theta=m.get("rope_theta", cfg["rope_parameters"]["rope_theta"]),
            layer_types=["indexed_attention"],
        )
        records["mtp"] = {"config": m, "target": "text"}
    if "dflash2" in selected:
        records["dflash2"] = {
            "config": dflash.draft_config(
                companions["dflash2"].config, cfg, "dflash2"
            ),
            "target": "text",
        }
    template = "qwen4.jinja" if variant != "Qwen4Exp" else "qwen3_8_flash_next.jinja"
    refs, res, count, special = load_qwen_resources(
        base.root,
        vocab_size=cfg["vocab_size"],
        vision_config=records.get("vision", {}).get("config"),
        overrides=resource_overrides,
        chat_template=Path(__file__).resolve().parents[1] / "chat_templates" / template,
    )
    for c, values in refs.items():
        records[c]["resources"] = values
    model = Model(
        records,
        resources=res,
        token_count=count,
        special_token_ids=special,
        proposal_domain="full",
    )
    b = Builder(model, base, cfg)
    h = cfg["hidden_size"]
    prefix = (
        "model.language_model."
        if "model.language_model.embed_tokens.weight" in base.weight_map
        else "model."
    )
    b.add(
        "text/token_embedding",
        prefix + "embed_tokens.weight",
        (cfg["vocab_size"], h),
    )
    b.add(
        "text/output_head",
        "lm_head.weight",
        (cfg["vocab_size"], h),
        inputs=("text/final_hidden",),
    )
    b.hc("text/final_hc/", prefix + "hyper_connection_mixer.", False)
    for l, kind in enumerate(cfg["layer_types"]):
        p = f"text/layers/{l}/"
        s = f"{prefix}layers.{l}."
        b.hc(p + "attention_hc/", s + "attn_hyper_connection.")
        b.feed_forward(p, s)
        if kind == "linear_attention":
            b.gdn(p, s)
        else:
            b.qsa(p, s)
        if l in cfg["ple_layer_ids"]:
            b.ple(p, s)
    if "mtp" in selected:
        for role, target in [
            ("token_embedding", "text/token_embedding"),
            ("output_head", "text/output_head"),
        ]:
            original = model.parameters[target]
            model.add(
                Parameter(
                    "mtp/" + role,
                    original.shape,
                    original.source,
                    inputs=("mtp/final_hidden",) if role == "output_head" else (),
                    residency="mtp",
                )
            )
        b.hc("mtp/final_hc/", "mtp.hyper_connection_mixer.", False)
        for role, field, n in [
            ("pre_fc_embedding_norm", "pre_fc_norm_embedding", h),
            ("pre_fc_hidden_norm", "pre_fc_norm_hidden", h * cfg["hc_count"]),
        ]:
            b.add("mtp/" + role, "mtp." + field + ".weight", (n,))
        for role, inp in [
            ("fc_embedding", "normalized_embedding"),
            ("fc_hidden", "normalized_hidden_streams"),
        ]:
            b.add(
                "mtp/" + role, "mtp." + role + ".weight", (h, h), inputs=("mtp/" + inp,)
            )
        p = "mtp/layers/0/"
        s = "mtp.layers.0."
        b.hc(p + "attention_hc/", s + "attn_hyper_connection.")
        b.qsa(p, s, True)
        b.feed_forward(p, s)
    if "dflash2" in selected:
        for role, target in [
            ("token_embedding", "text/token_embedding"),
            ("output_head", "text/output_head"),
        ]:
            original = model.parameters[target]
            model.add(
                Parameter(
                    "dflash2/" + role,
                    original.shape,
                    original.source,
                    inputs=("dflash2/final_hidden",) if role == "output_head" else (),
                    direct_format=original.direct_format,
                    residency="dflash2",
                )
            )
        draft = records["dflash2"]["config"]
        if draft["dflash_config"]["selector_top_k"] > count:
            raise ValueError("DFlash2 selector_top_k exceeds public token domain")
        b.draft(companions["dflash2"], draft)
    if "vision" in selected:
        b.vision(records["vision"]["config"])
    expected = {
        key
        for key in base.weight_map
        if not (key.startswith("model.visual.") and "vision" not in selected)
        and not (key.startswith("mtp.") and "mtp" not in selected)
    }
    if b.consumed != expected:
        raise ValueError(
            f"Qwen4 source coverage differs: missing {sorted(expected-b.consumed)}, extra {sorted(b.consumed-expected)}"
        )
    return model


def build_ngram_table_model(base):
    """Build a standalone v3 n-gram table override model without reading backbone weights."""
    cfg = text_config(base.config)
    layers = cfg.get("ple_layer_ids") or []
    if len(layers) != 1:
        raise ValueError(
            f"Qwen4 n-gram table override requires exactly one PLE layer, got {layers!r}"
        )
    layer = layers[0]
    prefix = (
        "model.language_model."
        if f"model.language_model.layers.{layer}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        in base.weight_map
        else "model."
    )
    p = f"text/layers/{layer}/"
    s = f"{prefix}layers.{layer}."
    parameter, controls, shard_shape, _ = _load_ple_table(base, cfg, p, s)
    override_cfg = {
        "architectures": ["NInferTableOverride"],
        "model_type": "ninfer_table_override",
        "override_kind": "ngram_table",
        "target_architecture": cfg["architectures"][0],
        "target_model_type": cfg["model_type"],
        "ple_layer_ids": list(layers),
        "ple_embed_dim": cfg["ple_embed_dim"],
        "ngram_size": cfg["ngram_size"],
        "heads_per_ngram": cfg["heads_per_ngram"],
        "split_ngram_parts": cfg["split_ngram_parts"],
        "ple_shard_shape": list(shard_shape),
    }
    rid = "resource/text/ple_hash_controls"
    records = {
        "text": {
            "config": override_cfg,
            "resources": {"ple_hash_controls": rid},
        }
    }
    model = Model(records, resources={rid: controls})
    model.add(parameter)
    return model
