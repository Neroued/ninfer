"""DeepSeek V4.1 Flash 1214 full-model conversion.

Usage with the official checkpoint

    --model OFFICIAL --recipe deepseek_v41_f4f8
    --model OFFICIAL --recipe deepseek_v41_spark_exl3 --source exl3=EXL3

Both recipes include vision, DSpark and a full-vocabulary proposal head.
Engram uses the official tokenizer API (tokenizers 0.23.3) and sympy.
validate_manifests needs only source metadata.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from math import prod
from pathlib import Path

import torch

from .engram_resources import bake_engram_resources
from .methods import import_encoded, quantize_fp4_g256, quantize_fp8_row
from .model import Model, Parameter
from .proposal import add_official_proposal
from .resources import TOKENIZER_RESOURCES, load_resources
from .sources.exl3 import expert_banks
from .sources.logical import EncodedRows, LogicalSource, bank_source
from .sources.safetensors import tensor_source
from .sources.stream import decode_encoded_rows

ARCH = "DeepseekV41ForCausalLM"
COMPONENTS = ("text", "vision", "dspark")
FP4 = "fp4_e2m1_g256_fp32"
FP8 = "fp8_e4m3fn_row_bf16"
_WORD_BYTES = {"BF16": 2, "F32": 4, "I8": 1, "F8_E4M3": 1, "F8_E8M0": 1}


@dataclass(frozen=True)
class Field:
    """A logical parameter and the complete set of official tensors it consumes."""

    key: str
    shape: tuple[int, ...]
    kind: str = "bf16"

    @property
    def name(self):
        if self.key in ("embed.weight", "head.weight", "norm.weight"):
            return {
                "embed.weight": "text/token_embedding",
                "head.weight": "text/output_head",
                "norm.weight": "text/final_norm",
            }[self.key]
        key = self.key.format("qk") if self.kind == "qk" else self.key
        path = key.removesuffix(".weight").replace(".{}.", ".").replace(".", "/")
        if path.startswith("mtp/"):
            return "dspark/layers/" + path[4:]
        if path.startswith("layers/"):
            return "text/" + path
        return path if path.startswith("vision/") else "vision/" + path

    def tensors(self):
        """Official key, physical shape and accepted safetensors storage."""
        if self.kind == "expert":
            experts, n, k = self.shape
            for expert in range(experts):
                prefix = self.key.format(expert)
                yield prefix + ".weight", (n, k // 2), "I8"
                yield prefix + ".scale", (n, k // 32), "F8_E8M0"
        elif self.kind in ("block", "table"):
            # wo_a is already group-major on disk, with G and N flattened.
            n, k = prod(self.shape[:-1]), self.shape[-1]
            yield self.key + ".weight", (n, k), "F8_E4M3"
            rows = n if self.kind == "table" else n // 32
            yield self.key + ".scale", (rows, k // 32), "F8_E8M0"
        elif self.kind == "qk":
            for side in ("q", "k"):
                yield self.key.format(side), self.shape, "BF16"
        else:
            yield self.key, self.shape, "F32" if self.kind in ("fp32", "hc_fn") else "BF16"


def _fields(config):
    """Generate exactly one logical owner for every official checkpoint key."""
    t = config["text_config"]
    v = config["vision_config"]
    h, inter, vocab = t["hidden_size"], t["moe_intermediate_size"], t["vocab_size"]
    main, draft = t["num_hidden_layers"], t["num_nextn_predict_layers"]
    heads, dim, q = t["num_attention_heads"], t["head_dim"], t["q_lora_rank"]
    out, groups = t["o_lora_rank"], t["o_groups"]
    hc = t["hc_mult"]
    tables = dict(zip(t["engram_layer_ids"], t["engram_num_embeddings"], strict=True))
    if (
        config["architectures"] != [ARCH]
        or main <= 0
        or draft <= 0
        or groups <= 0
        or heads % groups
        or t["n_shared_experts"] != 1
        or t["engram_head_dim"] != 256
        or len(t["compress_ratios"]) != main + draft
        or len(tables) != len(t["engram_layer_ids"])
        or any(layer not in range(main) for layer in tables)
    ):
        raise ValueError("invalid DeepSeek V4.1 Flash layer or Engram configuration")
    quant = config["quantization_config"]
    if (
        quant["quant_method"],
        quant["weight_block_size"],
        quant["scale_fmt"],
        quant["expert_dtype"],
    ) != ("fp8", [32, 32], "ue8m0", "fp4"):
        raise ValueError("expected official 32x32 FP8 and routed MXFP4 weights")
    yield Field("embed.weight", (vocab, h))
    yield Field("head.weight", (vocab, h))
    yield Field("norm.weight", (h,))
    for layer in range(main + draft):
        mtp = layer >= main
        p = f"mtp.{layer - main}." if mtp else f"layers.{layer}."
        experts = t["dspark_n_routed_experts" if mtp else "n_routed_experts"]
        if experts <= 0:
            raise ValueError(f"{p}missing routed experts")
        for role in ("attn", "ffn"):
            mix = hc * (hc + 2)
            yield Field(p + f"hc_{role}_fn", (mix, hc * h), "hc_fn")
            yield Field(p + f"hc_{role}_base", (mix,), "fp32")
            yield Field(p + f"hc_{role}_scale", (3,), "fp32")
            yield Field(p + role + "_norm.weight", (h,))
        a = p + "attn."
        yield Field(a + "attn_sink", (heads,), "fp32")
        yield Field(a + "q_norm.weight", (q,))
        yield Field(a + "kv_norm.weight", (dim,))
        yield Field(a + "wq_a", (q, h), "block")
        yield Field(a + "wq_b", (heads * dim, q), "block")
        yield Field(a + "wkv", (dim, h), "block")
        yield Field(a + "wo_a", (groups, out, heads * dim // groups), "block")
        yield Field(a + "wo_b", (h, groups * out), "block")
        if layer in t["kv_source_layer_ids"]:
            yield Field(a + "compressor.wkv.weight", (dim, h))
            if t["compress_ratios"][layer] > 1:
                yield Field(a + "compressor.wgate.weight", (dim, h))
            yield Field(a + "compressor.norm.weight", (dim,))
            yield Field(a + "indexer.wk.weight", (t["index_head_dim"], dim))
            yield Field(a + "indexer.k_norm.weight", (t["index_head_dim"],))
        if layer in t["index_source_layer_ids"]:
            yield Field(a + "indexer.wq_b", (t["index_n_heads"] * t["index_head_dim"], q), "block")
            yield Field(a + "indexer.weights_proj.weight", (t["index_n_heads"], h))
        if layer in tables:
            cols = (t["engram_max_ngram_size"] - 1) * t["engram_n_heads"]
            yield Field(p + "engram.embed", (tables[layer], 256), "table")
            yield Field(p + "engram.wkv", ((hc + 1) * h, cols * 256), "block")
            yield Field(p + "engram.{}_weight", (hc, h), "qk")
        yield Field(p + "ffn.gate.weight", (experts, h))
        yield Field(p + "ffn.gate.bias", (experts,), "fp32")
        yield Field(p + "ffn.gate.bias_vl", (experts,), "fp32")
        for proj in ("w1", "w2", "w3"):
            dims = (h, inter) if proj == "w2" else (inter, h)
            yield Field(p + "ffn.shared_experts." + proj, dims, "block")
            yield Field(p + "ffn.experts.{}." + proj, (experts, *dims), "expert")
        if layer == main:
            yield Field(p + "main_proj", (h, h * len(t["dspark_target_layer_ids"])), "block")
            yield Field(p + "main_norm.weight", (h,))
        if layer == main + draft - 1:
            rank = t["dspark_markov_rank"]
            yield Field(p + "norm.weight", (h,))
            yield Field(p + "markov_head.embed.weight", (vocab, rank))
            yield Field(p + "markov_head.head.weight", (vocab, rank))
            yield Field(p + "confidence_head.proj.weight", (1, h + rank))

    width, inner = v["hidden_size"], v["intermediate_size"]
    yield Field("vision.patch_embed.proj.weight", (width, 3 * v["patch_size"] ** 2))
    yield Field("vision.patch_embed.proj.bias", (width,))
    yield Field("vision.norm.weight", (width,))
    for i in range(v["num_hidden_layers"]):
        p = f"vision.blocks.{i}."
        yield Field(p + "norm1.weight", (width,))
        yield Field(p + "norm2.weight", (width,))
        for name, size in (("wqkv", 3 * width), ("wo", width)):
            yield Field(p + f"attn.{name}.weight", (size, width))
            yield Field(p + f"attn.{name}.bias", (size,))
        yield Field(p + "mlp.w1.weight", (2 * inner, width))
        yield Field(p + "mlp.w2.weight", (width, inner))
    yield Field("aligner.w1.weight", (h, width * v["downsample_ratio"] ** 2))
    yield Field("aligner.w2.weight", (h, h))
    for proj in ("w1", "w2"):
        yield Field(f"aligner.{proj}.bias", (h,))
    for name in ("image_start", "image_newline", "image_end"):
        yield Field(name, (h,))


def _manifest(base, exl3):
    fields = list(_fields(base.config))
    official = set()
    patterns = {}
    routed = 0
    expected_bytes = 0
    for field in fields:
        if field.kind == "expert":
            patterns[field.name] = field.key, field.shape
            routed += 2 * field.shape[0]
        for key, shape, dtype in field.tensors():
            expected_bytes += prod(shape) * _WORD_BYTES[dtype]
            if key in official:
                raise ValueError(f"duplicate owner for {key}")
            official.add(key)
    missing = official - base.weight_map.keys()
    extra = base.weight_map.keys() - official
    if missing or extra:
        raise ValueError(
            f"official index: {len(missing)} missing {sorted(missing)[:3]}, "
            f"{len(extra)} unexpected {sorted(extra)[:3]}"
        )
    banks, count = ({}, 0) if exl3 is None else expert_banks(exl3, base.config, patterns)
    summary = {
        "official": len(official),
        "official_expected_bytes": expected_bytes,
        "exl3_banks_by_format": dict(Counter(bank.source.encoding() for bank in banks.values())),
        "official_unmatched": len(extra),
        "official_non_routed": len(official) - routed,
        "official_routed_replaced": routed if banks else 0,
        "official_routed_used": 0 if banks else routed,
        "exl3_routed": count,
        "exl3_non_routed_ignored": len(exl3.weight_map) - count if banks else 0,
        "expert_banks": len(patterns),
        "expert_matrices": routed // 2,
    }
    return fields, banks, summary


def validate_manifests(base, exl3=None):
    """Metadata-only dry run. Any unaccounted official or routed EXL3 key fails."""
    return _manifest(base, exl3)[2]


def _validate_headers(store, field):
    for name, shape, dtype in field.tensors():
        info = store.describe(name)
        if (info.shape, info.dtype, info.bytes) != (shape, dtype, prod(shape) * _WORD_BYTES[dtype]):
            raise ValueError(f"{name}: expected {dtype} {shape}, got {info.dtype} {info.shape}")


def _mx_source(store, key, shape, fmt, scale_rows):
    """Read only the requested rows, including partial 32-row FP8 scale blocks."""
    n, k = prod(shape[:-1]), shape[-1]
    if n % scale_rows or k % 32:
        raise ValueError(f"{key}: incomplete {fmt} blocks")
    stride = k // 2 if fmt == "mxfp4" else k

    def encoded(begin, end):
        codes = store.read_flat(key + ".weight", begin * stride, end * stride)
        first, last = begin // scale_rows, (end + scale_rows - 1) // scale_rows
        scales = store.read_flat(key + ".scale", first * (k // 32), last * (k // 32))
        scales = scales.reshape(-1, k // 32)
        if scale_rows > 1:
            offset = begin % scale_rows
            scales = scales.repeat_interleave(scale_rows, dim=0)[offset : offset + end - begin]
        return EncodedRows(fmt, codes.view(torch.uint8).reshape(-1, stride), scales)

    def read(begin, end):
        if begin == end:
            return torch.empty(0, dtype=torch.float32)
        words = encoded(begin // k, (end + k - 1) // k)
        chunk = decode_encoded_rows(words, fmt, "cpu", k)
        return chunk.values.flatten()[begin % k : begin % k + end - begin]

    return LogicalSource(shape, f"{store.path}:{key}", read, encoded, encoded_format=fmt)


def _source(store, field):
    key, shape = field.key, field.shape
    if field.kind == "expert":
        matrices = [
            _mx_source(store, key.format(i), shape[1:], "mxfp4", 1) for i in range(shape[0])
        ]
        return bank_source(matrices, shape, label=f"{store.path}:{key}")
    if field.kind in ("block", "table"):
        return _mx_source(store, key, shape, "mxfp8", 32 if field.kind == "block" else 1)
    if field.kind == "qk":
        q, k = key.format("q"), key.format("k")

        def multiply(begin, end):
            # Match Engram.forward: both BF16 factors widen before the product.
            return store.read_flat(q, begin, end).float() * store.read_flat(k, begin, end).float()

        return LogicalSource(shape, f"{store.path}:{q} * {k}", multiply)
    return tensor_source(store, key, shape)


def build_model(base, *, components=COMPONENTS, companions=None, resource_overrides=None):
    if set(components) != set(COMPONENTS) or companions:
        raise ValueError(
            "DeepSeek V4.1 recipes require text,vision,dspark from the official checkpoint"
        )
    config = base.config
    cfg = dict(config["text_config"], architectures=[ARCH])
    for key in ("image_token_id", "bos_token_id", "eos_token_id", "pad_token_id"):
        cfg[key] = config[key]
    merged_overrides = dict(resource_overrides or {})
    default_template = Path(__file__).resolve().parents[1] / "chat_templates" / "deepseek_v41.jinja"
    if "chat_template.jinja" not in merged_overrides and default_template.is_file():
        merged_overrides["chat_template.jinja"] = default_template
    refs, data, count, special = load_resources(
        base.root,
        vocab_size=cfg["vocab_size"],
        roles={"text": (*TOKENIZER_RESOURCES, "chat_template.jinja")},
        overrides=merged_overrides,
    )
    for role, raw in bake_engram_resources(cfg, data[refs["text"]["tokenizer.json"]]).items():
        refs["text"][role] = f"resource/text/{role}"
        data[refs["text"][role]] = raw
    draft = {key: value for key, value in cfg.items() if key.startswith("dspark_")}
    draft.update(
        model_type="deepseek_v41_dspark", num_hidden_layers=cfg["num_nextn_predict_layers"]
    )
    records = {
        "text": {"config": cfg, "resources": refs["text"]},
        "vision": {"config": config["vision_config"], "target": "text"},
        "dspark": {"config": draft, "target": "text"},
    }
    model = Model(
        records,
        resources=data,
        token_count=count,
        special_token_ids=special,
        proposal_domain="full",
    )
    for field in _fields(config):
        name = field.name
        inputs = ()
        if name == "text/output_head":
            inputs = ("text/final_hidden",)
        elif field.kind in ("block", "expert") or (
            len(field.shape) == 2
            and field.key.endswith(".weight")
            and not field.key.endswith("embed.weight")
        ):
            inputs = (name + "/input",)
        model.add(
            Parameter(
                name,
                field.shape,
                _source(base, field),
                inputs=inputs,
                direct_format="fp32" if field.kind in ("fp32", "qk") else "bf16",
                residency=name.split("/")[0],
            )
        )
    for role in ("token_embedding", "output_head"):
        target = model.parameters["text/" + role]
        model.add(
            Parameter(
                "dspark/" + role,
                target.shape,
                target.source,
                inputs=("dspark/final_hidden",) if role == "output_head" else (),
                residency="dspark",
            )
        )
    return model


def _source_identity(store):
    # Record immutable metadata even for local snapshots without source-manifest.json.
    names = ["config.json", "model.safetensors.index.json", "tokenizer.json"]
    if store.config["quantization_config"]["quant_method"] == "exl3":
        names.append("quantization_config.json")
    result = {}
    for name in names:
        path = store.root / name
        if path.is_file():
            with path.open("rb") as stream:
                result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def _fp4_experts(recipe, prefix, placement):
    """Keep w1/w3/w2 bindings while packing physical gate_up and down banks."""
    gate, up, down = (prefix + role for role in ("w1", "w3", "w2"))
    params = recipe.model.parameters
    experts, inter, h = params[gate].shape
    width = inter * h
    gate_up = [
        (name, i * width, (i + 1) * width, params[name].source.matrix_sources[i])
        for i in range(experts)
        for name in (gate, up)
    ]
    recipe.parent(
        gate_up,
        shape=(experts, 2 * inter, h),
        format=FP4,
        layout="row_group_scale_v1",
        method=quantize_fp4_g256,
        order=placement,
    )
    recipe.assign(down, format=FP4, layout="row_group_scale_v1", method=quantize_fp4_g256)
    recipe.group(down, shape=params[down].shape)
    recipe.assign((gate, up, down), activation_policy="AllowA8")


def _pack_layers(recipe, *, spark):
    cfg = recipe.model.config
    recipe.place("text/*", (0,))
    recipe.place("vision/*", (1,))
    recipe.place("dspark/*", (2, 0))
    recipe.place("proposal/*", (2, 3))
    main = cfg["num_hidden_layers"]
    for layer in range(main + cfg["num_nextn_predict_layers"]):
        if layer < main:
            prefix = f"text/layers/{layer}/"
            placement = (3, layer)
            recipe.place(prefix + "*", placement)
            recipe.group((prefix + "attn/wq_a", prefix + "attn/wkv"))
            if layer in cfg["kv_source_layer_ids"] and cfg["compress_ratios"][layer] > 1:
                comp = prefix + "attn/compressor/"
                recipe.group((comp + "wkv", comp + "wgate"))
        else:
            # DSpark seeds the window from main hidden states independently of Q.
            prefix = f"dspark/layers/{layer - main}/"
            placement = (2, 0)
        shared = prefix + "ffn/shared_experts/"
        recipe.group((shared + "w1", shared + "w3"))
        if not spark:
            _fp4_experts(recipe, prefix + "ffn/experts/", placement)

    for layer in cfg["engram_layer_ids"]:
        recipe.place(f"text/layers/{layer}/engram/embed", (4, layer))


def _configure(model, recipe, base, exl3=None):
    if model.config["architectures"] != [ARCH]:
        raise ValueError("expected DeepSeek V4.1 Flash")
    fields, banks, summary = _manifest(base, exl3)
    spark = exl3 is not None
    identities = {"base": _source_identity(base)}
    if spark:
        identities["exl3"] = _source_identity(exl3)
        tokenizer = identities["exl3"].get("tokenizer.json")
        if tokenizer and tokenizer != identities["base"].get("tokenizer.json"):
            raise ValueError("EXL3 tokenizer differs from base")
    else:
        recipe.provenance.update(quantize_fp4_g256="lp3.0", quantize_fp8_row="pow2_zero_clip")
    recipe.provenance.update(
        mapping="deepseek_v41",
        accounting=summary,
        source_sha256=identities,
        default_proposal_format=FP8,
    )
    for field in fields:
        name = field.name
        if name in banks:
            bank = banks[name]
            bank.validate_headers()
            layout = "exl3_tile_kmajor_v1" if name.endswith("/w2") else "exl3_tile_nmajor_v1"
            recipe.assign(
                name,
                format=bank.source.encoding(),
                layout=layout,
                source=bank.source,
                method=bank.import_exl3,
                activation_policy="AllowA8",
            )
            # Each EXL3 projection has its own input and output transforms.
            recipe.group(name, shape=field.shape)
            continue
        _validate_headers(base, field)
        if field.kind == "block":
            recipe.assign(
                name,
                format="mxfp8" if spark else FP8,
                method=import_encoded if spark else quantize_fp8_row,
                activation_policy="AllowA8",
            )
            if len(field.shape) == 3:
                recipe.group(name, shape=field.shape)
        elif field.kind == "table":
            layout = "row_paged_g32_4k_v1" if spark else "row_interleaved_mxfp8_v1"
            recipe.assign(name, format="mxfp8", layout=layout, method=import_encoded)

    recipe.share("dspark/token_embedding", "text/token_embedding")
    recipe.share("dspark/output_head", "text/output_head")
    add_official_proposal(recipe)
    _pack_layers(recipe, spark=spark)


def deepseek_v41_spark_exl3(model, recipe, sources):
    _configure(model, recipe, sources["base"], sources["exl3"])


def deepseek_v41_f4f8(model, recipe, sources):
    _configure(model, recipe, sources["base"])
