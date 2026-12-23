"""DeepSeek V4.1 Flash 1214 full-model conversion.

Usage with the official checkpoint

    --model OFFICIAL --recipe deepseek_v41_f4f8
    --model OFFICIAL --recipe deepseek_v41_spark_exl3 --source exl3=EXL3

All recipes include vision and DSpark. validate_manifests needs only source metadata.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from math import prod

import torch

from .methods import QuantizationStats, fp8_row_maxabs, import_encoded
from .model import Model, Parameter
from .quantization.fp4_g256 import quantize_fp4_g256
from .quantization.lp_quant import estimate_top01_threshold
from .resources import TOKENIZER_RESOURCES, load_resources
from .engram_resources import bake_engram_resources
from .sources.exl3 import expert_banks
from .sources.logical import EncodedRows, LogicalSource
from .sources.safetensors import tensor_source

ARCH = "DeepseekV41ForCausalLM"
FP4 = "fp4_e2m1_g256_fp32"


@dataclass(frozen=True)
class Field:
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
        path = self.key.removesuffix(".weight").replace(".{}.", ".").replace(".", "/")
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
                yield prefix + ".weight", (n, k // 2), ("I8",)
                yield prefix + ".scale", (n, k // 32), ("F8_E8M0",)
        elif self.kind in ("block", "table"):
            n, k = self.shape
            yield self.key + ".weight", self.shape, ("F8_E4M3",)
            yield (
                self.key + ".scale",
                (n if self.kind == "table" else n // 32, k // 32),
                ("F8_E8M0",),
            )
        else:
            # The confidence projection is BF16 in the official checkpoint,
            # and materializes in FP32 for inference.
            if ".confidence_head." in self.key:
                types = ("BF16", "F32")
            elif ".hc_" in self.key or self.kind == "fp32":
                types = ("F32",)
            else:
                types = ("BF16",)
            yield self.key, self.shape, types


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
        or not main
        or not draft
        or t["n_shared_experts"] != 1
        or t["engram_head_dim"] != 256
        or len(t["compress_ratios"]) != main + draft
        or len(tables) != len(t["engram_layer_ids"])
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
            yield Field(p + f"hc_{role}_fn", (mix, hc * h))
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
        yield Field(a + "wo_a", (groups * out, heads * dim // groups), "block")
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
            for side in ("q", "k"):
                yield Field(p + f"engram.{side}_weight", (hc, h))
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
            yield Field(p + "confidence_head.proj.weight", (1, h + rank), "fp32")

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
        for key, shape, types in field.tensors():
            expected_bytes += prod(shape) * {"BF16": 2, "F32": 4}.get(types[0], 1)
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
    for name, shape, dtypes in field.tensors():
        info = store.describe(name)
        size = {"BF16": 2, "F32": 4}.get(info.dtype, 1)
        if info.shape != shape or info.dtype not in dtypes or info.bytes != prod(shape) * size:
            raise ValueError(f"{name}: expected {dtypes} {shape}, got {info.dtype} {info.shape}")


def _mxfp8_source(store, field):
    n, k = field.shape
    repeat = 1 if field.kind == "table" else 32
    if n % repeat or k % 32:
        raise ValueError(f"{field.key}: incomplete MXFP8 blocks")

    def encoded(begin, end):
        codes = store.read_flat(field.key + ".weight", begin * k, end * k).view(torch.uint8)
        first, last = begin // repeat, (end + repeat - 1) // repeat
        scales = store.read_flat(field.key + ".scale", first * (k // 32), last * (k // 32))
        scales = scales.reshape(-1, k // 32)
        if repeat > 1:
            offset = begin % repeat
            scales = scales.repeat_interleave(repeat, dim=0)[offset : offset + end - begin]
        return EncodedRows("mxfp8", codes.reshape(-1, k), scales)

    def read(begin, end):
        words = encoded(begin // k, (end + k - 1) // k)
        codes = words.codes.view(torch.float8_e4m3fn).float().reshape(-1, k // 32, 32)
        values = codes * torch.exp2(words.scales.float() - 127).unsqueeze(-1)
        return values.flatten()[begin % k : begin % k + end - begin]

    return LogicalSource(
        field.shape, f"{store.path}:{field.key}", read, encoded, encoded_format="mxfp8"
    )


def _expert_source(store, field):
    _, n, k = field.shape

    def encoded(begin, end):
        expert, row = divmod(begin, n)
        stop = row + end - begin
        if stop > n:
            raise ValueError("MXFP4 source read crosses an expert boundary")
        key = field.key.format(expert)
        codes = store.read_flat(key + ".weight", row * (k // 2), stop * (k // 2))
        scales = store.read_flat(key + ".scale", row * (k // 32), stop * (k // 32))
        return EncodedRows(
            "mxfp4", codes.view(torch.uint8).reshape(-1, k // 2), scales.reshape(-1, k // 32)
        )

    def read(begin, end):
        raise ValueError("routed MXFP4 conversion requires original group scales")

    return LogicalSource(
        field.shape, f"{store.path}:{field.key}", read, encoded, encoded_format="mxfp4"
    )


def build_model(
    base, *, components=("text", "vision", "dspark"), companions=None, resource_overrides=None
):
    if set(components) != {"text", "vision", "dspark"} or companions:
        raise ValueError(
            "DeepSeek V4.1 recipes require text,vision,dspark from the official checkpoint"
        )
    config = base.config
    cfg = dict(config["text_config"], architectures=[ARCH])
    for key in ("image_token_id", "bos_token_id", "eos_token_id", "pad_token_id"):
        cfg[key] = config[key]
    refs, data, count, special = load_resources(
        base.root,
        vocab_size=cfg["vocab_size"],
        roles={"text": (*TOKENIZER_RESOURCES, "chat_template.jinja")},
        overrides=resource_overrides,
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
        if field.kind == "expert":
            source = _expert_source(base, field)
        elif field.kind in ("block", "table"):
            source = _mxfp8_source(base, field)
        else:
            source = tensor_source(base, field.key, field.shape)
        inputs = ()
        if field.kind in ("block", "expert") or (
            len(field.shape) == 2
            and field.key.endswith(".weight")
            and not field.key.endswith("embed.weight")
        ):
            inputs = (field.name + "/input",)
        model.add(
            Parameter(
                field.name,
                field.shape,
                source,
                inputs=inputs,
                direct_format="fp32" if field.kind == "fp32" else "bf16",
                residency=field.name.split("/")[0],
            )
        )
    return model


def requantize_mxfp4(request):
    """Decode the original low-nibble-first E2M1 codes once per bounded chunk."""
    source = request.source
    experts, n, k = request.target.shape
    if source.encoding() != "mxfp4" or request.target.format != FP4:
        raise ValueError("expected MXFP4 to FP4 G256 conversion")
    chunk = request.chunk_rows(k * 4)
    stats = QuantizationStats()
    levels = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=request.device,
        dtype=torch.float32,
    )

    def produce(output):
        total_rows = experts * n
        sample_rows = min(total_rows, max(16, (16384 + k - 1) // k))
        top01_thr = None
        if not (experts == 1 and n <= chunk and sample_rows == total_rows):
            parts = []
            for i in range(sample_rows):
                r = i * total_rows // sample_rows
                w = source.read_encoded(r, r + 1)
                if bool((w.scales == 255).any()):
                    raise ValueError(f"{source.label}: invalid UE8M0 scale")
                p_u8 = w.codes.to(request.device)
                nibs = torch.stack((p_u8 & 15, p_u8 >> 4), dim=-1)
                sc = torch.exp2(w.scales.to(request.device).float() - 127)
                vals = (levels[nibs.long()].reshape(1, -1, 32) * sc.unsqueeze(-1)).reshape(1, k)
                parts.append(vals)
            top01_thr = estimate_top01_threshold(torch.cat(parts))
        for matrix in range(experts):

            def read(begin, end):
                return source.read_encoded(matrix * n + begin, matrix * n + end)

            for begin, end, words in request.read_chunks(read, n, chunk):
                if bool((words.scales == 255).any()):
                    raise ValueError(f"{source.label}: invalid UE8M0 scale")
                packed = words.codes.to(request.device)
                nibbles = torch.stack((packed & 15, packed >> 4), dim=-1)
                scales = torch.exp2(words.scales.to(request.device).float() - 127)
                values = levels[nibbles.long()].reshape(end - begin, -1, 32)
                values = (values * scales.unsqueeze(-1)).reshape(end - begin, k)
                result, diag = quantize_fp4_g256(
                    values, scales, return_diagnostics=True, top01_threshold=top01_thr
                )
                stats.merge_diagnostics(diag)
                output.write_codes(begin, result.codes.cpu(), result.scales.cpu(), matrix=matrix)

    return request.job(produce=produce, statistics=stats)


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


def _configure(model, recipe, sources, routed):
    if model.config["architectures"] != [ARCH]:
        raise ValueError("expected DeepSeek V4.1 Flash")
    base = sources["base"]
    exl3 = sources["exl3"] if routed == "exl3" else None
    fields, banks, summary = _manifest(base, exl3)
    identities = {"base": _source_identity(base)}
    if exl3 is not None:
        identities["exl3"] = _source_identity(exl3)
        tokenizer = identities["exl3"].get("tokenizer.json")
        if tokenizer and tokenizer != identities["base"].get("tokenizer.json"):
            raise ValueError("EXL3 tokenizer differs from base")
    recipe.provenance.update(mapping="deepseek_v41", accounting=summary, source_sha256=identities)
    if routed == FP4:
        recipe.provenance.update(fp4_g256="lp3.0", fp8_row="pow2_zero_clip")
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
            )
        else:
            _validate_headers(base, field)
            if field.kind == "expert":
                recipe.assign(
                    name, format=routed, layout="row_group_scale_v1", method=requantize_mxfp4
                )
            elif field.kind == "block":
                recipe.assign(
                    name,
                    format="mxfp8" if exl3 else "fp8_e4m3fn_row_bf16",
                    method=import_encoded if exl3 else fp8_row_maxabs,
                    activation_policy="AllowA8",
                )
            elif field.kind == "table":
                layout = "row_paged_g32_4k_v1" if exl3 else "row_interleaved_mxfp8_v1"
                recipe.assign(name, format="mxfp8", layout=layout, method=import_encoded)
                recipe.place(name, (1,))
        if field.kind == "expert":
            # Preserve E on disk, including independent w1 and w3 transform domains.
            recipe.group(name, shape=field.shape)


def deepseek_v41_spark_exl3(model, recipe, sources):
    _configure(model, recipe, sources, "exl3")


def deepseek_v41_f4f8(model, recipe, sources):
    _configure(model, recipe, sources, FP4)
