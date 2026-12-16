"""End-to-end synthetic tests for Qwen4 multi-precision n-gram table overrides (Q8 & BF16)."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_family_loading import dense as make_dense
from test_packed_prefill import fixture as make_base, text_resources
from tools.artifact.framing import HEADER, MAGIC
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter


def encode_q8_paged_stdlib(rows: int, width: int, shard_index: int, bad_scale: bool = False) -> bytes:
    """Pure-stdlib encoder for row_paged_g32_4k_v1 Q8_G32_FP16 test payloads."""
    groups = width // 32
    row_bytes = width + groups * 2
    rows_per_page = 4096 // row_bytes
    pages = (rows + rows_per_page - 1) // rows_per_page
    buf = bytearray(pages * 4096)
    for r in range(rows):
        page = r // rows_per_page
        slot = r % rows_per_page
        off = page * 4096 + slot * row_bytes
        for j in range(width):
            idx = r * width + j
            val = (idx * 31 + 7 + shard_index * 13) % 255 - 127
            buf[off + j] = val & 0xFF
        for g in range(groups):
            gidx = r * groups + g
            scale = (((gidx + shard_index * 5) % 19) - 9) * 0.0625
            struct.pack_into("<e", buf, off + width + g * 2, scale)
    if bad_scale and rows > 0:
        struct.pack_into("<H", buf, width, 0x7C00)  # +Inf
    return bytes(buf)


def encode_bf16_stdlib(rows: int, width: int, shard_index: int) -> bytes:
    """Pure-stdlib generator for nonzero finite BF16 test payloads."""
    out = bytearray(rows * width * 2)
    for idx in range(rows * width):
        word = ((idx * 131 + 17 + shard_index * 53) & 0x7EFF) | ((idx & 1) << 15)
        if (word & 0x7FFF) == 0:
            word = 0x3F80
        struct.pack_into("<H", out, idx * 2, word)
    return bytes(out)

CONTROLS = struct.pack("<35q", 1, 3, 5, *([1] * 16), *range(16))
CONTROLS_TP2 = struct.pack("<35q", 1, 3, 5, *([2] * 16), *[2 * i for i in range(16)])


def make_tp2_base(path: Path):
    """Minimal TP2-compatible Qwen4 fixture with 2 disjoint 16x128 PLE shards."""
    h, vocab = 128, 258
    config = dict(
        architectures=["Qwen4MoeForCausalLM"],
        model_type="qwen4_moe_text",
        hidden_act="silu",
        output_gate_type="sigmoid",
        tie_word_embeddings=False,
        attention_bias=False,
        mamba_ssm_dtype="float32",
        norm_topk_prob=True,
        hidden_size=h,
        vocab_size=vocab,
        max_position_embeddings=128,
        rms_norm_eps=1e-6,
        hc_count=1,
        hc_lowrank=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=2,
        linear_value_head_dim=2,
        linear_conv_kernel_dim=4,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=2,
        indexer_n_heads=1,
        indexer_kv_heads=1,
        indexer_head_dim=2,
        indexer_compress_ratio=4,
        indexer_budget=16,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=h,
        shared_expert_intermediate_size=h,
        num_hidden_layers=1,
        layer_types=["indexed_attention"],
        ple_layer_ids=[0],
        ple_shard_shape=[16, 128],
        eos_token_id=256,
        split_ngram_parts=2,
        ple_embed_dim=2048,
        ngram_size=3,
        heads_per_ngram=8,
        ple_conv_kernel_size=4,
        ple_conv_dilation=1,
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000,
            partial_rotary_factor=1,
            mrope_interleaved=True,
            mrope_section=[1, 0, 0],
        ),
    )
    resources = text_resources()
    resources["ple_hash_controls"] = CONTROLS_TP2
    specs = [ResourceSpec(name, len(value)) for name, value in resources.items()]
    bindings, uses = {}, []

    def weight(name, shape, input_name=None, fmt="bf16"):
        specs.append(TensorSpec(name, shape, fmt, "contiguous_le_v1"))
        bindings[name] = {"object": name}
        if input_name:
            uses.append(dict(parameter=name, input=input_name, activation_policy="A16Only"))

    def hc(name, final=False):
        weight(name + "norm", (h,))
        weight(name + "down", (8, h), name + "normalized_streams")
        weight(name + "up", (h, 8), name + "lowrank_activation")
        if not final:
            weight(name + "inject", (1, h), name + "normalized_streams")

    layer = "text/layers/0/"
    weight("text/token_embedding", (vocab, h))
    weight("text/output_head", (vocab, h), "text/final_hidden")
    hc("text/final_hc/", final=True)
    hc(layer + "attention_hc/")
    hc(layer + "moe_hc/")
    attn = layer + "attention/"
    for part in ("query", "key", "value", "output_gate"):
        weight(attn + part, (4, h), layer + "attention_input")
    for part in ("index_query", "index_key"):
        weight(attn + part, (2, h), layer + "attention_input")
    for part in ("query_norm", "key_norm", "index_query_norm", "index_key_norm"):
        weight(attn + part, (2,))
    weight(attn + "output", (h, 4), attn + "gated_output")
    moe = layer + "moe/"
    weight(moe + "router", (2, h), layer + "moe_input")
    weight(moe + "shared_score", (1, h), layer + "moe_input")
    for part in ("shared/gate", "shared/up", "shared/down"):
        edge = moe + "shared/product" if part == "shared/down" else layer + "moe_input"
        weight(moe + part, (h, h), edge)
    for name, width in (("gu", 2 * h), ("down", h)):
        specs.append(TensorSpec(name, (2, width, h), "nvfp4", "batched_block_scale_k16_m128x4_v1"))
    for part, name, parts in (
        (
            "gate",
            "gu",
            [dict(object="gu", range=[e * 2 * h * h, e * 2 * h * h + h * h]) for e in range(2)],
        ),
        (
            "up",
            "gu",
            [
                dict(object="gu", range=[e * 2 * h * h + h * h, (e + 1) * 2 * h * h])
                for e in range(2)
            ],
        ),
        ("down", "down", [dict(object="down", range=[0, 2 * h * h])]),
    ):
        key = moe + "experts/" + part
        bindings[key] = {"parts": parts}
        uses.append(
            dict(
                parameter=key,
                input=moe + "experts/product" if part == "down" else layer + "moe_input",
                activation_policy="A16Only",
            )
        )
    ple = layer + "ple/"
    for name in ("key", "value"):
        weight(ple + name, (h, 2048), ple + "embedding")
    for name in ("norm_key", "norm_query", "norm_conv"):
        weight(ple + name, (h,))
    weight(ple + "convolution", (4, h))
    ple_parts = []
    for s in range(2):
        obj = f"table_{s}"
        specs.append(TensorSpec(obj, (16, 128), "nf4_g16_e4m3fn", "row_paged_g16_4k_v1"))
        ple_parts.append({"object": obj, "range": [0, 16 * 128]})
    bindings[ple + "table"] = {"parts": ple_parts}
    with ArtifactWriter(
        path,
        specs,
        components={"text": {"config": config, "resources": {n: n for n in resources}}},
        bindings=bindings,
        uses=uses,
    ) as writer:
        for name, obj in writer.by_id.items():
            data = resources.get(name)
            if data is None:
                if name in {"table_0", "table_1"}:
                    data = bytes(obj.bytes - 4) + struct.pack("<f", 1.0)
                elif name in {"gu", "down"}:
                    data = bytes(obj.bytes - 8) + struct.pack("<2f", 1.0, 1.0)
                else:
                    data = bytes(obj.bytes)
            writer.write_object(name, data)


def write_override(
    path: Path,
    *,
    fmt: str,
    layout: str,
    shards: int = 1,
    rows: int = 16,
    width: int = 160,
    target_arch: str = "Qwen4MoeForCausalLM",
    target_type: str = "qwen4_moe_text",
    override_kind: str = "ngram_table",
    controls: bytes = CONTROLS,
    extra_binding: bool = False,
    bad_q8_scale: bool = False,
):
    cfg = {
        "architectures": ["NInferTableOverride"],
        "model_type": "ninfer_table_override",
        "override_kind": override_kind,
        "target_architecture": target_arch,
        "target_model_type": target_type,
        "ple_layer_ids": [0],
        "ple_embed_dim": 16 * width,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": shards,
        "ple_shard_shape": [rows, width],
    }
    specs = [ResourceSpec("resource/text/ple_hash_controls", len(controls))]
    parts = []
    for s in range(shards):
        obj_id = f"weight/{s:06d}"
        specs.append(TensorSpec(obj_id, (rows, width), fmt, layout))
        parts.append({"object": obj_id, "range": [0, rows * width]})
    bindings = {"text/layers/0/ple/table": {"parts": parts}}
    if extra_binding:
        extra_id = f"weight/{shards:06d}"
        specs.append(TensorSpec(extra_id, (16,), "bf16", "contiguous_le_v1"))
        bindings["text/extra"] = {"object": extra_id}

    with ArtifactWriter(
        path,
        specs,
        components={
            "text": {
                "config": cfg,
                "resources": {"ple_hash_controls": "resource/text/ple_hash_controls"},
            }
        },
        bindings=bindings,
        metadata={"name": f"test-override-{fmt}"},
    ) as writer:
        writer.write_object("resource/text/ple_hash_controls", controls)
        for s in range(shards):
            obj_id = f"weight/{s:06d}"
            if fmt == "q8_g32_fp16":
                payload = encode_q8_paged_stdlib(rows, width, s, bad_scale=(bad_q8_scale and s == 0))
                writer.write_object(obj_id, payload)
            else:
                writer.write_object(obj_id, encode_bf16_stdlib(rows, width, s))
        if extra_binding:
            writer.write_object(f"weight/{shards:06d}", bytes(32))


def resegment_cross_row(source: Path, destination: Path):
    """Split a single-file BF16 override across two physical files mid-row."""
    with Artifact(source) as artifact:
        payload = artifact.read_range(0, artifact.payload_bytes)
        shard = artifact.by_id["weight/000000"]
        boundary = shard.offset + 320 + 73  # mid-row 1
        identity = artifact.artifact_id
    with source.open("rb") as f:
        header = f.read(32)
        root = json.loads(f.read(struct.unpack_from("<Q", header, 8)[0]))
    sizes = (boundary, len(payload) - boundary)
    root["files"] = [
        {"path": None, "payload_bytes": sizes[0]},
        {"path": f"{destination.name}.part-1", "payload_bytes": sizes[1]},
    ]
    directory = json.dumps(root).encode()
    pos = 0
    for i, size in enumerate(sizes):
        target = destination if i == 0 else destination.parent / f"{destination.name}.part-{i}"
        with target.open("wb") as out:
            if i == 0:
                out.write(HEADER.pack(MAGIC, len(directory), identity))
                out.write(directory)
                pad = (4096 - out.tell() % 4096) % 4096
                out.write(b"\x00" * pad)
            else:
                out.write(struct.pack("<8sQ16s", b"NINPRT\x00\x03", i, identity))
                out.write(b"\x00" * (4096 - 32))
            out.write(payload[pos : pos + size])
        pos += size


def run(executable: str, *args: str):
    res = subprocess.run([executable, *args], capture_output=True, text=True)
    if res.returncode == 77:
        raise SystemExit(77)
    if res.returncode != 0:
        raise AssertionError(
            f"command failed ({res.returncode}): {args}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def main():
    executable, mode = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="ninfer-ngram-override-") as tmp:
        root = Path(tmp)
        base = root / "base.ninfer"
        make_base(base)
        q8 = root / "q8.ninfer"
        bf16 = root / "bf16.ninfer"
        write_override(q8, fmt="q8_g32_fp16", layout="row_paged_g32_4k_v1")
        write_override(bf16, fmt="bf16", layout="contiguous_le_v1")

        if mode == "--gpu":
            run(executable, "verify-q8-gpu", str(base), str(q8))
            run(executable, "verify-bf16-gpu", str(base), str(bf16))
            tp2_base = root / "tp2_base.ninfer"
            make_tp2_base(tp2_base)
            tp2_q8 = root / "tp2_q8.ninfer"
            tp2_bf16 = root / "tp2_bf16.ninfer"
            write_override(
                tp2_q8,
                fmt="q8_g32_fp16",
                layout="row_paged_g32_4k_v1",
                shards=2,
                rows=16,
                width=128,
                controls=CONTROLS_TP2,
            )
            write_override(
                tp2_bf16,
                fmt="bf16",
                layout="contiguous_le_v1",
                shards=2,
                rows=16,
                width=128,
                controls=CONTROLS_TP2,
            )
            run(executable, "verify-q8-dist-gpu", str(tp2_base), str(tp2_q8))
            run(executable, "verify-bf16-dist-gpu", str(tp2_base), str(tp2_bf16))
            print("Qwen4 n-gram override single & distributed GPU Device parity checks passed")
            return

        # Host & Disk parity (including resegmented multi-file BF16)
        run(executable, "verify-q8", str(base), str(q8))
        run(executable, "verify-bf16", str(base), str(bf16))
        bf16_split = root / "bf16_split.ninfer"
        resegment_cross_row(bf16, bf16_split)
        run(executable, "verify-bf16", str(base), str(bf16_split))

        # Rejection checks
        run(executable, "reject-as-base", str(q8))
        bad_arch = root / "bad_arch.ninfer"
        write_override(
            bad_arch,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            target_arch="Qwen4ExpForCausalLM",
        )
        run(executable, "reject-override", str(base), str(bad_arch))

        bad_kind = root / "bad_kind.ninfer"
        write_override(
            bad_kind,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            override_kind="other_table",
        )
        run(executable, "reject-override", str(base), str(bad_kind))

        bad_ctrl = root / "bad_ctrl.ninfer"
        write_override(
            bad_ctrl,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            controls=struct.pack("<35q", 2, 3, 5, *([1] * 16), *range(16)),
        )
        run(executable, "reject-override", str(base), str(bad_ctrl))

        bad_rows = root / "bad_rows.ninfer"
        write_override(
            bad_rows, fmt="q8_g32_fp16", layout="row_paged_g32_4k_v1", rows=17
        )
        run(executable, "reject-override", str(base), str(bad_rows))

        bad_extra = root / "bad_extra.ninfer"
        write_override(
            bad_extra,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            extra_binding=True,
        )
        run(executable, "reject-override", str(base), str(bad_extra))

        bad_scale = root / "bad_scale.ninfer"
        write_override(
            bad_scale,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            bad_q8_scale=True,
        )
        run(executable, "reject-q8-bad-scale", str(base), str(bad_scale))

        # Dense no-PLE Qwen4 must reject any override
        dense_base = root / "dense.ninfer"
        make_dense(dense_base)
        run(executable, "reject-override", str(dense_base), str(q8))
        print("Qwen4 n-gram override Host/Disk parity & validation checks passed")


if __name__ == "__main__":
    main()
