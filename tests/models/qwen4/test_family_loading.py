"""Sparse two-layer artifact built with geometries registered in the RTX 5090 Op library."""

from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

from test_packed_prefill import fixture, text_resources
from tools.artifact.framing import HEADER, MAGIC
from tools.artifact.layouts import row_scale_geometry
from tools.artifact.schema import ResourceSpec, TensorSpec, plan_objects
from tools.artifact.writer import layout_directory


def dense(path, replay=False):
    h, streams, lowrank = 5120, 4, 640
    intermediate, vocab = 17408, 248320
    cfg = dict(
        architectures=["Qwen4ForCausalLM"],
        model_type="qwen4_text",
        hidden_act="silu",
        tie_word_embeddings=False,
        attention_bias=False,
        mamba_ssm_dtype="float32",
        hidden_size=h,
        vocab_size=vocab,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        hc_count=streams,
        hc_lowrank=lowrank,
        linear_num_key_heads=16,
        linear_num_value_heads=48,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_attention_heads=24,
        num_key_value_heads=4,
        head_dim=256,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_compress_ratio=4,
        indexer_budget=2048,
        intermediate_size=intermediate,
        num_hidden_layers=2,
        layer_types=["linear_attention", "full_attention"],
        ple_layer_ids=[],
        rope_parameters=dict(
            rope_type="default",
            rope_theta=10000,
            partial_rotary_factor=0.25,
            mrope_interleaved=True,
            mrope_section=[11, 11, 10],
        ),
    )
    resources = text_resources()
    specs = [ResourceSpec(name, len(value)) for name, value in resources.items()]
    bindings, uses = {}, []
    fp8 = "fp8_e4m3fn_row_bf16"

    def parameter(name, shape, edge=None, fmt="bf16"):
        specs.append(
            TensorSpec(
                name, shape, fmt, "row_scale_v1" if fmt == fp8 else "contiguous_le_v1"
            )
        )
        bindings[name] = {"object": name}
        if edge:
            uses.append(dict(parameter=name, input=edge, activation_policy="A16Only"))

    def packed(prefix, roles, edge, fmt=fp8):
        parent = prefix + "packed_" + roles[0][0]
        specs.append(
            TensorSpec(
                parent,
                (sum(n for _, n in roles), h),
                fmt,
                "row_scale_v1" if fmt == fp8 else "contiguous_le_v1",
            )
        )
        begin = 0
        for role, n in roles:
            key = prefix + role
            bindings[key] = {
                "parts": [{"object": parent, "range": [begin * h, (begin + n) * h]}]
            }
            uses.append(dict(parameter=key, input=edge, activation_policy="A16Only"))
            begin += n

    def hc(p, final=False):
        total = h * streams
        parameter(p + "norm", (total,))
        parameter(p + "down", (lowrank, total), p + "normalized_streams", fp8)
        parameter(p + "up", (total, lowrank), p + "lowrank_activation", fp8)
        if not final:
            parameter(p + "inject", (streams, total), p + "normalized_streams")

    def layer(p, gdn=False):
        hc(p + "attention_hc/")
        hc(p + "ffn_hc/")
        packed(
            p + "ffn/", [("gate", intermediate), ("up", intermediate)], p + "ffn_input"
        )
        parameter(p + "ffn/down", (h, intermediate), p + "ffn/product", fp8)
        if gdn:
            g = p + "gdn/"
            packed(
                g,
                [("query", 2048), ("key", 2048), ("value", 6144), ("z", 6144)],
                p + "attention_input",
            )
            packed(
                g,
                [("a_projection", 48), ("b_projection", 48)],
                p + "attention_input",
                "bf16",
            )
            parameter(g + "a_log", (48,), fmt="fp32")
            parameter(g + "dt_bias", (48,), fmt="fp32")
            parameter(g + "convolution", (4, 10240))
            parameter(g + "norm", (128,))
            parameter(g + "output", (h, 6144), g + "gated_output", fp8)
        else:
            q = p + "attention/"
            packed(
                q,
                [
                    ("key", 1024),
                    ("value", 1024),
                    ("index_key", 128),
                    ("query", 6144),
                    ("output_gate", 6144),
                    ("index_query", 512),
                ],
                p + "attention_input",
            )
            for role in ("query", "key", "index_query", "index_key"):
                parameter(
                    q + role + "_norm", (128 if role.startswith("index") else 256,)
                )
            parameter(q + "output", (h, 6144), q + "gated_output", fp8)

    for kind, edge in [("token_embedding", None), ("output_head", "text/final_hidden")]:
        parameter("text/" + kind, (vocab, h), edge, fp8)
        bindings["mtp/" + kind] = bindings["text/" + kind]
    uses.append(
        dict(
            parameter="mtp/output_head",
            input="mtp/final_hidden",
            activation_policy="A16Only",
        )
    )
    hc("text/final_hc/", True)
    hc("mtp/final_hc/", True)
    layer("text/layers/0/", True)
    layer("text/layers/1/")
    layer("mtp/layers/0/")
    for role, size in [("embedding", h), ("hidden", h * streams)]:
        parameter("mtp/pre_fc_" + role + "_norm", (size,))
        edge = (
            "normalized_embedding"
            if role == "embedding"
            else "normalized_hidden_streams"
        )
        parameter("mtp/fc_" + role, (h, h), "mtp/" + edge, fp8)
    components = dict(
        text=dict(config=cfg, resources={name: name for name in resources}),
        mtp=dict(
            target="text",
            config=dict(
                architectures=["Qwen4MTP"],
                model_type="qwen4_mtp",
                num_mtp_layers=1,
                mtp_layer_types=["full_attention"],
            ),
        ),
    )
    if replay:
        # The GDN fold Op registers 36- and 48-layer record banks for these heads.
        # Reuse the synthetic block's matrices and give each layer its own state.
        template = "text/layers/0/"
        references = [(k, v) for k, v in bindings.items() if k.startswith(template)]
        edges = [u for u in uses if u["parameter"].startswith(template)]
        for i in range(2, 37):
            prefix = f"text/layers/{i}/"
            cfg["layer_types"].append("linear_attention")
            bindings.update({k.replace(template, prefix): v for k, v in references})
            uses.extend(
                dict(
                    u,
                    parameter=u["parameter"].replace(template, prefix),
                    input=u["input"].replace(template, prefix),
                )
                for u in edges
            )
        cfg["num_hidden_layers"] = len(cfg["layer_types"])
    objects = plan_objects(specs)
    size = objects[-1].offset + objects[-1].bytes
    _, directory, offset = layout_directory(
        path.name,
        dict(
            objects=[o.to_json() for o in objects],
            components=components,
            bindings=bindings,
            uses=uses,
            metadata={},
            provenance={},
        ),
        size,
    )
    # Leave unused weight extents sparse. The sentinel FFN reads two distinct input coordinates.
    with path.open("wb") as out:
        out.write(HEADER.pack(MAGIC, len(directory), uuid4().bytes))
        out.write(directory)
        out.truncate(offset + size)
        for obj in objects:
            if obj.id in resources:
                out.seek(offset + obj.offset)
                out.write(resources[obj.id])
            elif obj.id == "mtp/fc_hidden":
                # Project coordinate zero of each independently normalized HC stream.
                out.seek(offset + obj.offset)
                out.write(b"\x38")
                out.seek(
                    offset
                    + obj.offset
                    + row_scale_geometry(fp8, obj.shape).scale_plane_offset
                )
                out.write(b"\x80\x3f")
            elif obj.id.endswith(("/ffn/packed_gate", "/ffn/down")):
                n, k = obj.shape
                rows = (
                    [(0, 0, 0x38), (n // 2, 1, 0x38)]
                    if obj.id.endswith("packed_gate")
                    else [(7, 0, 0xC0)]
                )
                scales = row_scale_geometry(fp8, obj.shape).scale_plane_offset
                for row, col, code in rows:
                    out.seek(offset + obj.offset + row * k + col)
                    out.write(bytes([code]))  # E4M3FN +1 or -2
                    out.seek(offset + obj.offset + scales + 2 * row)
                    out.write(b"\x80\x3f")  # BF16 unit scale


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.ninfer"
        if sys.argv[2].startswith("dense"):
            dense(path, replay=sys.argv[2] == "dense-gpu")
        else:
            fixture(path, legacy=True)
        sys.exit(subprocess.run([sys.argv[1], str(path), sys.argv[2]]).returncode)
