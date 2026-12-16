import json
from math import prod
from pathlib import Path
from types import SimpleNamespace

import pytest
from safetensors.torch import load_file, save_file
import torch

from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.__main__ import main
from tools.convert.model import Model, Parameter
from tools.convert.official_recipes import qwen4_35b_a3b
from tools.convert.pipeline import convert
from tools.convert.qwen4 import Builder, bank_source, build_model, text_config
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source
from tools.convert.sources.safetensors import SafetensorsSource


class Checkpoint:
    path = Path("memory")

    def __init__(self, tensors):
        self.tensors = tensors

    def describe(self, name):
        return SimpleNamespace(shape=tuple(self.tensors[name].shape), dtype="BF16")

    def read_flat(self, name, begin=0, end=None):
        return self.tensors[name].flatten()[begin:end]


def test_qsa_q_gate_rows_and_gdn_conv_axes():
    cfg = dict(
        hidden_size=2,
        head_dim=2,
        num_attention_heads=3,
        num_key_value_heads=1,
        indexer_n_heads=2,
        indexer_head_dim=2,
        indexer_kv_heads=1,
        linear_num_key_heads=1,
        linear_key_head_dim=2,
        linear_num_value_heads=2,
        linear_value_head_dim=2,
        linear_conv_kernel_dim=4,
    )
    shapes = {
        "self_attn.q_proj.weight": (12, 2),
        "self_attn.k_proj.weight": (2, 2),
        "self_attn.v_proj.weight": (2, 2),
        "self_attn.o_proj.weight": (2, 6),
        "self_attn.indexer.index_qk_proj.weight": (6, 2),
        "self_attn.q_norm.weight": (2,),
        "self_attn.k_norm.weight": (2,),
        "self_attn.indexer.q_layernorm.weight": (2,),
        "self_attn.indexer.k_layernorm.weight": (2,),
        "linear_attn.in_proj_qkv.weight": (8, 2),
        "linear_attn.in_proj_z.weight": (4, 2),
        "linear_attn.in_proj_a.weight": (2, 2),
        "linear_attn.in_proj_b.weight": (2, 2),
        "linear_attn.out_proj.weight": (2, 4),
        "linear_attn.conv1d.weight": (8, 1, 4),
        "linear_attn.A_log": (2,),
        "linear_attn.dt_bias": (2,),
        "linear_attn.norm.weight": (2,),
    }
    store = Checkpoint(
        {
            key: torch.arange(prod(shape)).bfloat16().reshape(shape)
            for key, shape in shapes.items()
        }
    )
    model = Model({"text": {"config": cfg}})
    builder = Builder(model, store, cfg)
    builder.qsa("text/", "")
    builder.qsa("mtp/", "", mtp=True)
    builder.gdn("text/", "")
    query = model.parameters["text/attention/query"].source.values().reshape(-1, 2)
    gate = model.parameters["text/attention/output_gate"].source.values().reshape(-1, 2)
    assert query[:, 0].tolist() == [0, 2, 8, 10, 16, 18]
    assert gate[:, 0].tolist() == [4, 6, 12, 14, 20, 22]
    mtp_order = ("key", "value", "index_key", "query", "output_gate", "index_query")
    assert tuple("mtp/attention/" + role for role in mtp_order) in model.packing_groups
    conv = model.parameters["text/gdn/convolution"].source.values().reshape(4, 8)
    assert torch.equal(conv, store.tensors["linear_attn.conv1d.weight"][:, 0, :].T)
    assert model.parameters["text/gdn/a_log"].direct_format == "fp32"
    assert model.parameters["text/gdn/dt_bias"].direct_format == "fp32"
    replacement = Checkpoint(
        {name: values + 1 for name, values in store.tensors.items()}
    )
    assert torch.equal(
        model.source("text/attention/query", replacement).values().reshape(-1, 2),
        query + 1,
    )
    assert torch.equal(
        model.source("text/gdn/convolution", replacement).values().reshape(4, 8),
        conv + 1,
    )


def test_expert_source_splits_gate_up_and_preserves_down():
    values = torch.arange(48).bfloat16().reshape(3, 4, 4)
    down = torch.arange(-24, 0).bfloat16().reshape(3, 4, 2)
    store = Checkpoint({"gate_up": values, "down": down})
    for role, begin in (("gate", 0), ("up", 2)):
        source = bank_source(store, "gate_up", (3, 2, 4), role)
        expected = values[:, begin : begin + 2].contiguous().flatten()
        assert torch.equal(source.values(), expected)
        assert torch.equal(source.values(5, 17), expected[5:17])
    source = bank_source(store, "down", tuple(down.shape), "down")
    assert torch.equal(source.values(), down.flatten())
    assert torch.equal(source.values(5, 17), down.flatten()[5:17])
    with pytest.raises(ValueError, match="unsupported expert bank role 'router'"):
        bank_source(store, "down", tuple(down.shape), "router")


def test_text_config_accepts_official_qwen4_and_legacy_qwen4_exp():
    base = {
        "text_config": {
            "hidden_size": 2048,
            "vocab_size": 248320,
            "num_hidden_layers": 4,
            "max_position_embeddings": 1048576,
            "hc_count": 4,
            "hc_lowrank": 256,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 32,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_compress_ratio": 4,
            "indexer_budget": 2048,
            "num_experts": 256,
            "num_experts_per_tok": 8,
            "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512,
            "ple_embed_dim": 2048,
            "ngram_size": 3,
            "heads_per_ngram": 8,
            "split_ngram_parts": 128,
            "ple_conv_kernel_size": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "ple_layer_ids": [2],
            "eos_token_id": 248044,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000000,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        }
    }
    for family, kind in (("Qwen4Moe", "qwen4_moe"), ("Qwen4Exp", "qwen4_exp")):
        for suffix in ("ForConditionalGeneration", "ForCausalLM"):
            cfg = text_config({"architectures": [family + suffix], **base})
            assert cfg["architectures"] == [family + "ForCausalLM"]
            assert cfg["model_type"] == kind + "_text"
            assert cfg["layer_types"][-1] == "indexed_attention"
            assert cfg["ple_layer_ids"] == [1]
            assert cfg["ple_conv_dilation"] == 3
            assert cfg["norm_topk_prob"] is True


@pytest.fixture
def qwen4_checkpoint(tmp_path):
    h, c, r, vocab = 128, 4, 32, 16
    cfg = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": dict(
            hidden_size=h,
            vocab_size=vocab,
            num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"],
            max_position_embeddings=256,
            eos_token_id=0,
            hc_count=c,
            hc_lowrank=r,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            linear_key_head_dim=32,
            linear_value_head_dim=32,
            linear_conv_kernel_dim=4,
            indexer_n_heads=4,
            indexer_kv_heads=1,
            indexer_head_dim=8,
            indexer_compress_ratio=4,
            indexer_budget=32,
            num_experts=3,
            num_experts_per_tok=2,
            moe_intermediate_size=128,
            shared_expert_intermediate_size=64,
            ple_embed_dim=256,
            ple_layer_ids=[2],
            ngram_size=3,
            heads_per_ngram=1,
            split_ngram_parts=2,
            ple_conv_kernel_size=4,
            rope_parameters=dict(
                rope_type="default",
                rope_theta=10000000,
                partial_rotary_factor=0.5,
                mrope_interleaved=True,
                mrope_section=[1, 1, 2],
            ),
            mtp=dict(
                num_hidden_layers=1,
                layer_types=["full_attention"],
                hybrid=True,
                rope_theta=10000000,
            ),
        ),
        "vision_config": dict(
            model_type="qwen4_moe_vision",
            hidden_size=128,
            depth=1,
            intermediate_size=128,
            in_channels=3,
            num_heads=4,
            patch_size=8,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=h,
            num_position_embeddings=16,
            hidden_act="gelu_pytorch_tanh",
        ),
    }
    root = tmp_path / "hf"
    compat = root / "tokenizer-compat"
    compat.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps(cfg))
    (root / "tokenizer_config.json").write_text("unused source tokenizer config")
    (compat / "tokenizer.json").write_text('{"model":{"vocab":{"a":0,"b":1}}}')
    (compat / "tokenizer_config.json").write_text("{}")
    (compat / "chat_template.jinja").write_text("compat {{ messages }}")
    (root / "generation_config.json").write_text('{"eos_token_id":0}')
    for role in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (root / role).write_text(
            '{"patch_size":8,"temporal_patch_size":2,"merge_size":2}'
        )

    shapes = {
        "model.language_model.embed_tokens.weight": (vocab, h),
        "lm_head.weight": (vocab, h),
        "mtp.pre_fc_norm_embedding.weight": (h,),
        "mtp.pre_fc_norm_hidden.weight": (c * h,),
        "mtp.fc_embedding.weight": (h, h),
        "mtp.fc_hidden.weight": (h, h),
    }

    def add(prefix, values):
        shapes.update({prefix + "." + name: shape for name, shape in values.items()})

    def hc(prefix, inject=False):
        add(
            prefix,
            {
                "hc_norm.weight": (c * h,),
                "input_mix_weight_down.weight": (r, c * h),
                "input_mix_weight_up.weight": (c * h, r),
            },
        )
        if inject:
            add(prefix, {"block_inject_weight.weight": (c, c * h)})

    hc("model.language_model.hyper_connection_mixer")
    hc("mtp.hyper_connection_mixer")
    for prefix in (
        "model.language_model.layers.0",
        "model.language_model.layers.1",
        "mtp.layers.0",
    ):
        hc(prefix + ".attn_hyper_connection", inject=True)
        hc(prefix + ".mlp_hyper_connection", inject=True)
        add(
            prefix + ".mlp",
            {
                "experts.gate_up_proj": (3, 256, h),
                "experts.down_proj": (3, h, 128),
                "gate.weight": (3, h),
                "shared_expert_gate.weight": (1, h),
                "shared_expert.gate_proj.weight": (64, h),
                "shared_expert.up_proj.weight": (64, h),
                "shared_expert.down_proj.weight": (h, 64),
            },
        )
    add(
        "model.language_model.layers.0.linear_attn",
        {
            "in_proj_qkv.weight": (256, h),
            "conv1d.weight": (256, 1, 4),
            "in_proj_z.weight": (128, h),
            "in_proj_a.weight": (4, h),
            "in_proj_b.weight": (4, h),
            "out_proj.weight": (h, 128),
            "norm.weight": (32,),
            "A_log": (4,),
            "dt_bias": (4,),
        },
    )
    for prefix in ("model.language_model.layers.1.self_attn", "mtp.layers.0.self_attn"):
        add(
            prefix,
            {
                "q_proj.weight": (128, h),
                "k_proj.weight": (32, h),
                "v_proj.weight": (32, h),
                "o_proj.weight": (h, 64),
                "indexer.index_qk_proj.weight": (40, h),
                "q_norm.weight": (16,),
                "k_norm.weight": (16,),
                "indexer.q_layernorm.weight": (8,),
                "indexer.k_layernorm.weight": (8,),
            },
        )
    ple = "model.language_model.layers.1.ple"
    add(
        ple,
        {
            "key_proj.weight": (c * h, 256),
            "value_proj.weight": (h, 256),
            "norm_key.weight": (c * h,),
            "norm_query.weight": (c * h,),
            "norm_conv.weight": (c * h,),
            "conv1d.weight": (c * h, 1, 4),
            "ple_embedding.ngram_embedding.shard_0.weight": (54, 128),
            "ple_embedding.ngram_embedding.shard_1.weight": (54, 128),
        },
    )
    add(
        "model.visual",
        {
            "patch_embed.proj.weight": (128, 3, 2, 8, 8),
            "patch_embed.proj.bias": (128,),
            "pos_embed.weight": (16, 128),
            "blocks.0.attn.qkv.weight": (384, 128),
            "blocks.0.attn.qkv.bias": (384,),
            "blocks.0.attn.proj.weight": (128, 128),
            "blocks.0.attn.proj.bias": (128,),
            "blocks.0.mlp.linear_fc1.weight": (128, 128),
            "blocks.0.mlp.linear_fc1.bias": (128,),
            "blocks.0.mlp.linear_fc2.weight": (128, 128),
            "blocks.0.mlp.linear_fc2.bias": (128,),
            "blocks.0.norm1.weight": (128,),
            "blocks.0.norm1.bias": (128,),
            "blocks.0.norm2.weight": (128,),
            "blocks.0.norm2.bias": (128,),
            "merger.norm.weight": (128,),
            "merger.norm.bias": (128,),
            "merger.linear_fc1.weight": (512, 512),
            "merger.linear_fc1.bias": (512,),
            "merger.linear_fc2.weight": (h, 512),
            "merger.linear_fc2.bias": (h,),
        },
    )
    rng = torch.Generator().manual_seed(73)
    tensors = {}
    for name, shape in shapes.items():
        if name.startswith("model.visual.") and len(shape) >= 2:
            # Keep the CPU grouped MSE search small while exercising Vision packing.
            values = torch.zeros(shape, dtype=torch.bfloat16)
            values[0] = torch.randn(shape[1:], generator=rng)
        else:
            values = torch.randn(shape, generator=rng).bfloat16()
        tensors[name] = values
    for key, values in (
        ("layer_multipliers", [1, 5, 7]),
        ("ngram_heads_vocab_sizes", [54, 54]),
        ("ngram_heads_offsets", [0, 54]),
    ):
        tensors[ple + ".ple_embedding." + key] = torch.tensor(values, dtype=torch.int64)
    save_file(tensors, root / "model.safetensors")
    return root


def test_official_qwen4_conversion(qwen4_checkpoint, tmp_path):
    root = qwen4_checkpoint
    destination = tmp_path / "qwen4.ninfer"
    override = tmp_path / "custom.jinja"
    override.write_text("custom {{ messages }}")
    main(
        [
            "--model",
            str(root),
            "--recipe",
            "qwen4_35b_a3b_a16",
            "--components",
            "text,vision,mtp",
            "--device",
            "cpu",
            "--out",
            str(destination),
            "--chat-template",
            str(override),
            "--proposal",
        ]
    )
    with Artifact(destination) as artifact:
        directory = artifact.directory
        text, vision, mtp = (
            directory.components[part] for part in ("text", "vision", "mtp")
        )
        assert text["config"]["model_type"] == "qwen4_moe_text"
        assert vision["config"]["model_type"] == "qwen4_moe_vision"
        assert mtp["config"]["architectures"] == ["Qwen4MoeMTP"]
        assert mtp["config"]["model_type"] == "qwen4_moe_mtp"
        assert text["proposal"] == {"domain": "full"}
        assert (
            artifact.read_object(text["resources"]["chat_template.jinja"])
            == override.read_bytes()
        )
        for role in ("tokenizer.json", "tokenizer_config.json"):
            assert (
                artifact.read_object(text["resources"][role])
                == (root / "tokenizer-compat" / role).read_bytes()
            )
        for component, roles in (
            (text, ("generation_config.json",)),
            (
                vision,
                (
                    "preprocessor_config.json",
                    "video_preprocessor_config.json",
                ),
            ),
        ):
            for role in roles:
                assert (
                    artifact.read_object(component["resources"][role])
                    == (root / role).read_bytes()
                )

        def parts(name):
            return binding_parts(directory.bindings[name], artifact.by_id)

        def parent(name):
            return artifact.object(parts(name)[0][0])

        def assert_packed(first, second, first_rows):
            weight = parent(first)
            split = first_rows * weight.shape[1]
            assert parts(first) == ((weight.id, 0, split),)
            assert parts(second) == ((weight.id, split, prod(weight.shape)),)

        policies = {
            use["parameter"]: use["activation_policy"] for use in directory.uses
        }
        fp8 = "fp8_e4m3fn_row_bf16"
        for name in ("token_embedding", "output_head"):
            assert parts("text/" + name) == parts("mtp/" + name)
            assert parent("text/" + name).format == fp8
        assert policies["text/output_head"] == policies["mtp/output_head"] == "A16Only"
        assert parent("proposal/head").shape == (16, 128)
        assert parent("proposal/head").format == "q4_g64_fp16"
        assert policies["proposal/head"] == "A16Only"
        for prefix in ("text/layers/1/", "mtp/layers/0/"):
            names = ("key", "value", "index_key", "query", "output_gate", "index_query")
            rows = (32, 32, 8, 64, 64, 32)
            qsa = parent(prefix + "attention/key")
            assert (qsa.format, qsa.shape) == (fp8, (sum(rows), 128))
            offset = 0
            for role, n in zip(names, rows):
                name = prefix + "attention/" + role
                assert parts(name) == ((qsa.id, offset * 128, (offset + n) * 128),)
                assert policies[name] == "AllowA8"
                offset += n
        for prefix in ("text/layers/0/", "text/layers/1/", "mtp/layers/0/"):
            for role in (
                "attention_hc/down",
                "moe_hc/up",
                "moe/shared/gate",
                "moe/shared/up",
                "moe/shared/down",
            ):
                assert parent(prefix + role).format == fp8
                assert policies[prefix + role] == "AllowA8"
            for role in ("attention_hc/inject", "moe/router", "moe/shared_score"):
                assert parent(prefix + role).format == "bf16"
                assert policies[prefix + role] == "A16Only"
            assert_packed(prefix + "moe/router", prefix + "moe/shared_score", 3)
            assert_packed(prefix + "moe/shared/gate", prefix + "moe/shared/up", 64)
            assert (
                parent(prefix + "attention_hc/down").id
                != parent(prefix + "attention_hc/inject").id
            )
            for role in ("gate", "up", "down"):
                name = prefix + "moe/experts/" + role
                bank = parent(name)
                assert bank.format == "nvfp4"
                assert bank.layout == "batched_block_scale_k16_m128x4_v1"
                assert bank.shape == (
                    (3, 128, 128) if role == "down" else (3, 256, 128)
                )
                assert policies[name] == "A16Only"
            gate_up = parent(prefix + "moe/experts/gate")
            width = 128 * 128
            for half, role in enumerate(("gate", "up")):
                assert parts(prefix + "moe/experts/" + role) == tuple(
                    (gate_up.id, i * width, (i + 1) * width) for i in range(half, 6, 2)
                )
        for role in ("query", "key", "value", "z", "output"):
            name = "text/layers/0/gdn/" + role
            assert parent(name).format == fp8
            assert policies[name] == "AllowA8"
        assert parent("text/layers/0/gdn/a_projection").format == "bf16"
        assert parent("text/layers/0/gdn/a_log").format == "fp32"
        assert parent("text/layers/1/ple/key").format == "bf16"
        assert_packed("text/layers/1/ple/key", "text/layers/1/ple/value", 512)
        for parent_id, start, end in parts("text/layers/1/ple/table"):
            shard = artifact.object(parent_id)
            assert (shard.format, shard.layout, shard.shape) == (
                "nf4_g16_e4m3fn",
                "row_paged_g16_4k_v1",
                (54, 128),
            )
            assert (start, end) == (0, 54 * 128)
        assert parent("vision/patch_embedding").format == "q6_g64_fp16"
        assert policies["vision/patch_embedding"] == "A16Only"
        for name in ("mtp/fc_embedding", "mtp/fc_hidden", "text/final_hc/down"):
            assert parent(name).format == fp8
            assert policies[name] == "AllowA8"


def test_official_qwen4_text_only_has_no_proposal(qwen4_checkpoint, tmp_path):
    destination = tmp_path / "text.ninfer"
    override = tmp_path / "custom.jinja"
    override.write_text("custom {{ messages }}")
    args = [
        "--model",
        str(qwen4_checkpoint),
        "--recipe",
        "qwen4_35b_a3b_a16",
        "--components",
        "text",
        "--device",
        "cpu",
        "--out",
        str(destination),
        "--chat-template",
        str(override),
    ]
    with pytest.raises(ValueError, match="proposal head requires mtp"):
        main([*args, "--proposal"])
    assert not destination.exists()
    main(args)
    with Artifact(destination) as artifact:
        assert "proposal" not in artifact.directory.components["text"]
        assert "proposal/head" not in artifact.directory.bindings


def test_qwen4_rejects_conflicting_chat_template_options(tmp_path, capsys):
    with pytest.raises(SystemExit) as error:
        main(
            [
                "--model",
                str(tmp_path),
                "--recipe",
                "qwen4_35b_a3b_a16",
                "--out",
                str(tmp_path / "model.ninfer"),
                "--chat-template",
                str(tmp_path / "custom.jinja"),
                "--resource",
                f"chat_template.jinja={tmp_path / 'other.jinja'}",
            ]
        )
    assert error.value.code == 2
    assert "provide only one chat_template.jinja override" in capsys.readouterr().err


def test_qwen4_a4_recipe_and_resource_defaults(qwen4_checkpoint, tmp_path):
    root = qwen4_checkpoint
    with SafetensorsSource(root) as base:
        templates = Path(__file__).resolve().parents[2] / "tools/chat_templates"
        formal = templates / "qwen4.jinja"
        components = ("text", "mtp")
        expected = formal
        if formal.is_file():
            model = build_model(base, components=components)
        else:
            with pytest.raises(FileNotFoundError) as error:
                build_model(base, components=components)
            assert Path(error.value.filename) == formal
            expected = tmp_path / "custom.jinja"
            expected.write_text("custom {{ messages }}")
            model = build_model(
                base,
                components=components,
                resource_overrides={"chat_template.jinja": expected},
            )
        assert (
            model.resources["resource/text/chat_template.jinja"]
            == expected.read_bytes()
        )
        recipe = Recipe(model)
        qwen4_35b_a3b(model, recipe, {})
        expert_inputs = [key for key in recipe.policies if "/moe/experts/" in key[0]]
        assert len(expert_inputs) == 9
        assert all(recipe.policies[key] == "AllowA4" for key in expert_inputs)
        with pytest.raises(
            ValueError, match="provide an activation divisor for AllowA4"
        ):
            recipe.prepare(device="cpu")
        for key in expert_inputs:
            recipe.use(*key, auxiliaries={"activation_input_divisor": 7.0})
        uses = recipe.prepare(device="cpu").uses
        assert (
            sum(
                use["activation_policy"] == "AllowA4" and bool(use["auxiliaries"])
                for use in uses
            )
            == 9
        )

        base.config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        legacy = build_model(base, components=("text", "vision", "mtp"))
        assert legacy.config["architectures"] == ["Qwen4ExpForCausalLM"]
        assert legacy.components["vision"]["config"]["model_type"] == "qwen4_exp_vision"
        assert legacy.components["mtp"]["config"]["architectures"] == ["Qwen4ExpMTP"]
        assert legacy.components["mtp"]["config"]["model_type"] == "qwen4_exp_mtp"
        assert (
            legacy.resources["resource/text/chat_template.jinja"]
            == (templates / "qwen3_8_flash_next.jinja").read_bytes()
        )
        recipe = Recipe(legacy)
        prefix = "text/layers/1/attention/"
        recipe.assign(
            (prefix + "query", prefix + "output_gate"),
            format="q8_g32_fp16",
            method="grouped_mse",
        )
        plan = recipe.prepare(device="cpu")
        for roles, format in (
            (("query", "output_gate"), "q8_g32_fp16"),
            (("key", "value", "index_query", "index_key"), "bf16"),
        ):
            expected = tuple(prefix + role for role in roles)
            (job,) = [job for job in plan.weights if job.parameters == expected]
            assert job.spec.format == format


@pytest.mark.parametrize("device", ("cpu", "cuda"))
def test_nvfp4_bank_bytes_match_independent_matrix_conversion(tmp_path, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    e, n, k = 3, 256, 128
    values = torch.randn(
        (e, n, k), generator=torch.Generator().manual_seed(818)
    ).bfloat16()
    values[0].zero_()
    values[1] *= 2.0**-21
    values[2, -1, -1] = -73.5

    def write(name, tensor, layout):
        model = Model({"text": {"config": {}}})
        model.add(Parameter("experts", tuple(tensor.shape), array_source(tensor, name)))
        recipe = Recipe(model)
        recipe.assign(
            "experts", format="nvfp4", method="stored_scale_mse", layout=layout
        )
        path = tmp_path / f"{name}.ninfer"
        convert(model, recipe, path, device=device, rows_per_chunk=2 * n)
        with Artifact(path) as artifact:
            parent = artifact.directory.bindings["experts"]["object"]
            return artifact.read_object(parent)

    bank = write("bank", values, "batched_block_scale_k16_m128x4_v1")
    matrices = [
        write(f"matrix{i}", values[i], "block_scale_k16_m128x4_v1") for i in range(e)
    ]
    code_bytes = n * k // 2
    scale_end = code_bytes + n * k // 16
    expected = b"".join(obj[:code_bytes] for obj in matrices)
    expected += b"".join(obj[code_bytes:scale_end] for obj in matrices)
    expected += b"".join(obj[scale_end:] for obj in matrices)
    assert bank == expected
    assert len({obj[scale_end:] for obj in matrices}) == e


def make_dense_checkpoint(root, architecture, count_key="num_mtp_layers"):
    cfg = json.loads((root / "config.json").read_text())
    cfg["architectures"] = [architecture]
    cfg["vision_config"]["model_type"] = "qwen4"
    raw = cfg["text_config"]
    raw.pop("mtp")
    raw[count_key] = 1
    raw["mtp_layer_types"] = ["full_attention"]
    raw["intermediate_size"] = 96
    for key in list(raw):
        if key.startswith(
            ("ple_", "ngram_", "moe_", "num_experts", "shared_expert")
        ) or key in ("heads_per_ngram", "split_ngram_parts", "eos_token_id"):
            del raw[key]
    (root / "config.json").write_text(json.dumps(cfg))
    weights = root / "model.safetensors"
    prefix = "model" if architecture == "Qwen4ForCausalLM" else "model.language_model"
    tensors = {
        k.replace("model.language_model.", prefix + "."): v
        for k, v in load_file(weights).items()
        if ".ple." not in k and (".mlp." not in k or k.startswith("model.visual."))
    }
    for layer in (prefix + ".layers.0", prefix + ".layers.1", "mtp.layers.0"):
        for role, shape in [
            ("gate", (96, 128)),
            ("up", (96, 128)),
            ("down", (128, 96)),
        ]:
            tensors[f"{layer}.mlp.{role}_proj.weight"] = torch.zeros(
                shape, dtype=torch.bfloat16
            )
    save_file(tensors, weights)


@pytest.mark.parametrize("count_key", ["num_mtp_layers", "mtp_num_hidden_layers"])
def test_dense_no_ple_mtp_mapping(qwen4_checkpoint, count_key):
    make_dense_checkpoint(qwen4_checkpoint, "Qwen4ForCausalLM", count_key)
    with SafetensorsSource(qwen4_checkpoint) as base:
        model = build_model(base, components=("text", "mtp", "vision"))
        text = model.components["text"]["config"]
        assert text["model_type"] == "qwen4_text" and text["output_gate_type"] == "silu"
        assert not text["ple_layer_ids"] and "eos_token_id" not in text
        assert model.components["vision"]["config"]["model_type"] == "qwen4_vision"
        assert model.components["mtp"]["config"]["layer_types"] == ["indexed_attention"]
        for p in ("text/layers/0/", "text/layers/1/", "mtp/layers/0/"):
            assert model.parameters[p + "ffn/down"].shape == (128, 96)
            assert (p + "ffn/gate", p + "ffn/up") in model.packing_groups
            assert p + "ffn_hc/inject" in model.parameters
        assert "ple_hash_controls" not in model.components["text"]["resources"]


@pytest.mark.parametrize(
    ("architecture", "components"),
    [("Qwen4ForCausalLM", "text"), ("Qwen4ForConditionalGeneration", "text,vision")],
)
def test_dense_qwen4_cli_dispatch(qwen4_checkpoint, tmp_path, architecture, components):
    make_dense_checkpoint(qwen4_checkpoint, architecture)
    recipe = tmp_path / "direct.py"
    recipe.write_text("def configure(model, recipe, sources):\n    pass\n")
    destination = tmp_path / "dense.ninfer"
    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--recipe",
            str(recipe),
            "--components",
            components,
            "--device",
            "cpu",
            "--out",
            str(destination),
        ]
    )
    with Artifact(destination) as artifact:
        directory = artifact.directory
        assert set(directory.components) == set(components.split(","))
        text = directory.components["text"]["config"]
        assert text["architectures"] == ["Qwen4ForCausalLM"]
        assert text["model_type"] == "qwen4_text"
        assert "text/layers/0/ffn/down" in directory.bindings
        if "vision" in directory.components:
            assert (
                directory.components["vision"]["config"]["model_type"] == "qwen4_vision"
            )


def test_qwen4_dflash2_causal_and_q8_recipe(qwen4_checkpoint, tmp_path):
    h, vocab = 128, 16
    rank, top_k = 32, 2
    d2_root = tmp_path / "dflash2"
    d2_root.mkdir()
    d2_cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": h,
        "vocab_size": vocab,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 1,
        "max_position_embeddings": 256,
        "hidden_act": "silu",
        "attention_bias": False,
        "is_causal": True,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 10_000_000, "rope_type": "default"},
        "layer_types": ["sliding_attention"],
        "sliding_window": 64,
        "num_target_layers": None,
        "dflash_config": {
            "block_size": 8,
            "target_layer_ids": [0, 1],
            "mask_token_id": 15,
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": rank,
            "selector_top_k": top_k,
            "output_multiplier": 1.0,
            "final_logit_softcapping": None,
        },
    }
    (d2_root / "config.json").write_text(json.dumps(d2_cfg))
    groups = h // 16
    tensors = {
        "fc.weight": torch.randn((h, 2 * h), dtype=torch.bfloat16),
        "hidden_norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "norm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.input_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.post_attention_layernorm.weight": torch.ones((h,), dtype=torch.bfloat16),
        "layers.0.self_attn.q_proj.weight": torch.randn((64, h), dtype=torch.bfloat16),
        "layers.0.self_attn.k_proj.weight": torch.randn((32, h), dtype=torch.bfloat16),
        "layers.0.self_attn.v_proj.weight": torch.randn((32, h), dtype=torch.bfloat16),
        "layers.0.self_attn.q_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
        "layers.0.self_attn.k_norm.weight": torch.ones((16,), dtype=torch.bfloat16),
        "layers.0.self_attn.o_proj.weight": torch.randn((h, 64), dtype=torch.bfloat16),
        "layers.0.mlp.gate_proj.weight": torch.randn((128, h), dtype=torch.bfloat16),
        "layers.0.mlp.up_proj.weight": torch.randn((128, h), dtype=torch.bfloat16),
        "layers.0.mlp.down_proj.weight": torch.randn((h, 128), dtype=torch.bfloat16),
        "layers.0.attention_conv.base_kernel": torch.randn((2, 2, h), dtype=torch.bfloat16),
        "layers.0.attention_conv.kernel_projection.weight": torch.randn(
            (4 * groups, h), dtype=torch.bfloat16
        ),
        "layers.0.mlp_conv.base_kernel": torch.randn((2, 2, h), dtype=torch.bfloat16),
        "layers.0.mlp_conv.kernel_projection.weight": torch.randn(
            (4 * groups, h), dtype=torch.bfloat16
        ),
        "candidate_selector.hidden_projection.weight": torch.randn(
            (rank, h), dtype=torch.bfloat16
        ),
        "candidate_selector.predecessor_codebook": torch.randn(
            (vocab, rank), dtype=torch.bfloat16
        ),
        "candidate_selector.successor_codebook": torch.randn(
            (vocab, rank), dtype=torch.bfloat16
        ),
    }
    save_file(tensors, d2_root / "model.safetensors")

    destination = tmp_path / "qwen4_dflash2.ninfer"
    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--source",
            f"dflash2={d2_root}",
            "--recipe",
            "qwen4_35b_a3b_a16",
            "--components",
            "text,mtp,dflash2",
            "--device",
            "cpu",
            "--out",
            str(destination),
        ]
    )
    with Artifact(destination) as artifact:
        directory = artifact.directory
        assert set(directory.components) == {"text", "mtp", "dflash2"}
        d2 = directory.components["dflash2"]["config"]
        assert d2["is_causal"] is True
        assert d2["sliding_window"] == 64
        assert d2["dflash_config"]["target_layer_ids"] == [0, 1]
        assert directory.bindings["dflash2/token_embedding"] == directory.bindings["text/token_embedding"]
        assert directory.bindings["dflash2/output_head"] == directory.bindings["text/output_head"]
        assert (
            directory.bindings["dflash2/layers/0/attention/context_key"]
            == directory.bindings["dflash2/layers/0/attention/key"]
        )
        assert (
            directory.bindings["dflash2/layers/0/attention/context_value"]
            == directory.bindings["dflash2/layers/0/attention/value"]
        )
        objects = {o.id: o for o in directory.objects}
        for name in (
            "dflash2/feature_projection",
            "dflash2/layers/0/attention/query",
            "dflash2/layers/0/attention/output",
            "dflash2/layers/0/mlp/gate",
            "dflash2/layers/0/mlp/down",
            "dflash2/candidate_selector/predecessor_codebook",
            "dflash2/candidate_selector/successor_codebook",
        ):
            obj_id = binding_parts(directory.bindings[name], objects)[0][0]
            assert objects[obj_id].format == "q8_g32_fp16", name
        for name in (
            "dflash2/layers/0/attention_conv/kernel_projection",
            "dflash2/layers/0/mlp_conv/kernel_projection",
            "dflash2/candidate_selector/hidden_projection",
            "dflash2/context_norm",
            "dflash2/final_norm",
        ):
            obj_id = binding_parts(directory.bindings[name], objects)[0][0]
            assert objects[obj_id].format == "bf16", name
        proposal_inputs = {
            u["input"] for u in directory.uses if u["parameter"] == "proposal/head"
        }
        assert proposal_inputs == {"mtp/final_hidden", "dflash2/final_hidden"}


def test_qwen4_ngram_table_override_q8_and_bf16(qwen4_checkpoint, tmp_path):
    from tools.artifact.codecs.q8_paged import dequantize_q8_paged

    source_tensors = load_file(qwen4_checkpoint / "model.safetensors")
    q8_path = tmp_path / "ngram_q8.ninfer"
    bf16_path = tmp_path / "ngram_bf16.ninfer"
    base_path = tmp_path / "base.ninfer"

    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--recipe",
            "qwen4_35b_a3b_a16",
            "--components",
            "text",
            "--device",
            "cpu",
            "--out",
            str(base_path),
        ]
    )
    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--recipe",
            "qwen4_ngram_q8",
            "--components",
            "ngram_table",
            "--device",
            "cpu",
            "--out",
            str(q8_path),
        ]
    )
    main(
        [
            "--model",
            str(qwen4_checkpoint),
            "--recipe",
            "qwen4_ngram_bf16",
            "--components",
            "ngram_table",
            "--device",
            "cpu",
            "--out",
            str(bf16_path),
        ]
    )

    with Artifact(base_path) as base_art:
        base_controls = base_art.read_object(
            base_art.directory.components["text"]["resources"]["ple_hash_controls"]
        )

    for path, expected_fmt, expected_layout in (
        (q8_path, "q8_g32_fp16", "row_paged_g32_4k_v1"),
        (bf16_path, "bf16", "contiguous_le_v1"),
    ):
        with Artifact(path) as art:
            directory = art.directory
            assert set(directory.components) == {"text"}
            cfg = directory.components["text"]["config"]
            assert cfg["architectures"] == ["NInferTableOverride"]
            assert cfg["model_type"] == "ninfer_table_override"
            assert cfg["override_kind"] == "ngram_table"
            assert cfg["target_architecture"] == "Qwen4MoeForCausalLM"
            assert cfg["target_model_type"] == "qwen4_moe_text"
            assert cfg["ple_layer_ids"] == [1]
            assert cfg["ple_shard_shape"] == [54, 128]
            assert set(directory.bindings) == {"text/layers/1/ple/table"}
            controls = art.read_object(
                directory.components["text"]["resources"]["ple_hash_controls"]
            )
            assert controls == base_controls

            objects = {o.id: o for o in directory.objects}
            parts = binding_parts(directory.bindings["text/layers/1/ple/table"], objects)
            assert len(parts) == 2
            for shard_idx, (obj_id, _begin, _end) in enumerate(parts):
                obj = objects[obj_id]
                assert obj.format == expected_fmt
                assert obj.layout == expected_layout
                assert tuple(obj.shape) == (54, 128)
                src = source_tensors[
                    f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{shard_idx}.weight"
                ]
                raw = art.read_object(obj_id)
                if expected_fmt == "bf16":
                    decoded = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(54, 128)
                    assert torch.equal(decoded, src)
                else:
                    decoded = dequantize_q8_paged(raw, (54, 128))
                    src_f32 = src.float()
                    snr_db = 10.0 * torch.log10(
                        src_f32.pow(2).sum() / (src_f32 - decoded).pow(2).sum()
                    ).item()
                    assert snr_db > 44.0

    # Guard rails: ngram_table cannot combine with other components or --proposal,
    # and rejects dense Qwen4 without PLE.
    with pytest.raises(ValueError, match="standalone override component"):
        main(
            [
                "--model",
                str(qwen4_checkpoint),
                "--recipe",
                "qwen4_ngram_q8",
                "--components",
                "text,ngram_table",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "bad1.ninfer"),
            ]
        )
    with pytest.raises(ValueError, match="do not accept"):
        main(
            [
                "--model",
                str(qwen4_checkpoint),
                "--recipe",
                "qwen4_ngram_q8",
                "--components",
                "ngram_table",
                "--proposal",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "bad2.ninfer"),
            ]
        )
    make_dense_checkpoint(qwen4_checkpoint, "Qwen4ForCausalLM")
    with pytest.raises(ValueError, match="requires exactly one PLE layer"):
        main(
            [
                "--model",
                str(qwen4_checkpoint),
                "--recipe",
                "qwen4_ngram_q8",
                "--components",
                "ngram_table",
                "--device",
                "cpu",
                "--out",
                str(tmp_path / "bad3.ninfer"),
            ]
        )
