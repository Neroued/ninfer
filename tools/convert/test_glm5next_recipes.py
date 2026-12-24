"""Exercise both GLM5Next recipes on a small HF checkpoint with all components."""

import json
import math
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256
from tools.artifact.codecs.fp8_block import decode_fp8_block_scaled_words
from tools.artifact.codecs.fp8_row import dequantize_fp8_row_scaled
from tools.artifact.reader import Artifact
from tools.convert.glm5next import build_model
from tools.convert.official_recipes import RECIPES
from tools.convert.pipeline import convert
from tools.convert.proposal import add_official_proposal
from tools.convert.recipe import Recipe
from tools.convert.sources.safetensors import SafetensorsSource

BLOCK = "fp8_e4m3fn_block128x128_fp32"
ROW = "fp8_e4m3fn_row_bf16"
G256 = "fp4_e2m1_g256_fp32"


def write_checkpoint(root: Path):
    """One KDA/dense layer, one MLA/MoE layer, one MTP, vision and DFlash2."""
    text = dict(
        hidden_size=256, vocab_size=512, num_hidden_layers=2, max_position_embeddings=4096,
        num_attention_heads=2, num_key_value_heads=2, q_lora_rank=256, kv_lora_rank=256,
        qk_head_dim=128, qk_nope_head_dim=128, qk_rope_head_dim=0, v_head_dim=128,
        mla_use_nope=True, index_n_heads=2, index_head_dim=128, index_kpool=4,
        index_topk=32, index_kpool_always_select_tail=True, index_kpool_compress=True,
        index_share_for_mtp_iteration=True, indexer_types=["full", "full"],
        indexer_rope_interleave=True, hc_mult=4, hc_eps=1e-6, hc_sinkhorn_iters=20, mhc=True,
        linear_attn_config=dict(num_heads=2, head_dim=128, short_conv_kernel_size=4,
                                gate_lower_bound=-5.0),
        intermediate_size=256, moe_intermediate_size=512, n_routed_experts=2,
        n_shared_experts=1, num_experts_per_tok=1, first_k_dense_replace=1, n_group=1,
        topk_group=1, norm_topk_prob=True, routed_scaling_factor=2.5, scoring_func="sigmoid",
        topk_method="noaux_tc", moe_router_dtype="float32", swiglu_limit=10.0,
        hidden_act="silu", rms_norm_eps=1e-5, attention_bias=False, tie_word_embeddings=False,
        layer_types=["linear_attention", "deepseek_sparse_attention"],
        mlp_layer_types=["dense", "sparse"], num_nextn_predict_layers=1,
        eos_token_id=1, pad_token_id=0,
    )
    vision = dict(
        hidden_size=64, intermediate_size=128, out_hidden_size=256, num_heads=2,
        spatial_merge_size=2, depth=1, in_channels=3, temporal_patch_size=2, patch_size=2,
        projection_intermediate_size=128, hidden_act="silu", attention_bias=True,
        rms_norm_eps=1e-5, swiglu_limit=10.0,
    )
    config = dict(
        architectures=["Glm5NextForConditionalGeneration"], text_config=text,
        vision_config=vision,
        quantization_config=dict(quant_method="fp8", weight_block_size=[128, 128]),
    )
    (root / "config.json").write_text(json.dumps(config))
    (root / "tokenizer.json").write_text('{"model":{"vocab":{"a":0,"b":1,"c":2}}}')
    (root / "tokenizer_config.json").write_text("{}")
    (root / "generation_config.json").write_text('{"eos_token_id":1}')
    (root / "chat_template.jinja").write_text("{{ messages }}")
    (root / "processor_config.json").write_text(
        '{"image_processor":{"patch_size":2},"video_processor":{"patch_size":2}}'
    )
    gen = torch.Generator().manual_seed(31)
    tensors = {}

    def bf(name, *shape):
        tensors[name] = torch.randn(*shape, generator=gen).bfloat16()

    def fp8(name, n=256, k=256):
        tensors[name + ".weight"] = torch.randn(n, k, generator=gen).to(torch.float8_e4m3fn)
        tensors[name + ".weight_scale_inv"] = torch.rand(n // 128, k // 128, generator=gen) + 0.1

    bf("lm_head.weight", 512, 256)
    bf("model.language_model.embed_tokens.weight", 512, 256)
    bf("model.language_model.norm.weight", 256)
    for layer in range(3):
        prefix = f"model.language_model.layers.{layer}."
        bf(prefix + "input_layernorm.weight", 256)
        bf(prefix + "post_attention_layernorm.weight", 256)
        if layer == 2:
            for field in ("enorm", "hnorm", "shared_head.norm"):
                bf(prefix + field + ".weight", 256)
            bf(prefix + "eh_proj.weight", 256, 512)
        else:
            for site in ("attn", "ffn"):
                bf(prefix + f"hc_{site}_fn", 24, 1024)
                tensors[prefix + f"hc_{site}_base"] = torch.ones(24)
                tensors[prefix + f"hc_{site}_scale"] = torch.ones(3)

        a = prefix + "self_attn."
        if layer == 0:
            for role in ("q", "k", "v"):
                bf(a + role + "_proj.weight", 256, 256)
                bf(a + role + "_conv1d.weight", 256, 1, 4)
            for role in ("g", "f"):
                bf(a + role + "_a_proj.weight", 64, 256)
                bf(a + role + "_b_proj.weight", 256, 64)
            bf(a + "b_proj.weight", 2, 256)
            bf(a + "o_proj.weight", 256, 256)
            bf(a + "o_norm.weight", 128)
            tensors[a + "A_log"] = torch.zeros(2)
            tensors[a + "dt_bias"] = torch.zeros(256)
            banks = ("",)
        else:
            for proj in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "o_proj"):
                fp8(a + proj)
            bf(a + "kv_b_proj.weight", 512, 256)
            for role in ("q", "kv"):
                bf(a + role + "_a_layernorm.weight", 256)
            bf(a + "indexer.wk.weight", 128, 256)
            bf(a + "indexer.index_kpool_compress_gate", 128, 256)
            bf(a + "indexer.weights_proj.weight", 2, 256)
            bf(a + "indexer.wq_b.weight", 256, 256)
            bf(a + "indexer.k_norm.weight", 128)
            bf(a + "indexer.k_norm.bias", 128)
            bf(a + "indexer.index_kpool_compress_ape", 4, 128)
            bf(prefix + "mlp.gate.weight", 2, 256)
            tensors[prefix + "mlp.gate.e_score_correction_bias"] = torch.zeros(2)
            banks = ("shared_experts.", "experts.0.", "experts.1.")
        for bank in banks:
            for role in ("gate", "up", "down"):
                width = 512 if bank else 256
                shape = (256, width) if role == "down" else (width, 256)
                fp8(prefix + "mlp." + bank + role + "_proj", *shape)

    v = "model.visual."
    bf(v + "patch_embed.proj.weight", 64, 3, 2, 2, 2)
    bf(v + "patch_embed.proj.bias", 64)
    bf(v + "post_layernorm.weight", 64)
    bf(v + "downsample.weight", 256, 64, 2, 2)
    bf(v + "downsample.bias", 256)
    bf(v + "merger.post_projection_norm.weight", 256)
    bf(v + "merger.post_projection_norm.bias", 256)
    bf(v + "merger.proj.weight", 256, 256)
    bf(v + "blocks.0.norm1.weight", 64)
    bf(v + "blocks.0.norm2.weight", 64)
    bf(v + "blocks.0.attn.q_norm.weight", 32)
    bf(v + "blocks.0.attn.k_norm.weight", 32)
    for role, n, k in (("attn.qkv", 192, 64), ("attn.proj", 64, 64),
                       ("mlp.gate_proj", 128, 64), ("mlp.up_proj", 128, 64),
                       ("mlp.down_proj", 64, 128)):
        bf(v + "blocks.0." + role + ".weight", n, k)
        bf(v + "blocks.0." + role + ".bias", n)
        if role.startswith("mlp."):
            bf(v + "merger." + role[4:] + ".weight", 256 if n == 64 else 128,
               256 if k == 64 else 128)
    save_file(tensors, root / "model.safetensors")

    draft = root / "draft"
    draft.mkdir()
    config = dict(
        architectures=["DFlash2DraftModel"], model_type="qwen3", hidden_act="silu",
        attention_bias=False, hidden_size=256, vocab_size=512, intermediate_size=256,
        num_attention_heads=2, num_key_value_heads=2, head_dim=128, num_hidden_layers=1,
        max_position_embeddings=4096, layer_types=["sliding_attention"], sliding_window=128,
        dflash_config=dict(target_layer_ids=[0], mask_token_id=1, block_size=8,
                           conv_kernel_size=2, conv_group_size=16, selector_rank=16, selector_top_k=2),
    )
    (draft / "config.json").write_text(json.dumps(config))
    tensors = {}
    bf("fc.weight", 256, 256)
    for field in ("hidden_norm", "norm", "layers.0.input_layernorm", "layers.0.post_attention_layernorm"):
        bf(field + ".weight", 256)
    for field in ("q", "k", "v", "o"):
        bf(f"layers.0.self_attn.{field}_proj.weight", 256, 256)
    for field in ("q", "k"):
        bf(f"layers.0.self_attn.{field}_norm.weight", 128)
    for role in ("gate", "up", "down"):
        bf(f"layers.0.mlp.{role}_proj.weight", 256, 256)
    for role in ("attention_conv", "mlp_conv"):
        bf(f"layers.0.{role}.base_kernel", 2, 2, 256)
        bf(f"layers.0.{role}.kernel_projection.weight", 64, 256)
    bf("candidate_selector.hidden_projection.weight", 16, 256)
    bf("candidate_selector.predecessor_codebook", 512, 16)
    bf("candidate_selector.successor_codebook", 512, 16)
    save_file(tensors, draft / "model.safetensors")


class Glm5NextRecipeTest(unittest.TestCase):
    def test_hf_fp8_import_and_requantization(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_checkpoint(root)
            with SafetensorsSource(root) as base, SafetensorsSource(root / "draft") as draft:
                for perf in (False, True):
                    name = "glm5next_f4f8_perf" if perf else "glm5next_fp8_orig"
                    model = build_model(
                        base, components=("text", "mtp", "vision", "dflash2"),
                        companions={"dflash2": draft},
                    )
                    recipe = Recipe(model)
                    RECIPES[name](model, recipe, {"base": base})
                    path = root / (name + ".ninfer")
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    convert(model, recipe, path, device=device, rows_per_chunk=93)
                    report = json.loads(Path(str(path) + ".conversion.json").read_text())
                    jobs = {p: j for j in report["methods"] for p in j["parameters"]}
                    with Artifact(path) as artifact:
                        self.check_artifact(artifact, jobs, perf, base)

    def check_artifact(self, artifact, jobs, perf, base):
        self.assertEqual("proposal/head" in jobs, perf)
        self.assertNotIn("proposal/token_ids", jobs)
        self.assertEqual(jobs["text/output_head"]["format"], "bf16")
        self.assertEqual(jobs["vision/layers/0/mlp/down"]["format"], "bf16")
        self.assertEqual(jobs["dflash2/layers/0/mlp/down"]["format"], "bf16")
        kda = "text/layers/0/kda/"
        self.assertEqual(jobs[kda + "query"]["format"], ROW if perf else "bf16")
        for roles in (("query", "key", "value"), ("beta", "forget_a", "gate_a")):
            self.assertEqual(jobs[kda + roles[0]]["parameters"], [kda + r for r in roles])
        for role in ("beta", "forget_b", "gate_b", "convolution"):
            self.assertEqual(jobs[kda + role]["format"], "bf16")
        for prefix in ("text/layers/1/", "mtp/layers/0/"):
            a = prefix + "attention/"
            self.assertEqual(jobs[a + "latent"]["parameters"], [a + "latent", a + "query_a"])
            self.assertEqual(jobs[a + "index_key"]["parameters"],
                             [a + r for r in ("index_key", "pool_gate", "index_weight")])
            self.assertEqual(jobs[a + "index_key"]["format"], "bf16")
            self.assertEqual(jobs[a + "key_up"]["format"], "bf16")
            for role in ("latent", "query_a", "query_b", "output"):
                self.assertEqual(jobs[a + role]["format"], ROW if perf else BLOCK)
            self.assertEqual(jobs[prefix + "moe/shared/gate"]["format"], ROW if perf else BLOCK)
            self.assertEqual(jobs[prefix + "moe/experts/down"]["format"], G256 if perf else BLOCK)
        self.assertEqual(jobs["text/layers/0/mlp/down"]["format"], ROW if perf else BLOCK)

        bank = jobs["text/layers/1/moe/experts/gate"]
        self.assertEqual(bank["shape"], [2, 1024, 256])
        data = artifact.read_object(bank["object"])
        source = "model.language_model.layers.1.mlp.experts."
        names = [f"{source}{j}.{role}_proj" for j in range(2) for role in ("gate", "up")]
        codes = torch.stack([base.read_flat(n + ".weight").view(torch.uint8) for n in names])
        scales = torch.stack([base.read_flat(n + ".weight_scale_inv") for n in names])
        if perf:
            self.assertEqual(bank["method"], "quantize_fp4_g256")
            self.assertEqual(bank["layout"], "row_group_scale_v1")
            original = codes.view(torch.float8_e4m3fn).float().reshape(4, 4, 128, 2, 128)
            original *= scales.reshape(4, 4, 1, 2, 1)
            decoded = dequantize_fp4_g256(data, bank["shape"])
            self.check_statistics(bank, original, decoded)
            for key in ("eta_p95", "top01_rel", "top01_mse_share", "peak_chop_p95", "status"):
                self.assertIn(key, bank["quantization"])
            proposal = jobs["proposal/head"]
            self.assertEqual(proposal["format"], ROW)
            self.assertEqual(proposal["shape"], [512, 256])
            payload = artifact.read_object(proposal["object"])
            self.check_statistics(proposal, base.read_flat("lm_head.weight"),
                                  dequantize_fp8_row_scaled(payload, proposal["shape"]))
            for key in ("eta_p95", "top01_rel", "top01_mse_share", "peak_chop_p95", "status"):
                self.assertIn(key, proposal["quantization"])
        else:
            q, s = decode_fp8_block_scaled_words(data, bank["shape"], BLOCK)
            self.assertTrue(torch.equal(q.flatten(), codes.flatten()))
            self.assertTrue(torch.equal(s.view(torch.int32).flatten(), scales.view(torch.int32).flatten()))

    def check_statistics(self, job, original, decoded):
        x, y = original.double().flatten(), decoded.double().flatten()
        error = (x - y).abs()
        stats = job["quantization"]
        self.assertAlmostEqual(stats["sqnr_db"], 20 * math.log10(x.norm() / error.norm()))
        self.assertAlmostEqual(stats["cosine_similarity"], float(torch.cosine_similarity(x, y, 0)))
        nz = x != 0
        self.assertAlmostEqual(stats["max_relative_error"], float((error[nz] / x[nz].abs()).max()))

    def test_components_control_proposal_and_require_matching_scales(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            write_checkpoint(root)
            with SafetensorsSource(root) as base, SafetensorsSource(root / "draft") as draft:
                for extra in ((), ("mtp",), ("dflash2",)):
                    m = build_model(base, components=("text", *extra), companions={"dflash2": draft})
                    r = Recipe(m)
                    RECIPES["glm5next_f4f8_perf"](m, r, {})
                    self.assertEqual("proposal/head" in m.parameters, bool(extra))
                m = build_model(base, components=("text", "mtp"))
                r = Recipe(m)
                RECIPES["glm5next_fp8_orig"](m, r, {})
                self.assertNotIn("proposal/head", m.parameters)
                add_official_proposal(r)
                job = next(j for j in r.prepare(device="cpu").weights
                           if "proposal/head" in j.parameters)
                self.assertEqual(job.spec.format, ROW)
                del base.weight_map["model.language_model.layers.0.mlp.up_proj.weight_scale_inv"]
                with self.assertRaisesRegex(ValueError, "weight_scale_inv"):
                    build_model(base)
