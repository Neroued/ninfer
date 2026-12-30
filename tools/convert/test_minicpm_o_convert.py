"""Unit tests for MiniCPM-o 5.5 conversion (text + MiniCPMV4_7 Vision + recipe)."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from safetensors.torch import save_file
import torch

from tools.convert.official_recipes import Q4, Q5, Q6, Q8, RECIPES
from tools.convert.minicpm_tts import (
    _fold_weight_norm,
    _kaldi_fbank_80,
    _slaney_mel_filterbank,
    tts_config,
)
from tools.convert.qwen3_5 import audio_config, build_model, text_config, vision_config
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import array_source, pad_cols_source, pad_rows_source
from tools.convert.sources.safetensors import SafetensorsSource


def _minimal_minicpm_config(*, raw_vocab: int = 248168) -> dict:
    return {
        "architectures": ["MiniCPMO"],
        "model_type": "minicpmo",
        "text_model_type": "qwen3_5_moe_text",
        "downsample_mode": "16x",
        "use_image_id": True,
        "slice_config": {"scale_resolution": 448, "max_slice_nums": 9},
        "text_config": {
            "hidden_size": 64,
            "vocab_size": raw_vocab,
            "num_hidden_layers": 2,
            "max_position_embeddings": 4096,
            "tie_word_embeddings": False,
            "rms_norm_eps": 1e-6,
            "hidden_act": "silu",
            "attention_bias": False,
            "attn_output_gate": True,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_parameters": {
                "rope_theta": 10000000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [2, 1, 1],
            },
            "mamba_ssm_dtype": "float32",
            "linear_num_key_heads": 2,
            "linear_key_head_dim": 16,
            "linear_num_value_heads": 4,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "shared_expert_intermediate_size": 32,
        },
        "vision_config": {
            "model_type": "minicpmv4_7_vision",
            "num_channels": 3,
            "hidden_act": "gelu_pytorch_tanh",
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_attention_heads": 4,
            "patch_size": 14,
            "image_size": 56,
            "num_hidden_layers": 2,
            "insert_layer_id": 0,
            "window_kernel_size": [2, 2],
            "window_intermediate_size": 128,
        },
        "audio_pool_step": 5,
        "audio_chunk_length": 1.0,
        "stream_input": True,
        "audio_config": {
            "num_mel_bins": 80,
            "d_model": 32,
            "encoder_layers": 2,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": 64,
            "max_source_positions": 1500,
        },
    }


class LogicalPaddingTests(unittest.TestCase):
    def test_pad_rows_and_cols_preserve_values_and_zero_tail(self) -> None:
        base = torch.arange(1, 13, dtype=torch.float32).reshape(3, 4)
        src = array_source(base, "base")

        pr = pad_rows_source(src, 5)
        self.assertEqual(pr.shape, (5, 4))
        got_r = pr.values().reshape(5, 4)
        self.assertTrue(torch.equal(got_r[:3], base))
        self.assertTrue(torch.equal(got_r[3:], torch.zeros(2, 4)))
        # Partial slice spanning boundary
        self.assertTrue(torch.equal(pr.values(10, 14), torch.tensor([11.0, 12.0, 0.0, 0.0])))

        pc = pad_cols_source(src, 6)
        self.assertEqual(pc.shape, (3, 6))
        got_c = pc.values().reshape(3, 6)
        self.assertTrue(torch.equal(got_c[:, :4], base))
        self.assertTrue(torch.equal(got_c[:, 4:], torch.zeros(3, 2)))
        # Partial slice spanning row boundary
        self.assertTrue(torch.equal(pc.values(3, 9), torch.tensor([4.0, 0.0, 0.0, 5.0, 6.0, 7.0])))


class MiniCpmOConvertTests(unittest.TestCase):
    def test_config_parsing_and_padding(self) -> None:
        cfg = _minimal_minicpm_config(raw_vocab=248168)
        tc = text_config(cfg, mtp=False)
        self.assertEqual(tc["model_type"], "qwen3_5_moe_text")
        self.assertEqual(tc["architectures"], ["Qwen3_5MoeForCausalLM"])
        self.assertEqual(tc["vocab_size"], 248320)

        vc = vision_config(cfg, tc)
        self.assertEqual(vc["model_type"], "minicpmv4_7_vision")
        self.assertEqual(vc["padded_patch_width"], 640)
        self.assertEqual(vc["num_position_embeddings"], 16)
        self.assertEqual(vc["insert_layer_id"], 0)
        self.assertEqual(vc["window_kernel_size"], 2)
        self.assertEqual(vc["window_intermediate_size"], 128)
        self.assertEqual(vc["scale_resolution"], 448)
        self.assertEqual(vc["max_slice_nums"], 9)

    def test_build_model_and_official_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw_vocab = 16
            cfg = _minimal_minicpm_config(raw_vocab=raw_vocab)
            # Keep test fast by disabling vocab padding on tiny synthetic vocab
            cfg["text_config"]["vocab_size"] = 248320
            raw_vocab = 64
            cfg["text_config"]["vocab_size"] = raw_vocab
            # Build small safetensors checkpoint
            tensors: dict[str, torch.Tensor] = {}
            h = 64
            tensors["llm.model.embed_tokens.weight"] = torch.zeros(raw_vocab, h, dtype=torch.bfloat16)
            tensors["llm.lm_head.weight"] = torch.zeros(raw_vocab, h, dtype=torch.bfloat16)
            tensors["llm.model.norm.weight"] = torch.ones(h, dtype=torch.bfloat16)

            # Layer 0: GDN + MoE
            p0 = "llm.model.layers.0."
            tensors[p0 + "input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
            tensors[p0 + "post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.A_log"] = torch.zeros(4, dtype=torch.float32)
            tensors[p0 + "linear_attn.dt_bias"] = torch.zeros(4, dtype=torch.float32)
            tensors[p0 + "linear_attn.conv1d.weight"] = torch.zeros(128, 1, 4, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.in_proj_a.weight"] = torch.zeros(4, h, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.in_proj_b.weight"] = torch.zeros(4, h, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.in_proj_qkv.weight"] = torch.zeros(128, h, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.in_proj_z.weight"] = torch.zeros(64, h, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.norm.weight"] = torch.ones(16, dtype=torch.bfloat16)
            tensors[p0 + "linear_attn.out_proj.weight"] = torch.zeros(h, 64, dtype=torch.bfloat16)

            # Layer 1: FullAttention + MoE
            p1 = "llm.model.layers.1."
            tensors[p1 + "input_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
            tensors[p1 + "post_attention_layernorm.weight"] = torch.ones(h, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.q_proj.weight"] = torch.zeros(256, h, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.k_proj.weight"] = torch.zeros(64, h, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.v_proj.weight"] = torch.zeros(64, h, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.q_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.k_norm.weight"] = torch.ones(32, dtype=torch.bfloat16)
            tensors[p1 + "self_attn.o_proj.weight"] = torch.zeros(h, 128, dtype=torch.bfloat16)

            for prefix in (p0, p1):
                tensors[prefix + "mlp.gate.weight"] = torch.zeros(4, h, dtype=torch.bfloat16)
                tensors[prefix + "mlp.shared_expert_gate.weight"] = torch.zeros(1, h, dtype=torch.bfloat16)
                tensors[prefix + "mlp.experts.gate_up_proj"] = torch.zeros(4, 64, h, dtype=torch.bfloat16)
                tensors[prefix + "mlp.experts.down_proj"] = torch.zeros(4, h, 32, dtype=torch.bfloat16)
                tensors[prefix + "mlp.shared_expert.gate_proj.weight"] = torch.zeros(32, h, dtype=torch.bfloat16)
                tensors[prefix + "mlp.shared_expert.up_proj.weight"] = torch.zeros(32, h, dtype=torch.bfloat16)
                tensors[prefix + "mlp.shared_expert.down_proj.weight"] = torch.zeros(h, 32, dtype=torch.bfloat16)

            # MiniCPMV4_7 Vision weights
            vh, vi = 32, 64
            tensors["vpm.embeddings.patch_embedding.weight"] = torch.zeros(vh, 3, 14, 14, dtype=torch.bfloat16)
            tensors["vpm.embeddings.patch_embedding.bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors["vpm.embeddings.position_embedding.weight"] = torch.zeros(16, vh, dtype=torch.bfloat16)
            for l in range(2):
                sp = f"vpm.encoder.layers.{l}."
                for ln in ("layer_norm1", "layer_norm2"):
                    tensors[sp + ln + ".weight"] = torch.ones(vh, dtype=torch.bfloat16)
                    tensors[sp + ln + ".bias"] = torch.zeros(vh, dtype=torch.bfloat16)
                for pr in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    tensors[sp + "self_attn." + pr + ".weight"] = torch.zeros(vh, vh, dtype=torch.bfloat16)
                    tensors[sp + "self_attn." + pr + ".bias"] = torch.zeros(vh, dtype=torch.bfloat16)
                tensors[sp + "mlp.fc1.weight"] = torch.zeros(vi, vh, dtype=torch.bfloat16)
                tensors[sp + "mlp.fc1.bias"] = torch.zeros(vi, dtype=torch.bfloat16)
                tensors[sp + "mlp.fc2.weight"] = torch.zeros(vh, vi, dtype=torch.bfloat16)
                tensors[sp + "mlp.fc2.bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            vsp = "vpm.vit_merger."
            tensors[vsp + "layer_norm1.weight"] = torch.ones(vh, dtype=torch.bfloat16)
            tensors[vsp + "layer_norm1.bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            for pr in ("q_proj", "k_proj", "v_proj", "out_proj"):
                tensors[vsp + "self_attn." + pr + ".weight"] = torch.zeros(vh, vh, dtype=torch.bfloat16)
                tensors[vsp + "self_attn." + pr + ".bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors[vsp + "pre_norm.weight"] = torch.ones(4 * vh, dtype=torch.bfloat16)
            tensors[vsp + "pre_norm.bias"] = torch.zeros(4 * vh, dtype=torch.bfloat16)
            tensors[vsp + "linear_1.weight"] = torch.zeros(128, 4 * vh, dtype=torch.bfloat16)
            tensors[vsp + "linear_1.bias"] = torch.zeros(128, dtype=torch.bfloat16)
            tensors[vsp + "linear_2.weight"] = torch.zeros(vh, 128, dtype=torch.bfloat16)
            tensors[vsp + "linear_2.bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors["vpm.post_layernorm.weight"] = torch.ones(vh, dtype=torch.bfloat16)
            tensors["vpm.post_layernorm.bias"] = torch.zeros(vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.pre_norm.weight"] = torch.ones(4 * vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.pre_norm.bias"] = torch.zeros(4 * vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.linear_1.weight"] = torch.zeros(4 * vh, 4 * vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.linear_1.bias"] = torch.zeros(4 * vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.linear_2.weight"] = torch.zeros(h, 4 * vh, dtype=torch.bfloat16)
            tensors["resampler.mlp.0.linear_2.bias"] = torch.zeros(h, dtype=torch.bfloat16)

            # Whisper Audio Encoder + ReLU MultiModalProjector weights
            ah, af = 32, 64
            tensors["apm.conv1.weight"] = torch.zeros(ah, 80, 3, dtype=torch.bfloat16)
            tensors["apm.conv1.bias"] = torch.zeros(ah, dtype=torch.bfloat16)
            tensors["apm.conv2.weight"] = torch.zeros(ah, ah, 3, dtype=torch.bfloat16)
            tensors["apm.conv2.bias"] = torch.zeros(ah, dtype=torch.bfloat16)
            tensors["apm.embed_positions.weight"] = torch.zeros(1500, ah, dtype=torch.bfloat16)
            for l in range(2):
                sp = f"apm.layers.{l}."
                for ln in ("self_attn_layer_norm", "final_layer_norm"):
                    tensors[sp + ln + ".weight"] = torch.ones(ah, dtype=torch.bfloat16)
                    tensors[sp + ln + ".bias"] = torch.zeros(ah, dtype=torch.bfloat16)
                for pr in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    tensors[sp + "self_attn." + pr + ".weight"] = torch.zeros(ah, ah, dtype=torch.bfloat16)
                    if pr != "k_proj":
                        tensors[sp + "self_attn." + pr + ".bias"] = torch.zeros(ah, dtype=torch.bfloat16)
                tensors[sp + "fc1.weight"] = torch.zeros(af, ah, dtype=torch.bfloat16)
                tensors[sp + "fc1.bias"] = torch.zeros(af, dtype=torch.bfloat16)
                tensors[sp + "fc2.weight"] = torch.zeros(ah, af, dtype=torch.bfloat16)
                tensors[sp + "fc2.bias"] = torch.zeros(ah, dtype=torch.bfloat16)
            tensors["apm.layer_norm.weight"] = torch.ones(ah, dtype=torch.bfloat16)
            tensors["apm.layer_norm.bias"] = torch.zeros(ah, dtype=torch.bfloat16)
            tensors["audio_projection_layer.linear1.weight"] = torch.zeros(h, ah, dtype=torch.bfloat16)
            tensors["audio_projection_layer.linear1.bias"] = torch.zeros(h, dtype=torch.bfloat16)
            tensors["audio_projection_layer.linear2.weight"] = torch.zeros(h, h, dtype=torch.bfloat16)
            tensors["audio_projection_layer.linear2.bias"] = torch.zeros(h, dtype=torch.bfloat16)

            save_file(tensors, str(root / "model.safetensors"))
            (root / "config.json").write_text(json.dumps(cfg))
            vocab = {f"t{i}": i for i in range(raw_vocab)}
            (root / "tokenizer.json").write_text(json.dumps({"model": {"vocab": vocab}, "added_tokens": []}))
            (root / "tokenizer_config.json").write_text(json.dumps({"eos_token": "t0"}))
            (root / "chat_template.jinja").write_text("{{ messages }}")
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [0]}))
            (root / "preprocessor_config.json").write_text(
                json.dumps(
                    {
                        "patch_size": 14,
                        "downsample_mode": "16x",
                        "norm_mean": [0.5, 0.5, 0.5],
                        "norm_std": [0.5, 0.5, 0.5],
                    }
                )
            )

            with SafetensorsSource(root) as base:
                model = build_model(base, components=("text", "vision", "audio"))
                self.assertEqual(model.parameters["text/token_embedding"].shape, (248320, h))
                self.assertEqual(model.parameters["vision/patch_embedding"].shape, (vh, 640))
                self.assertEqual(model.parameters["vision/vit_merger/fc1"].shape, (128, 4 * vh))
                self.assertEqual(model.parameters["vision/merger/norm_weight"].shape, (4 * vh,))
                self.assertEqual(model.parameters["audio/conv1/weight"].shape, (ah, 80, 3))
                self.assertEqual(model.parameters["audio/layers/0/attention/key_bias"].shape, (ah,))
                self.assertEqual(model.parameters["audio/projector/linear1"].shape, (h, ah))
                self.assertEqual(model.components["audio"]["config"]["chunk_frames"], 50)

                recipe = Recipe(model)
                RECIPES["minicpm_o_5_5"](model, recipe, {"base": base})
                sel = {name: entries[0].format for name, entries in recipe.selections.items()}
                self.assertEqual(sel["text/token_embedding"], Q8)
                self.assertEqual(sel["text/output_head"], Q6)
                self.assertEqual(sel["vision/patch_embedding"], "bf16")
                self.assertEqual(sel["vision/layers/0/mlp/fc1"], "bf16")
                self.assertEqual(sel["vision/vit_merger/fc1"], Q4)
                self.assertEqual(sel["vision/vit_merger/fc2"], Q5)
                self.assertEqual(sel["vision/merger/fc1"], "bf16")
                self.assertEqual(sel["vision/merger/fc2"], Q8)
                self.assertEqual(sel["audio/layers/0/mlp/fc1"], "bf16")
                self.assertEqual(sel["audio/projector/linear1"], "bf16")
                prepared = recipe.prepare()
                self.assertTrue(len(prepared.weights) > 0)

    def test_tts_config_weight_norm_and_frontend_features(self) -> None:
        cfg = _minimal_minicpm_config(raw_vocab=248168)
        cfg["tts_config"] = {
            "llm_dim": 64,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 20,
            "num_attention_heads": 12,
            "num_key_value_heads": 12,
            "num_audio_tokens": 6562,
            "num_text_tokens": 248320,
        }
        tc = text_config(cfg, mtp=False)
        ttsc = tts_config(cfg, tc, ["zh", "en"])
        self.assertEqual(ttsc["padded_audio_tokens"], 6592)
        self.assertEqual(ttsc["voices"], ["zh", "en"])
        self.assertEqual(ttsc["default_voice"], "zh")
        self.assertEqual(ttsc["tts_bos_token_id"], 248100)
        self.assertEqual(ttsc["tts_eos_token_id"], 248101)

        # Weight-norm folding matches PyTorch weight_norm definition: g * v / ||v||_2
        g = torch.tensor([[2.0], [3.0]], dtype=torch.float32)
        v = torch.tensor([[3.0, 4.0], [0.0, 5.0]], dtype=torch.float32)
        folded = _fold_weight_norm(g, v)
        expected = torch.tensor([[1.2, 1.6], [0.0, 3.0]], dtype=torch.float32)
        self.assertTrue(torch.allclose(folded, expected, atol=1e-6))

        # Audio feature extractors produce exact expected shapes on 0.5s sine wave
        import numpy as np

        fb128 = _slaney_mel_filterbank(16000, 400, 128)
        self.assertEqual(fb128.shape, (128, 201))
        fb80 = _slaney_mel_filterbank(24000, 1920, 80, fmin=0.0, fmax=8000.0)
        self.assertEqual(fb80.shape, (80, 961))

        wav16 = (0.2 * np.sin(2.0 * np.pi * 440.0 * np.arange(8000) / 16000.0)).astype(np.float32)
        fbank80 = _kaldi_fbank_80(wav16)
        self.assertEqual(fbank80.ndim, 2)
        self.assertEqual(fbank80.shape[1], 80)


if __name__ == "__main__":
    unittest.main()
