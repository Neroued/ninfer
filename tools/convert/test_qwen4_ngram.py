"""End-to-end tests for standalone Qwen4 n-gram table override export."""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from tools.artifact.codecs.q8_paged import dequantize_q8_paged
from tools.artifact.reader import Artifact
from tools.convert.__main__ import main as convert_main


def _write_synthetic_qwen4_ple_checkpoint(
    root: Path,
    *,
    num_shards: int = 4,
    rows_per_shard: int = 64,
    row_width: int = 64,
    ple_layer_1based: int = 2,
) -> tuple[list[torch.Tensor], bytes]:
    ngram_size = 3
    heads_per_ngram = 8
    heads = (ngram_size - 1) * heads_per_ngram
    embed_dim = row_width * heads
    config = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "text_config": {
            "hidden_size": 256,
            "vocab_size": 1024,
            "num_hidden_layers": 4,
            "max_position_embeddings": 4096,
            "hc_count": 2,
            "hc_lowrank": 32,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "linear_conv_kernel_dim": 4,
            "indexer_n_heads": 4,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 32,
            "indexer_compress_ratio": 4,
            "indexer_budget": 128,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 128,
            "shared_expert_intermediate_size": 128,
            "layer_types": [
                "linear_attention",
                "indexed_attention",
                "linear_attention",
                "indexed_attention",
            ],
            "ple_layer_ids": [ple_layer_1based],
            "ple_embed_dim": embed_dim,
            "ngram_size": ngram_size,
            "heads_per_ngram": heads_per_ngram,
            "split_ngram_parts": num_shards,
            "ple_conv_kernel_size": 4,
            "eos_token_id": 2,
            "rope_parameters": {"rope_theta": 1000000.0},
        },
    }
    (root / "config.json").write_text(json.dumps(config))

    torch.manual_seed(41)
    layer = ple_layer_1based - 1
    prefix = f"model.language_model.layers.{layer}.ple.ple_embedding."
    tensors: dict[str, torch.Tensor] = {}
    shards: list[torch.Tensor] = []
    for j in range(num_shards):
        w = (torch.randn(rows_per_shard, row_width) * 0.25).to(torch.bfloat16)
        shards.append(w)
        tensors[f"{prefix}ngram_embedding.shard_{j}.weight"] = w

    multipliers = torch.tensor([1315423911, 2654435761, 2246822519], dtype=torch.int64)
    total_rows = num_shards * rows_per_shard
    per_head = total_rows // heads
    vocab_sizes = torch.full((heads,), per_head, dtype=torch.int64)
    offsets = torch.arange(heads, dtype=torch.int64) * per_head
    tensors[f"{prefix}layer_multipliers"] = multipliers
    tensors[f"{prefix}ngram_heads_vocab_sizes"] = vocab_sizes
    tensors[f"{prefix}ngram_heads_offsets"] = offsets

    save_file(tensors, str(root / "model.safetensors"))
    expected_controls = b"".join(
        struct.pack(f"<{t.numel()}q", *t.tolist())
        for t in (multipliers, vocab_sizes, offsets)
    )
    return shards, expected_controls


class Qwen4NgramOverrideConvertTest(unittest.TestCase):
    def test_convert_q8_and_bf16_overrides_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            shards, expected_controls = _write_synthetic_qwen4_ple_checkpoint(ckpt)

            q8_out = root / "qwen4.ngram-q8.ninfer"
            convert_main(
                [
                    "--model",
                    str(ckpt),
                    "--recipe",
                    "qwen4_ngram_q8",
                    "--components",
                    "ngram_table",
                    "--device",
                    "cpu",
                    "--out",
                    str(q8_out),
                ]
            )
            with Artifact.open(q8_out) as art:
                self.assertEqual(len(art.directory.files), 1)
                cfg = art.directory.components["text"]["config"]
                self.assertEqual(cfg["architectures"], ["NInferTableOverride"])
                self.assertEqual(cfg["model_type"], "ninfer_table_override")
                self.assertEqual(cfg["override_kind"], "ngram_table")
                self.assertEqual(cfg["target_architecture"], "Qwen4MoeForCausalLM")
                self.assertEqual(cfg["target_model_type"], "qwen4_moe_text")
                self.assertEqual(cfg["ple_layer_ids"], [1])
                self.assertEqual(cfg["ple_shard_shape"], [64, 64])
                self.assertEqual(
                    list(art.directory.bindings.keys()),
                    ["text/layers/1/ple/table"],
                )
                controls_id = art.directory.components["text"]["resources"]["ple_hash_controls"]
                self.assertEqual(art.read_object(controls_id), expected_controls)

                parts = art.directory.bindings["text/layers/1/ple/table"]["parts"]
                self.assertEqual(len(parts), 4)
                for idx, part in enumerate(parts):
                    obj = art.object(part["object"])
                    self.assertEqual(obj.format, "q8_g32_fp16")
                    self.assertEqual(obj.layout, "row_paged_g32_4k_v1")
                    self.assertEqual(obj.offset % 4096, 0)
                    self.assertEqual(tuple(obj.shape), (64, 64))
                    recon = dequantize_q8_paged(art.read_object(part["object"]), obj.shape)
                    ref = shards[idx].float()
                    rel_l2 = float((recon - ref).norm() / ref.norm())
                    self.assertLess(rel_l2, 0.01)

            bf16_out = root / "qwen4.ngram-bf16.ninfer"
            convert_main(
                [
                    "--model",
                    str(ckpt),
                    "--recipe",
                    "qwen4_ngram_bf16",
                    "--components",
                    "ngram_table",
                    "--device",
                    "cpu",
                    "--out",
                    str(bf16_out),
                ]
            )
            with Artifact.open(bf16_out) as art:
                self.assertEqual(len(art.directory.files), 1)
                parts = art.directory.bindings["text/layers/1/ple/table"]["parts"]
                self.assertEqual(len(parts), 4)
                for idx, part in enumerate(parts):
                    obj = art.object(part["object"])
                    self.assertEqual(obj.format, "bf16")
                    self.assertEqual(obj.layout, "contiguous_le_v1")
                    self.assertEqual(obj.offset % 256, 0)
                    raw = art.read_object(part["object"])
                    expected_raw = shards[idx].contiguous().view(torch.uint8).numpy().tobytes()
                    self.assertEqual(raw, expected_raw)

    def test_rejects_invalid_component_combinations_and_flags(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpt = root / "ckpt"
            ckpt.mkdir()
            _write_synthetic_qwen4_ple_checkpoint(ckpt)
            out = root / "bad.ninfer"
            template = root / "chat.jinja"
            template.write_text("{{ messages }}")

            with self.assertRaisesRegex(ValueError, "cannot be combined"):
                convert_main(
                    [
                        "--model",
                        str(ckpt),
                        "--recipe",
                        "qwen4_ngram_q8",
                        "--components",
                        "text,ngram_table",
                        "--device",
                        "cpu",
                        "--out",
                        str(out),
                    ]
                )
            with self.assertRaisesRegex(ValueError, "do not accept"):
                convert_main(
                    [
                        "--model",
                        str(ckpt),
                        "--recipe",
                        "qwen4_ngram_q8",
                        "--components",
                        "ngram_table",
                        "--proposal",
                        "--device",
                        "cpu",
                        "--out",
                        str(out),
                    ]
                )
            with self.assertRaisesRegex(ValueError, "do not accept"):
                convert_main(
                    [
                        "--model",
                        str(ckpt),
                        "--recipe",
                        "qwen4_ngram_q8",
                        "--components",
                        "ngram_table",
                        "--chat-template",
                        str(template),
                        "--device",
                        "cpu",
                        "--out",
                        str(out),
                    ]
                )


if __name__ == "__main__":
    unittest.main()
