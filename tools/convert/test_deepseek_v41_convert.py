"""Exercise both recipes on a narrow checkpoint with all 40 + 3 layers."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256
from tools.artifact.codecs.fp8_row import dequantize_fp8_row_scaled
from tools.artifact.reader import Artifact
from tools.artifact.schema import binding_parts
from tools.convert.__main__ import main
from tools.convert.deepseek_v41 import build_model, validate_manifests
from tools.convert.official_recipes import RECIPES
from tools.convert.sources.safetensors import SafetensorsSource

LAYERS = [(f"text/layers/{i}", f"layers.{i}", 2) for i in range(40)] + [
    (f"dspark/layers/{i}", f"mtp.{i}", 1) for i in range(3)
]
FP8 = "fp8_e4m3fn_row_bf16"


def _bytes(t):
    return t.contiguous().view(torch.uint8).numpy().tobytes()


def _save(root, config, tensors):
    (root / "config.json").write_text(json.dumps(config))
    filename = "model.safetensors"
    save_file(tensors, root / filename)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: filename for name in tensors}})
    )


def _checkpoint(base, exl):
    """Use independent gate and up transform planes, with DSpark absent from tensor_storage."""
    base.mkdir()
    exl.mkdir()
    config = dict(
        architectures=["DeepseekV41ForCausalLM"],
        bos_token_id=0,
        eos_token_id=1,
        image_token_id=3,
        pad_token_id=2,
        quantization_config=dict(
            quant_method="fp8", scale_fmt="ue8m0", weight_block_size=[32, 32], expert_dtype="fp4"
        ),
        text_config=dict(
            hidden_size=256,
            vocab_size=32,
            num_hidden_layers=40,
            num_nextn_predict_layers=3,
            hc_mult=4,
            n_routed_experts=2,
            dspark_n_routed_experts=1,
            n_shared_experts=1,
            dspark_markov_rank=16,
            dspark_target_layer_ids=[37, 38, 39],
            moe_intermediate_size=512,
            num_attention_heads=2,
            head_dim=32,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
            kv_source_layer_ids=[2, 8, 14, 20],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            index_head_dim=32,
            index_n_heads=2,
            engram_layer_ids=[1, 14],
            engram_num_embeddings=[88, 152],
            engram_head_dim=256,
            engram_max_ngram_size=3,
            engram_n_heads=2,
            engram_vocab_size=17,
            engram_compressed_vocab_size=30,
        ),
        vision_config=dict(
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            patch_size=2,
            downsample_ratio=3,
        ),
    )
    vocab = ["A", "a", "á", *map(str, range(3, 32))]
    tok = Tokenizer(models.WordLevel({v: i for i, v in enumerate(vocab)}))
    tok.save(str(base / "tokenizer.json"))
    (base / "tokenizer_config.json").write_text("{}")
    (base / "chat_template.jinja").write_text("{{ messages }}")
    quant = dict(
        quant_method="exl3",
        codebook="mul1",
        mtp_bits=4,
        original_quantization_config=config["quantization_config"],
    )
    official, tensors, storage = {}, {}, {}
    generator = torch.Generator().manual_seed(42)

    def direct(key, *dims, dtype=torch.bfloat16):
        official[key] = torch.randn(*dims, generator=generator).to(dtype)

    def fp8(key, n, k, table=False):
        data = torch.randn(n, k, generator=generator)
        official[key + ".weight"] = data.to(torch.float8_e4m3fn)
        scales = torch.randint(
            123, 129, (n if table else n // 32, k // 32), dtype=torch.uint8, generator=generator
        )
        official[key + ".scale"] = scales.view(torch.float8_e8m0fnu)

    direct("embed.weight", 32, 256)
    direct("head.weight", 32, 256)
    direct("norm.weight", 256)
    for key in ("image_start", "image_newline", "image_end"):
        direct(key, 256)
    direct("vision.patch_embed.proj.weight", 16, 12)
    direct("vision.patch_embed.proj.bias", 16)
    direct("vision.norm.weight", 16)
    for key in ("norm1", "norm2"):
        direct(f"vision.blocks.0.{key}.weight", 16)
    for key, n in (("wqkv", 48), ("wo", 16)):
        direct(f"vision.blocks.0.attn.{key}.weight", n, 16)
        direct(f"vision.blocks.0.attn.{key}.bias", n)
    direct("vision.blocks.0.mlp.w1.weight", 64, 16)
    direct("vision.blocks.0.mlp.w2.weight", 16, 32)
    for proj, k in (("w1", 144), ("w2", 256)):
        direct(f"aligner.{proj}.weight", 256, k)
        direct(f"aligner.{proj}.bias", 256)
    for _, scope, experts in LAYERS:
        for name in ("ffn", "attn"):
            direct(f"{scope}.{name}_norm.weight", 256)
            direct(f"{scope}.hc_{name}_fn", 24, 1024, dtype=torch.float32)
            direct(f"{scope}.hc_{name}_base", 24, dtype=torch.float32)
            direct(f"{scope}.hc_{name}_scale", 3, dtype=torch.float32)
        direct(scope + ".attn.attn_sink", 2, dtype=torch.float32)
        direct(scope + ".attn.q_norm.weight", 64)
        direct(scope + ".attn.kv_norm.weight", 32)
        fp8(scope + ".attn.wq_a", 64, 256)
        fp8(scope + ".attn.wq_b", 64, 64)
        fp8(scope + ".attn.wkv", 32, 256)
        fp8(scope + ".attn.wo_a", 64, 32)
        fp8(scope + ".attn.wo_b", 256, 64)
        direct(scope + ".ffn.gate.weight", experts, 256)
        for bias in ("bias", "bias_vl"):
            direct(scope + ".ffn.gate." + bias, experts, dtype=torch.float32)
        for role, n, k in (("w1", 512, 256), ("w3", 512, 256), ("w2", 256, 512)):
            fp8(scope + ".ffn.shared_experts." + role, n, k)
            for i in range(experts):
                p = f"{scope}.ffn.experts.{i}.{role}"
                # Each group fits a source scale exactly, while amax/6 and every
                # clipped candidate are strictly smaller than that scale.
                raw = torch.tensor([0x42, 0x76], dtype=torch.int8).repeat(n, k // 4)
                raw.reshape(-1, 128)[:, -16:] = 0x62
                scales = torch.full((n, k // 32), 126, dtype=torch.uint8)
                scales[:, 7::8] = 127
                # Make expert-order and gate/up swaps visible in the decoded bank.
                scales += 2 * i + (role == "w3")
                official[p + ".weight"] = raw
                official[p + ".scale"] = scales.view(torch.float8_e8m0fnu)
                bits = 4 if scope.startswith("mtp.") else 3 if role == "w2" else 2
                planes = {
                    p + ".mul1": torch.tensor(0x83DCD12D - 2**32, dtype=torch.int32),
                    p + ".trellis": torch.randint(
                        -32768,
                        32768,
                        (k // 16, n // 16, bits * 16),
                        dtype=torch.int16,
                        generator=generator,
                    ),
                    p + ".suh": torch.randn(k, generator=generator).half(),
                    p + ".svh": torch.randn(n, generator=generator).half(),
                }
                tensors.update(planes)
                if scope.startswith("layers."):
                    storage[p] = dict(
                        quant_format="exl3",
                        bits_per_weight=bits,
                        mul1_multiplier=0x83DCD12D,
                        stored_tensors={
                            key: dict(shape=list(t.shape), dtype=str(t.dtype), n_bytes=t.nbytes)
                            for key, t in planes.items()
                        },
                    )
    for layer in (2, 8, 14, 20):
        prefix = f"layers.{layer}.attn."
        direct(prefix + "compressor.wkv.weight", 32, 256)
        if layer != 20:
            direct(prefix + "compressor.wgate.weight", 32, 256)
        direct(prefix + "compressor.norm.weight", 32)
        direct(prefix + "indexer.wk.weight", 32, 32)
        direct(prefix + "indexer.k_norm.weight", 32)
    for layer in (2, 8, 14, 20, 24, 28, 32, 36):
        fp8(f"layers.{layer}.attn.indexer.wq_b", 64, 64)
        direct(f"layers.{layer}.attn.indexer.weights_proj.weight", 2, 256)
    for layer, rows in ((1, 88), (14, 152)):
        prefix = f"layers.{layer}.engram."
        fp8(prefix + "embed", rows, 256, True)
        fp8(prefix + "wkv", 1280, 1024)
        direct(prefix + "q_weight", 4, 256)
        direct(prefix + "k_weight", 4, 256)
    fp8("mtp.0.main_proj", 256, 768)
    direct("mtp.0.main_norm.weight", 256)
    direct("mtp.2.norm.weight", 256)
    direct("mtp.2.markov_head.embed.weight", 32, 16)
    direct("mtp.2.markov_head.head.weight", 32, 16)
    direct("mtp.2.confidence_head.proj.weight", 1, 272)
    tensors["mtp.0.main_proj.trellis"] = torch.zeros(1, dtype=torch.int16)
    _save(base, config, official)
    _save(exl, dict(config, quantization_config=quant), tensors)
    (exl / "quantization_config.json").write_text(json.dumps(dict(quant, tensor_storage=storage)))
    return official, tensors


class ConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.base = cls.root / "official"
        cls.exl = cls.root / "exl3"
        cls.official, cls.tensors = _checkpoint(cls.base, cls.exl)

    def convert(self, name):
        path = self.root / (name + ".ninfer")
        args = [
            "--model",
            str(self.base),
            "--recipe",
            "deepseek_v41_" + name,
            "--device",
            "cpu",
            "--rows-per-chunk",
            "373",
            "--out",
            str(path),
        ]
        if name == "spark_exl3":
            args.extend(["--source", f"exl3={self.exl}"])
        with redirect_stdout(StringIO()):
            main(args)
        return Artifact(path)

    def test_reject_missing_or_ragged(self):
        with SafetensorsSource(self.base) as o, SafetensorsSource(self.exl) as x:
            key = "mtp.0.ffn.experts.0.w1.mul1"
            file = x.weight_map.pop(key)
            with self.assertRaisesRegex(ValueError, "missing"):
                validate_manifests(o, x)
            x.weight_map[key] = file
            for bad in (3, 2.5):
                with tempfile.TemporaryDirectory() as tmp:
                    q = json.loads((self.exl / "quantization_config.json").read_text())
                    q["tensor_storage"]["layers.0.ffn.experts.1.w1"]["bits_per_weight"] = bad
                    x.root = Path(tmp)
                    (x.root / "quantization_config.json").write_text(json.dumps(q))
                    with self.assertRaisesRegex(ValueError, "fractional|ragged"):
                        validate_manifests(o, x)
            for key in ("mtp.2.markov_head.head.weight", "layers.14.engram.k_weight"):
                file = o.weight_map.pop(key)
                with self.assertRaisesRegex(ValueError, "missing"):
                    validate_manifests(o)
                o.weight_map[key] = file
            o.weight_map["layers.1.engram.qk_weight"] = file
            with self.assertRaisesRegex(ValueError, "unexpected"):
                validate_manifests(o)

    def test_mtp_payload_validation_before_writing(self):
        prefix = "mtp.0.ffn.experts.0.w2."
        for plane, data in (
            ("mul1", torch.tensor(1, dtype=torch.int32)),
            ("suh", torch.ones(512, dtype=torch.bfloat16)),
            ("trellis", torch.zeros(32, 16, 48, dtype=torch.int16)),
        ):
            with self.subTest(plane=plane), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                config = json.loads((self.exl / "config.json").read_text())
                _save(root, config, {**self.tensors, prefix + plane: data})
                (root / "quantization_config.json").write_bytes(
                    (self.exl / "quantization_config.json").read_bytes()
                )
                target = root / "broken.ninfer"
                with self.assertRaisesRegex(ValueError, "mtp.0.ffn.experts.0.w2"):
                    main(
                        [
                            "--model",
                            str(self.base),
                            "--source",
                            f"exl3={root}",
                            "--out",
                            str(target),
                            "--recipe",
                            "deepseek_v41_spark_exl3",
                            "--device",
                            "cpu",
                        ]
                    )
                self.assertFalse(target.exists())

    def test_manifests_and_production_shapes(self):
        self.assertEqual(
            {name for name in RECIPES if name.startswith("deepseek_v41")},
            {"deepseek_v41_spark_exl3", "deepseek_v41_f4f8"},
        )
        with SafetensorsSource(self.base) as base, SafetensorsSource(self.exl) as exl:
            direct = validate_manifests(base)
            mixed = validate_manifests(base, exl)
            self.assertEqual(base.bytes_read + exl.bytes_read, 0)
            self.assertEqual(direct["official"], len(self.official))
            self.assertEqual(
                direct["official_expected_bytes"], sum(t.nbytes for t in self.official.values())
            )
            self.assertEqual(direct["official_routed_used"], 498)
            self.assertEqual(
                mixed["official_non_routed"] + mixed["official_routed_replaced"], len(self.official)
            )
            self.assertEqual(mixed["official_routed_replaced"], 498)
            self.assertEqual(mixed["official_routed_used"], 0)
            self.assertEqual(mixed["exl3_routed"], len(self.tensors) - 1)
            self.assertEqual(mixed["exl3_non_routed_ignored"], 1)
            self.assertEqual(
                mixed["exl3_banks_by_format"],
                {"exl3_mul1_b2": 80, "exl3_mul1_b3": 40, "exl3_mul1_b4": 9},
            )

            # Logical construction is lazy, so exercise the published projection
            # dimensions without allocating full-size weight payloads.
            base.config["text_config"].update(
                hidden_size=5120, moe_intermediate_size=2304,
                num_attention_heads=64, head_dim=512, q_lora_rank=1280,
                o_lora_rank=1024, o_groups=8,
                n_routed_experts=384, dspark_n_routed_experts=128,
            )
            params = build_model(base).parameters
            for path, _, _ in LAYERS:
                self.assertEqual(params[path + "/attn/wo_a"].shape, (8, 1024, 4096))
                experts = 384 if path.startswith("text/") else 128
                self.assertEqual(params[path + "/ffn/experts/w1"].shape, (experts, 2304, 5120))
                self.assertEqual(params[path + "/ffn/experts/w2"].shape, (experts, 5120, 2304))
            for layer in (1, 14):
                self.assertEqual(params[f"text/layers/{layer}/engram/qk_weight"].shape, (4, 5120))
            self.assertEqual(base.bytes_read, 0)

    def check_engram(self, art, payloads, spark):
        controls = art.directory.components["text"]["resources"]
        np.testing.assert_array_equal(
            np.frombuffer(payloads[controls["compressed_token_map"]], "<i4"),
            [0, 0, *range(30)],
        )
        np.testing.assert_array_equal(
            np.frombuffer(payloads[controls["engram_primes"]], "<i8"),
            [17, 19, 23, 29, 31, 37, 41, 43],
        )
        # Reference values from the official hash routine for this 30-key domain.
        np.testing.assert_array_equal(
            np.frombuffer(payloads[controls["engram_multipliers"]], "<i8"),
            [253120922047154441, 15986433394620775, 118777194982298791,
             223673140325829569, 170143628917212277, 102135271233735825],
        )
        bindings = art.directory.bindings
        for layer, rows in ((1, 88), (14, 152)):
            prefix, key = f"text/layers/{layer}/engram/", f"layers.{layer}.engram."
            self.assertNotIn(prefix + "q_weight", bindings)
            self.assertNotIn(prefix + "k_weight", bindings)
            qk = art.object(bindings[prefix + "qk_weight"]["object"])
            self.assertEqual((qk.format, qk.shape), ("fp32", (4, 256)))
            q, k = (self.official[key + s + "_weight"].double() for s in ("q", "k"))
            actual = np.frombuffer(payloads[qk.id], "<f4").reshape(qk.shape)
            np.testing.assert_allclose(actual, (q * k).numpy(), rtol=1e-7, atol=0)

            table = art.object(bindings[prefix + "embed"]["object"])
            self.assertEqual((table.format, table.shape), ("mxfp8", (rows, 256)))
            self.assertEqual(
                table.layout, "row_paged_g32_4k_v1" if spark else "row_interleaved_mxfp8_v1"
            )
            expected = bytearray((rows + 14) // 15 * 4096 if spark else rows * 264)
            for i in range(rows):
                offset = i // 15 * 4096 + i % 15 * 264 if spark else i * 264
                row = _bytes(self.official[key + "embed.weight"][i])
                row += _bytes(self.official[key + "embed.scale"][i])
                expected[offset : offset + 264] = row
            self.assertEqual(payloads[table.id], expected)

    def check_placement(self, art):
        sections = {}
        for name, binding in art.directory.bindings.items():
            if name in ("dspark/output_head", "dspark/token_embedding"):
                continue  # aliases of the first section
            if name.startswith("text/layers/"):
                section = (4 if name.endswith("/engram/embed") else 3, int(name.split("/")[2]))
            else:
                section = {"text": (0,), "vision": (1,), "dspark": (2, 0), "proposal": (2, 3)}[
                    name.split("/")[0]
                ]
            for obj, _, _ in binding_parts(binding, art.by_id):
                self.assertEqual(sections.setdefault(obj, section), section)
        physical = [sections[obj.id] for obj in art.objects if obj.kind == "tensor"]
        self.assertEqual(physical, sorted(physical))
        self.assertEqual(physical[-2:], [(4, 1), (4, 14)])

    def check_projection(self, obj, data, keys, spark):
        codes = torch.cat([self.official[key + ".weight"].view(torch.uint8) for key in keys])
        scales = torch.cat([self.official[key + ".scale"].view(torch.uint8) for key in keys])
        scales = scales.repeat_interleave(32, 0)
        if spark:
            self.assertEqual((obj.format, obj.layout), ("mxfp8", "row_group_scale_v1"))
            self.assertEqual(data, _bytes(codes) + _bytes(scales))
        else:
            self.assertEqual((obj.format, obj.layout), (FP8, "row_scale_v1"))
            ref = codes.view(torch.float8_e4m3fn).float()
            ref *= torch.exp2(scales.float() - 127).repeat_interleave(32, 1)
            actual = dequantize_fp8_row_scaled(data, obj.shape).reshape_as(ref)
            self.assertLess(float((actual - ref).norm() / ref.norm()), 1e-5)

    def check_common(self, art, payloads, *, spark):
        bindings = art.directory.bindings
        uses = {use["parameter"]: use for use in art.directory.uses}

        def direct(name, key, dtype=torch.bfloat16):
            obj = art.object(bindings[name]["object"])
            self.assertEqual(obj.format, "fp32" if dtype == torch.float32 else "bf16")
            self.assertEqual(payloads[obj.id], _bytes(self.official[key].to(dtype)))

        def pair(prefix, first, second, split, rows):
            obj = art.object(bindings[prefix + first]["parts"][0]["object"])
            self.assertEqual(obj.shape, (rows, 256))
            for role, a, b in ((first, 0, split), (second, split, rows)):
                parts = binding_parts(bindings[prefix + role], art.by_id)
                self.assertEqual(parts, ((obj.id, a * 256, b * 256),))
            return obj

        self.check_placement(art)
        self.check_engram(art, payloads, spark)
        self.assertEqual(art.directory.components["text"]["proposal"], {"domain": "full"})
        self.assertNotIn("proposal/token_ids", bindings)
        self.assertEqual(uses["proposal/head"]["input"], "dspark/final_hidden")
        self.assertEqual(uses["proposal/head"]["activation_policy"], "AllowA8")
        proposal = art.object(bindings["proposal/head"]["object"])
        self.assertEqual((proposal.format, proposal.shape), (FP8, (32, 256)))
        ref = self.official["head.weight"].float()
        actual = dequantize_fp8_row_scaled(payloads[proposal.id], proposal.shape)
        self.assertLess(float((actual - ref).norm() / ref.norm()), 0.04)
        for role in ("token_embedding", "output_head"):
            self.assertEqual(bindings["dspark/" + role], bindings["text/" + role])
        for component in ("text", "dspark"):
            self.assertEqual(uses[component + "/output_head"]["input"], component + "/final_hidden")
        direct("text/token_embedding", "embed.weight")
        direct("text/output_head", "head.weight")
        for role in ("markov_head.embed", "markov_head.head", "confidence_head.proj"):
            direct("dspark/layers/2/" + role.replace(".", "/"), f"mtp.2.{role}.weight")
        for name, binding in bindings.items():
            if name.startswith("vision/"):
                self.assertEqual(art.object(binding["object"]).format, "bf16")
        direct("vision/aligner/w1", "aligner.w1.weight")
        direct("vision/blocks/0/attn/wqkv", "vision.blocks.0.attn.wqkv.weight")

        for path, key, _ in LAYERS:
            for role in ("attn", "ffn"):
                for part in ("fn", "base", "scale"):
                    field = f"hc_{role}_{part}"
                    direct(path + "/" + field, key + "." + field,
                           torch.bfloat16 if part == "fn" else torch.float32)
            direct(path + "/attn/attn_sink", key + ".attn.attn_sink", torch.float32)
            direct(path + "/ffn/gate", key + ".ffn.gate.weight")
            for bias in ("bias", "bias_vl"):
                direct(path + "/ffn/gate/" + bias, key + ".ffn.gate." + bias, torch.float32)
            shared = pair(path + "/ffn/shared_experts/", "w1", "w3", 512, 1024)
            keys = [key + ".ffn.shared_experts." + role for role in ("w1", "w3")]
            self.check_projection(shared, payloads[shared.id], keys, spark)
            attn = path + "/attn/"
            wo = art.object(bindings[attn + "wo_a"]["object"])
            self.assertEqual(wo.shape, (2, 32, 32))
            self.assertEqual(uses[attn + "wo_a"]["activation_policy"], "AllowA8")
            self.check_projection(wo, payloads[wo.id], [key + ".attn.wo_a"], spark)
            self.assertIn("object", bindings[attn + "wq_b"])
            if path.startswith("text/"):
                qkv = pair(attn, "wq_a", "wkv", 64, 96)
                keys = [key + ".attn." + role for role in ("wq_a", "wkv")]
                self.check_projection(qkv, payloads[qkv.id], keys, spark)
            else:
                q, kv = (bindings[attn + role]["object"] for role in ("wq_a", "wkv"))
                self.assertNotEqual(q, kv)
        for layer in (2, 8, 14, 20, 24, 28, 32, 36):
            prefix = f"text/layers/{layer}/attn/indexer/"
            for role in ("wq_b", "weights_proj"):
                self.assertIn("object", bindings[prefix + role])
        for layer in (2, 8, 14):
            comp = pair(f"text/layers/{layer}/attn/compressor/", "wkv", "wgate", 32, 64)
            self.assertEqual(comp.format, "bf16")
            self.assertEqual(payloads[comp.id], b"".join(
                _bytes(self.official[f"layers.{layer}.attn.compressor.{r}.weight"])
                for r in ("wkv", "wgate")
            ))
        self.assertIn("object", bindings["text/layers/20/attn/compressor/wkv"])
        self.assertNotIn("text/layers/20/attn/compressor/wgate", bindings)

    def test_spark(self):
        with self.convert("spark_exl3") as art:
            payloads = {obj.id: art.read_object(obj.id) for obj in art.objects}
            self.check_common(art, payloads, spark=True)
            policies = {u["parameter"]: u["activation_policy"] for u in art.directory.uses}
            for path, key, experts in LAYERS:
                for role in ("w1", "w3", "w2"):
                    name = path + "/ffn/experts/" + role
                    self.assertEqual(policies[name], "AllowA8")
                    obj = art.object(art.directory.bindings[name]["object"])
                    down = role == "w2"
                    shape = (experts, 256, 512) if down else (experts, 512, 256)
                    self.assertEqual(obj.shape, shape)
                    bits = 4 if key.startswith("mtp.") else 3 if down else 2
                    self.assertEqual(obj.format, f"exl3_mul1_b{bits}")
                    self.assertEqual(
                        obj.layout, "exl3_tile_kmajor_v1" if down else "exl3_tile_nmajor_v1"
                    )
                    expected = bytearray()
                    for plane in ("trellis", "suh", "svh"):
                        for i in range(experts):
                            tensor = self.tensors[f"{key}.ffn.experts.{i}.{role}.{plane}"]
                            if plane == "trellis" and not down:
                                tensor = tensor.transpose(0, 1)
                            expected.extend(_bytes(tensor))
                    self.assertEqual(payloads[obj.id], expected)

    def test_f4f8(self):
        with self.convert("f4f8") as art:
            payloads = {obj.id: art.read_object(obj.id) for obj in art.objects}
            self.check_common(art, payloads, spark=False)
            bindings = art.directory.bindings
            policies = {u["parameter"]: u["activation_policy"] for u in art.directory.uses}
            group = torch.tensor([0.5, 1, 2, 3] * 56 + [1, 4] * 16)
            for path, _, experts in LAYERS:
                prefix = path + "/ffn/experts/"
                gate_up = art.object(bindings[prefix + "w1"]["parts"][0]["object"])
                down = art.object(bindings[prefix + "w2"]["object"])
                self.assertEqual(gate_up.shape, (experts, 1024, 256))
                self.assertEqual(down.shape, (experts, 256, 512))
                for obj in (gate_up, down):
                    self.assertEqual(obj.format, "fp4_e2m1_g256_fp32")
                    self.assertEqual(obj.layout, "row_group_scale_v1")
                for role in ("w1", "w3", "w2"):
                    self.assertEqual(policies[prefix + role], "AllowA8")
                for index, role in enumerate(("w1", "w3")):
                    width = 512 * 256
                    parts = binding_parts(bindings[prefix + role], art.by_id)
                    self.assertEqual(parts, tuple(
                        (gate_up.id, j * width, (j + 1) * width)
                        for j in range(index, 2 * experts, 2)
                    ))
                # Each G256 group is representable with one of its source scales.
                # The four matrices have distinct magnitudes in physical expert order.
                for obj, factors in ((gate_up, [1, 2, 4, 8]), (down, [1, 4])):
                    decoded = dequantize_fp4_g256(payloads[obj.id], obj.shape)
                    matrices = decoded.reshape(-1, 512, 256)
                    for matrix, factor in zip(matrices, factors[:len(matrices)], strict=True):
                        torch.testing.assert_close(matrix, (group * factor).expand_as(matrix))
