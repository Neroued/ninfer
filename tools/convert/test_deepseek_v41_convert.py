"""Conversion checks. Set DSV41_REF_DIR to the folder containing official/ and exl3/
to also compare the published manifests, tokenizer and inference/engram.py.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from safetensors.torch import save_file
from tokenizers import Tokenizer, models
import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256
from tools.artifact.codecs.fp8_row import dequantize_fp8_row_scaled
from tools.artifact.reader import Artifact
from tools.convert.__main__ import main
from tools.convert.deepseek_v41 import validate_manifests
from tools.convert.engram_resources import bake_engram_resources
from tools.convert.quantization.fp4_g256 import quantize_fp4_g256
from tools.convert.sources.safetensors import SafetensorsSource


def _find_reader_test_binary() -> Path | None:
    override = os.getenv("NINFER_TEST_READER_BIN")
    if override:
        path = Path(override).expanduser().resolve()
        if path.is_file() and os.access(path, os.X_OK):
            return path

    def find(root):
        return next(
            (p for p in sorted(root.glob("build/*-release/tests/unit_cpu/test_exl3_slice"))
             if p.is_file() and os.access(p, os.X_OK)),
            None,
        )

    root = Path(__file__).resolve().parents[2]
    local = find(root)
    if local is not None:
        return local
    try:
        common = subprocess.check_output(
            ["git", "rev-parse", "--git-common-dir"], cwd=root, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return find((root / common).resolve().parent)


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
    """One main layer, one integrated draft, two independent EXL3 gate/up banks."""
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
            num_hidden_layers=1,
            num_nextn_predict_layers=1,
            hc_mult=4,
            n_routed_experts=2,
            dspark_n_routed_experts=1,
            n_shared_experts=1,
            dspark_markov_rank=16,
            dspark_target_layer_ids=[0],
            moe_intermediate_size=512,
            num_attention_heads=2,
            head_dim=32,
            q_lora_rank=64,
            o_lora_rank=32,
            o_groups=2,
            compress_ratios=[0, 0],
            kv_source_layer_ids=[],
            index_source_layer_ids=[],
            engram_layer_ids=[0],
            engram_num_embeddings=[17],
            engram_head_dim=256,
            engram_max_ngram_size=2,
            engram_n_heads=1,
            engram_vocab_size=17,
            engram_compressed_vocab_size=32,
        ),
        vision_config=dict(
            num_hidden_layers=1,
            hidden_size=16,
            intermediate_size=32,
            patch_size=2,
            downsample_ratio=3,
        ),
    )
    tok = Tokenizer(models.WordLevel({str(i): i for i in range(32)}))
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
    for scope, experts in (("layers.0", 2), ("mtp.0", 1)):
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
                # Values 1,2,3 and 4 can share scale 1 exactly, while amax/6
                # and every clipped candidate are strictly smaller than 1.
                raw = torch.tensor([0x42, 0x76], dtype=torch.int8).repeat(n, k // 4)
                raw.reshape(-1, 128)[:, -16:] = 0x62
                scales = torch.full((n, k // 32), 126, dtype=torch.uint8)
                scales[:, 7::8] = 127
                official[p + ".weight"] = raw
                official[p + ".scale"] = scales.view(torch.float8_e8m0fnu)
                bits = 4 if scope == "mtp.0" else 3 if role == "w2" else 2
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
                if scope == "layers.0":
                    storage[p] = dict(
                        quant_format="exl3",
                        bits_per_weight=bits,
                        mul1_multiplier=0x83DCD12D,
                        stored_tensors={
                            key: dict(shape=list(t.shape), dtype=str(t.dtype), n_bytes=t.nbytes)
                            for key, t in planes.items()
                        },
                    )
    fp8("layers.0.engram.embed", 17, 256, True)
    fp8("layers.0.engram.wkv", 1280, 256)
    direct("layers.0.engram.q_weight", 4, 256)
    direct("layers.0.engram.k_weight", 4, 256)
    fp8("mtp.0.main_proj", 256, 256)
    direct("mtp.0.main_norm.weight", 256)
    direct("mtp.0.norm.weight", 256)
    direct("mtp.0.markov_head.embed.weight", 32, 16)
    direct("mtp.0.markov_head.head.weight", 32, 16)
    direct("mtp.0.confidence_head.proj.weight", 1, 272)
    tensors["mtp.0.main_proj.trellis"] = torch.zeros(1, dtype=torch.int16)
    _save(base, config, official)
    _save(exl, dict(config, quantization_config=quant), tensors)
    (exl / "quantization_config.json").write_text(json.dumps(dict(quant, tensor_storage=storage)))
    return official, tensors


class ConversionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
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
            "cuda" if torch.cuda.is_available() else "cpu",
            "--rows-per-chunk",
            "13",
            "--out",
            str(path),
        ]
        if name == "spark_exl3":
            args.extend(["--source", f"exl3={self.exl}"])
        with redirect_stdout(StringIO()):
            main(args)
        reader = _find_reader_test_binary()
        if reader is not None:
            subprocess.run(
                [str(reader), "--test-case=v3 Reader*", "--no-version"],
                env=dict(os.environ, NINFER_TEST_CONVERTED_ARTIFACT=str(path)),
                check=True,
            )
        return Artifact(path)

    def test_cpp_reader_binary_available(self):
        if _find_reader_test_binary() is None:
            self.skipTest("Build test_exl3_slice in a release build or set NINFER_TEST_READER_BIN")

    def tensor(self, artifact, name):
        obj = artifact.object(artifact.directory.bindings[name]["object"])
        return obj, artifact.read_object(obj.id)

    def verify_common(self, artifact, paged):
        def check(name, key, dtype):
            obj, data = self.tensor(artifact, name)
            self.assertEqual(obj.format, "fp32" if dtype == torch.float32 else "bf16")
            self.assertEqual(data, _bytes(self.official[key].to(dtype)))

        for parent, key in (("text/layers/0", "layers.0"), ("dspark/layers/0", "mtp.0")):
            for role in ("attn", "ffn"):
                for part in ("fn", "base", "scale"):
                    field = f"hc_{role}_{part}"
                    check(
                        parent + "/" + field,
                        key + "." + field,
                        torch.bfloat16 if part == "fn" else torch.float32,
                    )
            for bias in ("bias", "bias_vl"):
                check(parent + "/ffn/gate/" + bias, key + ".ffn.gate." + bias, torch.float32)
        for role in ("embed", "head"):
            check(
                "dspark/layers/0/markov_head/" + role,
                "mtp.0.markov_head." + role + ".weight",
                torch.bfloat16,
            )
        check(
            "dspark/layers/0/confidence_head/proj",
            "mtp.0.confidence_head.proj.weight",
            torch.float32,
        )
        check("text/token_embedding", "embed.weight", torch.bfloat16)
        check("text/output_head", "head.weight", torch.bfloat16)
        check("vision/aligner/w1", "aligner.w1.weight", torch.bfloat16)
        check("vision/blocks/0/attn/wqkv", "vision.blocks.0.attn.wqkv.weight", torch.bfloat16)
        for key in ("image_start", "image_newline", "image_end"):
            check("vision/" + key, key, torch.bfloat16)
        table, payload = self.tensor(artifact, "text/layers/0/engram/embed")
        self.assertEqual(
            table.layout, "row_paged_g32_4k_v1" if paged else "row_interleaved_mxfp8_v1"
        )
        self.assertEqual(table.shape, (17, 256))
        self.assertEqual(table.format, "mxfp8")
        expected = bytearray(8192 if paged else 17 * 264)
        for i in range(17):
            offset = i // 15 * 4096 + i % 15 * 264 if paged else i * 264
            row = _bytes(self.official["layers.0.engram.embed.weight"][i])
            row += _bytes(self.official["layers.0.engram.embed.scale"][i])
            expected[offset : offset + 264] = row
        self.assertEqual(payload, expected)
        controls = artifact.directory.components["text"]["resources"]
        np.testing.assert_array_equal(
            np.frombuffer(artifact.read_object(controls["compressed_token_map"]), "<i4"),
            np.arange(32),
        )
        self.assertEqual(
            artifact.read_object(controls["engram_primes"]), (17).to_bytes(8, "little")
        )
        self.assertEqual(len(artifact.read_object(controls["engram_multipliers"])), 16)

    def test_spark(self):
        with self.convert("spark_exl3") as art:
            self.verify_common(art, True)
            for path, prefix, count in (
                ("text/layers/0", "layers.0", 2),
                ("dspark/layers/0", "mtp.0", 1),
            ):
                for role in ("w1", "w2", "w3"):
                    obj, payload = self.tensor(art, path + "/ffn/experts/" + role)
                    down = role == "w2"
                    self.assertEqual(obj.shape, (count, 256, 512) if down else (count, 512, 256))
                    bits = 4 if prefix == "mtp.0" else 3 if down else 2
                    self.assertEqual(obj.format, f"exl3_mul1_b{bits}")
                    self.assertEqual(
                        obj.layout, "exl3_tile_kmajor_v1" if down else "exl3_tile_nmajor_v1"
                    )
                    expected = bytearray()
                    for field in ("trellis", "suh", "svh"):
                        for i in range(count):
                            tensor = self.tensors[f"{prefix}.ffn.experts.{i}.{role}.{field}"]
                            if field == "trellis" and not down:
                                tensor = tensor.transpose(0, 1)
                            expected.extend(_bytes(tensor))
                    self.assertEqual(payload, expected)
            obj, raw = self.tensor(art, "text/layers/0/attn/wq_a")
            self.assertEqual(obj.format, "mxfp8")
            block = self.official["layers.0.attn.wq_a.scale"].view(torch.uint8)
            self.assertEqual(
                raw,
                _bytes(self.official["layers.0.attn.wq_a.weight"])
                + _bytes(block.repeat_interleave(32, dim=0)),
            )

    def test_f4f8(self):
        with self.convert("f4f8") as art:
            self.verify_common(art, False)
            obj, data = self.tensor(art, "dspark/layers/0/attn/wq_a")
            self.assertEqual(obj.format, "fp8_e4m3fn_row_bf16")
            x = self.official["mtp.0.attn.wq_a.weight"].float()
            s = self.official["mtp.0.attn.wq_a.scale"].float()
            ref = x * s.repeat_interleave(32, 0).repeat_interleave(32, 1)
            recon = dequantize_fp8_row_scaled(data, obj.shape)
            self.assertLess(float((recon - ref).norm() / ref.norm()), 1e-5)
            report = json.loads((self.root / "f4f8.ninfer.conversion.json").read_text())
            self.assertIn("quantization_diagnostics", report)
            jobs = {p: j for j in report["methods"] for p in j["parameters"]}
            self.assertEqual(jobs["text/layers/0/ffn/experts/w2"]["method"], "quantize_fp4_g256")
            self.assertEqual(jobs["dspark/layers/0/attn/wq_a"]["method"], "quantize_fp8_row")
            self.assertEqual(jobs["text/layers/0/engram/wkv"]["method"], "quantize_fp8_row")
            for key in ("eta_p95", "top01_rel", "top01_mse_share", "peak_chop_p95", "status"):
                self.assertIn(key, jobs["text/layers/0/ffn/experts/w2"]["quantization"])
                self.assertIn(key, jobs["dspark/layers/0/attn/wq_a"]["quantization"])
            for parent in ("text", "dspark"):
                obj, data = self.tensor(art, f"{parent}/layers/0/ffn/experts/w2")
                self.assertEqual(obj.format, "fp4_e2m1_g256_fp32")
                recon = dequantize_fp4_g256(data, obj.shape)
                original = torch.tensor([0.5, 1, 2, 3] * 56 + [1, 4] * 16).repeat(*obj.shape[:2], 2)
                levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]) * (4 / 6)
                naive = (original.unsqueeze(-1) - levels).abs().amin(-1).norm()
                self.assertLess(float((recon - original).norm()), float(naive))
                self.assertTrue(torch.allclose(recon, original))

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
            del o.weight_map["mtp.0.markov_head.head.weight"]
            with self.assertRaisesRegex(ValueError, "missing"):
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

    def test_scale_search(self):
        data = torch.randn(3, 512, generator=torch.Generator().manual_seed(93))
        data[0, :256] = 0
        for lp in (3.0, 2.0):
            for source in (None, torch.rand(3, 16, generator=torch.Generator().manual_seed(42))):
                words = (
                    quantize_fp4_g256(data, source)
                    if lp == 3.0
                    else quantize_fp4_g256(data, source, lp=lp)
                )
                for i, group in enumerate(data.reshape(-1, 256).double()):
                    candidates = group.abs().max() / 6 * torch.arange(16, 33) / 32
                    extra = (
                        group.view(8, 32).abs().amax(-1) / 6
                        if source is None
                        else source.reshape(-1, 8)[i]
                    )
                    candidates = torch.cat([candidates, extra])
                    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]).double()

                    def error(scales):
                        distances = (group.abs() - scales[:, None, None] * levels[:, None]).abs()
                        return distances.pow(lp).amin(1).sum(-1)

                    selected = words.scales.flatten()[i : i + 1]
                    self.assertLessEqual(
                        error(selected).item(), error(candidates).min().item() + 1e-5
                    )


@unittest.skipUnless(os.getenv("DSV41_REF_DIR"), "requires published DSV41_REF_DIR metadata")
class PublishedReferenceTest(unittest.TestCase):
    def test_reference(self):
        root = Path(os.environ["DSV41_REF_DIR"])
        official = root / "official"
        with SafetensorsSource(official) as base, SafetensorsSource(root / "exl3") as exl:
            summary = validate_manifests(base, exl)
            print("Manifest dry run:", summary)
            self.assertEqual(
                summary,
                dict(
                    official=96085,
                    official_expected_bytes=510286023000,
                    official_unmatched=0,
                    exl3_banks_by_format={
                        "exl3_mul1_b2": 14,
                        "exl3_mul1_b3": 106,
                        "exl3_mul1_b4": 9,
                    },
                    official_non_routed=1621,
                    official_routed_replaced=94464,
                    official_routed_used=0,
                    exl3_routed=188928,
                    exl3_non_routed_ignored=3571,
                    expert_banks=129,
                    expert_matrices=47232,
                ),
            )
            metadata = json.loads((official / "model.safetensors.index.json").read_text())[
                "metadata"
            ]
            self.assertEqual(metadata["total_size"], summary["official_expected_bytes"])
            cfg = base.config["text_config"]
        reference = runpy.run_path(str(official / "inference" / "engram.py"))
        tokenizer = (official / "tokenizer.json").read_bytes()

        class Wrapper:
            backend_tokenizer = Tokenizer.from_str(tokenizer.decode())

            def __len__(self):
                return self.backend_tokenizer.get_vocab_size()

        tokens, size = reference["build_compressed_token_map"](Wrapper())
        self.assertEqual((len(tokens), size), (129280, 99092))
        layout = reference["EngramLayout"].from_args(SimpleNamespace(**cfg))
        multipliers = reference["compute_hash_multipliers"](layout.layer_ids, 4, size)
        resources = bake_engram_resources(cfg, tokenizer)
        self.assertEqual(resources["compressed_token_map"], np.array(tokens, dtype="<i4").tobytes())
        self.assertEqual(resources["engram_multipliers"], _bytes(multipliers))
        self.assertEqual(
            resources["engram_primes"],
            np.array(layout.primes, dtype="<i8").reshape(2, 24).tobytes(),
        )
