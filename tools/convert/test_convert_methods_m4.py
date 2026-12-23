"""End-to-end tests for M4 offline quantization methods, phase preservation and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest

import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256
from tools.artifact.codecs.fp8_block import decode_fp8_block_scaled_words
from tools.artifact.codecs.fp8_row import dequantize_fp8_row_scaled
from tools.artifact.codecs.int4_row import dequantize_int4_row
from tools.artifact.codecs.int8_row import dequantize_int8_row
from tools.artifact.codecs.mxfp8 import decode_mxfp8_words
from tools.artifact.codecs.nvfp4 import unswizzle_nvfp4_scales
from tools.artifact.layouts import block_scale_geometry
from tools.artifact.reader import Artifact
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import EncodedRows, LogicalSource, array_source


def _make_model(params: list[Parameter]) -> Model:
    model = Model(
        {"text": {"config": {"architectures": ["SyntheticTest"]}}},
        resources={},
        token_count=0,
        special_token_ids=(),
    )
    for param in params:
        model.add(param)
    return model


def _mxfp8_logical(codes_u8: torch.Tensor, scales_u8: torch.Tensor, label: str) -> LogicalSource:
    n, k = codes_u8.shape

    def read_encoded(begin: int, end: int) -> EncodedRows:
        return EncodedRows("mxfp8", codes_u8[begin:end], scales_u8[begin:end])

    def read_values(begin: int, end: int) -> torch.Tensor:
        r0, r1 = begin // k, (end + k - 1) // k
        words = read_encoded(r0, r1)
        vals = (
            words.codes.view(torch.float8_e4m3fn).float().reshape(-1, k // 32, 32)
            * torch.exp2(words.scales.float() - 127.0).unsqueeze(-1)
        ).reshape(-1)
        return vals[begin - r0 * k : end - r0 * k]

    return LogicalSource((n, k), label, read_values, read_encoded, encoded_format="mxfp8")


def _block_fp8_logical(
    codes_u8: torch.Tensor, scales_f32: torch.Tensor, label: str
) -> LogicalSource:
    n, k = codes_u8.shape

    def read_encoded(begin: int, end: int) -> EncodedRows:
        if begin % 128 or end % 128:
            raise ValueError("block FP8 requires 128-row alignment")
        return EncodedRows(
            "fp8_e4m3fn_block128x128_fp32",
            codes_u8[begin:end],
            scales_f32[begin // 128 : end // 128],
        )

    def read_values(begin: int, end: int) -> torch.Tensor:
        r0, r1 = (begin // (128 * k)) * 128, ((end + 128 * k - 1) // (128 * k)) * 128
        words = read_encoded(r0, r1)
        vals = (
            words.codes.view(torch.float8_e4m3fn)
            .float()
            .reshape(-1, 128, k // 128, 128)
            * words.scales[:, None, :, None]
        ).reshape(-1)
        return vals[begin - r0 * k : end - r0 * k]

    return LogicalSource(
        (n, k), label, read_values, read_encoded, encoded_format="fp8_e4m3fn_block128x128_fp32"
    )


def _mxfp4_logical(codes_u8: torch.Tensor, scales_u8: torch.Tensor, label: str) -> LogicalSource:
    shape = (*codes_u8.shape[:-1], codes_u8.shape[-1] * 2)
    k = shape[-1]
    flat_codes = codes_u8.reshape(-1, k // 2)
    flat_scales = scales_u8.reshape(-1, k // 32)

    def read_encoded(begin: int, end: int) -> EncodedRows:
        return EncodedRows("mxfp4", flat_codes[begin:end], flat_scales[begin:end])

    def read_values(begin: int, end: int) -> torch.Tensor:
        raise ValueError("MXFP4 logical source expects encoded reads")

    return LogicalSource(shape, label, read_values, read_encoded, encoded_format="mxfp4")


class ConvertMethodsM4Test(unittest.TestCase):
    def _run_case(self, device: str):
        gen = torch.Generator().manual_seed(2026)
        # 1. FP8_ROW from MXFP8 -> lossless pow2_zero_clip
        mxfp8_codes = (
            torch.randn(128, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        mxfp8_scales = torch.randint(123, 130, (128, 8), dtype=torch.uint8, generator=gen)
        mxfp8_src = _mxfp8_logical(mxfp8_codes, mxfp8_scales, "mxfp8_w")
        mxfp8_ref = mxfp8_src.values().reshape(128, 256)

        # 2. FP8_ROW from Block-128 FP8 -> src_block_zero_clip without BF16 truncation
        blk_codes = (
            torch.randn(256, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        # Deliberately non-power-of-two shared block scales across a 128-row band
        blk_scales = torch.tensor([[0.137, 0.137], [0.293, 0.293]], dtype=torch.float32)
        blk_src = _block_fp8_logical(blk_codes, blk_scales, "blk_fp8_w")
        blk_ref = blk_src.values().reshape(256, 256)

        # 3. BF16 -> FP8_BLOCK128 (both BF16 & FP32 scales) and MXFP8
        dense_bf16 = torch.randn(128, 256, generator=gen).bfloat16()
        # 4. INT4_ROW (2D + 3D bank) & INT8_ROW with asymmetric peaks & heavy tail
        int4_2d = torch.randn(64, 512, generator=gen).float()
        int4_2d[0, 0] = -12.0  # negative peak favoring positive scale [-8, 7]
        int4_2d[1, 0] = 12.0   # positive peak favoring negative scale flip
        int4_bank = torch.randn(2, 32, 256, generator=gen).float()
        int8_2d = torch.randn(48, 256, generator=gen).float()
        # 5. FP4_G256_LP with calibration.json channel_weights hook
        fp4_w = torch.randn(32, 512, generator=gen).float()
        cw = (torch.rand(512, generator=gen) + 0.5).tolist()
        # 6. MXFP4 -> NVFP4 lossless aligned & FP4_G256_LP from MXFP4
        mxfp4_codes = torch.randint(0, 256, (128, 128), dtype=torch.uint8, generator=gen)
        mxfp4_scales = torch.randint(120, 130, (128, 8), dtype=torch.uint8, generator=gen)
        mxfp4_src = _mxfp4_logical(mxfp4_codes, mxfp4_scales, "mxfp4_w")

        model = _make_model(
            [
                Parameter("p/fp8_from_mxfp8", (128, 256), mxfp8_src),
                Parameter("p/fp8_from_block", (256, 256), blk_src),
                Parameter("p/fp8_from_block_maxabs", (256, 256), blk_src),
                Parameter("p/fp8_blk_fp32", (128, 256), array_source(dense_bf16, "dense_bf16")),
                Parameter("p/fp8_blk_pow2", (128, 256), mxfp8_src),
                Parameter("p/mxfp8_from_bf16", (128, 256), array_source(dense_bf16, "dense_bf16")),
                Parameter("p/mxfp8_pass", (128, 256), mxfp8_src),
                Parameter("p/int4_2d", (64, 512), array_source(int4_2d, "int4_2d")),
                Parameter("p/int4_bank", (2, 32, 256), array_source(int4_bank, "int4_bank")),
                Parameter("p/int4_maxabs", (64, 512), array_source(int4_2d, "int4_2d")),
                Parameter("p/int8_2d", (48, 256), array_source(int8_2d, "int8_2d")),
                Parameter("p/fp4_cal", (32, 512), array_source(fp4_w, "fp4_w")),
                Parameter("p/fp4_from_mxfp4", (128, 256), mxfp4_src),
                Parameter("p/nvfp4_from_mxfp4", (128, 256), mxfp4_src),
            ]
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal_path = root / "calibration.json"
            cal_path.write_text(json.dumps({"parameters": {"p/fp4_cal": {"channel_weights": cw}}}))

            recipe = Recipe(model)
            recipe.assign("p/fp8_from_mxfp8", format="fp8_e4m3fn_row_bf16", method="fp8_row_maxabs")
            recipe.assign("p/fp8_from_block", format="fp8_e4m3fn_row_bf16", method="fp8_row_maxabs")
            recipe.assign(
                "p/fp8_from_block_maxabs",
                format="fp8_e4m3fn_row_bf16",
                method="fp8_row_maxabs",
                parameters={"phase_mode": "maxabs"},
            )
            recipe.assign(
                "p/fp8_blk_fp32", format="fp8_e4m3fn_block128x128_fp32", method="fp8_block_maxabs"
            )
            recipe.assign(
                "p/fp8_blk_pow2", format="fp8_e4m3fn_block128x128_bf16", method="fp8_block_maxabs"
            )
            recipe.assign("p/mxfp8_from_bf16", format="mxfp8", method="mxfp8_quant")
            recipe.assign("p/mxfp8_pass", format="mxfp8", method="mxfp8_quant")
            recipe.assign("p/int4_2d", format="int4_row_fp32", method="int4_row_lp")
            recipe.assign(
                "p/int4_bank",
                format="int4_row_fp32",
                method="int4_row_lp",
                layout="row_scale_v1",
            )
            recipe.group("p/int4_bank", shape=(2, 32, 256))
            recipe.assign("p/int4_maxabs", format="int4_row_fp32", method="int4_row_maxabs")
            recipe.assign("p/int8_2d", format="int8_row_fp32", method="int8_row_maxabs")
            recipe.assign(
                "p/fp4_cal",
                format="fp4_e2m1_g256_fp32",
                method="fp4_g256_lp",
                parameters={"lp": 3.0, "calibration": str(cal_path)},
            )
            recipe.assign(
                "p/fp4_from_mxfp4", format="fp4_e2m1_g256_fp32", method="fp4_g256_lp"
            )
            recipe.assign(
                "p/nvfp4_from_mxfp4", format="nvfp4", method="stored_scale_mse"
            )

            out = root / f"m4_{device}.ninfer"
            report = convert(model, recipe, out, device=device, rows_per_chunk=47)
            self.assertIn("quantization_diagnostics", report)
            jobs = {p: j for j in report["methods"] for p in j["parameters"]}

            with Artifact(out) as art:
                # 1. FP8_ROW from MXFP8: exact lossless pow2_zero_clip
                obj = art.object(art.directory.bindings["p/fp8_from_mxfp8"]["object"])
                recon = dequantize_fp8_row_scaled(art.read_object(obj.id), obj.shape)
                self.assertEqual(float((recon - mxfp8_ref).abs().max()), 0.0)
                self.assertIn("status", jobs["p/fp8_from_mxfp8"]["quantization"])

                # 2. FP8_ROW from Block-128 FP8: src_block_zero_clip drastically beats maxabs
                obj = art.object(art.directory.bindings["p/fp8_from_block"]["object"])
                recon = dequantize_fp8_row_scaled(art.read_object(obj.id), obj.shape)
                err_src = float((recon - blk_ref).norm() / blk_ref.norm())
                obj_m = art.object(art.directory.bindings["p/fp8_from_block_maxabs"]["object"])
                recon_m = dequantize_fp8_row_scaled(art.read_object(obj_m.id), obj_m.shape)
                err_maxabs = float((recon_m - blk_ref).norm() / blk_ref.norm())
                self.assertLess(err_src, 0.01)
                self.assertLess(err_src, 0.4 * err_maxabs)

                # 3. FP8_BLOCK128 FP32 scale & pow2 BF16 scale
                obj = art.object(art.directory.bindings["p/fp8_blk_fp32"]["object"])
                q, s = decode_fp8_block_scaled_words(art.read_object(obj.id), obj.shape, obj.format)
                self.assertEqual(s.dtype, torch.float32)
                self.assertIn("eta_p95", jobs["p/fp8_blk_fp32"]["quantization"])

                obj = art.object(art.directory.bindings["p/fp8_blk_pow2"]["object"])
                q, s = decode_fp8_block_scaled_words(art.read_object(obj.id), obj.shape, obj.format)
                recon_blk = (
                    q.view(torch.float8_e4m3fn).float().reshape(1, 128, 2, 128)
                    * s.float()[:, None, :, None]
                ).reshape(128, 256)
                self.assertEqual(float((recon_blk - mxfp8_ref).abs().max()), 0.0)

                # 4. MXFP8 quant & passthrough
                obj = art.object(art.directory.bindings["p/mxfp8_pass"]["object"])
                q, s = decode_mxfp8_words(art.read_object(obj.id), obj.shape)
                self.assertTrue(torch.equal(q, mxfp8_codes))
                self.assertTrue(torch.equal(s, mxfp8_scales))

                obj = art.object(art.directory.bindings["p/mxfp8_from_bf16"]["object"])
                q, s = decode_mxfp8_words(art.read_object(obj.id), obj.shape)
                recon_mx = (
                    q.view(torch.float8_e4m3fn).float().reshape(128, 8, 32)
                    * torch.exp2(s.float() - 127.0).unsqueeze(-1)
                ).reshape(128, 256)
                self.assertGreater(jobs["p/mxfp8_from_bf16"]["quantization"]["sqnr_db"], 22.0)
                self.assertLess(
                    float((recon_mx - dense_bf16.float()).norm() / dense_bf16.float().norm()),
                    0.08,
                )

                # 5. INT4_ROW 2D, 3D bank, maxabs & INT8_ROW
                obj = art.object(art.directory.bindings["p/int4_2d"]["object"])
                self.assertEqual(obj.layout, "row_scale_v1")
                recon_i4 = dequantize_int4_row(art.read_object(obj.id), obj.shape)
                self.assertLess(float((recon_i4 - int4_2d).norm() / int4_2d.norm()), 0.25)
                self.assertGreater(jobs["p/int4_2d"]["quantization"]["sqnr_db"], 12.0)
                # Verify diagnostic status and heavy-tail metrics
                self.assertIn("peak_chop_p95", jobs["p/int4_2d"]["quantization"])

                obj = art.object(art.directory.bindings["p/int4_bank"]["object"])
                self.assertEqual(obj.shape, (2, 32, 256))
                recon_bank = dequantize_int4_row(art.read_object(obj.id), obj.shape)
                self.assertEqual(recon_bank.shape, (2, 32, 256))
                self.assertLess(float((recon_bank - int4_bank).norm() / int4_bank.norm()), 0.25)

                obj = art.object(art.directory.bindings["p/int8_2d"]["object"])
                recon_i8 = dequantize_int8_row(art.read_object(obj.id), obj.shape)
                self.assertGreater(jobs["p/int8_2d"]["quantization"]["sqnr_db"], 34.0)
                self.assertLess(float((recon_i8 - int8_2d).norm() / int8_2d.norm()), 0.03)

                # 6. FP4_G256_LP with calibration.json + from MXFP4
                obj = art.object(art.directory.bindings["p/fp4_cal"]["object"])
                recon_fp4 = dequantize_fp4_g256(art.read_object(obj.id), obj.shape)
                self.assertEqual(recon_fp4.shape, (32, 512))
                self.assertGreater(jobs["p/fp4_cal"]["quantization"]["sqnr_db"], 10.0)

                obj = art.object(art.directory.bindings["p/fp4_from_mxfp4"]["object"])
                recon_fp4_mx = dequantize_fp4_g256(art.read_object(obj.id), obj.shape)
                self.assertEqual(recon_fp4_mx.shape, (128, 256))
                self.assertIn("top01_rel", jobs["p/fp4_from_mxfp4"]["quantization"])

                # 7. MXFP4 -> NVFP4 bit-exact lossless aligned rebase
                obj = art.object(art.directory.bindings["p/nvfp4_from_mxfp4"]["object"])
                payload = art.read_object(obj.id)
                g = block_scale_geometry("nvfp4", obj.shape)
                stored_codes = torch.frombuffer(bytearray(payload[: g.code_plane_bytes]), dtype=torch.uint8).reshape(128, 128)
                swizzled_scales = torch.frombuffer(
                    bytearray(payload[g.scale_plane_offset : g.matrix_scale_offset]),
                    dtype=torch.uint8,
                )
                stored_scales = unswizzle_nvfp4_scales(swizzled_scales, obj.shape)
                divisor = struct.unpack("<f", payload[g.matrix_scale_offset : g.matrix_scale_offset + 4])[0]
                levels = torch.tensor(
                    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
                    dtype=torch.float64,
                )
                ref_nib = torch.stack((mxfp4_codes & 15, mxfp4_codes >> 4), -1).reshape(128, 256).long()
                ref_vals = levels[ref_nib] * torch.exp2(mxfp4_scales.double() - 127.0).repeat_interleave(32, -1)
                nv_nib = torch.stack((stored_codes & 15, stored_codes >> 4), -1).reshape(128, 256).long()
                nv_vals = (
                    levels[nv_nib]
                    * stored_scales.view(torch.float8_e4m3fn).double().repeat_interleave(16, -1)
                    / divisor
                )
                self.assertEqual(float((nv_vals - ref_vals).abs().max()), 0.0)

    def test_audit_regressions_cpu(self):
        # 1. Chunk-size invariance of top01_mse_share and status (exact audit repro)
        g = torch.Generator().manual_seed(25)
        w = torch.randn(16, 512, generator=g) * 0.01
        w[:4] *= 3.0
        reports = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for chunk in (1, 16):
                model = _make_model([Parameter("p/w", (16, 512), array_source(w, "w"))])
                recipe = Recipe(model)
                recipe.assign("p/w", format="int4_row_fp32", method="int4_row_lp")
                rep = convert(
                    model, recipe, root / f"c{chunk}.ninfer", device="cpu", rows_per_chunk=chunk
                )
                reports[chunk] = rep["methods"][0]["quantization"]
        self.assertAlmostEqual(
            reports[1]["top01_mse_share"], reports[16]["top01_mse_share"], places=12
        )
        self.assertEqual(reports[1]["status"], reports[16]["status"])

        # 1b. Chunk-size invariance for multi-band src_block FP8 (exact recheck repro)
        g1b = torch.Generator().manual_seed(25)
        b_codes = (
            (torch.randn(256, 256, generator=g1b) * 90.0)
            .clamp(-448.0, 448.0)
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
        )
        b_scales = torch.tensor([[1.113, 1.181], [3.339, 3.543]], dtype=torch.float32) / 4096.0
        b_src = _block_fp8_logical(b_codes, b_scales, "recheck_blk")
        b_reports = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for chunk in (128, 256):
                model = _make_model([Parameter("p/b", (256, 256), b_src)])
                recipe = Recipe(model)
                recipe.assign("p/b", format="fp8_e4m3fn_row_bf16", method="fp8_row_maxabs")
                rep = convert(
                    model, recipe, root / f"b{chunk}.ninfer", device="cpu", rows_per_chunk=chunk
                )
                b_reports[chunk] = rep["methods"][0]["quantization"]
        self.assertAlmostEqual(
            b_reports[128]["top01_mse_share"], b_reports[256]["top01_mse_share"], places=12
        )
        self.assertEqual(b_reports[128]["status"], b_reports[256]["status"])

        # 2. 3D [2, 128, 256] block FP8 bank via matrix_sources + explicit src_block
        g2 = torch.Generator().manual_seed(77)
        c0 = torch.randn(128, 256, generator=g2).to(torch.float8_e4m3fn).view(torch.uint8)
        c1 = torch.randn(128, 256, generator=g2).to(torch.float8_e4m3fn).view(torch.uint8)
        s0 = torch.tensor([[0.125, 0.125]], dtype=torch.bfloat16)
        s1 = torch.tensor([[0.25, 0.25]], dtype=torch.float32)

        def _bf16_blk(codes_u8, scales_bf16, label):
            n, k = codes_u8.shape
            def re(b, e):
                return EncodedRows("fp8_e4m3fn_block128x128_bf16", codes_u8[b:e], scales_bf16[b // 128 : e // 128])
            def rv(b, e):
                r0, r1 = (b // (128 * k)) * 128, ((e + 128 * k - 1) // (128 * k)) * 128
                w_ = re(r0, r1)
                v = w_.codes.view(torch.float8_e4m3fn).float().reshape(-1, 128, k // 128, 128) * w_.scales.float()[:, None, :, None]
                return v.reshape(-1)[b - r0 * k : e - r0 * k]
            return LogicalSource((n, k), label, rv, re, encoded_format="fp8_e4m3fn_block128x128_bf16")

        src0 = _bf16_blk(c0, s0, "b0")
        src1 = _block_fp8_logical(c1, s1, "b1")
        bank_src = LogicalSource(
            (2, 128, 256),
            "bank_blk",
            lambda a, b: torch.cat([src0.values(), src1.values()])[a:b],
            encoded_format="fp8_e4m3fn_block128x128_fp32",
            matrix_sources=(src0, src1),
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 3D bank + mixed BF16/FP32 grouped 2D at chunk=256
            model = _make_model(
                [
                    Parameter("p/bank", (2, 128, 256), bank_src),
                    Parameter("p/g0", (128, 256), src0),
                    Parameter("p/g1", (128, 256), src1),
                ]
            )
            recipe = Recipe(model)
            recipe.assign(
                "p/bank",
                format="fp8_e4m3fn_row_bf16",
                method="fp8_row_maxabs",
                parameters={"phase_mode": "src_block"},
            )
            recipe.group("p/bank", shape=(2, 128, 256))
            recipe.assign(("p/g0", "p/g1"), format="fp8_e4m3fn_row_bf16", method="fp8_row_maxabs")
            recipe.group(("p/g0", "p/g1"))
            out = root / "blk_mix.ninfer"
            convert(model, recipe, out, device="cpu", rows_per_chunk=256)
            with Artifact(out) as art:
                obj = art.object(art.directory.bindings["p/bank"]["object"])
                recon_bank = dequantize_fp8_row_scaled(art.read_object(obj.id), obj.shape)
                ref_bank = torch.stack([src0.values().reshape(128, 256), src1.values().reshape(128, 256)])
                self.assertEqual(float((recon_bank - ref_bank).abs().max()), 0.0)
                obj_g = art.object(art.directory.bindings["p/g0"]["parts"][0]["object"])
                recon_g = dequantize_fp8_row_scaled(art.read_object(obj_g.id), obj_g.shape)
                ref_g = torch.cat([src0.values().reshape(128, 256), src1.values().reshape(128, 256)])
                self.assertEqual(float((recon_g - ref_g).abs().max()), 0.0)

        # 3. Same-path updated calibration.json reload + Tensor channel_weights in grouped assign
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cal = root / "cal.json"
            cw_a = [1.0] * 256
            cw_b = [1.0] * 128 + [100.0] * 128
            w_cal = torch.randn(4, 256, generator=torch.Generator().manual_seed(11))
            scales_out = []
            for idx, cw_vec in enumerate((cw_a, cw_b)):
                cal.write_text(json.dumps({"p/x": cw_vec}))
                model = _make_model([Parameter("p/x", (4, 256), array_source(w_cal, "x"))])
                recipe = Recipe(model)
                recipe.assign(
                    "p/x",
                    format="fp4_e2m1_g256_fp32",
                    method="fp4_g256_lp",
                    parameters={"calibration": str(cal)},
                )
                out = root / f"cal_{idx}.ninfer"
                convert(model, recipe, out, device="cpu")
                with Artifact(out) as art:
                    obj = art.object(art.directory.bindings["p/x"]["object"])
                    scales_out.append(art.read_object(obj.id))
            self.assertNotEqual(scales_out[0], scales_out[1])

            # Tensor channel_weights across grouped parameters + JSON serialization
            cw_t = torch.ones(256, dtype=torch.float32)
            model = _make_model(
                [
                    Parameter("p/a", (4, 256), array_source(w_cal, "a")),
                    Parameter("p/b", (4, 256), array_source(w_cal, "b")),
                ]
            )
            recipe = Recipe(model)
            recipe.assign(
                ("p/a", "p/b"),
                format="int4_row_fp32",
                method="int4_row_lp",
                parameters={"channel_weights": cw_t},
            )
            recipe.group(("p/a", "p/b"))
            rep = convert(model, recipe, root / "tensor_cw.ninfer", device="cpu")
            self.assertEqual(
                rep["methods"][0]["method_parameters"]["channel_weights"],
                {"type": "vector", "length": 256},
            )

    def test_streaming_block_fp8_bank_bit_exact_and_errors(self):
        """Verify 3D Block-FP8 GPU/CPU encoded streaming matches raw values bit-exact across chunks."""
        from concurrent.futures import ThreadPoolExecutor
        from tools.artifact.file_io import Writeback
        from tools.convert.methods import _WriteQueue

        gen = torch.Generator().manual_seed(2026)
        e, n, k = 3, 256, 512
        raw_codes = (
            torch.randn(e, n, k, generator=gen).clamp(-400.0, 400.0).to(torch.float8_e4m3fn).view(torch.uint8)
        )
        raw_scales = (torch.rand(e, n // 128, k // 128, generator=gen) + 0.25) / 1024.0
        decoded_ref = (
            raw_codes.view(torch.float8_e4m3fn)
            .float()
            .reshape(e, n // 128, 128, k // 128, 128)
            * raw_scales[:, :, None, :, None]
        ).reshape(e, n, k)

        def make_bank_encoded():
            children = tuple(
                _block_fp8_logical(raw_codes[i], raw_scales[i], f"blk_{i}")
                for i in range(e)
            )
            return LogicalSource(
                (e, n, k),
                "blk_bank",
                lambda a, b: decoded_ref.reshape(-1)[a:b],
                encoded_format="fp8_e4m3fn_block128x128_fp32",
                matrix_sources=children,
            )

        methods = [
            ("fp4", "fp4_e2m1_g256_fp32", "fp4_g256_lp", {}),
            ("i4", "int4_row_fp32", "int4_row_lp", {}),
            ("i8", "int8_row_fp32", "int8_row_maxabs", {}),
            ("f8r", "fp8_e4m3fn_row_bf16", "fp8_row_maxabs", {"phase_mode": "maxabs"}),
            ("f8b", "fp8_e4m3fn_block128x128_bf16", "fp8_block_maxabs", {}),
            ("mx8", "mxfp8", "mxfp8_quant", {}),
        ]
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Same-device bit-exact invariance: raw values small-chunk (128) vs encoded Block-FP8 multi-matrix chunk (384)
            for dev in devices:
                ref_model = _make_model(
                    [Parameter(f"p/{name}", (e, n, k), array_source(decoded_ref, name)) for name, *_ in methods]
                )
                ref_recipe = Recipe(ref_model)
                for name, fmt, meth, params in methods:
                    ref_recipe.assign(f"p/{name}", format=fmt, method=meth, parameters=params)
                    ref_recipe.group((f"p/{name}",), shape=(e, n, k))
                ref_out = root / f"ref_{dev}.ninfer"
                ref_rep = convert(ref_model, ref_recipe, ref_out, device=dev, rows_per_chunk=128)

                enc_model = _make_model(
                    [Parameter(f"p/{name}", (e, n, k), make_bank_encoded()) for name, *_ in methods]
                )
                enc_recipe = Recipe(enc_model)
                for name, fmt, meth, params in methods:
                    enc_recipe.assign(f"p/{name}", format=fmt, method=meth, parameters=params)
                    enc_recipe.group((f"p/{name}",), shape=(e, n, k))
                enc_out = root / f"enc_{dev}.ninfer"
                enc_rep = convert(enc_model, enc_recipe, enc_out, device=dev, rows_per_chunk=384)
                with Artifact(ref_out) as a_ref, Artifact(enc_out) as a_enc:
                    for name, *_ in methods:
                        oid_ref = a_ref.directory.bindings[f"p/{name}"]["object"]
                        oid_enc = a_enc.directory.bindings[f"p/{name}"]["object"]
                        self.assertEqual(
                            a_ref.read_object(oid_ref),
                            a_enc.read_object(oid_enc),
                            f"byte mismatch on {name} ({dev})",
                        )
                for m_ref, m_enc in zip(ref_rep["methods"], enc_rep["methods"]):
                    q_ref, q_enc = m_ref.get("quantization"), m_enc.get("quantization")
                    if q_ref and q_enc:
                        for key in ("sqnr_db", "eta_p95", "top01_rel", "top01_mse_share", "peak_chop_p95"):
                            if key in q_ref and q_ref[key] is not None:
                                self.assertAlmostEqual(q_ref[key], q_enc[key], places=5, msg=(m_ref["parameters"], dev, key))

            # Verify _WriteQueue propagates exceptions cleanly without deadlock
            def boom():
                raise RuntimeError("injected writer failure")

            with ThreadPoolExecutor(max_workers=1) as pool:
                with self.assertRaisesRegex(RuntimeError, "injected writer failure"):
                    with _WriteQueue(pool, max_pending=2) as wq:
                        wq.submit(boom)

            # Verify Writeback async cycle + flush
            wb_path = root / "wb.bin"
            with wb_path.open("wb") as f:
                wb = Writeback()
                f.write(b"x" * 4096)
                wb.written(f.fileno(), 4096)
                wb.flush()

    def test_cpu_end_to_end(self):
        self._run_case("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_end_to_end(self):
        self._run_case("cuda")


if __name__ == "__main__":
    unittest.main()
