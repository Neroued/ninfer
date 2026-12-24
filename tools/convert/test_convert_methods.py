"""End-to-end tests for offline quantization methods, phase preservation and diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch

import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256
from tools.artifact.codecs.fp8_block import (
    decode_fp8_block_scaled_words,
    dequantize_fp8_block_scaled,
)
from tools.artifact.codecs.fp8_row import decode_fp8_row_scaled_words, dequantize_fp8_row_scaled
from tools.artifact.codecs.int4_row import dequantize_int4_row
from tools.artifact.codecs.int8_row import dequantize_int8_row
from tools.artifact.codecs.mxfp8 import decode_mxfp8_words, dequantize_mxfp8
from tools.artifact.codecs.nvfp4 import decode_nvfp4_words, unswizzle_nvfp4_scales
from tools.artifact.codecs.nf4 import decode_nf4_words
from tools.artifact.codecs.row_split import dequantize_row_split
from tools.artifact.layouts import block_scale_geometry
from tools.artifact.reader import Artifact
from tools.artifact.tensor_output import TensorOutput
from tools.convert.model import Model, Parameter
from tools.convert.pipeline import convert
from tools.convert.recipe import Recipe
from tools.convert.sources.logical import (
    EncodedPlanes,
    EncodedRows,
    LogicalSource,
    array_source,
    bank_source,
    select_rows,
    transpose_source,
)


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
    fmt = BLOCK_BF16 if scales_f32.dtype == torch.bfloat16 else BLOCK_FP32

    def read_encoded(begin: int, end: int) -> EncodedRows:
        if begin % 128 or end % 128:
            raise ValueError("block FP8 requires 128-row alignment")
        return EncodedRows(
            fmt,
            codes_u8[begin:end],
            scales_f32[begin // 128 : end // 128],
        )

    def read_values(begin: int, end: int) -> torch.Tensor:
        r0, r1 = (begin // (128 * k)) * 128, ((end + 128 * k - 1) // (128 * k)) * 128
        words = read_encoded(r0, r1)
        vals = (
            words.codes.view(torch.float8_e4m3fn).float().reshape(-1, 128, k // 128, 128)
            * words.scales[:, None, :, None]
        ).reshape(-1)
        return vals[begin - r0 * k : end - r0 * k]

    return LogicalSource((n, k), label, read_values, read_encoded, encoded_format=fmt)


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


ROW = "fp8_e4m3fn_row_bf16"
BLOCK_BF16 = "fp8_e4m3fn_block128x128_bf16"
BLOCK_FP32 = "fp8_e4m3fn_block128x128_fp32"
FP4 = "fp4_e2m1_g256_fp32"
INT4 = "int4_row_fp32"
INT8 = "int8_row_fp32"
NF4 = "nf4_g16_e4m3fn"
Q4 = "q4_g64_fp16"
METHOD = {
    ROW: "quantize_fp8_row",
    BLOCK_BF16: "quantize_fp8_block",
    BLOCK_FP32: "quantize_fp8_block",
    "mxfp8": "quantize_mxfp8",
    FP4: "quantize_fp4_g256",
    INT4: "quantize_int4_row",
    INT8: "quantize_int8_row",
    NF4: "quantize_stored_scale",
    "nvfp4": "quantize_stored_scale",
    "nvfp4_mul": "quantize_stored_scale",
    Q4: "quantize_grouped",
    "q5_g64_fp16": "quantize_grouped",
    "q6_g64_fp16": "quantize_grouped",
    "q8_g32_fp16": "quantize_grouped",
    "bf16": "cast_direct",
}
METRICS = ("eta_p95", "top01_rel", "top01_mse_share", "peak_chop_p95")


def _encoded_only(fmt, codes, scales, scalar=None):
    n, columns = codes.shape
    k = columns * 2 if fmt in ("nvfp4", "nvfp4_mul") else columns
    weight = None if scalar is None else struct.pack("<f", scalar)

    def read(begin, end):
        return EncodedRows(fmt, codes[begin:end], scales[begin:end], weight)

    def unexpected(begin, end):
        raise AssertionError(f"{fmt} requested dense values [{begin},{end})")

    return LogicalSource(
        (n, k),
        fmt,
        unexpected,
        read,
        (lambda: weight) if weight else None,
        encoded_format=fmt,
    )


def _e2m1(codes):
    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    nibbles = torch.stack((codes & 15, codes >> 4), -1).flatten(-2)
    return levels[(nibbles & 7).long()] * torch.where(nibbles >= 8, -1, 1)


def _reconstruct(data, shape, fmt):
    if fmt in (BLOCK_BF16, BLOCK_FP32):
        return dequantize_fp8_block_scaled(data, shape, format=fmt)
    if fmt == Q4:
        return dequantize_row_split(data, fmt, shape, dtype=torch.float32)
    if fmt in ("nvfp4", "nvfp4_mul"):
        codes, scales, scalar = decode_nvfp4_words(data, shape, fmt)
        scaled = _e2m1(codes) * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        scalar = scalar[..., None, None]
        return scaled / scalar if fmt == "nvfp4" else scaled * scalar
    return {
        ROW: dequantize_fp8_row_scaled,
        "mxfp8": dequantize_mxfp8,
        FP4: dequantize_fp4_g256,
        INT4: dequantize_int4_row,
        INT8: dequantize_int8_row,
    }[fmt](data, shape)


class ConvertMethodsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def _run_case(self, device: str):
        gen = torch.Generator().manual_seed(2026)
        # 1. FP8_ROW from MXFP8 -> lossless pow2_zero_clip
        mxfp8_codes = torch.randn(128, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        mxfp8_scales = torch.randint(123, 130, (128, 8), dtype=torch.uint8, generator=gen)
        mxfp8_src = _mxfp8_logical(mxfp8_codes, mxfp8_scales, "mxfp8_w")
        mxfp8_ref = mxfp8_src.values().reshape(128, 256)

        # 2. FP8_ROW from Block-128 FP8 -> src_block_zero_clip without BF16 truncation
        blk_codes = torch.randn(256, 256, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        # Deliberately non-power-of-two shared block scales across a 128-row band
        blk_scales = torch.tensor([[0.137, 0.137], [0.293, 0.293]], dtype=torch.float32)
        blk_src = _block_fp8_logical(blk_codes, blk_scales, "blk_fp8_w")
        blk_ref = blk_src.values().reshape(256, 256)

        # 3. BF16 -> FP8_BLOCK128 (both BF16 & FP32 scales) and MXFP8
        dense_bf16 = torch.randn(128, 256, generator=gen).bfloat16()
        # 4. INT4_ROW (2D + 3D bank) & INT8_ROW with asymmetric peaks & heavy tail
        int4_2d = torch.randn(64, 512, generator=gen).float()
        int4_2d[0, 0] = -12.0  # negative peak favoring positive scale [-8, 7]
        int4_2d[1, 0] = 12.0  # positive peak favoring negative scale flip
        int4_bank = torch.randn(2, 32, 256, generator=gen).float()
        int8_2d = torch.randn(48, 256, generator=gen).float()
        # 5. FP4 G256 with calibration.json channel_weights hook
        fp4_w = torch.randn(32, 512, generator=gen).float()
        cw = (torch.rand(512, generator=gen) + 0.5).tolist()
        # 6. MXFP4 -> NVFP4 lossless aligned & FP4 G256 from MXFP4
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
            recipe.assign(
                "p/fp8_from_mxfp8", format="fp8_e4m3fn_row_bf16", method="quantize_fp8_row"
            )
            recipe.assign(
                "p/fp8_from_block", format="fp8_e4m3fn_row_bf16", method="quantize_fp8_row"
            )
            recipe.assign(
                "p/fp8_from_block_maxabs",
                format="fp8_e4m3fn_row_bf16",
                method="quantize_fp8_row",
                parameters={"phase_mode": "maxabs"},
            )
            recipe.assign(
                "p/fp8_blk_fp32", format="fp8_e4m3fn_block128x128_fp32", method="quantize_fp8_block"
            )
            recipe.assign(
                "p/fp8_blk_pow2", format="fp8_e4m3fn_block128x128_bf16", method="quantize_fp8_block"
            )
            recipe.assign("p/mxfp8_from_bf16", format="mxfp8", method="quantize_mxfp8")
            recipe.assign("p/mxfp8_pass", format="mxfp8", method="quantize_mxfp8")
            recipe.assign("p/int4_2d", format="int4_row_fp32", method="quantize_int4_row")
            recipe.assign(
                "p/int4_bank",
                format="int4_row_fp32",
                method="quantize_int4_row",
                layout="row_scale_v1",
            )
            recipe.group("p/int4_bank", shape=(2, 32, 256))
            recipe.assign(
                "p/int4_maxabs",
                format="int4_row_fp32",
                method="quantize_int4_row",
                parameters={"maxabs_only": True},
            )
            recipe.assign("p/int8_2d", format="int8_row_fp32", method="quantize_int8_row")
            recipe.assign(
                "p/fp4_cal",
                format="fp4_e2m1_g256_fp32",
                method="quantize_fp4_g256",
                parameters={"lp": 3.0, "calibration": str(cal_path)},
            )
            recipe.assign(
                "p/fp4_from_mxfp4", format="fp4_e2m1_g256_fp32", method="quantize_fp4_g256"
            )
            recipe.assign("p/nvfp4_from_mxfp4", format="nvfp4", method="quantize_stored_scale")

            out = root / f"methods_{device}.ninfer"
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

                # 6. FP4 G256 with calibration.json + from MXFP4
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
                stored_codes = torch.frombuffer(
                    bytearray(payload[: g.code_plane_bytes]), dtype=torch.uint8
                ).reshape(128, 128)
                swizzled_scales = torch.frombuffer(
                    bytearray(payload[g.scale_plane_offset : g.matrix_scale_offset]),
                    dtype=torch.uint8,
                )
                stored_scales = unswizzle_nvfp4_scales(swizzled_scales, obj.shape)
                divisor = struct.unpack(
                    "<f", payload[g.matrix_scale_offset : g.matrix_scale_offset + 4]
                )[0]
                levels = torch.tensor(
                    [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
                    dtype=torch.float64,
                )
                ref_nib = (
                    torch.stack((mxfp4_codes & 15, mxfp4_codes >> 4), -1).reshape(128, 256).long()
                )
                ref_vals = levels[ref_nib] * torch.exp2(
                    mxfp4_scales.double() - 127.0
                ).repeat_interleave(32, -1)
                nv_nib = (
                    torch.stack((stored_codes & 15, stored_codes >> 4), -1).reshape(128, 256).long()
                )
                nv_vals = (
                    levels[nv_nib]
                    * stored_scales.view(torch.float8_e4m3fn).double().repeat_interleave(16, -1)
                    / divisor
                )
                self.assertEqual(float((nv_vals - ref_vals).abs().max()), 0.0)

    def test_chunk_invariant_outlier_diagnostics(self):
        g = torch.Generator().manual_seed(25)
        w = torch.randn(16, 512, generator=g) * 0.01
        w[:4] *= 3.0
        reports = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for chunk in (1, 16):
                model = _make_model([Parameter("p/w", (16, 512), array_source(w, "w"))])
                recipe = Recipe(model)
                recipe.assign("p/w", format="int4_row_fp32", method="quantize_int4_row")
                rep = convert(
                    model, recipe, root / f"c{chunk}.ninfer", device="cpu", rows_per_chunk=chunk
                )
                reports[chunk] = rep["methods"][0]["quantization"]
        self.assertAlmostEqual(
            reports[1]["top01_mse_share"], reports[16]["top01_mse_share"], places=12
        )
        self.assertEqual(reports[1]["status"], reports[16]["status"])

        # One threshold for all 128-row bands.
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
                recipe.assign("p/b", format="fp8_e4m3fn_row_bf16", method="quantize_fp8_row")
                rep = convert(
                    model, recipe, root / f"b{chunk}.ninfer", device="cpu", rows_per_chunk=chunk
                )
                b_reports[chunk] = rep["methods"][0]["quantization"]
        self.assertAlmostEqual(
            b_reports[128]["top01_mse_share"], b_reports[256]["top01_mse_share"], places=12
        )
        self.assertEqual(b_reports[128]["status"], b_reports[256]["status"])

    def test_grouped_and_banked_block_phase(self):
        g2 = torch.Generator().manual_seed(77)
        c0 = torch.randn(128, 256, generator=g2).to(torch.float8_e4m3fn).view(torch.uint8)
        c1 = torch.randn(128, 256, generator=g2).to(torch.float8_e4m3fn).view(torch.uint8)
        s0 = torch.tensor([[0.125, 0.125]], dtype=torch.bfloat16)
        s1 = torch.tensor([[0.25, 0.25]], dtype=torch.float32)

        src0 = _block_fp8_logical(c0, s0, "b0")
        src1 = _block_fp8_logical(c1, s1, "b1")
        bank_src = bank_source((src0, src1), (2, 128, 256))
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
                method="quantize_fp8_row",
                parameters={"phase_mode": "src_block"},
            )
            recipe.group("p/bank", shape=(2, 128, 256))
            recipe.assign(("p/g0", "p/g1"), format="fp8_e4m3fn_row_bf16", method="quantize_fp8_row")
            recipe.group(("p/g0", "p/g1"))
            out = root / "blk_mix.ninfer"
            convert(model, recipe, out, device="cpu", rows_per_chunk=256)
            with Artifact(out) as art:
                obj = art.object(art.directory.bindings["p/bank"]["object"])
                recon_bank = dequantize_fp8_row_scaled(art.read_object(obj.id), obj.shape)
                ref_bank = torch.stack(
                    [src0.values().reshape(128, 256), src1.values().reshape(128, 256)]
                )
                self.assertEqual(float((recon_bank - ref_bank).abs().max()), 0.0)
                obj_g = art.object(art.directory.bindings["p/g0"]["parts"][0]["object"])
                recon_g = dequantize_fp8_row_scaled(art.read_object(obj_g.id), obj_g.shape)
                ref_g = torch.cat(
                    [src0.values().reshape(128, 256), src1.values().reshape(128, 256)]
                )
                self.assertEqual(float((recon_g - ref_g).abs().max()), 0.0)

    def test_calibration_reload_and_grouped_tensor_weights(self):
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
                    method="quantize_fp4_g256",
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
                method="quantize_int4_row",
                parameters={"channel_weights": cw_t},
            )
            recipe.group(("p/a", "p/b"))
            rep = convert(model, recipe, root / "tensor_cw.ninfer", device="cpu")
            self.assertEqual(
                rep["methods"][0]["method_parameters"]["channel_weights"],
                {"type": "vector", "length": 256},
            )

    def run_formats(self, source, formats, chunk, device, *, overrides=None, cache=0):
        model = _make_model([Parameter(f"p/{fmt}", source.shape, source) for fmt in formats])
        recipe = Recipe(model)
        for fmt in formats:
            name = f"p/{fmt}"
            method = (overrides or {}).get(fmt, METHOD[fmt])
            recipe.assign(name, format=fmt, method=method)
            # Grouped integer artifacts store a flattened [E*N, K] matrix.
            if len(source.shape) == 3 and fmt not in (Q4, "nvfp4", "nvfp4_mul"):
                recipe.group(name, shape=source.shape)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "result.ninfer"
            convert(
                model, recipe, path, rows_per_chunk=chunk, device=device, source_cache_bytes=cache
            )
            report = json.loads(Path(str(path) + ".conversion.json").read_text())
            jobs = {job["format"]: job for job in report["methods"]}
            results = {}
            with Artifact(path) as artifact:
                for fmt in formats:
                    job = jobs[fmt]
                    obj = artifact.object(job["object"])
                    self.assertEqual(job["method"], (overrides or {}).get(fmt, METHOD[fmt]))
                    diag = job.get("quantization")
                    if job["method"].startswith("quantize_"):
                        self.assertIn(diag["status"], ("ok", "warn", "alert"))
                        for key in METRICS:
                            self.assertTrue(math.isfinite(diag[key]), (fmt, key))
                    results[fmt] = (artifact.read_object(obj.id), obj.shape, diag)
        return results

    def check_bank(self, source, reference, formats, device):
        small = self.run_formats(source, formats, 13, device)
        wide = self.run_formats(source, formats, 384, device)
        for fmt in formats:
            with self.subTest(device=device, source=source.label, target=fmt):
                data, shape, diag = wide[fmt]
                self.assertEqual(
                    shape,
                    source.shape if fmt != Q4 else (math.prod(source.shape[:-1]), source.shape[-1]),
                )
                self.assertTrue(small[fmt][0] == data, "encoded payload changed across chunks")
                for key in (*METRICS, "sqnr_db", "cosine_similarity", "max_relative_error"):
                    self.assertAlmostEqual(small[fmt][2][key], diag[key], places=10, msg=key)
                self.assertEqual(small[fmt][2]["status"], diag["status"])
                decoded = _reconstruct(data, shape, fmt).reshape_as(reference)
                relative = float((reference - decoded).norm() / reference.norm())
                self.assertLess(relative, 0.24 if fmt in (FP4, INT4, Q4, "nvfp4") else 0.05)
                if diag["sqnr_db"] is None:
                    self.assertEqual(relative, 0.0)
                    for key in (
                        "top01_rel",
                        "top01_mse_share",
                        "peak_chop_p95",
                        "max_relative_error",
                    ):
                        self.assertEqual(diag[key], 0.0)
                elif relative > 0:
                    self.assertAlmostEqual(diag["sqnr_db"], -20 * math.log10(relative), places=4)
        return wide

    def check_mxfp4_bank(self, device):
        gen = torch.Generator().manual_seed(41)
        shape = (3, 128, 256)
        codes = torch.randint(256, (3, 128, 128), dtype=torch.uint8, generator=gen)
        scales = torch.randint(122, 131, (3, 128, 8), dtype=torch.uint8, generator=gen)
        # Distinct scales per matrix, with the middle matrix on the 17-octave boundary.
        scales[0] -= 3
        scales[1, 0, :2] = torch.tensor([114, 131])
        codes[1, 0, :32] = 0x35

        def make_source():
            return bank_source(
                [
                    _mxfp4_logical(c, s, f"expert_{i}")
                    for i, (c, s) in enumerate(zip(codes, scales))
                ],
                shape,
            )

        def ref():
            return _e2m1(codes) * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)

        result = self.check_bank(make_source(), ref(), [FP4, "nvfp4", INT4, Q4], device)
        data, dims, diag = result["nvfp4"]
        q, _, divisors = decode_nvfp4_words(data, dims)
        self.assertTrue(torch.equal(q, codes))
        self.assertIsNone(diag["sqnr_db"])
        self.assertGreater(diag["eta_p95"], 0)
        self.assertGreater(divisors.unique().numel(), 1)

        # Cross the rebase limit for just one matrix. Its neighbors remain lossless.
        scales[1, 0, 0] = 113
        data, dims, diag = self.check_bank(make_source(), ref(), ["nvfp4"], device)["nvfp4"]
        recon = _reconstruct(data, dims, "nvfp4")
        self.assertTrue(torch.equal(recon[[0, 2]], ref()[[0, 2]]))
        self.assertGreater(float((recon[1] - ref()[1]).norm()), 0)
        self.assertIsNotNone(diag["sqnr_db"])

        # One shared exponent per G256 makes both targets exactly representable.
        # Compare the complete reports here, including the lossless error fields.
        scales[:] = torch.tensor([126, 127, 128], dtype=torch.uint8)[:, None, None]
        exact = make_source()
        small = self.run_formats(exact, [FP4, "nvfp4"], 13, device)
        large = self.run_formats(exact, [FP4, "nvfp4"], 384, device)
        for fmt in (FP4, "nvfp4"):
            self.assertTrue(small[fmt][0] == large[fmt][0])
            self.assertIsNone(small[fmt][2]["sqnr_db"])
            self.assertEqual(small[fmt][2], large[fmt][2])

    def check_block_bank(self, device):
        gen = torch.Generator().manual_seed(13)
        shape = (3, 128, 256)
        codes = torch.randn(shape, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        scales = [
            torch.tensor([[0.125, 0.25]], dtype=torch.bfloat16),
            torch.tensor([[0.137, 0.293]]),
            torch.tensor([[1.125, 0.5]], dtype=torch.bfloat16),
        ]
        source = bank_source(
            [_block_fp8_logical(c, s, f"blk_{i}") for i, (c, s) in enumerate(zip(codes, scales))],
            shape,
        )
        ref = source.values().reshape(shape)
        results = self.check_bank(
            source,
            ref,
            [ROW, BLOCK_FP32, BLOCK_BF16, FP4, INT4, INT8, "mxfp8", "nvfp4", Q4],
            device,
        )
        data, dims, diag = results[BLOCK_FP32]
        q, s = decode_fp8_block_scaled_words(data, dims, BLOCK_FP32)
        self.assertTrue(torch.equal(q, codes))
        self.assertTrue(torch.equal(s, torch.stack(scales)))
        self.assertIsNone(diag["sqnr_db"])
        with self.assertRaisesRegex(ValueError, "differs from target"):
            self.run_formats(
                source, [BLOCK_FP32], 384, device, overrides={BLOCK_FP32: "import_encoded"}
            )

    def check_mxfp8_bank(self, device):
        gen = torch.Generator().manual_seed(12)
        shape = (3, 128, 256)
        codes = torch.randn(shape, generator=gen).to(torch.float8_e4m3fn).view(torch.uint8)
        scales = torch.randint(124, 129, (3, 128, 8), generator=gen, dtype=torch.uint8)
        source = bank_source([_encoded_only("mxfp8", c, s) for c, s in zip(codes, scales)], shape)
        ref = codes.view(torch.float8_e4m3fn).float() * torch.exp2(
            scales.float() - 127
        ).repeat_interleave(32, -1)
        result = self.check_bank(source, ref, [ROW, BLOCK_BF16, "mxfp8", FP4], device)
        q, s = decode_mxfp8_words(result["mxfp8"][0], shape)
        self.assertTrue(torch.equal(q, codes))
        self.assertTrue(torch.equal(s, scales))
        for fmt in (ROW, BLOCK_BF16, "mxfp8"):
            self.assertIsNone(result[fmt][2]["sqnr_db"])
        self.assertGreater(result["mxfp8"][2]["eta_p95"], 0)

    def check_nvfp4_bank(self, device):
        gen = torch.Generator().manual_seed(23)
        shape = (3, 128, 256)
        codes = torch.randint(256, (3, 128, 128), generator=gen, dtype=torch.uint8)
        scales = torch.randint(48, 73, (3, 128, 16), generator=gen, dtype=torch.uint8)
        scalar = torch.tensor([1.0, 4.0, 0.5])
        ref = _e2m1(codes) * scales.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
        for fmt in ("nvfp4", "nvfp4_mul"):
            source = bank_source(
                [_encoded_only(fmt, c, s, t) for c, s, t in zip(codes, scales, scalar)], shape
            )
            factor = scalar.view(-1, 1, 1)
            values = ref / factor if fmt == "nvfp4" else ref * factor
            results = self.check_bank(source, values, [FP4, INT4, fmt], device)
            data = results[fmt][0]
            imported = self.run_formats(
                source, [fmt], 384, device, overrides={fmt: "import_encoded"}
            )
            self.assertTrue(data == imported[fmt][0])
            q, s, t = decode_nvfp4_words(data, shape, fmt)
            self.assertTrue(torch.equal(q, codes))
            self.assertTrue(torch.equal(s, scales))
            self.assertTrue(torch.equal(t, scalar))

    def test_precision_gate_before_read(self):
        def forbidden(*args):
            raise AssertionError("gate must run before any payload read")

        def source(fmt):
            return LogicalSource((128, 256), fmt, forbidden, forbidden, encoded_format=fmt)

        for src, targets in (
            (
                "mxfp4",
                [
                    ROW,
                    BLOCK_BF16,
                    BLOCK_FP32,
                    "mxfp8",
                    INT8,
                    "q8_g32_fp16",
                    "q6_g64_fp16",
                    "q5_g64_fp16",
                ],
            ),
            ("nvfp4", [ROW, "mxfp8"]),
            ("exl3_mul1_b3", ["bf16", FP4]),
        ):
            for fmt in targets:
                with self.subTest(src=src, fmt=fmt):
                    model = _make_model([Parameter("p/w", (128, 256), source(src))])
                    recipe = Recipe(model)
                    recipe.assign("p/w", format=fmt, method=METHOD[fmt])
                    with self.assertRaisesRegex(ValueError, "EXL3|up-quantize"):
                        recipe.prepare(device="cpu")
        mixed = bank_source([source("mxfp8"), source("mxfp4")], (2, 128, 256))
        model = _make_model([Parameter("p/w", mixed.shape, mixed)])
        recipe = Recipe(model)
        recipe.assign("p/w", format=ROW, method=METHOD[ROW])
        with self.assertRaisesRegex(ValueError, "up-quantize"):
            recipe.prepare(device="cpu")

    def test_cast_and_down_quantization(self):
        codes = torch.full((128, 128), 0x51, dtype=torch.uint8)
        scales = torch.full((128, 8), 126, dtype=torch.uint8)
        src = _mxfp4_logical(codes, scales, "expert")
        outputs = self.run_formats(src, ["bf16", FP4, "nvfp4", INT4, Q4], 13, "cpu")
        cast = torch.frombuffer(bytearray(outputs["bf16"][0]), dtype=torch.bfloat16)
        self.assertTrue(torch.equal(cast, (_e2m1(codes) * 0.5).flatten()))

    def test_passthrough_and_explicit_phase(self):
        codes = torch.full((2, 128, 256), 0x38, dtype=torch.uint8)
        scales = torch.ones((2, 128), dtype=torch.bfloat16)
        source = bank_source(
            [_encoded_only(ROW, c, s) for c, s in zip(codes, scales)], tuple(codes.shape)
        )
        auto = self.run_formats(source, [ROW, "mxfp8"], 13, "cpu")
        imported = self.run_formats(source, [ROW], 384, "cpu", overrides={ROW: "import_encoded"})
        self.assertTrue(auto[ROW][0] == imported[ROW][0])
        q, s = decode_fp8_row_scaled_words(auto[ROW][0], source.shape)
        self.assertTrue(torch.equal(q, codes))
        self.assertTrue(torch.equal(s, scales))

        model = _make_model([Parameter("p/w", source.shape, source)])
        recipe = Recipe(model)
        recipe.group("p/w", shape=source.shape)
        recipe.assign("p/w", format=ROW, method=METHOD[ROW], parameters={"phase_mode": "src_block"})
        with self.assertRaisesRegex(ValueError, "128-aligned"):
            recipe.prepare(device="cpu")
        recipe.assign("p/w", parameters={"phase_mode": "maxabs"})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forced.ninfer"
            convert(model, recipe, path, device="cpu")
            with Artifact(path) as artifact:
                oid = artifact.directory.bindings["p/w"]["object"]
                self.assertNotEqual(artifact.read_object(oid)[:128], auto[ROW][0][:128])

    def test_block_copy_and_explicit_override(self):
        codes = torch.full((2, 128, 256), 0x38, dtype=torch.uint8)
        scales = torch.tensor([[[0.25, 0.5]], [[1.0, 0.75]]], dtype=torch.bfloat16)
        source = bank_source(
            [_block_fp8_logical(c, s, "block") for c, s in zip(codes, scales)], tuple(codes.shape)
        )
        result = self.run_formats(source, [BLOCK_BF16], 384, "cpu")
        data, shape, diag = result[BLOCK_BF16]
        q, s = decode_fp8_block_scaled_words(data, shape, BLOCK_BF16)
        self.assertTrue(torch.equal(q, codes))
        self.assertTrue(torch.equal(s, scales))
        self.assertIsNone(diag["sqnr_db"])

        model = _make_model([Parameter("p/w", source.shape, source)])
        recipe = Recipe(model)
        recipe.group("p/w", shape=source.shape)
        recipe.assign(
            "p/w", format=BLOCK_BF16, method=METHOD[BLOCK_BF16], parameters={"phase_mode": "maxabs"}
        )
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "forced.ninfer"
            convert(model, recipe, path, device="cpu")
            with Artifact(path) as artifact:
                oid = artifact.directory.bindings["p/w"]["object"]
                self.assertTrue(artifact.read_object(oid) != data)

    def test_invalid_passthrough_words(self):
        for fmt, invalid_code, invalid_scale in (
            ("mxfp8", 0x7F, 127),
            ("mxfp8", 0, 255),
            (ROW, 0xFF, 1),
        ):
            with self.subTest(fmt=fmt, code=invalid_code, scale=invalid_scale):
                codes = torch.full((2, 256), invalid_code, dtype=torch.uint8)
                scales = (
                    torch.full((2,), invalid_scale, dtype=torch.bfloat16)
                    if fmt == ROW
                    else torch.full((2, 8), invalid_scale, dtype=torch.uint8)
                )
                with self.assertRaisesRegex(ValueError, "finite"):
                    self.run_formats(_encoded_only(fmt, codes, scales), [fmt], 13, "cpu")

    def test_writer_error_is_propagated(self):
        data = torch.ones(48, 256)
        model = _make_model([Parameter("p/w", tuple(data.shape), array_source(data, "w"))])
        recipe = Recipe(model)
        recipe.assign("p/w", format=INT8, method=METHOD[INT8])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unpublished.ninfer"
            with patch.object(
                TensorOutput, "write_codes", side_effect=OSError("injected sink failure")
            ):
                with self.assertRaisesRegex(ValueError, "injected sink failure"):
                    convert(model, recipe, path, device="cpu", rows_per_chunk=13)
            self.assertFalse(path.exists())
            self.assertFalse(Path(str(path) + ".conversion.json").exists())

    def check_stored_scale(self, device):
        dense = torch.randn(256, 256, generator=torch.Generator().manual_seed(51)).bfloat16()
        source = array_source(dense, "dense")
        formats = ["nvfp4", "nvfp4_mul", NF4, Q4]
        uncached = self.run_formats(source, formats, 13, device)
        cached = self.run_formats(source, formats, 384, device, cache=dense.numel() * 4)
        for fmt in formats:
            data, shape, diag = uncached[fmt]
            self.assertTrue(data == cached[fmt][0])
            self.assertGreater(diag["sqnr_db"], 10)
            if fmt == NF4:
                _, _, divisor = decode_nf4_words(data, shape)
                self.assertAlmostEqual(float(divisor), 448.0 / float(dense.abs().max()), places=5)
            else:
                recon = _reconstruct(data, shape, fmt)
                relative = float((dense.float() - recon).norm() / dense.float().norm())
                self.assertLess(relative, 0.2)

    def check_streams(self, device):
        for check in (
            self.check_mxfp4_bank,
            self.check_block_bank,
            self.check_mxfp8_bank,
            self.check_nvfp4_bank,
            self.check_stored_scale,
        ):
            with self.subTest(check=check.__name__):
                check(device)

    def test_source_transforms_and_layout_edge_cases(self):
        # 1. transpose_source and select_rows on mixed flattened bank preserve 4-bit precision.
        codes = torch.full((128, 64), 0x22, dtype=torch.uint8)
        scales = torch.full((128, 8), 0x38, dtype=torch.uint8)
        nv_a = _encoded_only("nvfp4", codes, scales, scalar=2.0)
        nv_b = _encoded_only("nvfp4", codes, scales, scalar=4.0)
        nv_vals = (
            _e2m1(codes).reshape(128, 8, 16)
            * scales.view(torch.float8_e4m3fn).float().unsqueeze(-1)
            / 2.0
        ).reshape(-1)
        nv_with_vals = LogicalSource(
            (128, 128),
            "nv_with_vals",
            lambda a, b: nv_vals[a:b],
            nv_a.read_encoded,
            nv_a.weight_scale,
            encoded_format="nvfp4",
        )
        transposed = transpose_source(nv_with_vals, (1, 0), (128, 128))
        for bad_fmt in (INT8, "q6_g64_fp16", "q5_g64_fp16"):
            with self.assertRaisesRegex(ValueError, "refusing to up-quantize"):
                self.run_formats(transposed, [bad_fmt], 13, "cpu")
        mixed_flat = bank_source(
            [array_source(torch.ones(128, 128, dtype=torch.bfloat16), "bf16"), nv_with_vals],
            (2, 128, 128),
        ).reshape((256, 128))
        with self.assertRaisesRegex(ValueError, "refusing to up-quantize"):
            self.run_formats(select_rows(mixed_flat, ((128, 256),)), [INT8], 13, "cpu")

        # 2. Reshaped 3D->2D NVFP4 bank splits encoded reads by child matrix height.
        nv_bank_flat = bank_source([nv_a, nv_b], (2, 128, 128)).reshape((256, 128))
        res_flat = self.run_formats(nv_bank_flat, ["bf16", INT4], 64, "cpu")
        self.assertEqual(res_flat["bf16"][1], (256, 128))
        self.assertEqual(res_flat[INT4][1], (256, 128))

        # 3. Unaligned row slice on block FP8 falls back cleanly to logical values.
        blk_codes = torch.full((256, 128), 0x38, dtype=torch.uint8)
        blk_scales = torch.tensor([[0.5], [1.0]], dtype=torch.bfloat16)
        blk_src = _block_fp8_logical(blk_codes, blk_scales, "blk256")
        unaligned = select_rows(blk_src, ((64, 192),))
        self.assertFalse(unaligned.has_encoded())
        res_unaligned = self.run_formats(unaligned, ["bf16", Q4, INT4], 64, "cpu")
        self.assertEqual(res_unaligned["bf16"][1], (128, 128))
        self.assertEqual(res_unaligned[INT4][1], (128, 128))

        # 4. CSF native_planes only inherited for import_encoded, not re-encoding.
        csf_src = LogicalSource(
            (128, 64),
            "csf_nvfp4_mul",
            lambda a, b: nv_vals[: 128 * 64][a:b],
            lambda a, b: EncodedRows("nvfp4_mul", codes[a:b, :32], scales[a:b, :4], struct.pack("<f", 0.5)),
            lambda: struct.pack("<f", 0.5),
            encoded_format="nvfp4_mul",
            native_planes=EncodedPlanes(
                "csf_32x2_v1",
                {"codes": 128 * 32},
                lambda plane, a, b: torch.zeros(b - a, dtype=torch.uint8),
                0,
            ),
        )
        res_csf = self.run_formats(csf_src, ["bf16", INT4, "nvfp4_mul"], 64, "cpu")
        self.assertEqual(res_csf["bf16"][1], (128, 64))
        self.assertEqual(res_csf[INT4][1], (128, 64))
        self.assertEqual(res_csf["nvfp4_mul"][1], (128, 64))

        # 5. Grouping two NVFP4 matrices with different scalars into one 2D target re-encodes
        #    under quantize_stored_scale while import_encoded still rejects scalar mismatch.
        model = _make_model(
            [Parameter("p/a", (128, 128), nv_a), Parameter("p/b", (128, 128), nv_b)]
        )
        recipe = Recipe(model)
        recipe.group(("p/a", "p/b"), shape=(256, 128))
        recipe.assign(("p/a", "p/b"), format="nvfp4", method="quantize_stored_scale")
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "grouped_nvfp4.ninfer"
            convert(model, recipe, out_path, device="cpu", rows_per_chunk=64)
            with Artifact(out_path) as artifact:
                self.assertEqual(artifact.directory.objects[0].shape, (256, 128))
        bad_recipe = Recipe(model)
        bad_recipe.group(("p/a", "p/b"), shape=(256, 128))
        bad_recipe.assign(("p/a", "p/b"), format="nvfp4", method="import_encoded")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "weight scales differ"):
                convert(model, bad_recipe, Path(tmp) / "bad.ninfer", device="cpu")

    def test_cpu_end_to_end(self):
        self._run_case("cpu")
        self.check_streams("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cuda_end_to_end(self):
        self._run_case("cuda")
        self.check_streams("cuda")


if __name__ == "__main__":
    unittest.main()
