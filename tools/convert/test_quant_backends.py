"""Run with python -m unittest tools.convert.test_quant_backends on CPU.

Under the GPU lock, use python -m tools.convert.test_quant_backends --cuda
or --benchmark. CUDA is requested explicitly so CPU test discovery never takes a GPU.
"""

import dataclasses
import math
import os
import statistics
import struct
import subprocess
import sys
import time
import unittest
from unittest.mock import patch

import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256, encode_fp4_g256
from tools.convert.quantization import (
    Mxfp8Words,
    backend,
    get_backend,
    mxfp4_to_nvfp4_aligned,
    quantize_bf16_rows,
    quantize_blocks,
    quantize_fp4_g256,
    quantize_fp32_rows,
    quantize_int4_row,
    quantize_int8_row,
    quantize_matrix,
    quantize_mxfp8,
    quantize_nvfp4_bank,
    quantize_stored_scale,
)

DEVICES = ("cpu",)


def setUpModule():
    # Keep the tiny portable-reference batches from oversubscribing CPU threads.
    previous = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, previous)
    torch.set_num_threads(min(previous, 4))


def _decode(kind, words):
    s = words.scales.float()
    if kind == "fp8":
        q = words.codes.view(torch.float8_e4m3fn).float()
    elif kind == "int8":
        q = words.codes.float()
    else:
        codes = words.codes
        b = torch.stack((codes & 15, codes >> 4), dim=-1).flatten(1).long()
        if kind == "int4":
            q = ((b + 8) % 16 - 8).float()
        else:
            levels = s.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
            q = levels[b & 7] * torch.where(b < 8, 1.0, -1.0)
            s = s.flatten()
    return q.reshape(len(s), -1) * s[:, None]


class QuantizationTest(unittest.TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(391)

    def sample(self, rows, width, dtype=torch.float32):
        return torch.randn(rows, width, generator=self.gen, dtype=dtype)

    def compare(self, fn, x, **kwargs):
        with patch.object(backend, "get_backend", return_value=None):
            ref = fn(x, **kwargs)
        continuous_irls = fn in (quantize_fp4_g256, quantize_int4_row) and not kwargs.get(
            "maxabs_only", False
        )
        for device in DEVICES:
            with self.subTest(fn=fn.__name__, shape=x.shape, dtype=x.dtype, device=device):
                result = fn(x.to(device), **kwargs)
                if continuous_irls:
                    self.assert_continuous_words(fn, x, result, ref, device, **kwargs)
                else:
                    self.assert_words(result, ref, device)
        return ref

    def assert_words(self, result, reference, device):
        for attr in ("codes", "scales"):
            actual = getattr(result, attr)
            expected = getattr(reference, attr)
            self.assertEqual(actual.device.type, device)
            self.assertEqual(actual.dtype, expected.dtype)
            torch.testing.assert_close(
                actual.cpu().view(torch.uint8), expected.view(torch.uint8), atol=0, rtol=0
            )

    def assert_continuous_words(self, fn, x, result, reference, device, **kwargs):
        # Continuous FP32 IRLS reductions across distinct SIMD/warp widths may differ
        # by a few ULPs; verify scale contract and Lp objective equivalence instead of
        # demanding cross-architecture bit-exactness on floating-point reductions.
        self.assertEqual(result.codes.device.type, device)
        self.assertEqual(result.scales.device.type, device)
        self.assertEqual(result.codes.dtype, reference.codes.dtype)
        self.assertEqual(result.scales.dtype, reference.scales.dtype)
        actual_scales = result.scales.cpu()
        expected_scales = reference.scales
        torch.testing.assert_close(actual_scales, expected_scales, rtol=2e-6, atol=1e-7)
        zero_mask = expected_scales == 0
        if bool(zero_mask.any()):
            self.assertTrue(bool((actual_scales[zero_mask] == 0).all()))
        if torch.equal(actual_scales.view(torch.uint8), expected_scales.view(torch.uint8)):
            torch.testing.assert_close(
                result.codes.cpu().view(torch.uint8),
                reference.codes.view(torch.uint8),
                atol=0,
                rtol=0,
            )
            return
        kind = "fp4" if fn is quantize_fp4_g256 else "int4"
        y_act = _decode(kind, result).cpu()
        y_ref = _decode(kind, reference).cpu()
        v = x.float().double().view_as(y_ref)
        p = kwargs.get("lp", 3.0 if kind == "fp4" else 0.0)
        if p <= 0:
            k = x.shape[-1]
            p_base = 3.0 if k <= 2048 else 3.5 if k <= 8192 else 4.0
            std = v.std(-1, correction=0)
            peak = v.abs().amax(-1)
            eta = torch.where(std > 0, peak / (std * math.sqrt(2 * math.log(k))), 0.0)
            bump = kwargs.get("heavy_tail_bump", True)
            p_vec = torch.where(
                eta > 2.2, min(4.0, p_base + 0.5), p_base
            )[:, None] if bump else p_base
        else:
            p_vec = p
        h = kwargs.get("channel_weights")
        w = h.double().view(-1, y_ref.shape[-1]).repeat(len(y_ref) // (x.shape[-1] // y_ref.shape[-1]), 1) if h is not None else 1.0
        loss_act = ((v - y_act).abs().pow(p_vec) * w).sum(-1)
        loss_ref = ((v - y_ref).abs().pow(p_vec) * w).sum(-1)
        torch.testing.assert_close(loss_act, loss_ref, rtol=1e-5, atol=1e-7)

    def test_abi(self):
        has_plugin = any((backend._ROOT / "plugins").glob("*/plugin.py"))
        for device in DEVICES:
            lib = get_backend(device)
            self.assertEqual(lib.ninfer_quant_memory_space(), int(device == "cuda"))
            name = lib.ninfer_quant_backend_name()
            if device == "cpu":
                self.assertEqual(name, b"cpu_openmp")
            else:
                if (
                    torch.version.cuda
                    and not os.getenv("NINFER_QUANT_BACKEND_LIB")
                    and not has_plugin
                ):
                    self.assertEqual(name, b"cuda")
                self.assertIsInstance(name, bytes)
                self.assertTrue(name and name.isascii() and name != b"cpu_openmp")
            caps = lib.ninfer_quant_capabilities()
            if name in (b"cpu_openmp", b"cuda"):
                self.assertEqual(caps, 255)
            else:
                self.assertTrue(caps)
        with patch.dict(os.environ, NINFER_QUANT_BACKEND_LIB=get_backend()._name):
            self.assertEqual(get_backend().ninfer_quant_backend_name(), b"cpu_openmp")
            with self.assertRaisesRegex(RuntimeError, "memory space"):
                get_backend("cuda:0")

    def test_fp4_search(self):
        for dtype in (torch.float32, torch.bfloat16):
            x = self.sample(9, 512, dtype)
            x[0] = 0
            h = torch.rand(512, generator=self.gen) + 0.05
            src = torch.rand(9, 16, generator=self.gen)
            src[:, ::4] = 0
            for p in (2.0, 2.5, 3.0, 3.5, 4.0, 3.2):
                for extra in (None, src):
                    words = self.compare(
                        quantize_fp4_g256,
                        x,
                        source_scales=extra,
                        lp=p,
                        channel_weights=h if extra is not None else None,
                    )
                    y = _decode("fp4", words)
                    v = x.float().view_as(y)
                    weights = h.view(-1, 256).repeat(len(x), 1) if extra is not None else 1
                    # Evaluate the physical grid independently, including the maxabs candidate.
                    base = v.abs().double().amax(1).float() / 6
                    candidates = [base]
                    if extra is None:
                        candidates.extend((v.view(-1, 8, 32).abs().amax(2) / 6).unbind(1))
                    else:
                        candidates.extend(src.view(-1, 8).unbind(1))
                        candidates.extend(base * (i / 32) for i in range(16, 32))
                    levels = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6]).double()
                    distances = (
                        v.abs().double()[:, :, None, None]
                        - torch.stack(candidates, 1).double()[:, None, :, None] * levels
                    )
                    cost = distances.abs().amin(-1).pow(p)
                    errors = (cost * (weights[..., None] if extra is not None else 1)).sum(1)
                    fit = ((v.double() - y).abs().pow(p) * weights).sum(1)
                    self.assertTrue(bool((fit <= errors.amin(1) * 1.000002 + 1e-10).all()))
            self.compare(quantize_fp4_g256, x, lp=2.0, channel_weights=h, source_scales=src)
            self.compare(quantize_fp4_g256, x, maxabs_only=True)
        tiny = torch.tensor([0.0, 2.0**-140, 2.0**-149], dtype=torch.float32)
        x = tiny[:, None].repeat(1, 256)
        x[:, ::2] *= -6
        result = self.compare(quantize_fp4_g256, x, lp=2.0)
        self.assertEqual(result.scales[1:, 0].tolist(), tiny[1:].tolist())

    def test_integer_search(self):
        for dtype in (torch.float32, torch.bfloat16):
            for k, p in (
                (2048, 3.0),
                (2050, 3.5),
                (4096, 3.5),
                (8192, 3.5),
                (8194, 4.0),
                (17408, 4.0),
                (49152, 4.0),
                (65536, 4.0),
            ):
                x = self.sample(3, k, dtype)
                x[0].zero_()
                x[2, 0] = 30
                self.compare(quantize_int8_row, x)
                auto = self.compare(quantize_int4_row, x)
                self.assertEqual(auto.scales[0], 0)
                self.assertFalse(bool(auto.codes[0].any()))
                for i, fixed in ((1, p), (2, min(4.0, p + 0.5))):
                    expected = quantize_int4_row(x[i : i + 1], lp=fixed)
                    torch.testing.assert_close(
                        auto.scales[i], expected.scales[0], atol=0, rtol=1e-6
                    )
                    torch.testing.assert_close(auto.codes[i], expected.codes[0])
                if k <= 8194:
                    h = torch.rand(k, generator=self.gen) + 0.01
                    self.compare(quantize_int4_row, x, channel_weights=h)
                if k >= 17408:
                    f = quantize_fp32_rows if dtype == torch.float32 else quantize_bf16_rows
                    self.compare(
                        f,
                        x,
                        phase_mode="src_block",
                        src_block_scales=torch.tensor([[0.03, 0.05]]),
                    )
            x = self.sample(8, 258, dtype)
            for opts in (
                dict(symmetric=True),
                dict(allow_neg_scale=False),
                dict(maxabs_only=True),
            ):
                self.compare(quantize_int4_row, x, **opts)
            self.compare(quantize_int8_row, x[:, :257], symmetric=True)
            for p in (2.0, 2.5, 3.0, 3.5, 4.0):
                self.compare(quantize_int4_row, x, lp=p)

    def test_integer_orientation_and_packing(self):
        for fn, hi in ((quantize_int4_row, 7), (quantize_int8_row, 127)):
            x = torch.tensor([[-hi - 1, hi, -1, 2], [hi + 1, -hi, 1, -2]], dtype=torch.float32)
            result = self.compare(fn, x)
            self.assertEqual(result.scales.tolist(), [1.0, -1.0])
            if hi == 7:
                self.assertEqual(result.codes.tolist(), [[0x78, 0x2F]] * 2)
            else:
                self.assertEqual(result.codes.tolist(), [[-128, 127, -1, 2]] * 2)

    def test_fp8_modes(self):
        for dtype, fn in (
            (torch.float32, quantize_fp32_rows),
            (torch.bfloat16, quantize_bf16_rows),
        ):
            x = self.sample(12, 513, dtype)
            x[0] = 0
            x[1] = 2.0**-133
            x[2, :6] = torch.tensor(
                [448.0, -448.0, 1.0625, 1.1875, 0.0009765625, -0.0009765625]
            )
            x[3, 0] = 448.5
            x[3, 1] = 1.0626
            for mode in ("maxabs", "pow2", "src_block"):
                src = torch.rand(3, 7, generator=self.gen) if mode == "src_block" else None
                if src is not None:
                    src[:, 0] = 0
                    src[:, 1] = src[:, 2]
                result = self.compare(
                    fn, x, phase_mode=mode, src_block_scales=src, src_block_rows=5
                )
                self.assertEqual(result.scales[0], 0)
                self.assertFalse(bool(result.codes[0].any()))
                if mode == "maxabs":
                    self.assertEqual(result.scales[1].item(), 2.0**-133)
                    self.assertEqual(result.codes[2, :6].tolist(), [126, 254, 56, 58, 0, 128])
                    if dtype == torch.float32:
                        self.assertEqual(result.codes[3, 1].item(), 57)
                else:
                    self.assertTrue(
                        bool((result.scales.double() * 448 >= x.double().abs().amax(1)).all())
                    )

    def test_phase_preservation(self):
        x = self.sample(256, 512)
        for device in DEVICES:
            data = x.to(device)
            # Exclude subnormal crossings here, and exercise them separately below.
            mx = quantize_mxfp8(torch.where(data.abs() < 0.001, 0.0, data))
            self.assertIs(quantize_mxfp8(mx), mx)
            source = mx.codes.view(torch.float8_e4m3fn).float() * (
                mx.scales.float() - 127
            ).exp2().repeat_interleave(32, 1)
            preserved = quantize_fp32_rows(source, phase_mode="pow2_zero_clip")
            self.assertEqual((_decode("fp8", preserved) - source).abs().max().item(), 0.0)
            for fmt in ("fp32", "bf16"):
                block = quantize_blocks(source, phase_mode="pow2", scale_format=fmt)
                scales = (
                    block.scales.float().repeat_interleave(128, 0).repeat_interleave(128, 1)
                )
                self.assertEqual(
                    block.scales.dtype, torch.float32 if fmt == "fp32" else torch.bfloat16
                )
                self.assertTrue(
                    torch.equal(block.codes.view(torch.float8_e4m3fn).float() * scales, source)
                )
            # A common significand with distinct binary exponents across blocks.
            scales = data.new_tensor(
                [[0.0113, 0.0226, 0.0452, 0.0113], [0.0045, 0.009, 0.009, 0.018]]
            )
            v = (data * 64).to(torch.float8_e4m3fn).float()
            source = v * scales.repeat_interleave(128, 0).repeat_interleave(128, 1)
            aligned = quantize_fp32_rows(
                source, phase_mode="src_block_zero_clip", src_block_scales=scales
            )
            raw = quantize_fp32_rows(source)
            ratio = (_decode("fp8", aligned) - source).norm() / (
                _decode("fp8", raw) - source
            ).norm()
            self.assertLess(ratio.item(), 0.5)
            block = quantize_blocks(data, scale_format="fp32")
            # The GPU tensor scalar division path may multiply by a rounded reciprocal.
            reference = data.cpu().reshape(2, 128, 4, 128).abs().amax((1, 3)) / 448
            torch.testing.assert_close(block.scales.cpu(), reference, atol=0, rtol=0)

    def test_pow2_subnormal_crossing(self):
        # A valid group value can be half the smallest nonzero value on a
        # coarser row grid. Zero clipping is possible, lossless storage is not.
        x = torch.zeros(1, 64)
        x[0, 0], x[0, 32], x[0, 33] = 4.0, 2.0**-16, 2.0
        mx = quantize_mxfp8(x)
        source = mx.codes.view(torch.float8_e4m3fn).float() * (
            mx.scales.float() - 127
        ).exp2().repeat_interleave(32, 1)
        self.assertTrue(torch.equal(x, source))
        result = self.compare(quantize_fp32_rows, source, phase_mode="pow2")
        self.assertEqual(result.scales.item(), 2.0**-6)
        self.assertEqual(result.codes[0, 32].item(), 0)

    def test_exact_midpoints(self):
        # Halfway between adjacent E4M3FN levels, including the subnormal range.
        levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
        cuts = (levels[:-1] + levels[1:]) * 0.5
        data = torch.cat((cuts, -cuts, torch.tensor([448.0])))[None]
        codes = self.compare(quantize_fp32_rows, data).codes
        expected = (torch.arange(126, dtype=torch.uint8) + 1) & 254
        self.assertTrue(torch.equal(codes[0, :126], expected))
        self.assertTrue(torch.equal(codes[0, 126:-1], expected | 128))
        x = torch.full((1, 256), 6.0)
        x[0, :7] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
        lower = self.compare(quantize_fp4_g256, x, maxabs_only=True)
        self.assertEqual(lower.codes[0, :4].tolist(), [0x10, 0x32, 0x54, 0x76])

    def test_refinement_near_midpoints(self):
        # IRLS may oscillate around the optimum, with a one-ULP step
        # distinguishing a repeated candidate from an improving one.
        x = self.sample(128, 4096, torch.bfloat16)
        self.compare(quantize_int4_row, x, lp=3.0)
        for dtype in (torch.float32, torch.bfloat16):
            for width in (512, 2048, 4096, 12288):
                x = self.sample(64, width, dtype)
                x[:32, 0] = 30.0
                self.compare(quantize_int4_row, x)

    def test_mx_edges(self):
        x = torch.tensor(
            [
                0.0,
                448.0,
                torch.nextafter(torch.tensor(448.0), torch.tensor(449.0)),
                448.0 * 2.0**-127,
            ]
        )[:, None].repeat(1, 32)
        mx = self.compare(quantize_mxfp8, x)
        self.assertEqual(mx.scales[:, 0].tolist(), [0, 127, 128, 0])
        with self.assertRaises(ValueError):
            quantize_mxfp8(Mxfp8Words(mx.codes, mx.scales.fill_(255)))
        for device in DEVICES:
            codes = torch.arange(16, device=device, dtype=torch.uint8).repeat(3, 19)
            codes[:, -16:] = 0x88
            scales = torch.arange(110, 129, device=device, dtype=torch.uint8).repeat(3, 1)
            scales[:, -1] = 0
            result, blob = mxfp4_to_nvfp4_aligned(codes, scales)
            (divisor,) = struct.unpack("<f", blob)
            self.assertEqual(divisor, 256)
            self.assertTrue(torch.equal(result.codes, codes))
            natural = (scales.float() - 127).exp2().repeat_interleave(2, 1)
            natural[:, -2:] = 0
            actual = result.scales.view(torch.float8_e4m3fn).float() / divisor
            self.assertEqual((natural - actual).abs().max().item(), 0.0)
            self.assertEqual(result.scales[0, :6].tolist(), [1, 1, 2, 2, 4, 4])
            scales[0, 0] -= 1
            with self.assertRaisesRegex(ValueError, "17"):
                mxfp4_to_nvfp4_aligned(codes, scales)
            zero, _ = mxfp4_to_nvfp4_aligned(codes.zero_(), scales)
            self.assertFalse(bool(zero.scales.any()))
            # Even UE8M0 byte zero represents a nonzero power of two.
            c = torch.full((1, 32), 0x11, dtype=torch.uint8, device=device)
            s = torch.tensor([[0, 8]], dtype=torch.uint8, device=device)
            words, divisor = mxfp4_to_nvfp4_aligned(c, s)
            self.assertEqual(struct.unpack("<f", divisor)[0], 2.0**127)
            self.assertEqual(words.scales[0].tolist(), [56, 56, 120, 120])
            s[0, 0] = 255
            with self.assertRaisesRegex(ValueError, "255"):
                mxfp4_to_nvfp4_aligned(c, s)

    def test_invalid(self):
        for device in DEVICES:
            for dtype in (torch.bfloat16, torch.float32):
                for value in (float("inf"), float("nan")):
                    x = torch.zeros((2, 512), dtype=dtype, device=device)
                    x[1, -1] = value
                    for fn in (
                        lambda x, **kw: quantize_blocks(x.repeat(64, 1), **kw),
                        lambda x, **kw: quantize_stored_scale(
                            x, "nvfp4", struct.pack("<f", 1.0), device=device, **kw
                        ),
                        lambda x, **kw: quantize_matrix(x, "q4_g64_fp16", device=device, **kw),
                        quantize_fp4_g256,
                        quantize_int4_row,
                        quantize_int8_row,
                        quantize_mxfp8,
                        quantize_bf16_rows if dtype == torch.bfloat16 else quantize_fp32_rows,
                    ):
                        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                            fn(x)
                        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                            fn(x, return_diagnostics=True)
        with self.assertRaisesRegex(ValueError, "positive"):
            quantize_int4_row(torch.ones(1, 16), channel_weights=torch.zeros(16))
        with self.assertRaisesRegex(ValueError, "src_block"):
            quantize_fp32_rows(torch.ones(1, 256), phase_mode="src_block")

    def test_diagnostics(self):
        x = self.sample(16, 512)
        x[0] = 0
        x[1] = 1
        x[2, -1] = 25.0
        for device in DEVICES:
            for kind, fn in (
                ("fp4", quantize_fp4_g256),
                ("int4", quantize_int4_row),
                ("int8", quantize_int8_row),
                ("fp8", quantize_fp32_rows),
            ):
                words, d = fn(x.to(device), return_diagnostics=True)
                y = _decode(kind, words).cpu().double()
                v = x.double().view_as(y)
                noise = (v - y).square()
                relative = torch.where(v != 0, ((v - y) / v).abs(), 0.0)
                threshold = v.abs().flatten().sort().values[-(v.numel() // 1000 + 1)]
                self.assertEqual(d.top01_threshold, threshold.item())
                top = v.abs() >= threshold
                std = v.std(1, correction=0)
                peak, at = v.abs().max(1)
                eta = torch.where(
                    std != 0, peak / std / math.sqrt(2 * math.log(v.size(1))), 0.0
                )
                chop = relative.gather(1, at[:, None]).flatten()
                torch.testing.assert_close(d.unit_eta.cpu(), eta.float())
                torch.testing.assert_close(d.unit_peak_chop.cpu(), chop.float())
                for got, expected in (
                    (d.signal, v.square().sum()),
                    (d.noise, noise.sum()),
                    (d.reconstructed, y.square().sum()),
                    (d.dot, (v * y).sum()),
                    (d.max_relative, relative.max()),
                    (d.top01_ref_sq, v[top].square().sum()),
                    (d.top01_err_sq, noise[top].sum()),
                    (d.eta_p95, eta.quantile(0.95)),
                    (d.peak_chop_p95, chop.quantile(0.95)),
                    (d.top01_rel, (noise[top].sum() / v[top].square().sum()).sqrt()),
                    (d.top01_mse_share, noise[top].sum() / noise.sum()),
                ):
                    self.assertTrue(
                        math.isclose(got, expected.item(), rel_tol=1e-6, abs_tol=1e-9),
                        (kind, device, got, expected),
                    )
        healthy = dataclasses.replace(
            d, eta_p95=1.0, peak_chop_p95=0.0, top01_ref_sq=1.0, top01_err_sq=0.0, noise=1.0
        )
        self.assertEqual(healthy.status, "ok")
        for updates, status in (
            (dict(eta_p95=2.21), "alert"),
            (dict(top01_err_sq=0.16**2), "warn"),
            (dict(top01_err_sq=0.23**2), "alert"),
            (dict(top01_err_sq=0.05, top01_ref_sq=100.0), "warn"),
            (dict(top01_err_sq=0.09, top01_ref_sq=100.0), "alert"),
            (dict(peak_chop_p95=0.36), "warn"),
            (dict(peak_chop_p95=0.46), "alert"),
        ):
            self.assertEqual(dataclasses.replace(healthy, **updates).status, status)

    def check_diagnostics(self, got, ref, device):
        for key in (
            "signal",
            "noise",
            "reconstructed",
            "dot",
            "max_relative",
            "top01_threshold",
            "top01_ref_sq",
            "top01_err_sq",
            "eta_p95",
            "peak_chop_p95",
        ):
            self.assertTrue(
                math.isclose(
                    getattr(got, key), getattr(ref, key), rel_tol=2e-6, abs_tol=1.0e-12
                ),
                (key, getattr(got, key), getattr(ref, key)),
            )
        for key in ("unit_eta", "unit_peak_chop"):
            values = getattr(got, key)
            self.assertEqual(values.device.type, device)
            torch.testing.assert_close(values.cpu(), getattr(ref, key), atol=1e-7, rtol=2e-6)

    def parity(self, fn, x, **options):
        def run(v, **kw):
            if fn in (quantize_matrix, quantize_stored_scale, quantize_nvfp4_bank):
                kw["device"] = v.device
            return fn(v, **options, **kw)

        settings = dict(return_diagnostics=True, top01_threshold=0.875)
        with patch.object(backend, "get_backend", return_value=None):
            reference = run(x, **settings)
        for device in DEVICES:
            with self.subTest(device=device, fn=fn.__name__, dtype=x.dtype, options=options):
                v = x.to(device)
                actual = run(v, **settings)
                self.assert_words(actual[0], reference[0], device)
                self.check_diagnostics(actual[-1], reference[-1], device)
                plain = run(v)
                if fn is quantize_nvfp4_bank:
                    torch.testing.assert_close(actual[1].cpu(), reference[1], atol=0, rtol=0)
                    torch.testing.assert_close(plain[1].cpu(), reference[1], atol=0, rtol=0)
                    plain = plain[0]
                self.assert_words(plain, reference[0], device)
        return reference

    def test_row_and_group_diagnostics_both_inputs(self):
        for dtype in (torch.float32, torch.bfloat16):
            x = self.sample(4, 512, dtype)
            x[0] = 0
            x[1, 0], x[1, -1] = 12.0, -12.0
            x[2] = torch.finfo(dtype).tiny / 2
            for fn in (
                quantize_fp4_g256,
                quantize_int4_row,
                quantize_int8_row,
                quantize_bf16_rows if dtype == torch.bfloat16 else quantize_fp32_rows,
            ):
                self.parity(fn, x)

    def test_direct_block_edges_and_layout(self):
        for dtype in (torch.float32, torch.bfloat16):
            x = self.sample(256, 384, dtype)
            x[:128, :128] = 0
            x[128:, 128:256] = 2.0 ** (-149 if dtype == torch.float32 else -133)
            x[0, 128:134] = torch.tensor([448.0, -448.0, 1.0625, 1.1875, 2.0**-10, -(2.0**-10)])
            x[129, 0] = torch.nextafter(
                torch.tensor(448.0, dtype=dtype), torch.tensor(math.inf, dtype=dtype)
            )
            for fmt in ("fp32", "bf16"):
                for phase in ("maxabs", "pow2"):
                    words, diag = self.parity(
                        quantize_blocks, x, scale_format=fmt, phase_mode=phase
                    )
                    self.assertEqual(tuple(words.scales.shape), (2, 3))
                    self.assertEqual(words.scales[0, 0].item(), 0)
                    self.assertFalse(words.codes[:128, :128].any())
                    self.assertEqual(
                        words.codes[0, 128:134].tolist(), [126, 254, 56, 58, 0, 128]
                    )
                    self.assertEqual(diag.unit_eta.numel(), 6)
                    if phase == "pow2":
                        self.assertEqual(words.scales[1, 0].item(), 2.0)
                    if phase == "maxabs" and fmt == "fp32":
                        self.assertEqual(
                            words.scales[1, 1].item(),
                            max((x[128, 128].float() / 448).item(), 2.0**-149),
                        )

    def test_mx_boundaries_and_passthrough(self):
        for dtype in (torch.float32, torch.bfloat16):
            x = self.sample(4, 128, dtype)
            x[0] = 0
            x[1, :32] = torch.finfo(dtype).tiny / 2
            x[1, 32:64] = -0.0
            peaks = torch.tensor([448.0 * 2.0**e for e in (-127, -20, 0, 97)], dtype=dtype)
            x[2] = peaks.repeat_interleave(32)
            x[3] = torch.nextafter(peaks, torch.full_like(peaks, math.inf)).repeat_interleave(
                32
            )
            words, _ = self.parity(quantize_mxfp8, x)
            self.assertEqual(words.scales[2].tolist(), [0, 107, 127, 224])
            self.assertEqual(words.scales[3].tolist(), [1, 108, 128, 225])
            for device in DEVICES:
                v = Mxfp8Words(words.codes.to(device), words.scales.to(device))
                unchanged, diag = quantize_mxfp8(
                    v, return_diagnostics=True, compute_percentiles=False
                )
                self.assertIs(unchanged, v)
                self.assertEqual(diag.noise, 0.0)
                self.assertEqual(diag.dot, diag.signal)
                self.assertEqual(diag.top01_err_sq, 0.0)
                self.assertTrue(diag.unit_eta.any())
                self.assertFalse(diag.unit_peak_chop.any())
                self.assertEqual(diag.eta_p95, 0.0)
        with self.assertRaises(ValueError):
            quantize_mxfp8(
                Mxfp8Words(
                    torch.full((1, 32), 127, dtype=torch.uint8),
                    torch.ones(1, 1, dtype=torch.uint8),
                )
            )

    def test_stored_scales_and_bank(self):
        for dtype in (torch.bfloat16, torch.float32):
            x = self.sample(3, 48, dtype)
            x[0, :16] = 0
            x[1, 0] = -1.0e6
            x[1, 16:32] = 2.0**-133
            x[2] = torch.tensor(
                [
                    6.0,
                    -6.0,
                    0.25,
                    0.75,
                    1.25,
                    1.75,
                    2.5,
                    3.5,
                    5.0,
                    -0.0,
                    0.5,
                    1.0,
                    1.5,
                    2.0,
                    3.0,
                    4.0,
                ]
            ).repeat(3)
            for fmt in ("nvfp4", "nf4_g16_e4m3fn"):
                words, diag = self.parity(
                    quantize_stored_scale, x, format=fmt, divisor=struct.pack("<f", 1.0)
                )
                self.assertEqual(words.scales[0, 0].item(), 0)
                self.assertEqual(
                    words.codes[0, :8].tolist(), [0 if fmt == "nvfp4" else 0x77] * 8
                )
                self.assertEqual(diag.unit_eta.numel(), 9)
            bank = torch.stack((x, torch.zeros_like(x), self.sample(3, 48, dtype) * 0.003))
            words, d, diag = self.parity(quantize_nvfp4_bank, bank)
            self.assertEqual(d[1].item(), 1.0)
            self.assertEqual(diag.unit_eta.numel(), 27)
            self.assertFalse(words.scales[1].any())
            self.assertFalse(words.codes[1].any())

    def test_grouped_tail_and_empty_units(self):
        for dtype in (torch.bfloat16, torch.float32):
            for bits in (4, 5, 6, 8):
                size = 32 if bits == 8 else 64
                x = self.sample(1, 200, dtype)
                x[0, :size] = 0
                x[0, size] = -9.0e5
                x[0, -8:] = torch.tensor([0.0, 1.0, -2.0, 3.0, 4.0, -2.0, -4.0, 5.0])
                words, diag = self.parity(
                    quantize_matrix, x, format=f"q{bits}_g{size}_fp16", k_alignment=384
                )
                self.assertFalse(words.codes.view(-1)[200:].any())
                self.assertFalse(words.scales[0, 256 // size :].any())
                self.assertFalse(diag.unit_eta[256 // size :].any())
                self.assertFalse(diag.unit_peak_chop[256 // size :].any())
                self.assertAlmostEqual(
                    diag.signal, x.double().square().sum().item(), delta=1.0e-3
                )
                eta = 5.0 / (
                    x[0, -8:].double().std(correction=0).item() * math.sqrt(2 * math.log(8))
                )
                self.assertAlmostEqual(diag.unit_eta[192 // size].item(), eta, places=6)

    def test_discrete_ties(self):
        # One exactly representable unit has many optimal scales.
        for device in DEVICES:
            x = torch.zeros(1, 64, device=device)
            x[0, 0] = 1
            q = quantize_matrix(x, "q4_g64_fp16", device=device)
            self.assertEqual(q.scales[0, 0].item(), 0.25)
            self.assertEqual(q.codes[0, 0, 0].item(), 4)
            # Force scale 1 with a mix of exact 4 and 6 anchors. A single
            # midpoint per group keeps alternative grid phases suboptimal.
            x = torch.tensor([6.0, 4.0], device=device).repeat(7, 8)
            x[:, 0] = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0])
            q = quantize_stored_scale(x, "nvfp4", struct.pack("<f", 1.0), device=device)
            self.assertEqual(q.scales.flatten().tolist(), [56] * 7)
            self.assertEqual((q.codes[:, 0] & 15).tolist(), [0, 2, 2, 4, 4, 6, 6])

    def test_invalid_auxiliaries(self):
        for device in DEVICES:
            x = torch.ones(2, 256, device=device)
            for bad in (-1.0, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    quantize_fp4_g256(x, torch.full((2, 8), bad))
                with self.assertRaises(ValueError):
                    quantize_int4_row(x, channel_weights=torch.full((256,), bad))
                with self.assertRaises(ValueError):
                    backend.quantize(
                        "stored_scale", x[None], matrix_divisors=torch.tensor([bad])
                    )
            for bad in (0.0, -1.0, math.inf, math.nan):
                with self.assertRaises(ValueError):
                    quantize_stored_scale(x, "nvfp4", struct.pack("<f", bad), device=device)
            with self.assertRaises(ValueError):
                backend.quantize(
                    "stored_scale", x[None], matrix_divisors=torch.ones(1), flags=backend.NF4
                )
            for bits, pad in ((3, 256), (4, 128), (8, 257)):
                with self.assertRaises(ValueError):
                    backend.quantize("grouped_fp16", x, bits=bits, k_pad=pad)


def reconstruct(words, shape):
    data = encode_fp4_g256(words.codes, words.scales, shape)
    return dequantize_fp4_g256(data, shape)


class Fp4G256MseTest(unittest.TestCase):
    def test_exact_levels_even_low_odd_high_and_zero_group(self):
        row = torch.tensor([0, -0.5, 1, -1.5, 2, -3, 4, -6], dtype=torch.bfloat16)
        x = torch.cat((row.repeat(32), row.repeat(32) * 2, row.new_zeros(256)))
        words = quantize_fp4_g256(x[None, :])
        self.assertEqual(words.codes.shape, (1, 384))
        self.assertEqual(words.codes.dtype, torch.uint8)
        self.assertEqual(words.scales.dtype, torch.float32)
        self.assertEqual(words.codes[0, :4].tolist(), [0x90, 0xB2, 0xD4, 0xF6])
        self.assertEqual(words.scales.tolist(), [[1, 2, 1]])
        torch.testing.assert_close(reconstruct(words, (1, 768))[0], x.float())

    def test_weighted_and_uniform_fits_match_portable_path(self):
        gen = torch.Generator().manual_seed(42)
        x = torch.randn(768, 23, generator=gen).T
        x[:, ::256] *= 4
        x[0] = 0
        baseline = reconstruct(quantize_fp4_g256(x, maxabs_only=True), x.shape)
        for h in (None, torch.rand(768, generator=gen) + 0.01):
            fitted = quantize_fp4_g256(x, lp=2.0, channel_weights=h)
            with patch("tools.convert.quantization.backend.get_backend", return_value=None):
                portable = quantize_fp4_g256(x, lp=2.0, channel_weights=h)
            torch.testing.assert_close(fitted.codes, portable.codes)
            torch.testing.assert_close(fitted.scales, portable.scales, atol=0, rtol=0)
            y = reconstruct(fitted, x.shape)
            importance = 1 if h is None else h
            error = ((x - y).double().square() * importance).reshape(-1, 256).sum(-1)
            initial = ((x - baseline).double().square() * importance).reshape(-1, 256).sum(-1)
            self.assertTrue(bool((error <= initial).all()))
            self.assertLess(error.sum(), 0.95 * initial.sum())

    def test_decoded_scales_and_channel_weights(self):
        # An exact E2M1 reconstruction needs a scale outside the clipping grid.
        x = torch.tensor([0.5, -1, 1.5, 2, 3, 4, 0, 1]).repeat(2, 64)
        gains = torch.tensor([[1.0, 2.0], [4.0, 0.5]])
        x *= gains.repeat_interleave(256, dim=1)
        source = torch.zeros(2, 2, 8)
        source[0, :, 7] = gains[0]
        source[1, :, 0] = gains[1]
        source = source.reshape(2, 16)
        for h in (None, torch.linspace(0.1, 1.0, 512)):
            fitted = quantize_fp4_g256(x, source_scales=source, channel_weights=h)
            with patch("tools.convert.quantization.backend.get_backend", return_value=None):
                portable = quantize_fp4_g256(x, source, channel_weights=h)
            torch.testing.assert_close(fitted.codes, portable.codes)
            torch.testing.assert_close(fitted.scales, gains)
            torch.testing.assert_close(portable.scales, gains)
            torch.testing.assert_close(reconstruct(fitted, x.shape), x)
        tie = torch.full((1, 256), 6.0)
        tie[0, 0] = 0.25
        for force_portable in (False, True):
            if force_portable:
                with patch("tools.convert.quantization.backend.get_backend", return_value=None):
                    rounded = quantize_fp4_g256(tie)
            else:
                rounded = quantize_fp4_g256(tie)
            self.assertEqual(rounded.codes[0, 0].item(), 0x70)
        with self.assertRaisesRegex(ValueError, "decoded"):
            quantize_fp4_g256(x, source.byte())
        with self.assertRaisesRegex(ValueError, "decoded"):
            quantize_fp4_g256(x, source[:, :-1])

    def test_reject_invalid_sources(self):
        for width in (0, 255):
            with self.assertRaisesRegex(ValueError, "divisible by 256"):
                quantize_fp4_g256(torch.ones(1, width))
        for value in (float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                quantize_fp4_g256(torch.full((1, 256), value))
        with self.assertRaisesRegex(ValueError, "positive"):
            quantize_fp4_g256(torch.ones(2, 256), channel_weights=torch.zeros(256))


if __name__ == "__main__" and "--cuda" in sys.argv:
    DEVICES = ("cpu", "cuda")
    sys.argv.remove("--cuda")

    class DeviceTests(unittest.TestCase):
        def test_partial_device_library(self):
            # Model a plugin that exports only the first five operations.
            from unittest.mock import Mock

            plugin = Mock(
                spec=[
                    "ninfer_quant_memory_space",
                    "ninfer_quant_backend_name",
                    "ninfer_quant_capabilities",
                    "ninfer_quant_fp4_g256",
                    "ninfer_quant_int4_row",
                    "ninfer_quant_int8_row",
                    "ninfer_quant_fp8_row",
                    "ninfer_quant_fp8_block128",
                ]
            )
            plugin.ninfer_quant_capabilities.return_value = 31
            plugin.ninfer_quant_memory_space.return_value = 1
            real = get_backend()
            data = torch.linspace(-3.0, 1.0, steps=192).view(3, 64)
            for kind, opts in (
                ("mxfp8", {}),
                ("stored_scale", dict(divisor=7.0)),
                ("grouped_fp16", dict(bits=4, k_pad=128)),
            ):
                settings = dict(return_diagnostics=True, top01_threshold=0.5, **opts)
                expected = backend.quantize(kind, data, **settings)
                name = "ninfer_quant_" + kind
                with (
                    patch.object(backend.ct, "CDLL", return_value=plugin),
                    patch.dict(os.environ, NINFER_QUANT_BACKEND_LIB="partial.so"),
                    patch.object(real, name, wraps=getattr(real, name)) as host,
                ):
                    codes, scales, diag = backend.quantize(kind, data.cuda(), **settings)
                    host.assert_called_once()
                for result, ref in (
                    (codes, expected[0]),
                    (scales, expected[1]),
                    (diag.unit_eta, expected[2].unit_eta),
                    (diag.unit_peak_chop, expected[2].unit_peak_chop),
                ):
                    self.assertTrue(result.is_cuda)
                    torch.testing.assert_close(result.cpu(), ref, atol=0, rtol=0)

        def test_cold_dynamic_shared_memory(self):
            # In each fresh process the first launch requests exactly 48 KiB
            # dynamic shared memory plus nonzero static reduction storage.
            for dtype, k in (("float32", 12288), ("bfloat16", 24576)):
                with self.subTest(dtype=dtype):
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            f"""
import torch
from tools.convert.quantization import *
assert get_backend('cuda').ninfer_quant_capabilities() & 10 == 10
x=torch.linspace(-5,4,{k},dtype=torch.{dtype}).reshape(1,-1)
fn=quantize_fp32_rows if x.dtype==torch.float32 else quantize_bf16_rows
for f,kwargs in ((quantize_int4_row,{{}}),(fn,dict(phase_mode='src_block',src_block_scales=torch.tensor([[0.03,0.05]])))):
    actual=f(x.cuda(),**kwargs)
    expected=f(x,**kwargs)
    torch.testing.assert_close(actual.codes.cpu(),expected.codes,rtol=0,atol=0)
    torch.testing.assert_close(actual.scales.cpu(),expected.scales,rtol=0,atol=0)
""",
                        ],
                        check=True,
                    )


def benchmark():
    """Cold BF16 weights. Time the whole synchronized public call, without diagnostics."""
    lib = get_backend("cuda")
    assert lib.ninfer_quant_memory_space() == 1
    print(
        lib.ninfer_quant_backend_name().decode(),
        torch.cuda.get_device_name(),
        torch.version.cuda,
    )
    torch.manual_seed(7192)
    x = torch.randn(8192, 4096, dtype=torch.bfloat16, device="cuda")
    flush = torch.zeros(512 << 20, dtype=torch.uint8, device="cuda")
    cases = [
        ("FP4 L3", lambda: quantize_fp4_g256(x)),
        *((f"INT4 L{p}", lambda p=p: quantize_int4_row(x, lp=p)) for p in (3.0, 3.5, 4.0)),
        ("INT4 auto", lambda: quantize_int4_row(x)),
        ("INT8", lambda: quantize_int8_row(x)),
        ("FP8 row", lambda: quantize_bf16_rows(x)),
        ("FP8 block BF16", lambda: quantize_blocks(x)),
        ("FP8 block FP32", lambda: quantize_blocks(x, scale_format="fp32")),
        ("MXFP8", lambda: quantize_mxfp8(x)),
        ("NVFP4", lambda: quantize_stored_scale(x, "nvfp4", struct.pack("<f", 512.0))),
        ("NF4", lambda: quantize_stored_scale(x, "nf4_g16_e4m3fn", struct.pack("<f", 112.0))),
        *(
            (
                f"Q{bits}",
                lambda bits=bits: quantize_matrix(
                    x, f"q{bits}_g{32 if bits == 8 else 64}_fp16", device="cuda"
                ),
            )
            for bits in (4, 5, 6, 8)
        ),
    ]
    for name, fn in cases:
        times = []
        for i in range(25):
            flush.add_(1)
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = fn()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            volume = x.nbytes + result.codes.nbytes + result.scales.nbytes
            del result
            if i >= 5:
                times.append(elapsed)
        ms = statistics.median(times)
        gbps = volume / ms / 1e6
        print(
            f"{name} {ms:.4f} ms ({min(times):.4f}..{max(times):.4f}), {gbps:.3f} GB/s, 500B {ms * 5.0e8 / x.numel():.3f} s",
            flush=True,
        )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
