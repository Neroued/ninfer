"""Run with python -m unittest tools.convert.test_lp_quant_backends on CPU.

Under the GPU lock, use python -m tools.convert.test_lp_quant_backends --cuda
or --benchmark. CUDA is requested explicitly so CPU test discovery never takes a GPU.
"""

import dataclasses
import math
import os
import statistics
import struct
import sys
import time
import unittest
from unittest.mock import patch

import torch

from tools.convert.quantization import (
    Mxfp8Words,
    estimate_top01_threshold,
    get_backend,
    mxfp4_to_nvfp4_aligned,
    quantize_bf16_rows,
    quantize_blocks,
    quantize_fp4_g256,
    quantize_fp4_g256_maxabs,
    quantize_fp4_g256_mse,
    quantize_fp32_rows,
    quantize_int4_row,
    quantize_int8_row,
    quantize_mxfp8,
)
from tools.convert.quantization import lp_quant

DEVICES = ("cpu",)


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
        with patch.object(lp_quant, "get_backend", return_value=None):
            ref = fn(x, **kwargs)
        for device in DEVICES:
            with self.subTest(fn=fn.__name__, shape=x.shape, dtype=x.dtype, device=device):
                result = fn(x.to(device), **kwargs)
                torch.testing.assert_close(result.codes.cpu(), ref.codes, atol=0, rtol=0)
                torch.testing.assert_close(result.scales.cpu(), ref.scales, atol=0, rtol=1e-6)
        return ref

    def test_abi(self):
        for device in DEVICES:
            backend = get_backend(device)
            self.assertEqual(backend.ninfer_lp_quant_abi_version(), 1)
            self.assertEqual(backend.ninfer_lp_quant_memory_space(), int(device == "cuda"))
            name = backend.ninfer_lp_quant_backend_name()
            if device == "cpu":
                self.assertEqual(name, b"cpu_openmp")
            else:
                self.assertIsInstance(name, bytes)
                self.assertTrue(name and name != b"cpu_openmp")
        with patch.dict(os.environ, NINFER_QUANT_BACKEND_LIB=get_backend()._name):
            self.assertEqual(get_backend().ninfer_lp_quant_backend_name(), b"cpu_openmp")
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
            self.compare(quantize_fp4_g256_mse, x, channel_weights=h, source_scales=src)
            self.compare(quantize_fp4_g256_maxabs, x)
        tiny = torch.tensor([0.0, 2.0**-140, 2.0**-149], dtype=torch.float32)
        x = tiny[:, None].repeat(1, 256)
        x[:, ::2] *= -6
        result = self.compare(quantize_fp4_g256_mse, x)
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
            reference = data.reshape(2, 128, 4, 128).abs().amax((1, 3)) / 448
            torch.testing.assert_close(block.scales, reference, atol=0, rtol=0)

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
        lower = self.compare(quantize_fp4_g256_maxabs, x)
        self.assertEqual(lower.codes[0, :4].tolist(), [0x10, 0x32, 0x54, 0x76])

    def test_refinement_near_midpoints(self):
        # IRLS may oscillate around the optimum, with a one-ULP step
        # distinguishing a repeated candidate from an improving one.
        x = self.sample(128, 4096, torch.bfloat16)
        self.compare(quantize_int4_row, x, lp=3.0)

    def test_mx_edges(self):
        x = torch.tensor(
            [
                0.0,
                448.0,
                torch.nextafter(torch.tensor(448.0), torch.tensor(449.0)),
                448.0 * 2.0**-127,
            ]
        )[:, None].repeat(1, 32)
        mx = quantize_mxfp8(x)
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
                        quantize_fp4_g256,
                        quantize_int4_row,
                        quantize_int8_row,
                        quantize_mxfp8,
                        quantize_bf16_rows if dtype == torch.bfloat16 else quantize_fp32_rows,
                    ):
                        with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                            fn(x)
                        if fn is not quantize_mxfp8:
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


def benchmark():
    """Cold BF16 input, wall clock through synchronous ABI status, diagnostics off."""
    backend = get_backend("cuda")
    assert backend is not None and backend.ninfer_lp_quant_memory_space() == 1
    print(backend.ninfer_lp_quant_backend_name().decode(), torch.cuda.get_device_name(), torch.version.cuda)
    x = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)
    flush = torch.empty(512 << 20, dtype=torch.uint8, device="cuda")
    cases = [
        ("FP4 L3", lambda: quantize_fp4_g256(x), 2.5),
        *((f"INT4 L{p}", lambda p=p: quantize_int4_row(x, lp=p), 1.2) for p in (3.0, 3.5, 4.0)),
        ("INT4 auto", lambda: quantize_int4_row(x), 1.2),
        ("threshold", lambda: estimate_top01_threshold(x), 0.2),
    ]
    for name, fn, target in cases:
        times = []
        for i in range(25):
            flush.zero_()
            torch.cuda.synchronize()
            start = time.perf_counter_ns()
            result = fn()
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1e6
            del result
            if i >= 5:
                times.append(elapsed)
        print(
            f"{name} target {target:.2f} ms, median {statistics.median(times):.3f} ms, "
            f"range {min(times):.3f}..{max(times):.3f} ms, "
            f"{sum(t>target for t in times)}/{len(times)} above target"
        )


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        if "--cuda" in sys.argv:
            sys.argv.remove("--cuda")
            DEVICES = ("cpu", "cuda")
        unittest.main()
