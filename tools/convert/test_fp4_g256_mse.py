"""K256 fitting, E2M1 byte order and portable conversion contracts."""

import unittest
from unittest.mock import patch

import torch

from tools.artifact.codecs.fp4_g256 import dequantize_fp4_g256, encode_fp4_g256
from tools.convert.quantization.fp4_g256 import (
    quantize_fp4_g256,
    quantize_fp4_g256_maxabs,
    quantize_fp4_g256_mse,
)


def reconstruct(words, shape):
    data = encode_fp4_g256(words.codes, words.scales, shape)
    return dequantize_fp4_g256(data, shape)


class Fp4G256MseTest(unittest.TestCase):
    def test_exact_levels_even_low_odd_high_and_zero_group(self):
        row = torch.tensor([0, -0.5, 1, -1.5, 2, -3, 4, -6], dtype=torch.bfloat16)
        x = torch.cat((row.repeat(32), row.repeat(32) * 2, row.new_zeros(256)))
        words = quantize_fp4_g256_mse(x[None, :])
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
        baseline = reconstruct(quantize_fp4_g256_maxabs(x), x.shape)
        for h in (None, torch.rand(768, generator=gen) + 0.01):
            fitted = quantize_fp4_g256_mse(x, channel_weights=h)
            with patch("tools.convert.quantization.lp_quant.get_backend", return_value=None):
                portable = quantize_fp4_g256_mse(x, channel_weights=h)
            torch.testing.assert_close(fitted.codes, portable.codes)
            torch.testing.assert_close(fitted.scales, portable.scales, atol=0, rtol=1e-6)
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
            with patch("tools.convert.quantization.lp_quant.get_backend", return_value=None):
                portable = quantize_fp4_g256(x, source, channel_weights=h)
            torch.testing.assert_close(fitted.codes, portable.codes)
            torch.testing.assert_close(fitted.scales, gains)
            torch.testing.assert_close(portable.scales, gains)
            torch.testing.assert_close(reconstruct(fitted, x.shape), x)
        tie = torch.full((1, 256), 6.0)
        tie[0, 0] = 0.25
        for force_portable in (False, True):
            if force_portable:
                with patch("tools.convert.quantization.lp_quant.get_backend", return_value=None):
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
                quantize_fp4_g256_mse(torch.ones(1, width))
        for value in (float("inf"), float("nan")):
            with self.assertRaisesRegex(ValueError, "NaN or infinity"):
                quantize_fp4_g256_mse(torch.full((1, 256), value))
        with self.assertRaisesRegex(ValueError, "positive"):
            quantize_fp4_g256_mse(torch.ones(2, 256), channel_weights=torch.zeros(256))
