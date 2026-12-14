"""Unit tests for FP4_E2M1_G256_FP32 row_group_scale_v1 codec and quantizer."""

from __future__ import annotations

import unittest

import torch

from tools.artifact.codecs.fp4_g256 import (
    decode_fp4_g256_words,
    dequantize_fp4_g256,
    encode_fp4_g256,
)
from tools.artifact.layouts import encoded_size, row_group_scale_geometry
from tools.convert.quantization.fp4_g256 import quantize_fp4_g256


class Fp4G256CodecTest(unittest.TestCase):
    def test_geometry_matches_cpp_weight_view(self) -> None:
        for shape in ((512, 2048), (2048, 512), (262144, 2048), (4, 512, 2048)):
            g = row_group_scale_geometry("fp4_e2m1_g256_fp32", shape)
            m = shape[0] if len(shape) == 3 else 1
            n, k = shape[-2:]
            exp_codes = m * n * (k // 2)
            exp_off = (exp_codes + 255) // 256 * 256
            exp_scales = m * n * (k // 256) * 4
            self.assertEqual(g.code_plane_bytes, exp_codes)
            self.assertEqual(g.scale_plane_offset, exp_off)
            self.assertEqual(g.scale_plane_bytes, exp_scales)
            self.assertEqual(g.payload_bytes, exp_off + exp_scales)
            self.assertEqual(
                encoded_size("row_group_scale_v1", "fp4_e2m1_g256_fp32", shape),
                g.payload_bytes,
            )

    def test_roundtrip_and_zero_group(self) -> None:
        torch.manual_seed(7)
        w = torch.randn(32, 512, dtype=torch.bfloat16) * 0.3
        w[5, 256:] = 0.0
        q = quantize_fp4_g256(w)
        blob = encode_fp4_g256(q.codes, q.scales, w.shape)
        c2, s2 = decode_fp4_g256_words(blob, w.shape)
        self.assertTrue(torch.equal(q.codes, c2))
        self.assertTrue(torch.equal(q.scales, s2))
        recon = dequantize_fp4_g256(blob, w.shape)
        self.assertTrue(torch.equal(recon[5, 256:], torch.zeros(256)))
        rel_l2 = float((recon - w.float()).norm() / w.float().norm())
        self.assertLess(rel_l2, 0.14)

    def test_exact_e2m1_grid_and_nibble_order(self) -> None:
        vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0, 0.0]
        grid = torch.tensor([vals * 16], dtype=torch.float32)
        q = quantize_fp4_g256(grid)
        self.assertTrue(torch.allclose(q.scales, torch.ones(1, 1)))
        self.assertEqual(int(q.codes[0, 0]), 0x10)
        self.assertEqual(int(q.codes[0, 1]), 0x32)
        self.assertEqual(int(q.codes[0, 4]), 0xA9)
        recon = dequantize_fp4_g256(
            encode_fp4_g256(q.codes, q.scales, grid.shape), grid.shape
        )
        self.assertTrue(torch.equal(recon, grid))

    def test_rejects_invalid_scales_and_nonzero_code_under_zero_scale(self) -> None:
        codes = torch.zeros((2, 128), dtype=torch.uint8)
        codes[0, 0] = 0x01
        scales = torch.zeros((2, 1), dtype=torch.float32)
        with self.assertRaises(ValueError):
            encode_fp4_g256(codes, scales, (2, 256))
        with self.assertRaises(ValueError):
            encode_fp4_g256(
                torch.zeros((2, 128), dtype=torch.uint8),
                torch.tensor([[-1.0], [1.0]], dtype=torch.float32),
                (2, 256),
            )


if __name__ == "__main__":
    unittest.main()
