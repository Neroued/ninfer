"""Exact row-scale words, matrix-bank geometry and v3 streaming contracts."""

from __future__ import annotations

import struct
import tempfile
import unittest
from pathlib import Path

import torch

from tools.artifact.codecs.fp8_row import encode_fp8_row_scaled
from tools.artifact.codecs.int4_row import (
    decode_int4_row_words,
    dequantize_int4_row,
    encode_int4_row,
    validate_int4_row_words,
)
from tools.artifact.codecs.int8_row import (
    decode_int8_row_words,
    dequantize_int8_row,
    encode_int8_row,
    validate_int8_row_words,
)
from tools.artifact.formats import (
    FP8_E4M3FN_ROW_BF16,
    INT4_ROW_FP32,
    INT8_ROW_FP32,
    get_format,
    valid_signed_fp32_word,
)
from tools.artifact.layouts import encoded_size, row_scale_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter


class IntRowTest(unittest.TestCase):
    def test_signed_fp32_words(self) -> None:
        for magnitude in (0, 1, 0x3F800000, 0x7F7FFFFF):
            self.assertTrue(valid_signed_fp32_word(magnitude))
            self.assertTrue(valid_signed_fp32_word(magnitude | 0x80000000))
        for word in (0x7F800000, 0xFF800000, 0x7FC00000, 0xFFFFFFFF, -1, 1 << 32, True):
            self.assertFalse(valid_signed_fp32_word(word))

    def test_plane_sizes(self) -> None:
        for spec, shape, codes, offset, scales, total in (
            (INT4_ROW_FP32, (3, 86), 129, 256, 12, 268),
            (INT4_ROW_FP32, (2, 3, 86), 258, 512, 24, 536),
            (INT8_ROW_FP32, (2, 128), 256, 256, 8, 264),
            (INT8_ROW_FP32, (2, 3, 43), 258, 512, 24, 536),
            (FP8_E4M3FN_ROW_BF16, (2, 3, 43), 258, 512, 12, 524),
        ):
            with self.subTest(format=spec.name, shape=shape):
                self.assertIs(get_format(spec.name), spec)
                g = row_scale_geometry(spec, shape)
                self.assertEqual(g.matrices, 2 if len(shape) == 3 else 1)
                self.assertEqual((g.n, g.k), shape[-2:])
                self.assertEqual(g.code_plane_bytes, codes)
                self.assertEqual(g.scale_plane_offset, offset)
                self.assertEqual(g.scale_plane_bytes, scales)
                self.assertEqual(g.payload_bytes, total)
                self.assertEqual(encoded_size("row_scale_v1", spec.name, shape), total)

    def test_int4_twos_complement_nibbles_and_scale_sign(self) -> None:
        row = bytes.fromhex("98 ba dc fe 10 32 54 76")
        codes = torch.tensor([list(row), list(row), [0] * 8], dtype=torch.uint8)
        scales = torch.tensor([1.0, -1.0, -0.0])
        shape = (3, 16)
        payload = encode_int4_row(codes, scales, shape)
        self.assertEqual(payload, row * 2 + bytes(240) + struct.pack("<3f", 1, -1, -0.0))
        lo, hi = struct.unpack_from("<II", payload)
        self.assertEqual(lo ^ 0x88888888, 0x76543210)
        self.assertEqual(hi ^ 0x88888888, 0xFEDCBA98)
        values = torch.arange(-8, 8, dtype=torch.float32)
        expected = torch.stack((values, -values, torch.full_like(values, -0.0)))
        for dims in (shape, (3, 1, 16)):
            actual = dequantize_int4_row(payload, dims)
            self.assertTrue(
                torch.equal(actual.view(torch.int32), expected.reshape(dims).view(torch.int32))
            )
        _, decoded = decode_int4_row_words(payload, shape)
        self.assertTrue(torch.equal(decoded.view(torch.int32), scales.view(torch.int32)))

    def test_int8_signed_extremes_and_odd_width(self) -> None:
        codes = torch.tensor([[[-128, -1, 0, 1, 127], [0] * 5]], dtype=torch.int8)
        scales = torch.tensor([[-0.5, 0.0]])
        payload = encode_int8_row(codes, scales, codes.shape)
        expected = bytes.fromhex("80 ff 00 01 7f") + bytes(251) + struct.pack("<2f", -0.5, 0)
        self.assertEqual(payload, expected)
        actual = dequantize_int8_row(payload, codes.shape, torch.bfloat16)
        self.assertEqual(actual.dtype, torch.bfloat16)
        self.assertEqual(actual.tolist(), [[[64, 0.5, 0, -0.5, -63.5], [0] * 5]])

    def _stream(self, tensor: TensorSpec, codes: torch.Tensor, scales: torch.Tensor) -> bytes:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.ninfer"
            with ArtifactWriter(
                path, [tensor], components={"text": {"config": {}}}, bindings={}
            ) as writer:
                out = TensorOutput(writer, tensor.id)
                for m in reversed(range(codes.shape[0])):
                    for rows in (slice(1, 3), slice(0, 1)):
                        out.write_codes(rows.start, codes[m, rows], scales[m, rows], matrix=m)
            with Artifact.open(path) as reader:
                obj = reader.object(tensor.id)
                self.assertEqual((obj.format, obj.shape), (tensor.format, tensor.shape))
                return reader.read_object(tensor.id)

    def test_streamed_matrices_and_banks(self) -> None:
        for spec, k, dtype, encode, decode in (
            (INT4_ROW_FP32, 86, torch.uint8, encode_int4_row, decode_int4_row_words),
            (INT8_ROW_FP32, 43, torch.int8, encode_int8_row, decode_int8_row_words),
            (FP8_E4M3FN_ROW_BF16, 43, torch.uint8, encode_fp8_row_scaled, None),
        ):
            for shape in ((3, k), (2, 3, k)):
                with self.subTest(format=spec.name, shape=shape):
                    tensor = TensorSpec("weight/rows", shape, spec.name, "row_scale_v1")
                    matrices = shape[0] if len(shape) == 3 else 1
                    codes = torch.arange(matrices * 3 * 43).reshape(matrices, 3, 43)
                    scales = torch.tensor([[1.0, -0.25, 0], [-2.0, 0, 0.5]])[:matrices]
                    if spec == FP8_E4M3FN_ROW_BF16:
                        codes = codes % 127
                        scales = scales.abs().bfloat16()
                    codes = codes.to(dtype)
                    codes[scales == 0] = 0
                    payload = self._stream(tensor, codes, scales)
                    if decode is None:
                        # The FP8 codec accepts a matrix. The bank shares one scale plane.
                        expected = encode(
                            codes.flatten(0, 1), scales.flatten(), (matrices * 3, k)
                        )
                    else:
                        q = codes.reshape(*shape[:-1], 43)
                        s = scales.reshape(shape[:-1])
                        expected = encode(q, s, shape)
                        actual_q, actual_s = decode(payload, shape)
                        self.assertEqual(actual_q.dtype, dtype)
                        self.assertEqual(actual_s.dtype, torch.float32)
                        self.assertTrue(torch.equal(actual_q, q))
                        self.assertTrue(torch.equal(actual_s, s))
                    self.assertEqual(payload, expected)

    def test_rejects_invalid_words_on_input_and_in_payload(self) -> None:
        for k, dtype, validate, encode, decode in (
            (2, torch.uint8, validate_int4_row_words, encode_int4_row, decode_int4_row_words),
            (1, torch.int8, validate_int8_row_words, encode_int8_row, decode_int8_row_words),
        ):
            shape = (1, 1, k)
            for value, byte in (
                (float("nan"), 0),
                (float("inf"), 0),
                (-float("inf"), 0),
                (0.0, 0x08),
                (-0.0, 0x80),
            ):
                with self.subTest(k=k, scale=value):
                    codes = torch.tensor([[[byte]]], dtype=torch.uint8).view(dtype)
                    scales = torch.tensor([[value]])
                    with self.assertRaises(ValueError):
                        validate(codes, scales)
                    with self.assertRaises(ValueError):
                        encode(codes, scales, shape)
                    payload = bytes([byte]) + bytes(255) + struct.pack("<f", value)
                    with self.assertRaises(ValueError):
                        decode(payload, shape)
            codes = torch.zeros((1, 1, 1), dtype=dtype)
            wrong_dtype = torch.int8 if dtype == torch.uint8 else torch.uint8
            with self.assertRaises(TypeError):
                validate(codes.view(wrong_dtype), torch.ones(1, 1))
            with self.assertRaises(TypeError):
                validate(codes, torch.ones(1, 1, dtype=torch.float16))
            with self.assertRaises(TypeError):
                encode(codes, torch.ones(1), shape)
            with self.assertRaises(TypeError):
                encode(codes, torch.ones(1, 1), (1, 1, k * 2))
            with self.assertRaises(ValueError):
                decode(bytes(259), shape)

    def test_rejects_invalid_geometry(self) -> None:
        for shape in ((1, 3), (2, 1, 3), (2,), (1, 2, 3, 4)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                encoded_size("row_scale_v1", "int4_row_fp32", shape)
        with self.assertRaises(ValueError):
            encode_int4_row(torch.zeros(1, 1, dtype=torch.uint8), torch.ones(1), (1, 3))


if __name__ == "__main__":
    unittest.main()
