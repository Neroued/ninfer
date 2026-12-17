"""Unit tests for Q8 paged 4K codec, streaming TensorOutput, and smart tail-merge writer."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from tools.artifact.codecs.q8_paged import (
    decode_q8_paged_words,
    dequantize_q8_paged,
    encode_q8_paged,
)
from tools.artifact.framing import PAYLOAD_ALIGNMENT
from tools.artifact.layouts import (
    ROW_PAGED_G32_4K_V1,
    encoded_size,
    row_paged_geometry,
)
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import (
    ArtifactWriter,
    DEFAULT_HARD_MAX_FILE_BYTES,
    DEFAULT_MAX_FILE_BYTES,
    layout_directory,
)
from tools.convert.quantization.groupwise import quantize_matrix


class Q8PagedCodecTest(unittest.TestCase):
    def test_geometry_matches_4k_aos_contract(self) -> None:
        for shape in ((128, 32), (1000, 64), (256, 256), (4096, 128)):
            n, k = shape
            g = row_paged_geometry("q8_g32_fp16", shape)
            exp_row_bytes = k + (k // 32) * 2
            exp_rows_per_page = 4096 // exp_row_bytes
            exp_pages = (n + exp_rows_per_page - 1) // exp_rows_per_page
            self.assertEqual(g.row_bytes, exp_row_bytes)
            self.assertEqual(g.rows_per_page, exp_rows_per_page)
            self.assertEqual(g.page_count, exp_pages)
            self.assertEqual(g.payload_bytes, exp_pages * 4096)
            self.assertEqual(ROW_PAGED_G32_4K_V1.alignment, 4096)
            self.assertEqual(
                encoded_size("row_paged_g32_4k_v1", "q8_g32_fp16", shape),
                g.payload_bytes,
            )

    def test_rejects_invalid_geometry(self) -> None:
        with self.assertRaises(ValueError):
            row_paged_geometry("q8_g32_fp16", (16, 48))
        with self.assertRaises(ValueError):
            row_paged_geometry("q8_g32_fp16", (4, 4096))

    def test_roundtrip_and_padding_validation(self) -> None:
        torch.manual_seed(17)
        w = torch.randn(75, 64, dtype=torch.bfloat16) * 0.25
        encoded = quantize_matrix(w, "q8_g32_fp16", device="cpu", k_alignment=32)
        blob = encode_q8_paged(encoded.codes, encoded.scales, w.shape)
        c2, s2 = decode_q8_paged_words(blob, w.shape)
        self.assertTrue(torch.equal(encoded.codes.reshape(75, 2, 32), c2))
        self.assertTrue(torch.equal(encoded.scales, s2))

        recon = dequantize_q8_paged(blob, w.shape)
        rel_l2 = float((recon - w.float()).norm() / w.float().norm())
        self.assertLess(rel_l2, 0.01)

        # Mutate unused padding byte at end of page 0 -> must reject.
        bad = bytearray(blob)
        bad[4095] = 1
        with self.assertRaisesRegex(ValueError, "padding"):
            decode_q8_paged_words(bytes(bad), w.shape)

        # Non-finite scale -> must reject on encode.
        bad_scales = encoded.scales.clone()
        bad_scales[0, 0] = float("nan")
        with self.assertRaisesRegex(ValueError, "finite"):
            encode_q8_paged(encoded.codes, bad_scales, w.shape)

    def test_streaming_tensor_output_matches_bulk_encode(self) -> None:
        torch.manual_seed(23)
        shape = (137, 64)  # 64 + 4 = 68 B/row -> 60 rows/page -> 3 pages (60, 60, 17)
        w = torch.randn(shape, dtype=torch.bfloat16) * 0.5
        encoded = quantize_matrix(w, "q8_g32_fp16", device="cpu", k_alignment=32)
        expected = encode_q8_paged(encoded.codes, encoded.scales, shape)

        spec = TensorSpec(
            id="weight/ple_q8",
            shape=shape,
            format="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "q8_stream.ninfer"
            with ArtifactWriter(
                out_path,
                [spec],
                components={"text": {"config": {}}},
                bindings={},
            ) as writer:
                out = TensorOutput(writer, "weight/ple_q8")
                with self.assertRaises(ValueError):
                    out.write_codes(0, encoded.codes[:10], encoded.scales[:10], b"\x00" * 4)
                with self.assertRaises(ValueError):
                    out.write_codes(5, encoded.codes[:10], encoded.scales[:10])
                # Write in deliberately misaligned chunk sizes crossing page boundaries.
                cursor = 0
                for step in (19, 43, 1, 58, 16):
                    end = cursor + step
                    out.write_codes(cursor, encoded.codes[cursor:end], encoded.scales[cursor:end])
                    cursor = end
                self.assertEqual(cursor, shape[0])

            with Artifact.open(out_path) as reader:
                obj = reader.object("weight/ple_q8")
                self.assertEqual(obj.layout, "row_paged_g32_4k_v1")
                self.assertEqual(obj.offset % 4096, 0)
                self.assertEqual(obj.bytes, len(expected))
                actual = reader.read_object("weight/ple_q8")
                self.assertEqual(actual, expected)


class WriterTailMergeTest(unittest.TestCase):
    def _dummy_description(self, payload_bytes: int) -> dict:
        return {
            "components": {"text": {"config": {"model_type": "test"}}},
            "objects": [
                {
                    "id": "resource/blob",
                    "kind": "resource",
                    "offset": 0,
                    "bytes": payload_bytes,
                    "encoding": "application/octet-stream",
                }
            ],
            "bindings": {},
            "uses": [],
            "metadata": {},
            "provenance": {},
        }

    def test_qwen4_bf16_40gb_merges_into_single_file_by_default(self) -> None:
        bf16_payload = 40_960_918_016  # 128 shards * 320,007,172-aligned bytes
        directory, _, entry_start = layout_directory(
            "qwen4.ngram-bf16.ninfer",
            self._dummy_description(bf16_payload),
            bf16_payload,
        )
        self.assertEqual(len(directory.files), 1)
        self.assertIsNone(directory.files[0].path)
        self.assertEqual(directory.files[0].payload_bytes, bf16_payload)
        self.assertLessEqual(entry_start + bf16_payload, DEFAULT_HARD_MAX_FILE_BYTES)

    def test_qwen4_q8_21gb_stays_single_file(self) -> None:
        q8_payload = 21_846_036_480
        directory, _, _ = layout_directory(
            "qwen4.ngram-q8.ninfer",
            self._dummy_description(q8_payload),
            q8_payload,
        )
        self.assertEqual(len(directory.files), 1)

    def test_three_part_small_tail_merges_into_two_files(self) -> None:
        # 2 full 32GB files + 5GB tail (< 30% of 32GB = 9.6GB) -> merges into 2 files (~32GB, ~37GB).
        payload = 69_000_000_000 // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
        directory, _, _ = layout_directory(
            "model.ninfer",
            self._dummy_description(payload),
            payload,
        )
        self.assertEqual(len(directory.files), 2)
        self.assertEqual(
            sum(f.payload_bytes for f in directory.files),
            payload,
        )
        self.assertLessEqual(
            PAYLOAD_ALIGNMENT + directory.files[1].payload_bytes,
            DEFAULT_HARD_MAX_FILE_BYTES,
        )

    def test_large_tail_at_or_above_30_percent_does_not_merge(self) -> None:
        # 32GB + 10GB tail (> 9.6GB = 30% of 32GB) -> stays 2 files.
        payload = 42_000_000_000 // PAYLOAD_ALIGNMENT * PAYLOAD_ALIGNMENT
        directory, _, _ = layout_directory(
            "model.ninfer",
            self._dummy_description(payload),
            payload,
        )
        self.assertEqual(len(directory.files), 2)

    def test_explicit_max_file_bytes_enforces_strict_ceiling_without_merge(self) -> None:
        bf16_payload = 40_960_918_016
        directory, _, entry_start = layout_directory(
            "qwen4.ngram-bf16.ninfer",
            self._dummy_description(bf16_payload),
            bf16_payload,
            max_file_bytes=DEFAULT_MAX_FILE_BYTES,
        )
        self.assertEqual(len(directory.files), 2)
        self.assertLessEqual(entry_start + directory.files[0].payload_bytes, DEFAULT_MAX_FILE_BYTES)
        self.assertLessEqual(
            PAYLOAD_ALIGNMENT + directory.files[1].payload_bytes, DEFAULT_MAX_FILE_BYTES
        )


if __name__ == "__main__":
    unittest.main()
