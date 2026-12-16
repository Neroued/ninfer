import struct

import numpy as np
import pytest
import torch

from tools.artifact.codecs.q8_paged import (
    decode_q8_paged_words,
    dequantize_q8_paged,
    encode_q8_paged,
)
from tools.artifact.layouts import encoded_size, row_paged_geometry
from tools.artifact.reader import Artifact
from tools.artifact.schema import TensorSpec
from tools.artifact.tensor_output import TensorOutput
from tools.artifact.writer import ArtifactWriter
from tools.convert.quantization.groupwise import quantize_matrix


@pytest.mark.parametrize("width", [128, 160, 256])
@pytest.mark.parametrize("rows", [1, 15, 24, 30, 31, 61])
def test_q8_paged_streaming_and_roundtrip(tmp_path, width, rows):
    groups = width // 32
    codes = (
        ((torch.arange(rows * width) * 17) % 255 - 127)
        .to(torch.int8)
        .reshape(rows, groups, 32)
    )
    scales = (
        ((torch.arange(rows * groups) % 29) - 14).to(torch.float16) * 0.015625
    ).reshape(rows, groups)
    g = row_paged_geometry("q8_g32_fp16", (rows, width))
    assert g.row_bytes == width + groups * 2
    assert g.rows_per_page == 4096 // g.row_bytes
    assert g.weight_divisor_offset == 0
    assert g.payload_bytes == g.page_count * 4096
    assert encoded_size("row_paged_g32_4k_v1", "q8_g32_fp16", (rows, width)) == g.payload_bytes

    expected = bytearray(g.payload_bytes)
    for row in range(rows):
        offset = g.row_offset(row)
        code_bytes = codes[row].reshape(-1).numpy().view(np.uint8).tobytes()
        scale_bytes = np.ascontiguousarray(scales[row].numpy(), dtype="<f2").tobytes()
        expected[offset : offset + width] = code_bytes
        expected[offset + width : offset + g.row_bytes] = scale_bytes
    assert encode_q8_paged(codes, scales, (rows, width)) == expected

    for chunk in (1, 7, g.rows_per_page, 64):
        path = tmp_path / f"{width}_{rows}_{chunk}.ninfer"
        with ArtifactWriter(
            path,
            [TensorSpec("table", (rows, width), "q8_g32_fp16", "row_paged_g32_4k_v1")],
            components={"text": {"config": {}}},
            bindings={"table": {"object": "table"}},
            max_file_bytes=16384,
        ) as writer:
            out = TensorOutput(writer, "table")
            for first in range(0, rows, chunk):
                out.write_codes(
                    first,
                    codes[first : first + chunk],
                    scales[first : first + chunk],
                )
        with Artifact(path) as artifact:
            raw = artifact.read_object("table")
            assert raw == expected
            dec_codes, dec_scales = decode_q8_paged_words(raw, (rows, width))
            assert torch.equal(dec_codes, codes)
            assert torch.equal(dec_scales.view(torch.uint16), scales.view(torch.uint16))
            expected_fp32 = (codes.float() * scales.float().unsqueeze(-1)).reshape(rows, width)
            assert torch.equal(dequantize_q8_paged(raw, (rows, width)), expected_fp32)


def test_q8_paged_validation_and_geometry():
    g128 = row_paged_geometry("q8_g32_fp16", (1250028, 128))
    assert (g128.row_bytes, g128.rows_per_page, g128.page_count, g128.payload_bytes) == (
        136,
        30,
        41668,
        41668 * 4096,
    )
    g160 = row_paged_geometry("q8_g32_fp16", (2500012, 160))
    assert (g160.row_bytes, g160.rows_per_page) == (170, 24)
    g256 = row_paged_geometry("q8_g32_fp16", (100, 256))
    assert (g256.row_bytes, g256.rows_per_page) == (272, 15)

    codes = torch.zeros((2, 128), dtype=torch.int8)
    scales = torch.ones((2, 4), dtype=torch.float16)
    payload = encode_q8_paged(codes, scales, (2, 128))

    # Nonzero padding in trailing page space or unused row slot must fail.
    for pos in (2 * 136, 4080, 4095):
        bad = bytearray(payload)
        bad[pos] = 1
        with pytest.raises(ValueError):
            decode_q8_paged_words(bad, (2, 128))

    # Non-finite FP16 scale (Inf / NaN) must fail on both encode and decode.
    bad_scale = bytearray(payload)
    bad_scale[128:130] = struct.pack("<H", 0x7C00)  # +Inf
    with pytest.raises(ValueError):
        decode_q8_paged_words(bad_scale, (2, 128))
    with pytest.raises(ValueError):
        encode_q8_paged(codes, torch.full((2, 4), float("nan"), dtype=torch.float16), (2, 128))

    for bad_shape in ((2, 16), (2, 96 + 1), (2, 4096)):
        with pytest.raises(ValueError):
            row_paged_geometry("q8_g32_fp16", bad_shape)


def test_quantize_matrix_k_alignment_32_for_width_160():
    gen = torch.Generator().manual_seed(7)
    w = torch.randn((4, 160), generator=gen, dtype=torch.bfloat16)
    q = quantize_matrix(w, "q8_g32_fp16", device="cpu", k_alignment=32)
    assert tuple(q.codes.shape) == (4, 5, 32)
    assert tuple(q.scales.shape) == (4, 5)
    payload = encode_q8_paged(q.codes, q.scales, (4, 160))
    recon = dequantize_q8_paged(payload, (4, 160))
    rel_rmse = (recon - w.float()).pow(2).mean().sqrt() / w.float().pow(2).mean().sqrt()
    assert rel_rmse.item() < 0.01
