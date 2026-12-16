"""End-to-end synthetic tests for Qwen4 multi-precision n-gram table overrides (Q8 & BF16)."""

import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_family_loading import dense as make_dense
from test_packed_prefill import fixture as make_base
from tools.artifact.codecs.q8_paged import encode_q8_paged
from tools.artifact.framing import HEADER, MAGIC
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter

CONTROLS = struct.pack("<35q", 1, 3, 5, *([1] * 16), *range(16))


def write_override(
    path: Path,
    *,
    fmt: str,
    layout: str,
    rows: int = 16,
    width: int = 160,
    target_arch: str = "Qwen4MoeForCausalLM",
    target_type: str = "qwen4_moe_text",
    override_kind: str = "ngram_table",
    controls: bytes = CONTROLS,
    extra_binding: bool = False,
    bad_q8_scale: bool = False,
):
    cfg = {
        "architectures": ["NInferTableOverride"],
        "model_type": "ninfer_table_override",
        "override_kind": override_kind,
        "target_architecture": target_arch,
        "target_model_type": target_type,
        "ple_layer_ids": [0],
        "ple_embed_dim": 16 * width,
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "split_ngram_parts": 1,
        "ple_shard_shape": [rows, width],
    }
    specs = [
        ResourceSpec("resource/text/ple_hash_controls", len(controls)),
        TensorSpec("weight/000000", (rows, width), fmt, layout),
    ]
    bindings = {
        "text/layers/0/ple/table": {
            "parts": [{"object": "weight/000000", "range": [0, rows * width]}]
        }
    }
    if extra_binding:
        specs.append(TensorSpec("weight/000001", (16,), "bf16", "contiguous_le_v1"))
        bindings["text/extra"] = {"object": "weight/000001"}

    with ArtifactWriter(
        path,
        specs,
        components={
            "text": {
                "config": cfg,
                "resources": {"ple_hash_controls": "resource/text/ple_hash_controls"},
            }
        },
        bindings=bindings,
        metadata={"name": f"test-override-{fmt}"},
    ) as writer:
        writer.write_object("resource/text/ple_hash_controls", controls)
        if fmt == "q8_g32_fp16":
            groups = width // 32
            codes = (
                ((torch.arange(rows * width) * 31 + 7) % 255 - 127)
                .to(torch.int8)
                .reshape(rows, groups, 32)
            )
            scales = (
                ((torch.arange(rows * groups) % 19) - 9).to(torch.float16) * 0.0625
            ).reshape(rows, groups)
            payload = bytearray(encode_q8_paged(codes, scales, (rows, width)))
            if bad_q8_scale:
                payload[width : width + 2] = struct.pack("<H", 0x7C00)  # +Inf
            writer.write_object("weight/000000", payload)
        else:
            words = np.arange(rows * width, dtype=np.uint16)
            words = ((words * 131 + 17) & 0x7EFF) | ((words & 1) << 15)
            writer.write_object("weight/000000", words.tobytes())
        if extra_binding:
            writer.write_object("weight/000001", bytes(32))


def resegment_cross_row(source: Path, destination: Path):
    """Split a single-file BF16 override across two physical files mid-row."""
    with Artifact(source) as artifact:
        payload = artifact.read_range(0, artifact.payload_bytes)
        shard = artifact.by_id["weight/000000"]
        boundary = shard.offset + 320 + 73  # mid-row 1
        identity = artifact.artifact_id
    with source.open("rb") as f:
        header = f.read(32)
        root = json.loads(f.read(struct.unpack_from("<Q", header, 8)[0]))
    sizes = (boundary, len(payload) - boundary)
    root["files"] = [
        {"path": None, "payload_bytes": sizes[0]},
        {"path": f"{destination.name}.part-1", "payload_bytes": sizes[1]},
    ]
    directory = json.dumps(root).encode()
    pos = 0
    for i, size in enumerate(sizes):
        target = destination if i == 0 else destination.parent / f"{destination.name}.part-{i}"
        with target.open("wb") as out:
            if i == 0:
                out.write(HEADER.pack(MAGIC, len(directory), identity))
                out.write(directory)
                pad = (4096 - out.tell() % 4096) % 4096
                out.write(b"\x00" * pad)
            else:
                out.write(struct.pack("<8sQ16s", b"NINPRT\x00\x03", i, identity))
                out.write(b"\x00" * (4096 - 32))
            out.write(payload[pos : pos + size])
        pos += size


def run(executable: str, *args: str):
    res = subprocess.run([executable, *args], capture_output=True, text=True)
    if res.returncode == 77:
        raise SystemExit(77)
    if res.returncode != 0:
        raise AssertionError(
            f"command failed ({res.returncode}): {args}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}"
        )


def main():
    executable, mode = sys.argv[1:]
    with tempfile.TemporaryDirectory(prefix="ninfer-ngram-override-") as tmp:
        root = Path(tmp)
        base = root / "base.ninfer"
        make_base(base)
        q8 = root / "q8.ninfer"
        bf16 = root / "bf16.ninfer"
        write_override(q8, fmt="q8_g32_fp16", layout="row_paged_g32_4k_v1")
        write_override(bf16, fmt="bf16", layout="contiguous_le_v1")

        if mode == "--gpu":
            run(executable, "verify-q8-gpu", str(base), str(q8))
            run(executable, "verify-bf16-gpu", str(base), str(bf16))
            print("Qwen4 n-gram override GPU Device parity & budget checks passed")
            return

        # Host & Disk parity (including resegmented multi-file BF16)
        run(executable, "verify-q8", str(base), str(q8))
        run(executable, "verify-bf16", str(base), str(bf16))
        bf16_split = root / "bf16_split.ninfer"
        resegment_cross_row(bf16, bf16_split)
        run(executable, "verify-bf16", str(base), str(bf16_split))

        # Rejection checks
        run(executable, "reject-as-base", str(q8))
        bad_arch = root / "bad_arch.ninfer"
        write_override(
            bad_arch,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            target_arch="Qwen4ExpForCausalLM",
        )
        run(executable, "reject-override", str(base), str(bad_arch))

        bad_kind = root / "bad_kind.ninfer"
        write_override(
            bad_kind,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            override_kind="other_table",
        )
        run(executable, "reject-override", str(base), str(bad_kind))

        bad_ctrl = root / "bad_ctrl.ninfer"
        write_override(
            bad_ctrl,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            controls=struct.pack("<35q", 2, 3, 5, *([1] * 16), *range(16)),
        )
        run(executable, "reject-override", str(base), str(bad_ctrl))

        bad_rows = root / "bad_rows.ninfer"
        write_override(
            bad_rows, fmt="q8_g32_fp16", layout="row_paged_g32_4k_v1", rows=17
        )
        run(executable, "reject-override", str(base), str(bad_rows))

        bad_extra = root / "bad_extra.ninfer"
        write_override(
            bad_extra,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            extra_binding=True,
        )
        run(executable, "reject-override", str(base), str(bad_extra))

        bad_scale = root / "bad_scale.ninfer"
        write_override(
            bad_scale,
            fmt="q8_g32_fp16",
            layout="row_paged_g32_4k_v1",
            bad_q8_scale=True,
        )
        run(executable, "reject-q8-bad-scale", str(base), str(bad_scale))

        # Dense no-PLE Qwen4 must reject any override
        dense_base = root / "dense.ninfer"
        make_dense(dense_base)
        run(executable, "reject-override", str(dense_base), str(q8))
        print("Qwen4 n-gram override Host/Disk parity & validation checks passed")


if __name__ == "__main__":
    main()
