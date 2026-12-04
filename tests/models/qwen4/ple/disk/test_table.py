"""PLE shard/page addressing and NF4 reconstruction using a small synthetic artifact."""

from pathlib import Path
import bisect
import json
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
from nf4_reference import fp32, table as exact_table
from tools.artifact.reader import Artifact
from tools.artifact.schema import ResourceSpec, TensorSpec
from tools.artifact.writer import ArtifactWriter


def check(executable, path):
    with Artifact(path) as artifact:
        binding = artifact.directory.bindings["text/layers/1/ple/table"]
        parts = binding["parts"]
        objects = [artifact.by_id[p["object"]] for p in parts]
        width = objects[0].shape[1]
        row_bytes = width * 9 // 16
        per_page = 4096 // row_bytes
        ends = []
        rows = 0
        ids = []
        for obj in objects:
            ids += [
                rows + r
                for r in sorted({0, 1, per_page - 1, per_page, obj.shape[0] - 1})
                if r < obj.shape[0]
            ]
            rows += obj.shape[0]
            ends.append(rows)
        result = subprocess.run(
            [executable, str(path)],
            input=struct.pack(f"<{len(ids)}I", *ids),
            check=True,
            stdout=subprocess.PIPE,
        )
        data = result.stdout
        assert struct.unpack_from("<Q", data)[0] == rows
        controls_id = artifact.directory.components["text"]["resources"][
            "ple_hash_controls"
        ]
        assert data[8:288] == artifact.read_object(controls_id)
        assert struct.unpack_from("<I", data, 288)[0] == len(objects)
        offset = 292
        tables = []
        for obj in objects:
            pages = (obj.shape[0] + per_page - 1) // per_page
            (word,) = struct.unpack(
                "<I", artifact.read_range(obj.offset + pages * 4096, 4)
            )
            expected = exact_table(fp32(word))
            actual = struct.unpack_from("<2048H", data, offset)
            assert list(actual) == expected, obj.id
            tables.append(expected)
            offset += 4096
        for gid in ids:
            shard = bisect.bisect_right(ends, gid)
            local = gid - (ends[shard - 1] if shard else 0)
            obj = objects[shard]
            encoded = artifact.read_range(
                obj.offset + local // per_page * 4096 + local % per_page * row_bytes, row_bytes
            )
            expected = [
                tables[shard][
                    encoded[width // 2 + k // 16] * 16
                    + ((encoded[k // 2] >> (4 * (k % 2))) & 15)
                ]
                for k in range(width)
            ]
            assert list(struct.unpack_from(f"<{width}H", data, offset)) == expected, gid
            offset += 2 * width
        assert len(data) == offset
    print(
        f"PLE width {width}: {len(objects)} LUTs and {len(ids)} Host/Disk rows match exact reference"
    )


def fixture(
    path, divisor=2.0, invalid_controls=False, hash_controls=None, width=160, bad_scale=False
):
    row_bytes = width * 9 // 16
    per_page = 4096 // row_bytes
    sizes = (per_page + 1, 2)
    specs = [ResourceSpec("controls", 280)] + [
        TensorSpec(f"shard-{i}", (n, width), "nf4_g16_e4m3fn", "row_paged_g16_4k_v1")
        for i, n in enumerate(sizes)
    ]
    controls = (
        list(hash_controls)
        if hash_controls is not None
        else [0x123456789123456, -77, 1234567890123456] + [1] * 16 + list(range(16))
    )
    if invalid_controls:
        controls[3] = 0
    with ArtifactWriter(
        path,
        specs,
        components={
            "text": {"config": {}, "resources": {"ple_hash_controls": "controls"}}
        },
        bindings={
            "text/layers/1/ple/table": {
                "parts": [
                    {"object": f"shard-{i}", "range": [0, n * width]}
                    for i, n in enumerate(sizes)
                ]
            }
        },
        max_file_bytes=12288,
    ) as writer:
        writer.write_object("controls", struct.pack("<35q", *controls))
        for i, n in enumerate(sizes):
            raw = bytearray(b"\xff" * (((n + per_page - 1) // per_page) * 4096))
            for r in range(n):
                begin = r // per_page * 4096 + r % per_page * row_bytes
                raw[begin : begin + width // 2] = bytes(
                    (j * 53 + r * 19 + i) % 256 for j in range(width // 2)
                )
                raw[begin + width // 2 : begin + row_bytes] = bytes(
                    (j * 17 + r + i) % 127 for j in range(width // 16)
                )
            if bad_scale and i == 0:
                raw[width // 2] = 127
            raw.extend(struct.pack("<f", divisor if i == 0 else 3.25))
            writer.write_object(f"shard-{i}", raw)


def resegment(source, destination):
    # Split one row across three physical files, independently of the producer's
    # usual 4 KiB volume boundaries. The logical payload and represented values stay intact.
    with Artifact(source) as artifact:
        payload = artifact.read_range(0, artifact.payload_bytes)
        shard = artifact.by_id["shard-0"]
        row_bytes = shard.shape[1] * 9 // 16
        boundary = shard.offset + (4096 // row_bytes - 1) * row_bytes + 37
        identity = artifact.artifact_id
    with source.open("rb") as f:
        header = f.read(32)
        root = json.loads(f.read(struct.unpack_from("<Q", header, 8)[0]))
    sizes = (boundary, 29, len(payload) - boundary - 29)
    root["files"] = [
        {"path": None if i == 0 else f"{destination.name}.part-{i}", "payload_bytes": n}
        for i, n in enumerate(sizes)
    ]
    directory = json.dumps(root).encode()
    prefix = ((32 + len(directory) + 4095) // 4096) * 4096
    offset = 0
    for i, n in enumerate(sizes):
        path = destination if i == 0 else destination.parent / root["files"][i]["path"]
        with path.open("wb") as f:
            if i == 0:
                f.write(
                    struct.pack("<8sQ16s", b"NINFER\x00\x03", len(directory), identity)
                )
                f.write(directory)
                f.write(bytes(prefix - 32 - len(directory)))
            else:
                f.write(struct.pack("<8sQ16s", b"NINPRT\x00\x03", i, identity))
                f.write(bytes(4096 - 32))
            f.write(payload[offset : offset + n])
        offset += n


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: test_table.py <test executable>")
    executable = sys.argv[1]
    with tempfile.TemporaryDirectory(prefix="ninfer-ple-table-") as directory:
        for width in (128, 160):
            path = Path(directory) / f"fixture-{width}.ninfer"
            fixture(path, width=width)
            check(executable, path)
            split = Path(directory) / f"split-{width}.ninfer"
            resegment(path, split)
            check(executable, split)
        for name, options in (
            ("bad-divisor", {"divisor": 0}),
            ("bad-controls", {"invalid_controls": True}),
        ):
            path = Path(directory) / (name + ".ninfer")
            fixture(path, **options)
            result = subprocess.run(
                [executable, str(path)],
                input=b"",
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            assert result.returncode == 1, (name, result.returncode, result.stderr)
