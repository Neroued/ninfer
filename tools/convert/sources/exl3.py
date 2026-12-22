"""Lossless import of K-major EXL3 mul1 expert banks from safetensors."""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import prod

from .logical import LogicalSource
from .safetensors import SafetensorsSource

MUL1 = 0x83DCD12D
# name -> (safetensors dtype, published metadata dtype, bytes per word)
_PLANES = {
    "trellis": ("I16", "torch.int16", 2),
    "suh": ("F16", "torch.float16", 2),
    "svh": ("F16", "torch.float16", 2),
    "mul1": ("I32", "torch.int32", 4),
}


def _check_keys(label, actual, expected):
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise ValueError(
            f"{label}: {len(missing)} missing {missing[:3]}, {len(extra)} unexpected {extra[:3]}"
        )


def _shapes(n, k, bits):
    return {"trellis": (k // 16, n // 16, 16 * bits), "suh": (k,), "svh": (n,), "mul1": ()}


def _encoded_only(begin, end):
    raise ValueError("EXL3 import requires lossless tile access")


@dataclass(frozen=True)
class Exl3Bank:
    store: SafetensorsSource
    pattern: str
    shape: tuple[int, int, int]
    bits: int

    @property
    def source(self):
        return LogicalSource(
            self.shape,
            f"{self.store.path}:{self.pattern}",
            _encoded_only,
            encoded_format=f"exl3_mul1_b{self.bits}",
        )

    def validate_headers(self):
        experts, n, k = self.shape
        shapes = _shapes(n, k, self.bits)
        for expert in range(experts):
            prefix = self.pattern.format(expert)
            for plane, (dtype, _, size) in _PLANES.items():
                name = f"{prefix}.{plane}"
                info = self.store.describe(name)
                shape = shapes[plane]
                if (info.shape, info.dtype, info.bytes) != (shape, dtype, prod(shape) * size):
                    raise ValueError(
                        f"{name}: expected {dtype} {shape}, got {info.dtype} {info.shape}"
                    )
            if (self.store.read_flat(prefix + ".mul1").item() & 0xFFFFFFFF) != MUL1:
                raise ValueError(f"{prefix}: invalid mul1 multiplier")

    def import_exl3(self, request):
        """Stream one expert at a time. Only the two tile axes change order."""
        experts, n, k = self.shape
        if request.target.shape != self.shape or request.target.format != self.source.encoding():
            raise ValueError("EXL3 target differs from source bank")
        n_major = request.target.layout == "exl3_tile_nmajor_v1"

        def read(begin, end):
            prefix = self.pattern.format(begin)
            trellis = self.store.read_flat(prefix + ".trellis").reshape(
                k // 16, n // 16, 16 * self.bits
            )
            if n_major:
                trellis = trellis.transpose(0, 1).contiguous()
            return (
                trellis,
                self.store.read_flat(prefix + ".suh"),
                self.store.read_flat(prefix + ".svh"),
            )

        def produce(output):
            for matrix, _, planes in request.read_chunks(read, experts, 1):
                output.write_exl3(matrix, *planes)

        return request.job(produce=produce)


def expert_banks(store, base_config, patterns):
    """Check index and quantization metadata without opening any tensor shards.

    patterns maps logical bank names to (source prefix with {}, [E,N,K]).
    The published tensor_storage omits all MTP layers. Their four planes still
    have to exist for every expert, with the advertised mtp_bits width.
    """
    q = json.loads((store.root / "quantization_config.json").read_text())
    if any(
        store.config.get(key) != base_config[key]
        for key in ("architectures", "text_config", "vision_config", "image_token_id")
    ):
        raise ValueError("EXL3 architecture or dimensions differ from base")
    if q.get("version") != store.config["quantization_config"].get("version"):
        raise ValueError("EXL3 quantization metadata versions disagree")
    for config in (q, store.config["quantization_config"]):
        if (
            config.get("quant_method") != "exl3"
            or config.get("codebook") != "mul1"
            or type(config.get("mtp_bits")) is not int
            or config["mtp_bits"] != 4
            or config.get("original_quantization_config") != base_config["quantization_config"]
        ):
            raise ValueError("expected matching EXL3 mul1 metadata with mtp_bits=4")
    storage = q["tensor_storage"]
    remaining = {key for key in storage if ".ffn.experts." in key}
    has_mtp_storage = any(key.startswith("mtp.") for key in remaining)
    expected = set()
    banks = {}
    for name, (pattern, shape) in patterns.items():
        experts, n, k = shape
        if n % 128 or k % 128:
            raise ValueError(f"{name}: EXL3 requires N,K divisible by 128")
        mtp = pattern.startswith("mtp.")
        bits = q["mtp_bits"] if mtp else None
        for i in range(experts):
            prefix = pattern.format(i)
            expected.update(f"{prefix}.{suffix}" for suffix in _PLANES)
            if mtp and not has_mtp_storage:
                continue
            if prefix not in storage:
                raise ValueError(f"{prefix}: missing EXL3 tensor_storage")
            remaining.remove(prefix)
            record = storage[prefix]
            width = record.get("bits_per_weight")
            if type(width) is not int or width not in (2, 3, 4) or bits not in (None, width):
                raise ValueError(f"{prefix}: fractional, unsupported or ragged EXL3 width {width}")
            bits = width
            if record.get("quant_format") != "exl3" or record.get("mul1_multiplier") != MUL1:
                raise ValueError(f"{prefix}: expected EXL3 mul1")
            planes = record["stored_tensors"]
            shapes = _shapes(n, k, bits)
            _check_keys(prefix, planes.keys(), {f"{prefix}.{p}" for p in shapes})
            for plane, dims in shapes.items():
                key = f"{prefix}.{plane}"
                _, dtype, size = _PLANES[plane]
                data = planes[key]
                if (tuple(data["shape"]), data["dtype"], data["n_bytes"]) != (
                    dims,
                    dtype,
                    prod(dims) * size,
                ):
                    raise ValueError(f"{key}: invalid EXL3 storage description")
        banks[name] = Exl3Bank(store, pattern, shape, bits)
    _check_keys("EXL3 tensor_storage", remaining, set())
    _check_keys("EXL3 index", {key for key in store.weight_map if ".ffn.experts." in key}, expected)
    return banks, len(expected)
