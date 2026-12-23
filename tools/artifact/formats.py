"""Closed registry of persistent NInfer tensor numeric formats."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from types import MappingProxyType
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class DirectFormat:
    """One fixed-width word per logical tensor element."""

    name: str
    word_bytes: int


@dataclass(frozen=True, slots=True)
class QuantFormat:
    """Signed grouped codes with one finite signed binary16 multiplier per group."""

    name: str
    bits: int
    group_size: int
    qmin: int
    qmax: int


@dataclass(frozen=True, slots=True)
class Nvfp4Format:
    """E2M1 weights with one E4M3FN scale word per K-axis group."""

    name: str
    group_size: int
    scalar_operation: str = "divide"


@dataclass(frozen=True, slots=True)
class Mxfp8Format:
    """E4M3FN weights with a UE8M0 multiplier for each K32 group."""

    name: str
    group_size: int = 32


@dataclass(frozen=True, slots=True)
class Fp4G256Format:
    """Packed E2M1 weights with one FP32 multiplier per K256 group."""

    name: str
    group_size: int = 256
    scale_format: str = "fp32"


@dataclass(frozen=True, slots=True)
class Exl3Format:
    """Closed 16x16 mul1 trellis with independent input and output transforms."""

    name: str
    bits: int


@dataclass(frozen=True, slots=True)
class Fp8RowFormat:
    """E4M3FN weights with one BF16 multiplier per logical row."""

    name: str


@dataclass(frozen=True, slots=True)
class IntRowFormat:
    """Two's-complement codes with one signed FP32 multiplier per logical row."""

    name: str
    bits: int
    qmin: int
    qmax: int
    scale_format: str = "fp32"


@dataclass(frozen=True, slots=True)
class Fp8BlockFormat:
    """E4M3FN weights with one stored multiplier per rectangular block."""

    name: str
    block_rows: int = 128
    block_columns: int = 128
    scale_format: str = "bf16"

    @property
    def scale_bytes(self) -> int:
        return 2 if self.scale_format == "bf16" else 4


@dataclass(frozen=True, slots=True)
class Nf4Format:
    """Fixed NF4 codebook, K16 E4M3FN scales and an FP32 divisor."""

    name: str
    group_size: int = 16


NumericFormat: TypeAlias = (
    DirectFormat
    | QuantFormat
    | Nvfp4Format
    | Mxfp8Format
    | Fp4G256Format
    | Exl3Format
    | Fp8RowFormat
    | IntRowFormat
    | Fp8BlockFormat
    | Nf4Format
)


BF16 = DirectFormat("bf16", 2)
FP32 = DirectFormat("fp32", 4)
INT32 = DirectFormat("int32", 4)

Q4_G64_FP16 = QuantFormat("q4_g64_fp16", 4, 64, -8, 7)
Q5_G64_FP16 = QuantFormat("q5_g64_fp16", 5, 64, -16, 15)
Q6_G64_FP16 = QuantFormat("q6_g64_fp16", 6, 64, -32, 31)
Q8_G32_FP16 = QuantFormat("q8_g32_fp16", 8, 32, -128, 127)
NVFP4 = Nvfp4Format("nvfp4", 16)
NVFP4_MUL = Nvfp4Format("nvfp4_mul", 16, "multiply")
MXFP8 = Mxfp8Format("mxfp8")
EXL3_FORMATS = MappingProxyType({
    f"exl3_mul1_b{bits}": Exl3Format(f"exl3_mul1_b{bits}", bits) for bits in (2, 3, 4)
})
FP4_E2M1_G256_FP32 = Fp4G256Format("fp4_e2m1_g256_fp32")
FP8_E4M3FN_ROW_BF16 = Fp8RowFormat("fp8_e4m3fn_row_bf16")
INT8_ROW_FP32 = IntRowFormat("int8_row_fp32", 8, -128, 127)
INT4_ROW_FP32 = IntRowFormat("int4_row_fp32", 4, -8, 7)
FP8_E4M3FN_BLOCK128X128_BF16 = Fp8BlockFormat("fp8_e4m3fn_block128x128_bf16")
FP8_E4M3FN_BLOCK128X128_FP32 = Fp8BlockFormat(
    "fp8_e4m3fn_block128x128_fp32", scale_format="fp32"
)
NF4_G16_E4M3FN = Nf4Format("nf4_g16_e4m3fn")
NF4_CODEBOOK_WORDS = (
    0xBF800000,
    0xBF3239B1,
    0xBF066B30,
    0xBECA32A0,
    0xBE91A24D,
    0xBE3D353F,
    0xBDBA7871,
    0x00000000,
    0x3DA2FAFF,
    0x3E24CAE3,
    0x3E7C04DD,
    0x3EAD033A,
    0x3EE1A4B8,
    0x3F1007AB,
    0x3F3913B3,
    0x3F800000,
)
NF4_CODEBOOK = tuple(
    struct.unpack("<f", struct.pack("<I", w))[0] for w in NF4_CODEBOOK_WORDS
)


DIRECT_FORMATS = MappingProxyType({item.name: item for item in (BF16, FP32, INT32)})
QUANT_FORMATS = MappingProxyType(
    {item.name: item for item in (Q4_G64_FP16, Q5_G64_FP16, Q6_G64_FP16, Q8_G32_FP16)}
)
NVFP4_FORMATS = MappingProxyType({item.name: item for item in (NVFP4, NVFP4_MUL)})
MXFP8_FORMATS = MappingProxyType({MXFP8.name: MXFP8})
FP4_G256_FORMATS = MappingProxyType({FP4_E2M1_G256_FP32.name: FP4_E2M1_G256_FP32})
FP8_ROW_FORMATS = MappingProxyType({FP8_E4M3FN_ROW_BF16.name: FP8_E4M3FN_ROW_BF16})
INT_ROW_FORMATS = MappingProxyType(
    {item.name: item for item in (INT8_ROW_FP32, INT4_ROW_FP32)}
)
FP8_BLOCK_FORMATS = MappingProxyType(
    {
        item.name: item
        for item in (FP8_E4M3FN_BLOCK128X128_BF16, FP8_E4M3FN_BLOCK128X128_FP32)
    }
)
NF4_FORMATS = MappingProxyType({NF4_G16_E4M3FN.name: NF4_G16_E4M3FN})
NUMERIC_FORMATS = MappingProxyType(
    {
        **DIRECT_FORMATS,
        **QUANT_FORMATS,
        **NVFP4_FORMATS,
        **MXFP8_FORMATS,
        **FP4_G256_FORMATS,
        **EXL3_FORMATS,
        **FP8_ROW_FORMATS,
        **INT_ROW_FORMATS,
        **FP8_BLOCK_FORMATS,
        **NF4_FORMATS,
    }
)


_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def decode_e2m1_word(word: int) -> float:
    """Decode one exact four-bit E2M1 word, including signed zero."""

    if type(word) is not int or not 0 <= word <= 0xF:
        raise ValueError("E2M1 word must be an integer in [0, 15]")
    magnitude = _E2M1_MAGNITUDES[word & 0x7]
    return math.copysign(magnitude, -1.0 if word & 0x8 else 1.0)


def decode_e4m3fn_word(word: int) -> float:
    """Decode one exact eight-bit E4M3FN word."""

    if type(word) is not int or not 0 <= word <= 0xFF:
        raise ValueError("E4M3FN word must be an integer in [0, 255]")
    sign = -1.0 if word & 0x80 else 1.0
    exponent = (word >> 3) & 0xF
    fraction = word & 0x7
    if exponent == 0:
        if fraction == 0:
            return math.copysign(0.0, sign)
        return sign * fraction * (2.0**-9)
    if exponent == 0xF and fraction == 0x7:
        return math.copysign(math.nan, sign)
    return sign * (1.0 + fraction / 8.0) * (2.0 ** (exponent - 7))


def valid_nvfp4_scale_word(word: int) -> bool:
    """Return whether *word* is an admitted nonnegative finite E4M3FN scale."""

    return type(word) is int and 0 <= word <= 0xFF and word & 0x80 == 0 and word != 0x7F


def valid_fp8_weight_word(word: int) -> bool:
    """Return whether *word* is a finite E4M3FN weight code."""

    return type(word) is int and 0 <= word <= 0xFF and (word & 0x7F) != 0x7F


def valid_fp8_row_scale_word(word: int) -> bool:
    """Return whether *word* is a nonnegative finite BF16 multiplier."""

    if type(word) is not int or not 0 <= word <= 0xFFFF or word & 0x8000:
        return False
    value = struct.unpack("<f", struct.pack("<I", word << 16))[0]
    return math.isfinite(value)


def valid_signed_fp32_word(word: int) -> bool:
    """Accept all finite IEEE binary32 words, including both signs of zero."""

    return (
        type(word) is int
        and 0 <= word <= 0xFFFFFFFF
        and (word & 0x7F800000) != 0x7F800000
    )


def valid_positive_fp32_word(word: int) -> bool:
    """Return whether an IEEE binary32 word represents a finite positive value."""

    if type(word) is not int or not 0 <= word <= 0xFFFFFFFF:
        return False
    value = struct.unpack("<f", struct.pack("<I", word))[0]
    return math.isfinite(value) and value > 0.0


def get_format(name: str) -> NumericFormat:
    """Return the registered format named *name*."""

    try:
        return NUMERIC_FORMATS[name]
    except KeyError:
        raise ValueError(f"unknown numeric format: {name!r}") from None


__all__ = [
    "BF16",
    "FP32",
    "INT32",
    "Q4_G64_FP16",
    "Q5_G64_FP16",
    "Q6_G64_FP16",
    "Q8_G32_FP16",
    "NVFP4",
    "NVFP4_MUL",
    "MXFP8",
    "FP4_E2M1_G256_FP32",
    "EXL3_FORMATS",
    "Exl3Format",
    "FP8_E4M3FN_ROW_BF16",
    "INT8_ROW_FP32",
    "INT4_ROW_FP32",
    "FP8_E4M3FN_BLOCK128X128_BF16",
    "FP8_E4M3FN_BLOCK128X128_FP32",
    "NF4_G16_E4M3FN",
    "NF4_CODEBOOK_WORDS",
    "NF4_CODEBOOK",
    "NF4_FORMATS",
    "Nf4Format",
    "DIRECT_FORMATS",
    "QUANT_FORMATS",
    "NVFP4_FORMATS",
    "MXFP8_FORMATS",
    "FP4_G256_FORMATS",
    "FP8_ROW_FORMATS",
    "INT_ROW_FORMATS",
    "FP8_BLOCK_FORMATS",
    "NUMERIC_FORMATS",
    "DirectFormat",
    "QuantFormat",
    "Nvfp4Format",
    "Mxfp8Format",
    "Fp4G256Format",
    "Fp8RowFormat",
    "IntRowFormat",
    "Fp8BlockFormat",
    "NumericFormat",
    "get_format",
    "decode_e2m1_word",
    "decode_e4m3fn_word",
    "valid_fp8_row_scale_word",
    "valid_fp8_weight_word",
    "valid_nvfp4_scale_word",
    "valid_positive_fp32_word",
    "valid_signed_fp32_word",
]
