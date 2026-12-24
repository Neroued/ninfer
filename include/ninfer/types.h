#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer {

using TokenId = std::int32_t;

enum class ServingRole : std::uint8_t {
    Unified,
    PrefillOnly,
    DecodeOnly,
};

enum class DType : std::uint8_t {
    BF16       = 0,
    FP32       = 1,
    I32        = 2,
    U8         = 3,
    I64        = 4,
    I8         = 5,
    FP16       = 6,
    FP8_E4M3FN = 7,
    U32        = 8,
    U64        = 9,
    FP8_E5M2   = 10,
    UE8M0      = 11,
    FP4_E2M1   = 12,
    I4         = 13,
    U4         = 14,
    I16        = 15,
    U16        = 16,
    BOOL       = 17,
};

[[nodiscard]] constexpr std::size_t dtype_bits(DType type) noexcept {
    switch (type) {
    case DType::FP4_E2M1:
    case DType::I4:
    case DType::U4:
        return 4;
    case DType::U8:
    case DType::I8:
    case DType::BOOL:
    case DType::FP8_E4M3FN:
    case DType::FP8_E5M2:
    case DType::UE8M0:
        return 8;
    case DType::BF16:
    case DType::FP16:
    case DType::I16:
    case DType::U16:
        return 16;
    case DType::FP32:
    case DType::I32:
    case DType::U32:
        return 32;
    case DType::I64:
    case DType::U64:
        return 64;
    }
    return 0;
}

// Byte size for byte-addressable types (returns 0 for sub-byte 4-bit types; use dtype_bits()).
[[nodiscard]] constexpr std::size_t dtype_size(DType type) noexcept {
    const std::size_t bits = dtype_bits(type);
    return (bits >= 8 && (bits % 8) == 0) ? (bits / 8) : 0;
}

// On-disk v3 .ninfer quantization formats (synced across CUDA / Blackwell / Spark and external targets).
enum class QType : std::uint16_t {
    Q4_G64_FP16                  = 0,
    Q5_G64_FP16                  = 1,
    Q6_G64_FP16                  = 2,
    Q8_G32_FP16                  = 3,
    BF16                         = 4,
    FP32                         = 5,
    INT32                        = 6,
    NVFP4                        = 7,
    FP8_E4M3FN_ROW_BF16          = 8,
    NF4_G16_E4M3FN               = 9,
    FP8_E4M3FN_BLOCK128X128_BF16 = 10,
    FP8_E4M3FN_BLOCK64X64_BF16   = 11,
    NVFP4_MUL                    = 12,
    MXFP8                        = 13,
    FP8_E4M3FN_BLOCK128X128_FP32 = 14,
    FP4_E2M1_G256_FP32           = 15,
    INT8_ROW_FP32                = 17,
    INT4_ROW_FP32                = 18,
    EXL3_MUL1_B2                 = 21,
    EXL3_MUL1_B3                 = 22,
    EXL3_MUL1_B4                 = 23,
};

// On-disk v3 .ninfer tensor layout descriptors (pure runtime kernel repacks stay private in L1).
enum class QuantLayout : std::uint16_t {
    RowSplit                   = 0,
    Contiguous                 = 1,
    BlockScaleK16M128x4        = 2,
    RowScale                   = 3,
    RowPagedG16_4K             = 4,
    BatchedBlockScaleK16M128x4 = 5,
    BlockScaleM128K128         = 6,
    BlockScaleM64K64           = 7,
    Csf32                      = 8,
    RowGroupScale              = 9,
    RowPagedG32_4K             = 11,
    Exl3TileNMajor             = 12,
    Exl3TileKMajor             = 13,
    RowInterleavedMxfp8        = 14,
};

enum class MatrixScaleOperation : std::uint8_t { None, Divide, Multiply };

// Semantic consumer role of a materialized weight tensor.
// Targets use this role during device-weight planning to decide whether a tensor
// may be transformed into a target-private matrix/bank layout or must stay raw.
enum class WeightUsage : std::uint8_t {
    DirectTensor = 0,
    LookupTable  = 1,
    LinearMatrix = 2,
    ExpertBank   = 3,
};

[[nodiscard]] constexpr MatrixScaleOperation matrix_scale_operation(QType format) noexcept {
    switch (format) {
    case QType::NVFP4:
    case QType::NF4_G16_E4M3FN:
        return MatrixScaleOperation::Divide;
    case QType::NVFP4_MUL:
        return MatrixScaleOperation::Multiply;
    default:
        return MatrixScaleOperation::None;
    }
}

enum class MemoryKind : std::uint8_t { Cpu, HostPinned, Device, Unified, Fabric };

[[nodiscard]] constexpr bool is_device_memory(MemoryKind kind) noexcept {
    return kind == MemoryKind::Device || kind == MemoryKind::Unified || kind == MemoryKind::Fabric;
}

[[nodiscard]] constexpr bool is_host_accessible(MemoryKind kind) noexcept {
    return kind == MemoryKind::Cpu || kind == MemoryKind::HostPinned || kind == MemoryKind::Unified;
}

struct ConstMemorySpan {
    const std::byte* data  = nullptr;
    std::size_t bytes      = 0;
    MemoryKind kind        = MemoryKind::Cpu;
    std::int32_t device_id = -1;

    [[nodiscard]] constexpr bool empty() const noexcept { return bytes == 0; }

    [[nodiscard]] constexpr ConstMemorySpan subspan(std::size_t offset, std::size_t count) const {
        if (offset > bytes || count > bytes - offset)
            throw std::out_of_range("memory subspan exceeds the range");
        return {offset ? data + offset : data, count, kind, device_id};
    }
};

struct MemorySpan {
    std::byte* data        = nullptr;
    std::size_t bytes      = 0;
    MemoryKind kind        = MemoryKind::Cpu;
    std::int32_t device_id = -1;

    [[nodiscard]] constexpr bool empty() const noexcept { return bytes == 0; }

    [[nodiscard]] constexpr operator ConstMemorySpan() const noexcept {
        return {data, bytes, kind, device_id};
    }

    [[nodiscard]] constexpr MemorySpan subspan(std::size_t offset, std::size_t count) const {
        if (offset > bytes || count > bytes - offset)
            throw std::out_of_range("memory subspan exceeds the range");
        return {offset ? data + offset : data, count, kind, device_id};
    }
};

struct MappedHostView {
    ConstMemorySpan host;
    void* device_address   = nullptr;
    std::int32_t device_id = -1;

    [[nodiscard]] MappedHostView subspan(std::size_t offset, std::size_t count) const {
        const auto slice = host.subspan(offset, count);
        void* mapped =
            device_address ? static_cast<std::byte*>(device_address) + offset : nullptr;
        return {slice, mapped, device_id};
    }
};

inline void validate_memory_span(ConstMemorySpan span) {
    if (span.bytes > 0 && span.data == nullptr)
        throw std::invalid_argument("non-empty memory span requires non-null data");
    if (is_device_memory(span.kind) && span.device_id < 0)
        throw std::invalid_argument("device memory span requires non-negative device_id");
    if (span.kind == MemoryKind::Cpu && span.device_id != -1)
        throw std::invalid_argument("CPU memory span must not carry a device_id");
}

enum class StreamDomain : std::uint8_t { Compute, Transfer, Pipeline, Comm };

struct Locality {
    std::uint32_t node_id                  = 0;
    std::uint32_t domain_id                = 0;
    std::uint32_t clique_id                = 0;
    std::uint32_t numa_node                = 0;
    bool operator==(const Locality&) const = default;
};

} // namespace ninfer
