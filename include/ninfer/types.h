#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace ninfer {

using TokenId = std::int32_t;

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
};

[[nodiscard]] constexpr std::size_t dtype_size(DType type) noexcept {
    switch (type) {
    case DType::U8:
    case DType::I8:
    case DType::FP8_E4M3FN:
        return 1;
    case DType::BF16:
    case DType::FP16:
        return 2;
    case DType::FP32:
    case DType::I32:
    case DType::U32:
        return 4;
    case DType::I64:
    case DType::U64:
        return 8;
    }
    return 0;
}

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
};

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
    Ix30KMajorPack32           = 10,
};

enum class MatrixScaleOperation : std::uint8_t { None, Divide, Multiply };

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

enum class MemoryKind : std::uint8_t { Cpu, HostPinned, Device };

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

enum class StreamDomain : std::uint8_t { Compute, Transfer, Pipeline };

struct Locality {
    std::uint32_t node_id                  = 0;
    std::uint32_t domain_id                = 0;
    std::uint32_t clique_id                = 0;
    bool operator==(const Locality&) const = default;
};

} // namespace ninfer
