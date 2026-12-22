#pragma once

#include "ninfer/ops/residual/engram.h"

#include <cstdint>
#include <filesystem>
#include <span>
#include <stop_token>
#include <vector>

namespace ninfer::models::common::engram {

inline constexpr std::size_t kEngramRowBytes        = ops::kEngramMxfp8RowBytes;
inline constexpr std::size_t kEngramDiskPageBytes   = 4096;
inline constexpr std::size_t kEngramRowsPerDiskPage = kEngramDiskPageBytes / kEngramRowBytes;
inline constexpr std::size_t kHistory               = 3;
inline constexpr std::size_t kHeads                 = 8;
inline constexpr std::size_t kColumns               = kHistory * kHeads;
static_assert(kEngramRowsPerDiskPage == 15 && kEngramRowBytes == 264);

// One immutable extent per layer, in hash-plan order. Layers may share a file.
// Disk extents start on a 4 KiB boundary and include the entire final page.
struct TableFile {
    std::filesystem::path path;
    std::uint32_t rows;
    std::uint64_t offset = 0;
};

struct FileExtent {
    std::filesystem::path path;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

// Multi-file logical extent for one sharded Engram layer (e.g. across 32 GB v3 .part files).
struct TableExtents {
    std::uint32_t rows = 0;
    std::vector<FileExtent> segments;
};

// Layer-major so each layer is a contiguous U8 [264, 24, T] L1 operand.
// Inactive tokens retain their official all-pad hashes but gather as zero bytes.
struct LookupBatch {
    std::size_t tokens = 0;
    std::vector<std::int64_t> rows;        // [layer][token][column]
    std::vector<std::uint8_t> active_mask; // [T], empty = all active

    [[nodiscard]] std::size_t bytes() const noexcept { return rows.size() * kEngramRowBytes; }

    void validate(std::span<const std::uint32_t> table_rows, std::span<std::byte> output) const;
};

class RowTable {
public:
    virtual ~RowTable() = default;
    // One dispatcher per table. On cancellation false means discard the entire
    // output. All writes have retired on return, including exceptional exits.
    [[nodiscard]] virtual bool gather(const LookupBatch&, std::span<std::byte> output,
                                      std::stop_token stop = {}) = 0;
};

} // namespace ninfer::models::common::engram
