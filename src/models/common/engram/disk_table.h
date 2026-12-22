#pragma once

#include "common/engram/types.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/read_queue.h"

#include <memory>
#include <string_view>

namespace ninfer::models::common::engram {

struct DiskOptions {
    std::size_t cache_bytes      = std::size_t{512} << 20;
    std::uint32_t io_depth       = 256;
    io::ReadQueueBackend backend = io::ReadQueueBackend::IoUring;
    // Strict direct I/O by default. Buffered is also useful for CPU fixtures.
    io::ReadMode mode            = io::ReadMode::Direct;
    bool allow_buffered_fallback = false;
};

struct DiskStats {
    // Logical rows exclude masked tokens. Cache probes are per unique page
    // within a batch. Physical counts include reads retired during cancellation.
    std::uint64_t logical_rows = 0, cache_hits = 0, cache_misses = 0, evictions = 0;
    std::uint64_t page_reads = 0, io_bytes = 0;
    std::size_t peak_outstanding = 0;

    [[nodiscard]] double dedup_ratio() const noexcept {
        return logical_rows ? 1.0 - static_cast<double>(cache_hits + cache_misses) /
                                        static_cast<double>(logical_rows)
                            : 0.0;
    }
};

// A single dispatcher owns the ring, page index and CLOCK cache. Use Pipeline
// for asynchronous lookahead. Stats can also be sampled by the program thread.
class DiskTable final : public RowTable {
public:
    explicit DiskTable(std::span<const TableFile> tables, DiskOptions options = {});
    explicit DiskTable(std::span<const TableExtents> tables, DiskOptions options = {});
    DiskTable(const artifact::Reader& reader, std::span<const std::string_view> object_ids,
              DiskOptions options = {});
    ~DiskTable() override;

    [[nodiscard]] bool gather(const LookupBatch&, std::span<std::byte> output,
                              std::stop_token stop = {}) override;
    [[nodiscard]] DiskStats stats() const;
    [[nodiscard]] io::ReadMode read_mode(std::size_t table) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::common::engram
