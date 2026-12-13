#pragma once

#include "qwen4/ple/hash.h"

#include <atomic>
#include <memory>

namespace ninfer::models::qwen4::ple {

struct DiskOptions {
    std::size_t cache_bytes              = kDefaultDiskCacheBytes;
    std::uint32_t io_depth               = kDefaultDiskIoDepth;
    std::atomic<bool>* host_offload_busy = nullptr;
};

// A single I/O thread owns decode and the persistent page cache. The reader may be
// destroyed after construction. The optional offload signal must outlive the table.
class DiskTable {
public:
    DiskTable(const artifact::Reader&, const LookupParameters&, DiskOptions = {});
    ~DiskTable();

    [[nodiscard]] const LookupParameters& parameters() const noexcept;
    void decode(TokenBatch, TokenId eos, std::span<std::uint16_t> output,
                const std::atomic<bool>& cancelled);
    // Counts admitted physical reads, including reads retired during cancellation.
    [[nodiscard]] std::uint64_t page_reads() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::qwen4::ple
