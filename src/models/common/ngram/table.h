#pragma once

#include "common/ngram/hasher.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/read_queue.h"
#include "ninfer/core/tensor.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <stop_token>
#include <string_view>

namespace ninfer::models::common::ngram {

inline constexpr std::size_t kPageBytes = 4096;

struct FileExtent {
    std::filesystem::path path;
    std::uint64_t offset = 0;
    std::uint64_t bytes  = 0;
};

struct TableExtents {
    std::uint32_t rows;
    std::vector<FileExtent> segments;
};

struct DeviceShard {
    Tensor rows; // local U8 [row_bytes, local_rows]
    std::uint32_t first_row;
    std::uint32_t rank;
    std::uint32_t ranks;
};

// A single dispatcher prepares one layer at a time. Host and Disk produce the
// exact stored bytes. Device produces I32 local selectors for the device gather.
// The immutable hash policy and any Device shard backing outlive this table.
class RowTable {
public:
    virtual ~RowTable() = default;

    [[nodiscard]] const NgramHasher& hasher() const noexcept { return hasher_; }

    [[nodiscard]] std::uint32_t column_shard_begin() const noexcept { return begin_; }

    [[nodiscard]] std::uint32_t column_shard_count() const noexcept { return count_; }

    [[nodiscard]] std::size_t layer_bytes(std::size_t tokens) const noexcept {
        return tokens * count_ * hasher_.row_bytes();
    }

    [[nodiscard]] std::size_t staging_bytes(std::size_t tokens) const noexcept {
        return tokens * count_ * element_bytes_;
    }

    [[nodiscard]] const DeviceShard* device_shard(std::size_t layer) const noexcept {
        return shards_.empty() ? nullptr : &shards_[layer];
    }

    // All writes retire before return, including cancellation and exception paths.
    [[nodiscard]] bool prepare_layer(const LookupBatch&, std::size_t layer, std::span<std::byte>,
                                     std::stop_token = {});
protected:
    explicit RowTable(const NgramHasher&, std::uint32_t begin = 0, std::uint32_t count = 0);
    RowTable(const NgramHasher&, std::vector<DeviceShard>);
    virtual bool prepare(const LookupBatch&, std::size_t, std::span<std::byte>,
                         std::stop_token) = 0;
private:
    const NgramHasher& hasher_;
    std::uint32_t begin_, count_, element_bytes_;
    std::vector<DeviceShard> shards_;
};

class DeviceShardedTable final : public RowTable {
public:
    // One contiguous balanced row range per layer per rank. Non-local selectors
    // become -1. A U8 Sum across ranks reconstructs each byte from its sole owner.
    DeviceShardedTable(const NgramHasher&, std::span<const Tensor> local_tables,
                       std::uint32_t rank = 0, std::uint32_t ranks = 1);
private:
    bool prepare(const LookupBatch&, std::size_t, std::span<std::byte>, std::stop_token) override;
};

class HostMappedTable final : public RowTable {
public:
    HostMappedTable(const NgramHasher&, std::span<const TableExtents>, std::uint32_t workers = 2);
    HostMappedTable(const NgramHasher&, const artifact::Reader&,
                    std::span<const std::string_view> objects, std::uint32_t workers = 2);
    ~HostMappedTable() override;
private:
    bool prepare(const LookupBatch&, std::size_t, std::span<std::byte>, std::stop_token) override;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

struct DiskOptions {
    std::size_t cache_bytes          = 0; // External MemoryPlanner allocation, in whole pages.
    std::uint32_t io_depth           = 256;
    io::ReadQueueBackend backend     = io::ReadQueueBackend::IoUring;
    io::ReadMode mode                = io::ReadMode::Direct;
    std::uint32_t column_shard_begin = 0;
    std::uint32_t column_shard_count = 0; // Zero selects all columns.
    // Paired busy / idle notifications around actual reads. Must not throw.
    std::function<void(bool)> host_offload_busy{};
};

struct DiskStats {
    std::uint64_t logical_rows = 0, cache_hits = 0, cache_misses = 0, evictions = 0;
    std::uint64_t page_reads = 0, io_bytes = 0;
    std::size_t peak_outstanding = 0;
};

class DiskIoUringTable final : public RowTable {
public:
    DiskIoUringTable(const NgramHasher&, std::span<const TableExtents>, DiskOptions = {});
    DiskIoUringTable(const NgramHasher&, const artifact::Reader&,
                     std::span<const std::string_view> objects, DiskOptions = {});
    ~DiskIoUringTable() override;
    [[nodiscard]] DiskStats stats() const;
    [[nodiscard]] io::ReadMode read_mode(std::size_t layer) const;
private:
    bool prepare(const LookupBatch&, std::size_t, std::span<std::byte>, std::stop_token) override;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::common::ngram
