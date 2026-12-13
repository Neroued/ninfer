#pragma once

#include "ninfer/core/nf4.h"
#include "ninfer/core/task_pool.h"
#include "qwen4/ple/hash.h"

#include <atomic>
#include <chrono>
#include <exception>
#include <memory>
#include <string_view>

namespace ninfer::models::qwen4::ple {

class HostTable {
public:
    // All ranks on one node use the same deployment-unique key when sharing.
    // The reader is only used during construction.
    HostTable(const artifact::Reader&, const LookupParameters&, PleNodeSharingInfo = {},
              std::string_view shared_table_key = {},
              std::chrono::milliseconds timeout = std::chrono::minutes(5));
    ~HostTable();

    [[nodiscard]] const LookupParameters& parameters() const noexcept;
    void decode_row(std::uint32_t global_row, std::span<std::uint16_t> out_bf16) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// One dispatching thread plus a persistent team for larger batches. The table is borrowed.
class RowDecoder {
public:
    RowDecoder(const HostTable&, TokenId eos, std::uint32_t workers);
    void decode(TokenBatch, std::span<std::uint16_t> output, const std::atomic<bool>& cancelled);

private:
    const HostTable& table_;
    TokenHasher hasher_;
    std::unique_ptr<TaskPool> team_;
    std::vector<std::exception_ptr> errors_;
};

namespace detail {

// Relative ranges in one artifact tensor. RowSplit has a second, non-adjacent range.
// The other formats use just the first range, including any in-row scales.
struct EncodedRow {
    std::size_t shard;
    std::size_t offset, bytes;
    std::size_t scale_offset = 0, scale_bytes = 0;
};

[[nodiscard]] EncodedRow locate_row(const LookupParameters&, std::uint32_t global_row);
void decode_row(QType, std::span<const std::byte> encoded, const std::byte* split_scales,
                const Nf4Bf16Lut* lut, std::span<std::uint16_t> output);

} // namespace detail
} // namespace ninfer::models::qwen4::ple
