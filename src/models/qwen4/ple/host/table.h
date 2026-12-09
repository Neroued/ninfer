#pragma once

#include "models/qwen4/ple/parameters.h"
#include "core/nf4.h"

#include <cstdlib>
#include <memory>
#ifdef _WIN32
#include <malloc.h> // _aligned_free
#endif

namespace ninfer::models::qwen4::ple::host {

// Owns compact NF4 rows in ordinary RAM. Construction borrows the Reader for sequential
// loading. Concurrent lookup only reads the table and writes the caller's destination.
struct RowRequest {
    std::uint32_t destination, row;
};

class Table {
public:
    Table(const artifact::Reader&, const LookupParameters&);
    Table(Table&&) noexcept            = default;
    Table& operator=(Table&&) noexcept = default;
    Table(const Table&)                = delete;
    Table& operator=(const Table&)     = delete;

    [[nodiscard]] RowGeometry row_geometry() const noexcept { return row_; }

    [[nodiscard]] const HashControls& hash() const noexcept { return hash_; }

    [[nodiscard]] std::size_t memory_bytes() const noexcept { return bytes_; }

    [[nodiscard]] std::uint64_t read_bytes() const noexcept { return read_bytes_; }

    [[nodiscard]] static std::size_t memory_bytes(const LookupParameters&);
    void decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const;

private:
    friend class RowDecoder;

    struct Shard {
        struct Free {
            void operator()(std::byte* ptr) const noexcept {
#ifdef _WIN32
                // Pairs with _aligned_malloc in table.cpp; std::free invalid on Win32.
                ::_aligned_free(ptr);
#else
                std::free(ptr);
#endif
            }
        };

        std::unique_ptr<std::byte, Free> rows;
        std::uint64_t end;
    };

    struct Row {
        std::size_t shard_index;
        const std::byte* encoded;
    };

    [[nodiscard]] Row locate(std::uint32_t global_row) const;
    void decode_rows(std::span<const RowRequest>, std::span<std::uint16_t> output) const;

    RowGeometry row_;
    HashControls hash_;
    std::vector<Shard> shards_;
    std::vector<Nf4Bf16Lut> luts_;
    std::uint64_t rows_, uniform_shard_rows_, read_bytes_ = 0;
    std::size_t bytes_;
};

} // namespace ninfer::models::qwen4::ple::host
