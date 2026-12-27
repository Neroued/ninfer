#pragma once

#include "common/ngram/table.h"

namespace ninfer::models::common::ngram::detail {

// Common load boundary for raw extents and Reader-backed objects. Each file is
// opened independently of the Reader and held until mmap or queue teardown.
struct Backing {
    struct Segment {
        std::uint32_t file;
        std::uint64_t offset;
        std::uint64_t bytes;
        std::uint64_t logical_begin;
    };

    std::vector<io::ReadOnlyFile> files;
    std::vector<std::vector<Segment>> layers;

    Backing(const NgramHasher&, std::span<const TableExtents>, const DiskOptions* = nullptr);
    Backing(const NgramHasher&, const artifact::Reader&, std::span<const std::string_view>,
            const DiskOptions* = nullptr);
private:
    void validate(const NgramHasher&, bool paged) const;
};

} // namespace ninfer::models::common::ngram::detail
