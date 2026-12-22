#pragma once

#include "common/engram/types.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/hash.h"

#include <memory>
#include <string_view>

namespace ninfer::models::common::engram {

// Map the canonical immutable, densely packed table extents on this node.
// Give co-located processes the same backing files (hard links are fine).
// Linux shares pages by inode and file offset. Each mapping keeps the backing
// alive independently of the loader, pathname and other processes' lifetimes.
class HostTable final : public RowTable {
public:
    explicit HostTable(std::span<const TableFile> tables, std::uint32_t workers = 1);
    explicit HostTable(std::span<const TableExtents> tables, std::uint32_t workers = 1);
    HostTable(const artifact::Reader& reader, std::span<const std::string_view> object_ids,
              std::uint32_t workers = 1);
    ~HostTable() override;

    [[nodiscard]] Hash128 resource_id(std::size_t table) const;
    [[nodiscard]] bool gather(const LookupBatch&, std::span<std::byte> output,
                              std::stop_token stop = {}) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer::models::common::engram
