#include "common/ngram/backing.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::models::common::ngram {

RowTable::RowTable(const NgramHasher& h, std::uint32_t begin, std::uint32_t count)
    : hasher_(h), begin_(begin), count_(count ? count : h.columns()),
      element_bytes_(h.row_bytes()) {
    if (!h.layer_count() || h.layer_count() != h.table_rows().size() ||
        std::ranges::find(h.table_rows(), 0U) != h.table_rows().end() || !h.columns() ||
        !h.row_bytes() || h.row_bytes() > INT32_MAX || h.columns() > INT32_MAX ||
        begin >= h.columns() || count_ > h.columns() - begin)
        throw std::invalid_argument("invalid ngram geometry or column shard");
}

RowTable::RowTable(const NgramHasher& h, std::vector<DeviceShard> shards) : RowTable(h) {
    shards_        = std::move(shards);
    element_bytes_ = sizeof(std::int32_t);
}

bool RowTable::prepare_layer(const LookupBatch& batch, std::size_t layer, std::span<std::byte> dst,
                             std::stop_token stop) {
    const auto columns = hasher_.columns();
    if (layer >= hasher_.layer_count() || !batch.tokens ||
        batch.rows.size() != batch.tokens * columns * hasher_.layer_count() ||
        (!batch.active_mask.empty() && batch.active_mask.size() != batch.tokens) ||
        dst.size() != staging_bytes(batch.tokens))
        throw std::invalid_argument("invalid ngram batch or destination extent");
    if (stop.stop_requested()) return false;
    const auto rows = hasher_.table_rows()[layer];
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        if (!batch.active_mask.empty() && !batch.active_mask[t]) continue;
        const auto base = (layer * batch.tokens + t) * columns + begin_;
        for (auto i = base; i < base + count_; ++i)
            if (batch.rows[i] < -1 || batch.rows[i] >= rows)
                throw std::out_of_range("ngram row outside layer table");
    }
    return prepare(batch, layer, dst, stop);
}

namespace detail {
Backing::Backing(const NgramHasher& h, std::span<const TableExtents> tables,
                 const DiskOptions* disk) {
    if (tables.size() != h.layer_count()) throw std::invalid_argument("ngram layer count mismatch");
    std::unordered_map<std::filesystem::path, std::uint32_t> opened;
    for (const auto& table : tables) {
        if (table.rows != h.table_rows()[layers.size()])
            throw std::invalid_argument("ngram extent row count mismatch");
        auto& layer          = layers.emplace_back();
        std::uint64_t cursor = 0;
        for (const auto& s : table.segments) {
            auto [it, inserted] = opened.emplace(s.path, files.size());
            if (inserted) files.emplace_back(s.path, disk ? disk->mode : io::ReadMode::Buffered);
            layer.push_back({it->second, s.offset, s.bytes, cursor});
            cursor += s.bytes;
        }
    }
    validate(h, disk != nullptr);
}

Backing::Backing(const NgramHasher& h, const artifact::Reader& reader,
                 std::span<const std::string_view> objects, const DiskOptions* disk) {
    if (objects.size() != h.layer_count())
        throw std::invalid_argument("ngram object count mismatch");
    std::unordered_map<std::size_t, std::uint32_t> opened;
    for (const auto name : objects) {
        const auto& directory = reader.directory();
        const auto handle     = [&] {
            if (auto it = directory.object_index.find(name); it != directory.object_index.end())
                return it->second;
            if (auto it = directory.bindings.find(name); it != directory.bindings.end()) {
                const auto& binding = it->second;
                if (!binding.whole_object || binding.parts.size() != 1)
                    throw std::invalid_argument("ngram binding must cover a whole object");
                return binding.parts.front().object;
            }
            return reader.find(name);
        }();
        const auto& obj = directory.tensor(handle);
        const auto& g   = reader.geometry(handle);
        if (g.shape.size() != 2 || g.shape[0] != h.table_rows()[layers.size()] ||
            (disk ? g.rows_per_page == 0 || g.row_bytes != h.row_bytes()
                  : g.layout != QuantLayout::RowInterleavedMxfp8 &&
                        g.layout != QuantLayout::Contiguous))
            throw std::invalid_argument("ngram artifact does not match row layout");
        auto& layer = layers.emplace_back();
        for (const auto& s : reader.segments(obj.offset, obj.bytes)) {
            auto [it, inserted] = opened.emplace(s.file_index, files.size());
            if (inserted)
                files.push_back(
                    reader.open_file(s.file_index, disk ? disk->mode : io::ReadMode::Buffered));
            layer.push_back({it->second, s.file_offset, s.bytes, s.destination_offset});
        }
    }
    validate(h, disk != nullptr);
}

void Backing::validate(const NgramHasher& h, bool paged) const {
    if (paged && h.row_bytes() > kPageBytes)
        throw std::invalid_argument("ngram row exceeds a disk page");
    for (std::size_t i = 0; i < layers.size(); ++i) {
        std::uint64_t cursor = 0;
        for (const auto& s : layers[i]) {
            const auto& file = files[s.file];
            if (!s.bytes || s.logical_begin != cursor || s.offset > file.bytes() ||
                s.bytes > file.bytes() - s.offset ||
                (paged && (s.offset % kPageBytes || s.bytes % kPageBytes ||
                           file.view().memory_alignment > kPageBytes ||
                           file.view().offset_alignment > kPageBytes)))
                throw std::invalid_argument("invalid ngram file segment or page alignment");
            cursor += s.bytes;
        }
        const std::uint64_t rows = h.table_rows()[i];
        const auto per_page      = kPageBytes / h.row_bytes();
        const auto expected =
            paged ? ((rows + per_page - 1) / per_page) * kPageBytes : rows * h.row_bytes();
        if (cursor != expected) throw std::invalid_argument("ngram table byte size mismatch");
    }
}
} // namespace detail
} // namespace ninfer::models::common::ngram
