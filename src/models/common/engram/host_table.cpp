#include "common/engram/host_table.h"

#include "ninfer/core/file.h"
#include "ninfer/core/task_pool.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ninfer::models::common::engram {
namespace {

struct Unmap {
    std::size_t bytes;

    void operator()(std::byte* p) const noexcept { ::munmap(p, bytes); }
};

struct MappedSegment {
    std::unique_ptr<std::byte, Unmap> region;
    const std::byte* base       = nullptr;
    std::uint64_t logical_begin = 0;
    std::uint64_t bytes         = 0;
};

struct LayerMapping {
    std::vector<MappedSegment> segments;
    Hash128 id{};
};

MappedSegment map_fd_extent(int fd, std::uint64_t file_bytes, std::uint64_t offset,
                            std::uint64_t bytes, std::uint64_t logical_begin, Hasher128& identity) {
    if (!bytes || offset > file_bytes || bytes > file_bytes - offset)
        throw std::invalid_argument("invalid Engram host extent");

    struct stat status {};
    if (::fstat(fd, &status) < 0)
        throw std::system_error(errno, std::generic_category(), "stat Engram backing");
    identity.update_value(status.st_dev);
    identity.update_value(status.st_ino);
    identity.update_value(offset);
    identity.update_value(bytes);

    const auto prefix = offset % static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto length = static_cast<std::size_t>(bytes + prefix);
    auto* addr        = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, fd,
                               static_cast<off_t>(offset - prefix));
    if (addr == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "map shared Engram table");
    std::unique_ptr<std::byte, Unmap> region(static_cast<std::byte*>(addr), Unmap{length});
    // Fault the shared pages in at load time. Unlike MAP_POPULATE, this
    // reports read failures. Stop speculative readahead for random gathers.
    while (::madvise(addr, length, MADV_POPULATE_READ) != 0)
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "populate Engram table");
    (void)::madvise(addr, length, MADV_RANDOM);
    return {std::move(region), static_cast<const std::byte*>(addr) + prefix, logical_begin, bytes};
}

LayerMapping map_extents(const TableExtents& table) {
    const auto total_bytes = static_cast<std::uint64_t>(table.rows) * kEngramRowBytes;
    if (!total_bytes || table.segments.empty())
        throw std::invalid_argument("invalid Engram host table extent");
    Hasher128 identity;
    LayerMapping out;
    out.segments.reserve(table.segments.size());
    std::uint64_t cursor = 0;
    for (const auto& extent : table.segments) {
        const io::ReadOnlyFile file(extent.path);
        out.segments.push_back(map_fd_extent(file.view().descriptor, file.bytes(), extent.offset,
                                             extent.bytes, cursor, identity));
        cursor += extent.bytes;
    }
    if (cursor != total_bytes)
        throw std::invalid_argument("Engram host extent size disagrees with row count");
    out.id = identity.finish();
    return out;
}

artifact::ObjectHandle resolve_engram_object(const artifact::Reader& reader, std::string_view name) {
    const auto& dir = reader.directory();
    if (const auto it = dir.object_index.find(name); it != dir.object_index.end()) {
        return it->second;
    }
    if (const auto bit = dir.bindings.find(name); bit != dir.bindings.end()) {
        const auto& b = bit->second;
        if (!b.whole_object || b.parts.size() != 1)
            throw std::invalid_argument("Engram binding must reference a single whole object");
        return b.parts[0].object;
    }
    return reader.find(name);
}

std::vector<TableExtents> to_extents(std::span<const TableFile> tables) {
    std::vector<TableExtents> out;
    out.reserve(tables.size());
    for (const auto& table : tables) {
        const auto bytes = static_cast<std::uint64_t>(table.rows) * kEngramRowBytes;
        out.push_back(TableExtents{table.rows, {FileExtent{table.path, table.offset, bytes}}});
    }
    return out;
}

inline void copy_engram_row(std::byte* target, const std::byte* src) noexcept {
    // A whole-row memcpy can lower to a string move. Copy the codes in
    // unaligned vectorizable blocks, then the eight scales, with no overread
    // at the end of a mapping.
    constexpr auto codes = ops::kEngramRowDim;
    for (std::size_t i = 0; i < codes; i += 64) std::memcpy(target + i, src + i, 64);
    std::memcpy(target + codes, src + codes, kEngramRowBytes - codes);
}

inline const MappedSegment* find_segment(const LayerMapping& layer,
                                         std::uint64_t byte_offset) noexcept {
    for (const auto& seg : layer.segments) {
        if (byte_offset >= seg.logical_begin && byte_offset - seg.logical_begin < seg.bytes) {
            return &seg;
        }
    }
    return nullptr;
}

void copy_segmented_row(const LayerMapping& layer, std::uint64_t byte_offset,
                        std::byte* target) noexcept {
    const auto* seg = find_segment(layer, byte_offset);
    const auto local = byte_offset - seg->logical_begin;
    if (local + kEngramRowBytes <= seg->bytes) {
        copy_engram_row(target, seg->base + local);
        return;
    }
    std::size_t copied = 0;
    std::size_t idx    = static_cast<std::size_t>(seg - layer.segments.data());
    std::uint64_t off  = local;
    while (copied < kEngramRowBytes) {
        const auto& cur = layer.segments[idx];
        const auto take =
            static_cast<std::size_t>(std::min<std::uint64_t>(kEngramRowBytes - copied, cur.bytes - off));
        std::memcpy(target + copied, cur.base + off, take);
        copied += take;
        ++idx;
        off = 0;
    }
}

struct GatherJob {
    const LookupBatch& batch;
    std::span<const LayerMapping> tables;
    std::span<std::byte> output;
    std::stop_token stop;

    static void run(void* state, std::uint32_t rank, std::uint32_t workers) noexcept {
        const auto& job   = *static_cast<GatherJob*>(state);
        const auto& batch = job.batch;
        for (std::size_t layer = 0; layer < job.tables.size(); ++layer) {
            const auto& mapping  = job.tables[layer];
            const bool single    = mapping.segments.size() == 1;
            const auto* single_b = single ? mapping.segments[0].base : nullptr;
            const auto end       = batch.tokens * (rank + 1) / workers;
            for (auto t = batch.tokens * rank / workers; t < end; ++t) {
                if (job.stop.stop_requested()) return;
                const auto first = (layer * batch.tokens + t) * kColumns;
                auto* dst        = job.output.data() + first * kEngramRowBytes;
                if (!batch.active_mask.empty() && !batch.active_mask[t]) {
                    std::memset(dst, 0, kColumns * kEngramRowBytes);
                    continue;
                }
                constexpr std::size_t ahead = 8;
                if (single) {
                    const auto row = [&](std::size_t col) {
                        return single_b +
                               static_cast<std::size_t>(batch.rows[first + col]) * kEngramRowBytes;
                    };
                    for (std::size_t c = 0; c < kColumns; ++c) {
                        if (c + ahead < kColumns) {
                            const auto* p = row(c + ahead);
                            __builtin_prefetch(p, 0, 1);
                            __builtin_prefetch(p + 128, 0, 1);
                            __builtin_prefetch(p + 256, 0, 1);
                        }
                        copy_engram_row(dst + c * kEngramRowBytes, row(c));
                    }
                } else {
                    for (std::size_t c = 0; c < kColumns; ++c) {
                        if (c + ahead < kColumns) {
                            const auto next_off =
                                static_cast<std::uint64_t>(batch.rows[first + c + ahead]) *
                                kEngramRowBytes;
                            if (const auto* seg = find_segment(mapping, next_off)) {
                                const auto local = next_off - seg->logical_begin;
                                if (local + kEngramRowBytes <= seg->bytes) {
                                    const auto* p = seg->base + local;
                                    __builtin_prefetch(p, 0, 1);
                                    __builtin_prefetch(p + 128, 0, 1);
                                    __builtin_prefetch(p + 256, 0, 1);
                                }
                            }
                        }
                        const auto off =
                            static_cast<std::uint64_t>(batch.rows[first + c]) * kEngramRowBytes;
                        copy_segmented_row(mapping, off, dst + c * kEngramRowBytes);
                    }
                }
            }
        }
    }
};

} // namespace

struct HostTable::Impl {
    std::vector<LayerMapping> tables;
    std::vector<std::uint32_t> rows;
    std::uint32_t workers;
    std::unique_ptr<TaskPool> team;

    Impl(std::span<const TableExtents> files, std::uint32_t count) : workers(count) {
        if (files.empty() || !workers)
            throw std::invalid_argument("empty Engram host table or worker team");
        for (const auto& file : files) {
            tables.push_back(map_extents(file));
            rows.push_back(file.rows);
        }
        if (workers > 1) team = std::make_unique<TaskPool>(TaskPoolOptions{workers - 1, 1, {}, {}});
    }

    Impl(const artifact::Reader& reader, std::span<const std::string_view> object_ids,
         std::uint32_t count)
        : workers(count) {
        if (object_ids.empty() || !workers)
            throw std::invalid_argument("empty Engram host object list or worker team");
        for (const auto id : object_ids) {
            const auto handle = resolve_engram_object(reader, id);
            const auto& obj   = reader.directory().tensor(handle);
            const auto& geom  = reader.geometry(handle);
            if (geom.format != QType::MXFP8 || geom.layout != QuantLayout::RowInterleavedMxfp8 ||
                geom.shape.size() != 2 || geom.shape[1] != ops::kEngramRowDim ||
                geom.shape[0] == 0 || geom.shape[0] > std::numeric_limits<std::uint32_t>::max())
                throw std::invalid_argument("artifact object is not a dense MXFP8 Engram table");
            const auto layer_rows  = static_cast<std::uint32_t>(geom.shape[0]);
            const auto total_bytes = static_cast<std::uint64_t>(layer_rows) * kEngramRowBytes;
            if (obj.bytes != total_bytes)
                throw std::invalid_argument("artifact Engram host byte size mismatch");
            const auto raw_segs = reader.segments(obj.offset, obj.bytes);
            Hasher128 identity;
            LayerMapping mapping;
            mapping.segments.reserve(raw_segs.size());
            std::uint64_t cursor = 0;
            for (const auto& s : raw_segs) {
                const auto file = reader.open_file(s.file_index, io::ReadMode::Buffered);
                mapping.segments.push_back(map_fd_extent(file.view().descriptor, file.bytes(),
                                                         s.file_offset, s.bytes, cursor, identity));
                cursor += s.bytes;
            }
            if (cursor != total_bytes)
                throw std::invalid_argument("artifact Engram host segments incomplete");
            mapping.id = identity.finish();
            tables.push_back(std::move(mapping));
            rows.push_back(layer_rows);
        }
        if (workers > 1) team = std::make_unique<TaskPool>(TaskPoolOptions{workers - 1, 1, {}, {}});
    }
};

HostTable::HostTable(std::span<const TableFile> tables, std::uint32_t workers)
    : HostTable(to_extents(tables), workers) {}

HostTable::HostTable(std::span<const TableExtents> tables, std::uint32_t workers)
    : impl_(std::make_unique<Impl>(tables, workers)) {}

HostTable::HostTable(const artifact::Reader& reader, std::span<const std::string_view> object_ids,
                     std::uint32_t workers)
    : impl_(std::make_unique<Impl>(reader, object_ids, workers)) {}

HostTable::~HostTable() = default;

Hash128 HostTable::resource_id(std::size_t table) const { return impl_->tables.at(table).id; }

bool HostTable::gather(const LookupBatch& batch, std::span<std::byte> output,
                       std::stop_token stop) {
    batch.validate(impl_->rows, output);
    GatherJob job{batch, impl_->tables, output, stop};
    if (impl_->team && batch.tokens >= 16)
        impl_->team->run_team(impl_->workers, GatherJob::run, &job);
    else
        GatherJob::run(&job, 0, 1);
    return !stop.stop_requested();
}

} // namespace ninfer::models::common::engram
