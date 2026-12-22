#include "common/engram/disk_table.h"

#include "flat_map.h"
#include "ninfer/core/buffer.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <system_error>

namespace ninfer::models::common::engram {
namespace {

constexpr auto kPage = kEngramDiskPageBytes;
constexpr auto kEnd  = SIZE_MAX;

// Both the layer index and its page number fit in uint32_t.
using PageKey = std::uint64_t;

PageKey page_key(std::size_t layer, std::uint32_t row) {
    return (static_cast<PageKey>(layer) << 32) | (row / kEngramRowsPerDiskPage);
}

io::ReadOnlyFile open_table(const TableFile& table, const DiskOptions& options) {
    try {
        io::ReadOnlyFile file(table.path, options.mode);
        const auto view = file.view();
        if (view.memory_alignment <= kPage && view.offset_alignment <= kPage) return file;
        throw std::system_error(EOPNOTSUPP, std::generic_category(),
                                "Engram direct I/O requires alignment above 4 KiB");
    } catch (const std::system_error& error) {
        if (options.mode != io::ReadMode::Direct || !options.allow_buffered_fallback ||
            (error.code().value() != EINVAL && error.code().value() != EOPNOTSUPP))
            throw;
        return io::ReadOnlyFile(table.path);
    }
}

class PageCache {
    struct Entry {
        PageKey key;
        bool referenced;
    };

public:
    explicit PageCache(std::size_t bytes) {
        if (bytes > (std::size_t{1} << 30) || bytes % kPage)
            throw std::invalid_argument("Engram page cache requires whole pages up to 1 GiB");
        data_ = HostBuffer(bytes, kPage);
        entries_.resize(bytes / kPage);
        index_.reserve(entries_.size());
    }

    const std::byte* find(PageKey key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return nullptr;
        entries_[it->second].referenced = true;
        return data_.data() + it->second * kPage;
    }

    void insert(PageKey key, const std::byte* page, bool reused, DiskStats& stats) {
        if (entries_.empty()) return;
        if (index_.size() == entries_.size()) {
            while (entries_[hand_].referenced) {
                entries_[hand_].referenced = false;
                advance();
            }
            index_.erase(entries_[hand_].key);
            ++stats.evictions;
        }
        std::memcpy(data_.data() + hand_ * kPage, page, kPage);
        // Give repeated pages a second chance over one-off prefill misses.
        entries_[hand_] = {key, reused};
        index_.emplace(key, hand_);
        advance();
    }

private:
    void advance() {
        if (++hand_ == entries_.size()) hand_ = 0;
    }

    std::size_t hand_ = 0;
    HostBuffer data_;
    std::vector<Entry> entries_;
    FlatMap<PageKey, std::size_t> index_;
};

} // namespace

struct DiskTable::Impl {
    struct Miss {
        PageKey key;
        std::size_t head;
    };

    PageCache cache;
    std::vector<io::ReadOnlyFile> files;
    std::vector<std::uint32_t> rows;
    std::vector<std::uint64_t> offsets;
    HostBuffer ring;
    std::vector<io::ReadCompletion> completions;
    std::vector<std::uint32_t> available;
    std::unique_ptr<io::DirectReadQueue> queue;

    // A flat index and linked lists of destination rows avoid a sort and
    // per-page heap allocation. Scratch capacity is retained across chunks.
    FlatMap<PageKey, std::size_t> small_heads, large_heads;
    std::vector<std::size_t> next;
    std::vector<Miss> misses;
    std::mutex stats_mutex;
    DiskStats totals;

    Impl(std::span<const TableFile> tables, const DiskOptions& opts) : cache(opts.cache_bytes) {
        if (tables.empty() || !opts.io_depth || opts.io_depth > 512)
            throw std::invalid_argument("invalid Engram disk table count or queue depth");
        std::vector<io::FileView> views;
        for (const auto& table : tables) {
            auto& file       = files.emplace_back(open_table(table, opts));
            const auto pages = (table.rows + kEngramRowsPerDiskPage - 1) / kEngramRowsPerDiskPage;
            if (!pages || table.offset % kPage || table.offset > file.bytes() ||
                pages * kPage > file.bytes() - table.offset)
                throw std::invalid_argument("invalid Engram disk extent");
            views.push_back(file.view());
            rows.push_back(table.rows);
            offsets.push_back(table.offset);
        }
        ring = HostBuffer(opts.io_depth * kPage, kPage);
        std::vector<MemorySpan> buffers;
        for (std::uint32_t i = 0; i < opts.io_depth; ++i)
            buffers.push_back(ring.span().subspan(i * kPage, kPage));
        completions.resize(opts.io_depth);
        available.reserve(opts.io_depth);
        queue = std::make_unique<io::DirectReadQueue>(views, buffers, opts.io_depth, opts.backend);
    }

    void gather(const LookupBatch& batch, std::span<std::byte> output, std::stop_token stop,
                DiskStats& stats) {
        // Clearing a prefill-sized hash index on every decode would touch
        // several MiB even for a single-token request.
        auto& heads = batch.rows.size() <= 4096 ? small_heads : large_heads;
        heads.clear();
        heads.reserve(batch.rows.size());
        next.resize(batch.rows.size());
        misses.clear();
        const auto stride        = batch.tokens * kColumns;
        std::size_t logical_rows = 0;
        for (std::size_t layer = 0; layer < rows.size(); ++layer) {
            for (std::size_t t = 0; t < batch.tokens; ++t) {
                if (stop.stop_requested()) return;
                const auto base = layer * stride + t * kColumns;
                if (!batch.active_mask.empty() && !batch.active_mask[t]) {
                    std::memset(output.data() + base * kEngramRowBytes, 0,
                                kColumns * kEngramRowBytes);
                    continue;
                }
                logical_rows += kColumns;
                for (auto i = base; i < base + kColumns; ++i) {
                    const auto key = page_key(layer, static_cast<std::uint32_t>(batch.rows[i]));
                    auto it        = heads.try_emplace(key, kEnd).first;
                    next[i]        = it->second;
                    it->second     = i;
                }
            }
        }

        const auto scatter = [&](std::size_t i, const std::byte* page) {
            for (; i != kEnd; i = next[i]) {
                const auto row = static_cast<std::size_t>(batch.rows[i]) % kEngramRowsPerDiskPage;
                std::memcpy(output.data() + i * kEngramRowBytes, page + row * kEngramRowBytes,
                            kEngramRowBytes);
            }
        };
        // Consume every hit before a read completion can evict another hit.
        misses.reserve(heads.size());
        for (const auto& [key, head] : heads) {
            if (const auto* page = cache.find(key)) {
                ++stats.cache_hits;
                scatter(head, page);
            } else {
                misses.push_back({key, head});
            }
        }
        stats.cache_misses = misses.size();
        stats.logical_rows = logical_rows;
        if (misses.empty()) return;

        available.clear();
        for (std::uint32_t i = 0; i < completions.size(); ++i) available.push_back(i);
        std::size_t cursor = 0;
        int read_error     = 0;
        // On a short read, error or cancellation, stop admission and still
        // account for every byte completed by the outstanding DMA requests.
        auto admitting = [&] {
            return cursor < misses.size() && !read_error && !stop.stop_requested();
        };
        while (admitting() || queue->outstanding()) {
            while (!available.empty() && admitting()) {
                const auto key  = misses[cursor].key;
                const auto file = static_cast<std::uint32_t>(key >> 32);
                const auto pos  = offsets[file] + static_cast<std::uint32_t>(key) * kPage;
                const auto admission =
                    queue->try_enqueue({file, available.back(), pos, kPage, cursor});
                if (admission == io::ReadAdmission::Full) break;
                if (admission == io::ReadAdmission::Closed)
                    throw std::runtime_error("Engram disk queue closed");
                available.pop_back();
                ++cursor;
                ++stats.page_reads;
            }
            if (!queue->outstanding()) {
                if (!admitting()) break;
                throw std::runtime_error("Engram disk queue made no progress");
            }
            stats.peak_outstanding = std::max(stats.peak_outstanding, queue->outstanding());
            queue->submit();
            auto n = queue->poll(completions);
            if (!n) {
                (void)queue->wait();
                continue;
            }
            for (const auto& c : std::span(completions).first(n)) {
                stats.io_bytes += c.bytes;
                if (!read_error && (c.error || c.bytes != kPage))
                    read_error = c.error ? c.error : ENODATA;
                if (!read_error && !stop.stop_requested()) {
                    const auto& miss = misses[c.tag];
                    const auto* page = ring.data() + c.buffer_index * kPage;
                    scatter(miss.head, page);
                    cache.insert(miss.key, page, next[miss.head] != kEnd, stats);
                }
                available.push_back(c.buffer_index);
            }
        }
        if (read_error)
            throw std::system_error(read_error, std::generic_category(), "read Engram page");
    }

    void record(const DiskStats& stats) {
        std::lock_guard lock(stats_mutex);
        totals.logical_rows += stats.logical_rows;
        totals.cache_hits += stats.cache_hits;
        totals.cache_misses += stats.cache_misses;
        totals.evictions += stats.evictions;
        totals.page_reads += stats.page_reads;
        totals.io_bytes += stats.io_bytes;
        totals.peak_outstanding = std::max(totals.peak_outstanding, stats.peak_outstanding);
    }
};

DiskTable::DiskTable(std::span<const TableFile> tables, DiskOptions options)
    : impl_(std::make_unique<Impl>(tables, options)) {}

DiskTable::~DiskTable() = default;

bool DiskTable::gather(const LookupBatch& batch, std::span<std::byte> output,
                       std::stop_token stop) {
    batch.validate(impl_->rows, output);
    DiskStats stats;
    try {
        impl_->gather(batch, output, stop, stats);
    } catch (...) {
        impl_->queue->drain();
        impl_->record(stats);
        throw;
    }
    impl_->record(stats);
    return !stop.stop_requested();
}

DiskStats DiskTable::stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    return impl_->totals;
}

io::ReadMode DiskTable::read_mode(std::size_t table) const {
    return impl_->files.at(table).view().mode;
}

} // namespace ninfer::models::common::engram
