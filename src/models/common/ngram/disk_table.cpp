#include "common/ngram/backing.h"

#include "flat_map.h"
#include "ninfer/core/buffer.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <system_error>

#include <sys/mman.h>

namespace ninfer::models::common::ngram {
namespace {

constexpr auto kPage = kPageBytes;
constexpr auto kEnd  = SIZE_MAX;

// Both the layer index and its page number fit in uint32_t.
using PageKey = std::uint64_t;

class PageCache {
    struct Entry {
        PageKey key;
        bool referenced;
    };

public:
    explicit PageCache(std::size_t bytes) {
        if (bytes % kPage) throw std::invalid_argument("ngram page cache requires whole pages");
        data_ = HostBuffer(bytes, kPage);
        if (bytes) {
#ifdef MADV_HUGEPAGE
            if (bytes >= (std::size_t{2} << 20))
                (void)::madvise(data_.data(), bytes, MADV_HUGEPAGE);
#endif
            // Prefault once at init so cold prefill steps never pay minor-fault tax inside I/O.
            std::memset(data_.data(), 0, bytes);
        }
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

struct DiskIoUringTable::Impl {
    struct Miss {
        PageKey key;
        std::size_t head;
    };

    PageCache cache;
    detail::Backing backing;
    std::function<void(bool)> busy;
    std::size_t width, per_page;
    HostBuffer ring;
    std::vector<io::ReadCompletion> completions;
    std::vector<std::uint32_t> available;
    std::unique_ptr<io::DirectReadQueue> queue;

    // A flat index and linked lists of destination rows avoid a sort and
    // per-page heap allocation. Scratch capacity is retained across chunks.
    FlatMap<PageKey, std::size_t> small_heads, large_heads;

    struct Destination {
        std::size_t next;
        std::size_t offset;
    };

    std::vector<Destination> destinations;
    std::vector<Miss> misses;
    std::mutex stats_mutex;
    DiskStats totals;

    Impl(const NgramHasher& h, detail::Backing files, const DiskOptions& opts)
        : cache(opts.cache_bytes), backing(std::move(files)), busy(opts.host_offload_busy),
          width(h.row_bytes()), per_page(kPage / width) {
        if (!opts.io_depth || opts.io_depth > 512)
            throw std::invalid_argument("invalid ngram read queue depth");
        std::vector<io::FileView> views;
        for (const auto& file : backing.files) views.push_back(file.view());
        ring = HostBuffer(opts.io_depth * kPage, kPage);
        std::vector<MemorySpan> buffers;
        buffers.reserve(opts.io_depth);
        for (std::uint32_t i = 0; i < opts.io_depth; ++i)
            buffers.push_back(ring.span().subspan(i * kPage, kPage));
        completions.resize(opts.io_depth);
        available.reserve(opts.io_depth);
        queue = std::make_unique<io::DirectReadQueue>(views, buffers, opts.io_depth, opts.backend);
    }

    std::pair<std::uint32_t, std::uint64_t> locate_page(std::size_t layer,
                                                        std::uint32_t page) const {
        const auto offset = page * kPage;
        for (const auto& seg : backing.layers[layer]) {
            if (offset < seg.logical_begin + seg.bytes)
                return {seg.file, seg.offset + (offset - seg.logical_begin)};
        }
        throw std::out_of_range("ngram disk page outside mapped segments");
    }

    void gather(const LookupBatch& batch, std::size_t layer, const RowTable& table,
                std::span<std::byte> output, std::stop_token stop, DiskStats& stats) {
        const auto count   = table.column_shard_count();
        const auto columns = table.hasher().columns();
        const auto size    = batch.tokens * count;
        auto& heads        = size <= 4096 ? small_heads : large_heads;
        heads.clear();
        heads.reserve(size);
        destinations.resize(size);
        misses.clear();
        std::size_t logical_rows = 0;
        for (std::size_t t = 0; t < batch.tokens; ++t) {
            if (stop.stop_requested()) return;
            const auto dest = t * count;
            if (!batch.active_mask.empty() && !batch.active_mask[t]) {
                std::memset(output.data() + dest * width, 0, count * width);
                continue;
            }
            const auto base = (layer * batch.tokens + t) * columns + table.column_shard_begin();
            for (std::size_t c = 0; c < count; ++c) {
                const auto i = dest + c;
                if (batch.rows[base + c] == -1) {
                    std::memset(output.data() + i * width, 0, width);
                    continue;
                }
                const auto row  = static_cast<std::size_t>(batch.rows[base + c]);
                const auto key  = (static_cast<PageKey>(layer) << 32) | (row / per_page);
                auto it         = heads.try_emplace(key, kEnd).first;
                destinations[i] = {it->second, (row % per_page) * width};
                it->second      = i;
                ++logical_rows;
            }
        }
        const auto scatter = [&](std::size_t i, const std::byte* page) {
            for (; i != kEnd; i = destinations[i].next)
                std::memcpy(output.data() + i * width, page + destinations[i].offset, width);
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

        struct IoGuard {
            const std::function<void(bool)>& busy;

            ~IoGuard() {
                if (busy) busy(false);
            }
        };

        if (busy) busy(true);
        IoGuard guard{busy};
        try {
            read_misses(layer, stop, stats, scatter);
        } catch (...) {
            // Retire all accepted writes before releasing offload arbitration.
            queue->drain();
            throw;
        }
    }

    void read_misses(std::size_t layer, std::stop_token stop, DiskStats& stats,
                     const auto& scatter) {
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
                const auto key         = misses[cursor].key;
                const auto page        = static_cast<std::uint32_t>(key);
                const auto [file, pos] = locate_page(layer, page);
                const auto admission =
                    queue->try_enqueue({file, available.back(), pos, kPage, cursor});
                if (admission == io::ReadAdmission::Full) break;
                if (admission == io::ReadAdmission::Closed)
                    throw std::runtime_error("ngram disk queue closed");
                available.pop_back();
                ++cursor;
                ++stats.page_reads;
            }
            if (!queue->outstanding()) {
                if (!admitting()) break;
                throw std::runtime_error("ngram disk queue made no progress");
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
                    cache.insert(miss.key, page, destinations[miss.head].next != kEnd, stats);
                }
                available.push_back(c.buffer_index);
            }
        }
        if (read_error)
            throw std::system_error(read_error, std::generic_category(), "read ngram page");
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

DiskIoUringTable::DiskIoUringTable(const NgramHasher& h, std::span<const TableExtents> tables,
                                   DiskOptions options)
    : RowTable(h, options.column_shard_begin, options.column_shard_count),
      impl_(std::make_unique<Impl>(h, detail::Backing(h, tables, &options), options)) {}

DiskIoUringTable::DiskIoUringTable(const NgramHasher& h, const artifact::Reader& reader,
                                   std::span<const std::string_view> objects, DiskOptions options)
    : RowTable(h, options.column_shard_begin, options.column_shard_count),
      impl_(std::make_unique<Impl>(h, detail::Backing(h, reader, objects, &options), options)) {}

DiskIoUringTable::~DiskIoUringTable() = default;

bool DiskIoUringTable::prepare(const LookupBatch& batch, std::size_t layer,
                               std::span<std::byte> output, std::stop_token stop) {
    DiskStats stats;
    try {
        impl_->gather(batch, layer, *this, output, stop, stats);
    } catch (...) {
        impl_->record(stats);
        throw;
    }
    impl_->record(stats);
    return !stop.stop_requested();
}

DiskStats DiskIoUringTable::stats() const {
    std::lock_guard lock(impl_->stats_mutex);
    return impl_->totals;
}

io::ReadMode DiskIoUringTable::read_mode(std::size_t layer) const {
    return impl_->backing.files.at(impl_->backing.layers.at(layer).front().file).view().mode;
}
} // namespace ninfer::models::common::ngram
