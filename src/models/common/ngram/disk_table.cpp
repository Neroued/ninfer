#include "common/ngram/backing.h"

#include "flat_map.h"
#include "ninfer/core/buffer.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>

#include <sys/mman.h>
#include <unistd.h>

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

    [[nodiscard]] std::size_t capacity() const noexcept { return entries_.size(); }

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

    // Self-stopping NVMe APST keep-warm: keeps O_DIRECT SSD in PS0 during active inference bursts
    // (preventing ~10 ms APST PS3 wakeup latency between >100 ms Decode/Prefill steps) and goes
    // completely silent after 2 seconds of idle so the drive still saves power when unused.
    static constexpr std::int64_t kKeepWarmIntervalNs = 65'000'000LL;
    static constexpr std::int64_t kKeepWarmIdleStopNs = 2'000'000'000LL;
    std::atomic<std::int64_t> last_real_io_ns{0};
    std::mutex kw_mu;
    std::condition_variable kw_cv;
    bool kw_stop   = false;
    bool kw_active = false;
    HostBuffer kw_buf;
    std::thread kw_thread;

    static std::int64_t steady_now_ns() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void note_real_io() noexcept {
        if (!kw_thread.joinable()) return;
        last_real_io_ns.store(steady_now_ns(), std::memory_order_relaxed);
        if (!kw_active) {
            std::lock_guard lk(kw_mu);
            if (!kw_active) {
                kw_active = true;
                kw_cv.notify_one();
            }
        }
    }

    void start_keep_warm() {
        if (backing.files.empty()) return;
        const auto fv = backing.files.front().view();
        if (fv.mode != io::ReadMode::Direct || fv.descriptor < 0) return;
        kw_buf       = HostBuffer(kPage, kPage);
        const int fd = fv.descriptor;
        kw_thread    = std::thread([this, fd]() {
            std::int64_t last_touch_ns = 0;
            std::unique_lock lk(kw_mu);
            for (;;) {
                kw_cv.wait(lk, [&] { return kw_stop || kw_active; });
                if (kw_stop) return;
                while (!kw_stop) {
                    const std::int64_t now      = steady_now_ns();
                    const std::int64_t last_io  = last_real_io_ns.load(std::memory_order_relaxed);
                    if (last_io == 0 || now - last_io >= kKeepWarmIdleStopNs) {
                        kw_active = false;
                        break;
                    }
                    const std::int64_t ref_ns = std::max(last_io, last_touch_ns);
                    const std::int64_t age_ns = now - ref_ns;
                    if (age_ns >= kKeepWarmIntervalNs) {
                        lk.unlock();
                        const ssize_t kw_rd = ::pread(fd, kw_buf.data(), kPage, 0);
                        (void)kw_rd;
                        last_touch_ns = steady_now_ns();
                        lk.lock();
                    } else {
                        const auto wait_ns =
                            std::chrono::nanoseconds(kKeepWarmIntervalNs - age_ns);
                        kw_cv.wait_for(lk, wait_ns, [&] { return kw_stop; });
                    }
                }
            }
        });
    }

    // Persistent helper DirectReadQueue workers for large Prefill misses (>= kParallelMissThreshold).
    // Each helper creates, uses, and destroys its own DirectReadQueue on its own thread so multi-ring
    // NVMe random 4KB reads scale to ~1.6M IOPS without exposing liburing outside ninfer_io.
    static constexpr std::size_t kParallelMissThreshold = 1024U;
    static constexpr std::size_t kHelperThreads         = 3U;
    static constexpr std::uint32_t kHelperQd            = 128U;

    struct HelperJob {
        std::size_t layer = 0;
        std::size_t total = 0;
        std::stop_token stop{};
        std::span<std::byte> output{};
        bool cache_reused = false;
    };

    struct HelperWorker {
        std::thread thread;
        DiskStats stats{};
        int read_error = 0;
        std::exception_ptr ex;
    };

    std::vector<io::FileView> helper_views;
    io::ReadQueueBackend helper_backend = io::ReadQueueBackend::Auto;
    std::vector<HelperWorker> helpers;
    std::mutex helper_mu;
    std::condition_variable helper_cv;
    std::condition_variable helper_done_cv;
    std::uint64_t helper_epoch = 0;
    std::size_t helper_pending = 0;
    bool helper_stop           = false;
    HelperJob cur_job{};
    std::mutex cache_mu;

    void start_helpers(const DiskOptions& opts) {
        if (opts.backend == io::ReadQueueBackend::Pread || opts.io_depth < 64U) return;
        helper_backend = opts.backend;
        helper_views.reserve(backing.files.size());
        for (const auto& f : backing.files) helper_views.push_back(f.view());
        helpers.resize(kHelperThreads);
        for (std::size_t wid = 0; wid < kHelperThreads; ++wid) {
            helpers[wid].thread = std::thread([this, wid]() { helper_loop(wid); });
        }
    }

    void helper_loop(std::size_t wid) {
        HostBuffer hring(kHelperQd * kPage, kPage);
        std::vector<MemorySpan> hbufs;
        hbufs.reserve(kHelperQd);
        for (std::uint32_t i = 0; i < kHelperQd; ++i)
            hbufs.push_back(hring.span().subspan(static_cast<std::size_t>(i) * kPage, kPage));
        std::unique_ptr<io::DirectReadQueue> hq;
        try {
            hq = std::make_unique<io::DirectReadQueue>(helper_views, hbufs, kHelperQd,
                                                       helper_backend);
        } catch (...) { hq.reset(); }

        std::vector<io::ReadCompletion> hcomp(kHelperQd);
        std::vector<std::uint32_t> havail;
        havail.reserve(kHelperQd);
        std::uint64_t seen_epoch = 0;

        for (;;) {
            HelperJob job{};
            {
                std::unique_lock lk(helper_mu);
                helper_cv.wait(lk, [&] { return helper_stop || helper_epoch != seen_epoch; });
                if (helper_stop) break;
                seen_epoch = helper_epoch;
                job        = cur_job;
            }

            auto& hw      = helpers[wid];
            hw.stats      = {};
            hw.read_error = 0;
            hw.ex         = nullptr;

            const std::size_t total_workers = kHelperThreads + 1U;
            const std::size_t slice_idx     = wid + 1U; // slice 0 is executed by caller thread
            const std::size_t beg           = (job.total * slice_idx) / total_workers;
            const std::size_t end           = (job.total * (slice_idx + 1U)) / total_workers;

            try {
                if (beg < end) {
                    if (hq) {
                        havail.clear();
                        for (std::uint32_t i = 0; i < kHelperQd; ++i) havail.push_back(i);
                        std::size_t cursor = beg;
                        auto admitting     = [&] {
                            return cursor < end && !hw.read_error && !job.stop.stop_requested();
                        };
                        while (admitting() || hq->outstanding()) {
                            while (!havail.empty() && admitting()) {
                                const auto key         = misses[cursor].key;
                                const auto page        = static_cast<std::uint32_t>(key);
                                const auto [file, pos] = locate_page(job.layer, page);
                                const auto adm =
                                    hq->try_enqueue({file, havail.back(), pos, kPage, cursor});
                                if (adm == io::ReadAdmission::Full) break;
                                if (adm == io::ReadAdmission::Closed)
                                    throw std::runtime_error("ngram helper disk queue closed");
                                havail.pop_back();
                                ++cursor;
                                ++hw.stats.page_reads;
                            }
                            if (!hq->outstanding()) {
                                if (!admitting()) break;
                                throw std::runtime_error("ngram helper disk queue made no progress");
                            }
                            hw.stats.peak_outstanding =
                                std::max(hw.stats.peak_outstanding, hq->outstanding());
                            hq->submit();
                            const auto n = hq->poll(hcomp);
                            if (!n) {
                                (void)hq->wait();
                                continue;
                            }
                            for (const auto& c : std::span(hcomp).first(n)) {
                                hw.stats.io_bytes += c.bytes;
                                if (!hw.read_error && (c.error || c.bytes != kPage))
                                    hw.read_error = c.error ? c.error : ENODATA;
                                if (!hw.read_error && !job.stop.stop_requested()) {
                                    const auto& miss = misses[c.tag];
                                    const auto* page = hring.data() + c.buffer_index * kPage;
                                    for (std::size_t di = miss.head; di != kEnd;
                                         di             = destinations[di].next) {
                                        std::memcpy(job.output.data() + di * width,
                                                    page + destinations[di].offset, width);
                                    }
                                    if (job.cache_reused && destinations[miss.head].next != kEnd) {
                                        std::lock_guard clk(cache_mu);
                                        cache.insert(miss.key, page, true, hw.stats);
                                    }
                                }
                                havail.push_back(c.buffer_index);
                            }
                        }
                    } else {
                        HostBuffer pbuf(kPage, kPage);
                        for (std::size_t cursor = beg; cursor < end && !job.stop.stop_requested();
                             ++cursor) {
                            const auto key         = misses[cursor].key;
                            const auto page        = static_cast<std::uint32_t>(key);
                            const auto [file, pos] = locate_page(job.layer, page);
                            ssize_t rd;
                            do {
                                rd = ::pread(helper_views[file].descriptor, pbuf.data(), kPage,
                                             static_cast<off_t>(pos));
                            } while (rd < 0 && errno == EINTR);
                            ++hw.stats.page_reads;
                            if (rd > 0) hw.stats.io_bytes += static_cast<std::size_t>(rd);
                            if (rd < 0 || static_cast<std::size_t>(rd) != kPage) {
                                hw.read_error = rd < 0 ? errno : ENODATA;
                                break;
                            }
                            const auto& miss = misses[cursor];
                            for (std::size_t di = miss.head; di != kEnd;
                                 di             = destinations[di].next) {
                                std::memcpy(job.output.data() + di * width,
                                            pbuf.data() + destinations[di].offset, width);
                            }
                        }
                    }
                }
            } catch (...) {
                if (hq) hq->drain();
                hw.ex = std::current_exception();
            }

            {
                std::lock_guard lk(helper_mu);
                if (--helper_pending == 0) helper_done_cv.notify_one();
            }
        }
    }

    ~Impl() {
        if (kw_thread.joinable()) {
            {
                std::lock_guard lk(kw_mu);
                kw_stop = true;
            }
            kw_cv.notify_all();
            kw_thread.join();
        }
        if (!helpers.empty()) {
            {
                std::lock_guard lk(helper_mu);
                helper_stop = true;
            }
            helper_cv.notify_all();
            for (auto& hw : helpers) {
                if (hw.thread.joinable()) hw.thread.join();
            }
        }
    }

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
        start_keep_warm();
        start_helpers(opts);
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
        note_real_io();
        try {
            read_misses(layer, output, stop, stats, scatter);
        } catch (...) {
            // Retire all accepted writes before releasing offload arbitration.
            queue->drain();
            throw;
        }
        note_real_io();
    }

    void read_misses_range(std::size_t layer, std::size_t beg, std::size_t end,
                           bool insert_unreused, bool insert_reused, bool lock_cache,
                           std::stop_token stop, DiskStats& stats, const auto& scatter) {
        available.clear();
        for (std::uint32_t i = 0; i < completions.size(); ++i) available.push_back(i);
        std::size_t cursor = beg;
        int read_error     = 0;
        // On a short read, error or cancellation, stop admission and still
        // account for every byte completed by the outstanding DMA requests.
        auto admitting = [&] {
            return cursor < end && !read_error && !stop.stop_requested();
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
                    const auto& miss  = misses[c.tag];
                    const auto* page  = ring.data() + c.buffer_index * kPage;
                    const bool reused = destinations[miss.head].next != kEnd;
                    scatter(miss.head, page);
                    if (reused ? insert_reused : insert_unreused) {
                        if (lock_cache) {
                            std::lock_guard clk(cache_mu);
                            cache.insert(miss.key, page, reused, stats);
                        } else {
                            cache.insert(miss.key, page, reused, stats);
                        }
                    }
                }
                available.push_back(c.buffer_index);
            }
        }
        if (read_error)
            throw std::system_error(read_error, std::generic_category(), "read ngram page");
    }

    void read_misses(std::size_t layer, std::span<std::byte> output, std::stop_token stop,
                     DiskStats& stats, const auto& scatter) {
        const bool skip_unreused =
            (misses.size() >= 1024U && cache.capacity() > 0U && misses.size() > cache.capacity() / 2U);
        if (!helpers.empty() && misses.size() >= kParallelMissThreshold) {
            const std::size_t total_workers = kHelperThreads + 1U;
            const std::size_t slice0_end    = misses.size() / total_workers;
            {
                std::lock_guard lk(helper_mu);
                cur_job        = HelperJob{layer, misses.size(), stop, output, cache.capacity() > 0U};
                helper_pending = helpers.size();
                ++helper_epoch;
            }
            helper_cv.notify_all();

            std::exception_ptr main_ex;
            try {
                read_misses_range(layer, 0U, slice0_end, !skip_unreused, cache.capacity() > 0U,
                                  true, stop, stats, scatter);
            } catch (...) { main_ex = std::current_exception(); }

            {
                std::unique_lock lk(helper_mu);
                helper_done_cv.wait(lk, [&] { return helper_pending == 0; });
            }

            std::exception_ptr first_ex = main_ex;
            int first_err               = 0;
            for (const auto& hw : helpers) {
                stats.evictions += hw.stats.evictions;
                stats.page_reads += hw.stats.page_reads;
                stats.io_bytes += hw.stats.io_bytes;
                stats.peak_outstanding = std::max(stats.peak_outstanding, hw.stats.peak_outstanding);
                if (!first_ex && hw.ex) first_ex = hw.ex;
                if (!first_err && hw.read_error) first_err = hw.read_error;
            }
            if (first_ex) std::rethrow_exception(first_ex);
            if (first_err)
                throw std::system_error(first_err, std::generic_category(), "read ngram page");
            return;
        }
        read_misses_range(layer, 0U, misses.size(), !skip_unreused, true, false, stop, stats,
                          scatter);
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
