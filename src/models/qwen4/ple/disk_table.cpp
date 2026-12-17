#include "qwen4/ple/disk_table.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/q8_row.h"
#include "ninfer/core/read_queue.h"
#include "qwen4/ple/host_table.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <unordered_map>

namespace ninfer::models::qwen4::ple {
namespace {

struct Page {
    std::uint64_t offset;
    std::uint32_t file;
    bool operator==(const Page&) const = default;
};

struct PageHash {
    std::size_t operator()(Page p) const noexcept {
        return (p.offset >> 12) ^ (std::size_t{p.file} * 0x9e3779b9U);
    }
};

// Clock eviction. Only completed pages enter the cache, so victims never have I/O owners.
class PageCache {
public:
    void allocate(std::size_t budget, std::size_t bytes) {
        bytes_ = bytes;
        slots_.resize(budget / bytes);
        index_.reserve(slots_.size());
        if (!slots_.empty()) storage_ = HostBuffer(slots_.size() * bytes_);
    }

    const std::byte* find(Page key) {
        const auto it = index_.find(key);
        if (it == index_.end()) return nullptr;
        slots_[it->second].used = true;
        return storage_.data() + it->second * bytes_;
    }

    void insert(Page key, const std::byte* data, std::size_t count) {
        if (slots_.empty()) return;
        while (slots_[hand_].used) {
            slots_[hand_].used = false;
            advance();
        }
        auto& slot = slots_[hand_];
        if (slot.valid) index_.erase(slot.key);
        std::memcpy(storage_.data() + hand_ * bytes_, data, count);
        slot = {key, true, true};
        index_.emplace(key, hand_);
        advance();
    }

private:
    void advance() noexcept {
        if (++hand_ == slots_.size()) hand_ = 0;
    }

    struct Slot {
        Page key{};
        bool valid = false;
        bool used  = false;
    };

    HostBuffer storage_;
    std::vector<Slot> slots_;
    std::unordered_map<Page, std::size_t, PageHash> index_;
    std::size_t hand_ = 0, bytes_ = 0;
};

struct Fragment {
    std::uint64_t file_offset;
    std::size_t destination;
    std::uint32_t file, bytes;
};

struct BusyGuard {
    std::atomic<bool>* flag;

    explicit BusyGuard(std::atomic<bool>* busy) : flag(busy) {
        if (flag && flag->exchange(true, std::memory_order_acq_rel)) flag = nullptr;
    }

    ~BusyGuard() {
        if (flag) flag->store(false, std::memory_order_release);
    }
};

} // namespace

struct DiskTable::Impl {
    LookupParameters params;
    DiskOptions options;
    std::vector<std::vector<artifact::ReadSegment>> sources;
    std::vector<Nf4Bf16Lut> luts;
    std::vector<io::ReadOnlyFile> files;
    std::uint32_t page_bytes = 4096;
    HostBuffer ring;
    PageCache cache;
    std::vector<io::ReadCompletion> completions;
    std::vector<std::uint32_t> available;
    std::vector<Fragment> fragments;
    std::vector<std::uint32_t> shard_ids;
    std::vector<std::byte> scratch;
    std::atomic<std::uint64_t> reads{0};
    // Must close and drain before the borrowed files and ring are destroyed.
    std::unique_ptr<io::DirectReadQueue> queue;

    Impl(const artifact::Reader& reader, const LookupParameters& p, DiskOptions opts)
        : params(p), options(opts) {
        if (!opts.io_depth || p.shards.empty())
            throw std::invalid_argument("invalid PLE disk geometry");
        std::unordered_map<std::size_t, std::uint32_t> opened;
        std::vector<io::FileView> views;
        for (const auto& shard : params.shards) {
            const auto offset = reader.directory().tensor(shard.object).offset;
            auto& segments    = sources.emplace_back(reader.segments(offset, shard.geometry.bytes));
            for (auto& seg : segments) {
                const auto [it, fresh] = opened.try_emplace(seg.file_index, files.size());
                if (fresh) {
                    files.push_back(reader.open_file(seg.file_index, io::ReadMode::Direct));
                    const auto view = files.back().view();
                    views.push_back(view);
                    const auto alignment = std::max(view.memory_alignment, view.offset_alignment);
                    if (alignment > std::numeric_limits<std::uint32_t>::max())
                        throw std::invalid_argument(
                            "PLE direct read alignment exceeds queue range");
                    page_bytes = std::max(page_bytes, static_cast<std::uint32_t>(alignment));
                }
                seg.file_index = it->second;
            }
            if (p.format == QType::NF4_G16_E4M3FN) luts.push_back(make_nf4_bf16_lut(shard.divisor));
        }
        cache.allocate(opts.cache_bytes, page_bytes);
        ring = HostBuffer(std::size_t{opts.io_depth} * page_bytes, page_bytes);
        completions.resize(opts.io_depth);
        std::vector<MemorySpan> buffers;
        for (std::uint32_t i = 0; i < opts.io_depth; ++i)
            buffers.push_back(ring.span().subspan(std::size_t{i} * page_bytes, page_bytes));
        queue = std::make_unique<io::DirectReadQueue>(views, buffers, opts.io_depth);
    }

    Page page(const Fragment& f) const noexcept {
        return {f.file_offset - f.file_offset % page_bytes, f.file};
    }

    void request(std::size_t shard, std::size_t offset, std::size_t bytes, std::size_t dst) {
        const auto& segments = sources[shard];
        auto it              = std::ranges::upper_bound(segments, offset, {},
                                                        &artifact::ReadSegment::destination_offset) -
                  1;
        while (bytes) {
            const auto local       = offset - it->destination_offset;
            const auto file_offset = it->file_offset + local;
            const auto n =
                std::min({bytes, it->bytes - local, page_bytes - file_offset % page_bytes});
            if (n)
                fragments.push_back({file_offset, dst, static_cast<std::uint32_t>(it->file_index),
                                     static_cast<std::uint32_t>(n)});
            if (local + n == it->bytes) ++it;
            dst += n;
            offset += n;
            bytes -= n;
        }
    }

    void scatter(std::span<std::byte> output, std::size_t begin, const std::byte* data) const {
        const auto key = page(fragments[begin]);
        for (auto i = begin; i < fragments.size() && page(fragments[i]) == key; ++i) {
            const auto& f = fragments[i];
            std::memcpy(output.data() + f.destination, data + (f.file_offset - key.offset),
                        f.bytes);
        }
    }

    void read_pages(std::span<std::byte> output, const std::atomic<bool>& cancelled) {
        // Each run is one page, even when non-adjacent tokens request duplicate rows.
        // The first fragment's index is the completion tag for the whole run.
        std::ranges::sort(fragments, [](const Fragment& a, const Fragment& b) {
            return a.file != b.file ? a.file < b.file : a.file_offset < b.file_offset;
        });
        available.clear();
        for (std::uint32_t i = 0; i < options.io_depth; ++i) available.push_back(i);
        std::size_t next = 0;
        while (next < fragments.size() || queue->outstanding()) {
            while (!available.empty() && next < fragments.size() &&
                   !cancelled.load(std::memory_order_relaxed)) {
                const auto key = page(fragments[next]);
                if (const auto* hit = cache.find(key)) {
                    scatter(output, next, hit);
                } else {
                    const auto result = queue->try_enqueue(
                        {key.file, available.back(), key.offset, page_bytes, next});
                    if (result == io::ReadAdmission::Full) break;
                    if (result == io::ReadAdmission::Closed)
                        throw std::runtime_error("closed PLE read queue");
                    reads.fetch_add(1, std::memory_order_relaxed);
                    available.pop_back();
                }
                do { ++next; } while (next < fragments.size() && page(fragments[next]) == key);
            }
            if (cancelled.load(std::memory_order_relaxed)) {
                queue->drain();
                return;
            }
            if (!queue->outstanding()) continue;
            queue->submit();
            const auto count = queue->poll(completions);
            if (!count) (void)queue->wait();
            for (std::size_t i = 0; i < count; ++i) {
                const auto& c = completions[i];
                if (c.error)
                    throw std::system_error(c.error, std::generic_category(), "read PLE page");
                const auto key = page(fragments[c.tag]);
                const auto expected =
                    std::min<std::uint64_t>(page_bytes, files[key.file].bytes() - key.offset);
                if (c.bytes != expected) throw std::runtime_error("short direct read of PLE page");
                const auto* data = ring.data() + std::size_t{c.buffer_index} * page_bytes;
                scatter(output, c.tag, data);
                cache.insert(key, data, c.bytes);
                available.push_back(c.buffer_index);
            }
        }
    }

    void decode(TokenBatch batch, TokenId eos, std::span<std::uint16_t> output,
                const std::atomic<bool>& cancelled) {
        batch.validate();
        if (output.size() != batch.ids.size() * params.embedding_elements())
            throw std::invalid_argument("invalid Disk PLE output size");
        const TokenHasher hasher(params.hash, eos);
        const std::size_t width = params.row_width;
        const auto stride       = width * sizeof(std::uint16_t);
        auto bytes              = std::as_writable_bytes(output);
        fragments.clear();
        shard_ids.resize(batch.ids.size() * kHeads);
        for (std::size_t i = 0; i < batch.ids.size(); ++i) {
            if (cancelled.load(std::memory_order_relaxed)) return;
            HeadRows rows;
            if (!hasher.rows(batch, i, rows)) {
                std::fill_n(output.data() + i * params.embedding_elements(),
                            params.embedding_elements(), 0);
                std::fill_n(shard_ids.data() + i * kHeads, kHeads, UINT32_MAX);
                continue;
            }
            for (std::size_t h = 0; h < kHeads; ++h) {
                const auto row   = detail::locate_row(params, rows[h]);
                const auto index = i * kHeads + h;
                shard_ids[index] = static_cast<std::uint32_t>(row.shard);
                // Each encoding fits in its BF16 destination. Assemble split codes and
                // scales adjacently there, without allocating another batch of raw rows.
                request(row.shard, row.offset, row.bytes, index * stride);
                if (row.scale_bytes)
                    request(row.shard, row.scale_offset, row.scale_bytes,
                            index * stride + row.bytes);
            }
        }
        {
            BusyGuard busy(options.host_offload_busy);
            try {
                read_pages(bytes, cancelled);
            } catch (...) {
                queue->drain();
                throw;
            }
        }
        if (params.format == QType::BF16) return;
        const auto encoded_bytes = params.format == QType::NF4_G16_E4M3FN ? width / 2 + width / 16
                                                                          : width + width / 32 * 2;
        scratch.resize(encoded_bytes);
        for (std::size_t i = 0; i < shard_ids.size(); ++i) {
            if (cancelled.load(std::memory_order_relaxed)) return;
            if (shard_ids[i] == UINT32_MAX) continue;
            std::memcpy(scratch.data(), bytes.data() + i * stride, encoded_bytes);
            if (params.format == QType::Q8_G32_FP16) {
                decode_q8_g32_row(scratch, output.subspan(i * width, width));
            } else {
                detail::decode_row(params.format, scratch, nullptr,
                                   luts.empty() ? nullptr : &luts[shard_ids[i]],
                                   output.subspan(i * width, width));
            }
        }
    }
};

DiskTable::DiskTable(const artifact::Reader& reader, const LookupParameters& params,
                     DiskOptions options)
    : impl_(std::make_unique<Impl>(reader, params, options)) {}

DiskTable::~DiskTable() = default;

const LookupParameters& DiskTable::parameters() const noexcept { return impl_->params; }

std::uint64_t DiskTable::page_reads() const noexcept {
    return impl_->reads.load(std::memory_order_relaxed);
}

void DiskTable::decode(TokenBatch batch, TokenId eos, std::span<std::uint16_t> output,
                       const std::atomic<bool>& cancelled) {
    impl_->decode(batch, eos, output, cancelled);
}

} // namespace ninfer::models::qwen4::ple
