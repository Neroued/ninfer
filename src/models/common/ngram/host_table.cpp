#include "common/ngram/backing.h"
#include "ninfer/core/task_pool.h"

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <unistd.h>

namespace ninfer::models::common::ngram {
namespace {
struct Unmap {
    std::size_t bytes;

    void operator()(std::byte* p) const noexcept { ::munmap(p, bytes); }
};

struct Segment {
    std::unique_ptr<std::byte, Unmap> region;
    const std::byte* data;
    std::size_t begin, end;
};

struct Job {
    std::span<const Segment> segments;
    std::span<const std::int64_t> rows;
    std::span<const std::uint8_t> mask;
    std::size_t width, cols;
    std::byte* dst;
    std::stop_token stop;

    static void run(void* arg, std::uint32_t rank, std::uint32_t workers) noexcept {
        const auto& job = *static_cast<Job*>(arg);
        const auto end  = job.rows.size() * (rank + 1) / workers;
        for (auto i = job.rows.size() * rank / workers; i < end; ++i) {
            if (job.stop.stop_requested()) return;
            auto* out = job.dst + i * job.width;
            if (job.rows[i] == -1 || (!job.mask.empty() && !job.mask[i / job.cols])) {
                std::memset(out, 0, job.width);
                continue;
            }
            auto offset = static_cast<std::size_t>(job.rows[i]) * job.width;
            if (job.segments.size() == 1) {
                std::memcpy(out, job.segments.front().data + offset, job.width);
                continue;
            }
            // A dense row can straddle any .part boundary, even inside its scales.
            auto seg = job.segments.begin();
            while (seg->end <= offset) ++seg;
            for (auto left = job.width; left; ++seg) {
                const auto bytes = std::min(left, seg->end - offset);
                std::memcpy(out, seg->data + (offset - seg->begin), bytes);
                left -= bytes;
                offset += bytes;
                out += bytes;
            }
        }
    }
};
} // namespace

struct HostMappedTable::Impl {
    std::vector<std::vector<Segment>> layers;
    std::uint32_t workers;
    std::unique_ptr<TaskPool> team;

    Impl(detail::Backing backing, std::uint32_t count) : workers(count) {
        if (!workers) throw std::invalid_argument("empty ngram host worker team");
        const auto page = static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
        for (const auto& parts : backing.layers) {
            auto& layer = layers.emplace_back();
            for (const auto& s : parts) {
                const auto prefix = s.offset % page;
                const auto length = prefix + s.bytes;
                auto* addr        = ::mmap(nullptr, length, PROT_READ, MAP_SHARED,
                                           backing.files[s.file].view().descriptor,
                                           static_cast<off_t>(s.offset - prefix));
                if (addr == MAP_FAILED)
                    throw std::system_error(errno, std::generic_category(), "map ngram table");
                auto* ptr = static_cast<std::byte*>(addr);
                std::unique_ptr<std::byte, Unmap> region(ptr, Unmap{length});
                while (::madvise(addr, length, MADV_POPULATE_READ) != 0)
                    if (errno != EINTR)
                        throw std::system_error(errno, std::generic_category(),
                                                "populate ngram table");
                (void)::madvise(addr, length, MADV_RANDOM);
                layer.push_back(
                    {std::move(region), ptr + prefix, s.logical_begin, s.logical_begin + s.bytes});
            }
        }
        if (workers > 1) team = std::make_unique<TaskPool>(TaskPoolOptions{workers - 1, 1, {}, {}});
    }
};

HostMappedTable::HostMappedTable(const NgramHasher& h, std::span<const TableExtents> tables,
                                 std::uint32_t workers)
    : RowTable(h), impl_(std::make_unique<Impl>(detail::Backing(h, tables), workers)) {}

HostMappedTable::HostMappedTable(const NgramHasher& h, const artifact::Reader& reader,
                                 std::span<const std::string_view> objects, std::uint32_t workers)
    : RowTable(h), impl_(std::make_unique<Impl>(detail::Backing(h, reader, objects), workers)) {}

HostMappedTable::~HostMappedTable() = default;

bool HostMappedTable::prepare(const LookupBatch& batch, std::size_t layer, std::span<std::byte> dst,
                              std::stop_token stop) {
    const auto count = batch.tokens * hasher().columns();
    Job job{impl_->layers[layer],
            std::span(batch.rows).subspan(layer * count, count),
            batch.active_mask,
            hasher().row_bytes(),
            hasher().columns(),
            dst.data(),
            stop};
    if (impl_->team && batch.tokens >= 16)
        impl_->team->run_team(impl_->workers, Job::run, &job);
    else
        Job::run(&job, 0, 1);
    return !stop.stop_requested();
}
} // namespace ninfer::models::common::ngram
