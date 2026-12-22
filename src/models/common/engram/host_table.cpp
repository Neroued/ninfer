#include "common/engram/host_table.h"

#include "ninfer/core/file.h"
#include "ninfer/core/task_pool.h"

#include <cerrno>
#include <cstring>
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

struct Mapping {
    std::unique_ptr<std::byte, Unmap> region;
    const std::byte* base;
    Hash128 id;
};

Mapping map_table(const TableFile& table) {
    const io::ReadOnlyFile file(table.path);
    const auto bytes = table.rows * kEngramRowBytes;
    if (!bytes || table.offset > file.bytes() || bytes > file.bytes() - table.offset)
        throw std::invalid_argument("invalid Engram host extent");
    const int fd = file.view().descriptor;

    struct stat status {};

    if (::fstat(fd, &status) < 0)
        throw std::system_error(errno, std::generic_category(), "stat Engram backing");
    Hasher128 identity;
    identity.update_value(status.st_dev);
    identity.update_value(status.st_ino);
    identity.update_value(table.offset);
    identity.update_value(bytes);

    const auto prefix = table.offset % static_cast<std::size_t>(::sysconf(_SC_PAGESIZE));
    const auto length = bytes + prefix;
    auto* addr        = ::mmap(nullptr, length, PROT_READ, MAP_SHARED, fd,
                               static_cast<off_t>(table.offset - prefix));
    if (addr == MAP_FAILED)
        throw std::system_error(errno, std::generic_category(), "map shared Engram table");
    std::unique_ptr<std::byte, Unmap> region(static_cast<std::byte*>(addr), Unmap{length});
    // Fault the shared pages in at load time. Unlike MAP_POPULATE, this
    // reports read failures. Stop speculative readahead for random gathers.
    while (::madvise(addr, length, MADV_POPULATE_READ) != 0)
        if (errno != EINTR)
            throw std::system_error(errno, std::generic_category(), "populate Engram table");
    (void)::madvise(addr, length, MADV_RANDOM);
    return {std::move(region), static_cast<const std::byte*>(addr) + prefix, identity.finish()};
}

struct GatherJob {
    const LookupBatch& batch;
    std::span<const Mapping> tables;
    std::span<std::byte> output;
    std::stop_token stop;

    static void run(void* state, std::uint32_t rank, std::uint32_t workers) noexcept {
        const auto& job   = *static_cast<GatherJob*>(state);
        const auto& batch = job.batch;
        for (std::size_t layer = 0; layer < job.tables.size(); ++layer) {
            const auto* base = job.tables[layer].base;
            const auto end   = batch.tokens * (rank + 1) / workers;
            for (auto t = batch.tokens * rank / workers; t < end; ++t) {
                if (job.stop.stop_requested()) return;
                const auto first = (layer * batch.tokens + t) * kColumns;
                auto* dst        = job.output.data() + first * kEngramRowBytes;
                if (!batch.active_mask.empty() && !batch.active_mask[t]) {
                    std::memset(dst, 0, kColumns * kEngramRowBytes);
                    continue;
                }
                const auto row = [&](std::size_t col) {
                    return base +
                           static_cast<std::size_t>(batch.rows[first + col]) * kEngramRowBytes;
                };
                constexpr std::size_t ahead = 8;
                for (std::size_t c = 0; c < kColumns; ++c) {
                    if (c + ahead < kColumns) {
                        const auto* p = row(c + ahead);
                        __builtin_prefetch(p, 0, 1);
                        __builtin_prefetch(p + 128, 0, 1);
                        __builtin_prefetch(p + 256, 0, 1);
                    }
                    // A whole-row memcpy can lower to a string move. Copy
                    // the codes in unaligned vectorizable blocks, then the
                    // eight scales, with no overread at the end of a mapping.
                    const auto* src      = row(c);
                    auto* target         = dst + c * kEngramRowBytes;
                    constexpr auto codes = ops::kEngramRowDim;
                    for (std::size_t i = 0; i < codes; i += 64)
                        std::memcpy(target + i, src + i, 64);
                    std::memcpy(target + codes, src + codes, kEngramRowBytes - codes);
                }
            }
        }
    }
};

} // namespace

struct HostTable::Impl {
    std::vector<Mapping> tables;
    std::vector<std::uint32_t> rows;
    std::uint32_t workers;
    std::unique_ptr<TaskPool> team;

    Impl(std::span<const TableFile> files, std::uint32_t count) : workers(count) {
        if (files.empty() || !workers)
            throw std::invalid_argument("empty Engram host table or worker team");
        for (const auto& file : files) {
            tables.push_back(map_table(file));
            rows.push_back(file.rows);
        }
        if (workers > 1) team = std::make_unique<TaskPool>(TaskPoolOptions{workers - 1, 1, {}, {}});
    }
};

HostTable::HostTable(std::span<const TableFile> tables, std::uint32_t workers)
    : impl_(std::make_unique<Impl>(tables, workers)) {}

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
