#include "models/qwen4/ple/host/table.h"

#include "artifact/reader.h"

#include <algorithm>
#include <cstring>
#ifdef _WIN32
// The Host placement tables allocate 2 MiB-aligned shards. MSVC has no
// posix_memalign/madvise; _aligned_malloc covers the alignment and the huge-page
// hint has no Windows equivalent (large pages need privileges and are opt-in).
#include <intrin.h> // _mm_prefetch
#include <malloc.h>
#else
#include <sys/mman.h>
#endif

namespace ninfer::models::qwen4::ple::host {
namespace {

constexpr std::size_t kArtifactPage = 4096;

std::size_t packed_bytes(const LookupParameters& params) {
    return artifact::checked_mul(params.rows, params.row.bytes(), "PLE Host rows");
}


} // namespace

std::size_t Table::memory_bytes(const LookupParameters& params) {
    if (params.shards.empty() || !params.row.supported())
        throw std::invalid_argument("invalid PLE Host table geometry");
    using artifact::checked_add;
    using artifact::checked_mul;
    return checked_add(
        packed_bytes(params),
        checked_add(sizeof(Table),
                    checked_mul(params.shards.size(), sizeof(Shard), "PLE Host LUTs"),
                    "PLE Host metadata"),
        "PLE Host table");
}

Table::Table(const artifact::Reader& reader, const LookupParameters& params)
    : row_(params.row), hash_(params.hash), rows_(params.rows), uniform_shard_rows_(0),
      bytes_(memory_bytes(params)) {
    uniform_shard_rows_               = params.shards.front().geometry.shape[0];
    constexpr std::size_t block_pages = 512;
    auto scratch = std::make_unique_for_overwrite<std::byte[]>(block_pages * kArtifactPage);
    shards_.reserve(params.shards.size());
    for (const auto& shard : params.shards) {
        const auto& tensor   = reader.directory().tensor(shard.object);
        const auto& geometry = shard.geometry;
        const auto rows      = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        constexpr std::size_t alignment = 2U << 20;
        const auto size = artifact::checked_mul(rows, row_.bytes(), "PLE Host shard");
        void* address   = nullptr;
#ifdef _WIN32
        address = ::_aligned_malloc(size, alignment);
        if (!address) throw std::bad_alloc();
        std::unique_ptr<std::byte, Shard::Free> data(static_cast<std::byte*>(address));
#else
        if (posix_memalign(&address, alignment, size) != 0) throw std::bad_alloc();
        std::unique_ptr<std::byte, Shard::Free> data(static_cast<std::byte*>(address));
        // Advisory only. The immutable backing stays pageable on kernels without THP.
        (void)madvise(address, size, MADV_HUGEPAGE);
#endif
        try {
            const auto lut   = make_nf4_bf16_lut(shard.divisor);
            const auto pages = geometry.page_count;
            for (std::uint64_t first = 0; first < pages; first += block_pages) {
                const auto count = std::min<std::uint64_t>(block_pages, pages - first);
                const auto bytes = count * kArtifactPage;
                reader.read_into(tensor.offset + first * kArtifactPage, {scratch.get(), bytes});
                read_bytes_ += bytes;
                for (std::uint64_t p = 0; p < count; ++p) {
                    const auto row   = (first + p) * geometry.rows_per_page;
                    const auto valid = std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                    const auto* encoded = scratch.get() + p * kArtifactPage;
                    for (std::size_t r = 0; r < valid; ++r) {
                        const auto* end = encoded + (r + 1) * row_.bytes();
                        if (std::any_of(end - row_.elements / 16, end,
                                        [](std::byte s) { return s >= std::byte{127}; }))
                            throw std::invalid_argument("invalid NF4 scale word");
                    }
                    std::memcpy(data.get() + row * row_.bytes(), scratch.get() + p * kArtifactPage,
                                valid * row_.bytes());
                }
            }
            shards_.push_back({std::move(data), lut, shard.row_end});
        } catch (const std::exception& e) {
            throw artifact::ArtifactError(tensor.id + ": " + e.what());
        }
    }
}

Table::Row Table::locate(std::uint32_t global_row) const {
    if (global_row >= rows_) throw std::out_of_range("PLE global row exceeds table");
    const auto index =
        uniform_shard_rows_
            ? std::size_t(global_row / uniform_shard_rows_)
            : std::size_t(
                  std::upper_bound(shards_.begin(), shards_.end(), global_row,
                                   [](auto row, const Shard& shard) { return row < shard.end; }) -
                  shards_.begin());
    const auto local  = global_row - (index ? shards_[index - 1].end : 0);
    const auto& shard = shards_[index];
    return {&shard, shard.rows.get() + local * row_.bytes()};
}

void Table::decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const {
    if (output.size() != row_.elements) throw std::invalid_argument("invalid PLE Host row width");
    const auto row = locate(global_row);
    decode_nf4_row_validated({row.encoded, row_.bytes()}, row.shard->lut, output);
}

void Table::decode_rows(std::span<const RowRequest> requests,
                        std::span<std::uint16_t> output) const {
    // Issue independent cache misses for one token's heads before resolving its scales.
    std::array<Row, kHeads> batch;
    while (!requests.empty()) {
        const auto count = std::min(requests.size(), batch.size());
        for (std::size_t i = 0; i < count; ++i) {
            batch[i] = locate(requests[i].row);
#ifdef _MSC_VER
            // MSVC has no __builtin_prefetch; _mm_prefetch carries the same hint.
            _mm_prefetch(reinterpret_cast<const char*>(batch[i].encoded), _MM_HINT_T0);
            _mm_prefetch(reinterpret_cast<const char*>(batch[i].encoded) + row_.bytes() - 1,
                         _MM_HINT_T0);
#else
            __builtin_prefetch(batch[i].encoded, 0, 3);
            __builtin_prefetch(batch[i].encoded + row_.bytes() - 1, 0, 3);
#endif
        }
        for (std::size_t i = 0; i < count; ++i)
            decode_nf4_row_validated(
                {batch[i].encoded, row_.bytes()}, batch[i].shard->lut,
                output.subspan(std::size_t(requests[i].destination) * row_.elements,
                               row_.elements));
        requests = requests.subspan(count);
    }
}

} // namespace ninfer::models::qwen4::ple::host
