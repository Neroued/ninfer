#include "models/qwen4/ple/host/table.h"

#include "artifact/reader.h"
#include "core/buffer.h"
#include "core/io/file.h"
#include "core/q8_row.h"

#include <algorithm>
#include <cstring>
#ifdef _WIN32
// The Host placement tables allocate 2 MiB-aligned shards. MSVC has no
// posix_memalign/madvise; _aligned_malloc covers the alignment and the huge-page
// hint has no Windows equivalent (large pages need privileges and are opt-in).
#include <intrin.h> // _mm_prefetch
#include <malloc.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#endif
#include <vector>

namespace ninfer::models::qwen4::ple::host {
namespace {

constexpr std::size_t kArtifactPage = 4096;

std::size_t packed_bytes(const LookupParameters& params) {
    return artifact::checked_mul(params.rows, params.row.bytes(), "PLE Host rows");
}

void prefetch_row(const std::byte* encoded, std::size_t row_bytes) noexcept {
#ifdef _MSC_VER
    // MSVC has no __builtin_prefetch; _mm_prefetch carries the same hint.
    for (std::size_t offset = 0; offset < row_bytes; offset += 64)
        _mm_prefetch(reinterpret_cast<const char*>(encoded + offset), _MM_HINT_T0);
    _mm_prefetch(reinterpret_cast<const char*>(encoded + row_bytes - 1), _MM_HINT_T0);
#else
    for (std::size_t offset = 0; offset < row_bytes; offset += 64)
        __builtin_prefetch(encoded + offset, 0, 3);
    __builtin_prefetch(encoded + row_bytes - 1, 0, 3);
#endif
}

// Streams large Host PLE tables via O_DIRECT when supported by the filesystem so loading a
// 10–40+ GiB table does not pollute the OS page cache and force anonymous table pages into swap.
// Falls back cleanly to buffered Reader::read_into on filesystems without O_DIRECT support.
class SequentialLoader {
public:
    SequentialLoader(const artifact::Reader& reader, const LookupParameters& params)
        : reader_(reader) {
        try {
            const auto file_count = reader.directory().files.size();
            std::vector<bool> needed(file_count, false);
            for (const auto& shard : params.shards) {
                const auto& tensor = reader.directory().tensor(shard.object);
                const auto span_bytes =
                    params.row.layout == QuantLayout::Contiguous
                        ? artifact::checked_mul(shard.geometry.shape[0], params.row.bytes(),
                                                "PLE Host shard")
                        : artifact::checked_mul(shard.geometry.page_count, kArtifactPage,
                                                "PLE Host shard pages");
                for (const auto& seg : reader.segments(tensor.offset, span_bytes))
                    needed.at(seg.file_index) = true;
            }
            files_.resize(file_count);
            std::size_t max_mem_align = 4096;
            std::size_t max_off_align = 4096;
            for (std::size_t i = 0; i < file_count; ++i) {
                if (!needed[i]) continue;
                files_[i].emplace(reader.open_file(i, io::ReadMode::Direct));
                const auto view = files_[i]->view();
#ifndef _WIN32
                // Drop any pre-existing stale page cache for this table file so RAM stays free for
                // the resident Host allocation. Advisory only; no Windows equivalent.
                (void)::posix_fadvise(view.descriptor, 0, 0, POSIX_FADV_DONTNEED);
#endif
                max_mem_align = std::max(max_mem_align, std::size_t(view.memory_alignment));
                max_off_align = std::max(max_off_align, std::size_t(view.offset_alignment));
            }
            chunk_bytes_ = 4U << 20;
            bounce_      = HostBuffer(chunk_bytes_ + 2 * max_off_align, max_mem_align);
            direct_      = true;
        } catch (...) {
            files_.clear();
            bounce_ = {};
            direct_ = false;
        }
    }

    void read_into(std::uint64_t offset, std::span<std::byte> destination) {
        if (!direct_) {
            reader_.read_into(offset, destination);
            return;
        }
        auto* bounce_ptr = static_cast<std::byte*>(bounce_.data());
        for (const auto& seg : reader_.segments(offset, destination.size())) {
            const auto& file = *files_.at(seg.file_index);
            const auto view  = file.view();
            std::uint64_t done = 0;
            while (done < seg.bytes) {
                const auto take = static_cast<std::size_t>(
                    std::min<std::uint64_t>(chunk_bytes_, seg.bytes - done));
                const auto window = io::direct_read_window(view, seg.file_offset + done, take);
                const auto got    = file.read_direct(window.offset, {bounce_ptr, window.bytes});
                if (got < window.required)
                    throw artifact::ArtifactError("short direct read while loading PLE Host table");
                std::memcpy(destination.data() + seg.destination_offset + done,
                            bounce_ptr + window.prefix, take);
                done += take;
            }
        }
    }

private:
    const artifact::Reader& reader_;
    std::vector<std::optional<io::ReadOnlyFile>> files_;
    HostBuffer bounce_;
    std::size_t chunk_bytes_ = 0;
    bool direct_             = false;
};

} // namespace

std::size_t Table::memory_bytes(const LookupParameters& params) {
    if (params.shards.empty() || !params.row.supported())
        throw std::invalid_argument("invalid PLE Host table geometry");
    using artifact::checked_add;
    using artifact::checked_mul;
    const auto shard_bytes = checked_mul(params.shards.size(), sizeof(Shard), "PLE Host shards");
    const auto lut_bytes   = params.row.format == QType::NF4_G16_E4M3FN
                                 ? checked_mul(params.shards.size(), sizeof(Nf4Bf16Lut),
                                               "PLE Host LUTs")
                                 : 0;
    return checked_add(packed_bytes(params),
                       checked_add(sizeof(Table),
                                   checked_add(shard_bytes, lut_bytes, "PLE Host metadata"),
                                   "PLE Host metadata"),
                       "PLE Host table");
}

Table::Table(const artifact::Reader& reader, const LookupParameters& params)
    : row_(params.row), hash_(params.hash), rows_(params.rows), uniform_shard_rows_(0),
      bytes_(memory_bytes(params)) {
    uniform_shard_rows_               = params.shards.front().geometry.shape[0];
    constexpr std::size_t block_pages = 512;
    const bool paged                  = row_.layout != QuantLayout::Contiguous;
    std::unique_ptr<std::byte[]> scratch;
    if (paged) scratch = std::make_unique_for_overwrite<std::byte[]>(block_pages * kArtifactPage);
    SequentialLoader loader(reader, params);
    shards_.reserve(params.shards.size());
    if (row_.format == QType::NF4_G16_E4M3FN) luts_.reserve(params.shards.size());
    const auto row_bytes = row_.bytes();
    for (const auto& shard : params.shards) {
        const auto& tensor   = reader.directory().tensor(shard.object);
        const auto& geometry = shard.geometry;
        const auto rows      = geometry.shape[0];
        if (rows != uniform_shard_rows_) uniform_shard_rows_ = 0;
        constexpr std::size_t alignment = 2U << 20;
        const auto size                 = artifact::checked_mul(rows, row_bytes, "PLE Host shard");
        void* address                   = nullptr;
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
            if (row_.format == QType::BF16) {
                constexpr std::size_t chunk_bytes = 16U << 20;
                for (std::size_t offset = 0; offset < size; offset += chunk_bytes) {
                    const auto count = std::min(chunk_bytes, size - offset);
                    loader.read_into(tensor.offset + offset, {data.get() + offset, count});
                    read_bytes_ += count;
                }
            } else {
                if (row_.format == QType::NF4_G16_E4M3FN)
                    luts_.push_back(make_nf4_bf16_lut(shard.divisor));
                const auto pages = geometry.page_count;
                for (std::uint64_t first = 0; first < pages; first += block_pages) {
                    const auto count = std::min<std::uint64_t>(block_pages, pages - first);
                    const auto bytes = count * kArtifactPage;
                    loader.read_into(tensor.offset + first * kArtifactPage, {scratch.get(), bytes});
                    read_bytes_ += bytes;
                    for (std::uint64_t p = 0; p < count; ++p) {
                        const auto row   = (first + p) * geometry.rows_per_page;
                        const auto valid =
                            std::min<std::uint64_t>(rows - row, geometry.rows_per_page);
                        const auto* encoded = scratch.get() + p * kArtifactPage;
                        if (row_.format == QType::NF4_G16_E4M3FN) {
                            for (std::size_t r = 0; r < valid; ++r) {
                                const auto* end = encoded + (r + 1) * row_bytes;
                                if (std::any_of(end - row_.elements / 16, end,
                                                [](std::byte s) { return s >= std::byte{127}; }))
                                    throw std::invalid_argument("invalid NF4 scale word");
                            }
                        } else {
                            for (std::size_t r = 0; r < valid; ++r) {
                                if (!validate_q8_g32_row({encoded + r * row_bytes, row_bytes},
                                                         row_.elements))
                                    throw std::invalid_argument("invalid Q8_G32_FP16 scale word");
                            }
                        }
                        std::memcpy(data.get() + row * row_bytes, encoded, valid * row_bytes);
                    }
                }
            }
            shards_.push_back({std::move(data), shard.row_end});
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
    return {index, shard.rows.get() + local * row_.bytes()};
}

void Table::decode_row(std::uint32_t global_row, std::span<std::uint16_t> output) const {
    if (output.size() != row_.elements) throw std::invalid_argument("invalid PLE Host row width");
    const auto row       = locate(global_row);
    const auto row_bytes = row_.bytes();
    switch (row_.format) {
    case QType::NF4_G16_E4M3FN:
        decode_nf4_row_validated({row.encoded, row_bytes}, luts_[row.shard_index], output);
        break;
    case QType::Q8_G32_FP16:
        decode_q8_g32_row_validated({row.encoded, row_bytes}, output);
        break;
    case QType::BF16:
        std::memcpy(output.data(), row.encoded, row_bytes);
        break;
    default:
        throw std::logic_error("unsupported PLE Host format");
    }
}

void Table::decode_rows(std::span<const RowRequest> requests,
                        std::span<std::uint16_t> output) const {
    // Issue independent cache misses for one token's heads before resolving its scales.
    const auto row_bytes = row_.bytes();
    std::array<Row, kHeads> batch;
    while (!requests.empty()) {
        const auto count = std::min(requests.size(), batch.size());
        for (std::size_t i = 0; i < count; ++i) {
            batch[i] = locate(requests[i].row);
            prefetch_row(batch[i].encoded, row_bytes);
        }
        switch (row_.format) {
        case QType::NF4_G16_E4M3FN:
            for (std::size_t i = 0; i < count; ++i)
                decode_nf4_row_validated(
                    {batch[i].encoded, row_bytes}, luts_[batch[i].shard_index],
                    output.subspan(std::size_t(requests[i].destination) * row_.elements,
                                   row_.elements));
            break;
        case QType::Q8_G32_FP16:
            for (std::size_t i = 0; i < count; ++i)
                decode_q8_g32_row_validated(
                    {batch[i].encoded, row_bytes},
                    output.subspan(std::size_t(requests[i].destination) * row_.elements,
                                   row_.elements));
            break;
        case QType::BF16:
            for (std::size_t i = 0; i < count; ++i)
                std::memcpy(output.data() + std::size_t(requests[i].destination) * row_.elements,
                            batch[i].encoded, row_bytes);
            break;
        default:
            throw std::logic_error("unsupported PLE Host format");
        }
        requests = requests.subspan(count);
    }
}

} // namespace ninfer::models::qwen4::ple::host
