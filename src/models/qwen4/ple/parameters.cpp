#include "models/qwen4/ple/parameters.h"

#include "artifact/reader.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>

namespace ninfer::models::qwen4::ple {

std::size_t LookupParameters::shard_index(std::uint32_t global_row) const {
    if (global_row >= rows) throw std::out_of_range("PLE global row exceeds table");
    return std::upper_bound(shards.begin(), shards.end(), global_row,
                            [](auto row, const TableShard& shard) { return row < shard.row_end; }) -
           shards.begin();
}

LookupParameters load_lookup_parameters(const artifact::Reader& reader,
                                        const artifact::Binding& table,
                                        std::span<const std::byte> controls,
                                        HashGeometry hash_geometry) {
    using namespace artifact;
    if (hash_geometry.ngram_size != 3 || hash_geometry.heads_per_ngram != kHeads / 2)
        throw ArtifactError(
            "PLE hash controls v1 require eight heads for each of 2-gram and 3-gram");
    if (table.parts.empty()) throw ArtifactError("PLE table has no shards");
    LookupParameters result{};
    result.shards.reserve(table.parts.size());
    for (const auto& part : table.parts) {
        const auto& geometry = reader.geometry(part.object);
        if (result.shards.empty() && geometry.shape.size() == 2 &&
            geometry.shape[1] <= kMaxRowElements) {
            result.row.elements = static_cast<std::uint32_t>(geometry.shape[1]);
            result.row.format   = geometry.format;
            result.row.layout   = geometry.layout;
        }
        if (geometry.shape.size() != 2 || !result.row.supported() ||
            geometry.format != result.row.format || geometry.layout != result.row.layout ||
            geometry.shape[1] != result.row.elements || part.begin ||
            part.end != geometry.elements) {
            throw ArtifactError(
                "PLE requires complete shards of a common width (128 or 160) in "
                "nf4_g16_e4m3fn/row_paged_g16_4k_v1, q8_g32_fp16/row_paged_g32_4k_v1, or "
                "bf16/contiguous_le_v1");
        }
        result.rows = checked_add(result.rows, geometry.shape[0], "PLE rows");
        float divisor = 0.0F;
        if (result.row.format == QType::NF4_G16_E4M3FN) {
            std::array<std::byte, 4> word{};
            reader.read_into(checked_add(reader.directory().tensor(part.object).offset,
                                         geometry.matrix_scale_offset, "PLE divisor offset"),
                             word);
            divisor = std::bit_cast<float>(read_u32_le(word.data()));
            if (!(divisor > 0) || !std::isfinite(divisor)) {
                throw ArtifactError("PLE requires a positive finite divisor");
            }
        }
        result.shards.push_back({part.object, geometry, result.rows, divisor});
    }
    if (result.rows > std::numeric_limits<std::uint32_t>::max() ||
        checked_mul(result.rows, result.row.elements, "PLE elements") != table.elements) {
        throw ArtifactError("PLE table logical extent is inconsistent");
    }
    if (controls.size() != 280) throw ArtifactError("invalid PLE hash controls resource");
    auto word = [&](std::size_t i) {
        return std::bit_cast<std::int64_t>(read_u64_le(controls.data() + 8 * i));
    };
    auto& hash = result.hash;
    for (std::size_t i = 0; i < 3; ++i) hash.multipliers[i] = word(i);
    for (std::size_t i = 0; i < kHeads; ++i) {
        hash.vocab_sizes[i] = word(3 + i);
        hash.offsets[i]     = word(19 + i);
        if (hash.vocab_sizes[i] <= 0 || hash.offsets[i] < 0 ||
            std::uint64_t(hash.offsets[i]) > result.rows ||
            std::uint64_t(hash.vocab_sizes[i]) > result.rows - hash.offsets[i]) {
            throw ArtifactError("PLE hash head exceeds table rows");
        }
    }
    return result;
}

} // namespace ninfer::models::qwen4::ple
