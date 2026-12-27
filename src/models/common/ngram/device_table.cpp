#include "common/ngram/table.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace ninfer::models::common::ngram {
namespace {

std::vector<DeviceShard> bind(const NgramHasher& h, std::span<const Tensor> local,
                              std::uint32_t rank, std::uint32_t ranks) {
    if (rank >= ranks || local.size() != h.layer_count() || local.size() != h.table_rows().size())
        throw std::invalid_argument("invalid ngram device assignment");
    std::vector<DeviceShard> shards;
    for (std::size_t l = 0; l < local.size(); ++l) {
        const auto rows    = h.table_rows()[l];
        const auto first   = rank * (rows / ranks) + std::min(rank, rows % ranks);
        const auto count   = rows / ranks + (rank < rows % ranks);
        const auto& tensor = local[l];
        if (!count || !tensor.data || tensor.dtype != DType::U8 || !tensor.is_contiguous() ||
            !is_device_memory(tensor.memory_kind) ||
            tensor.ne[0] != static_cast<int>(h.row_bytes()) ||
            tensor.ne[1] != static_cast<int>(count) || tensor.ne[2] != 1 || tensor.ne[3] != 1)
            throw std::invalid_argument("ngram device shard does not match local row interval");
        shards.push_back({tensor, first, rank, ranks});
    }
    return shards;
}
} // namespace

DeviceShardedTable::DeviceShardedTable(const NgramHasher& h, std::span<const Tensor> local,
                                       std::uint32_t rank, std::uint32_t ranks)
    : RowTable(h, bind(h, local, rank, ranks)) {}

bool DeviceShardedTable::prepare(const LookupBatch& batch, std::size_t layer,
                                 std::span<std::byte> dst, std::stop_token stop) {
    const auto& shard = *device_shard(layer);
    const auto cols   = hasher().columns();
    for (std::size_t t = 0; t < batch.tokens; ++t) {
        if (stop.stop_requested()) return false;
        const bool active = batch.active_mask.empty() || batch.active_mask[t];
        for (std::size_t c = 0; c < cols; ++c) {
            const auto row =
                active ? batch.rows[(layer * batch.tokens + t) * cols + c] - shard.first_row : -1;
            const std::int32_t index =
                row >= 0 && row < shard.rows.ne[1] ? static_cast<int>(row) : -1;
            std::memcpy(dst.data() + (t * cols + c) * sizeof(index), &index, sizeof(index));
        }
    }
    return true;
}

} // namespace ninfer::models::common::ngram
