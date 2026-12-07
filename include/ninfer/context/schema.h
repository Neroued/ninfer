#pragma once

#include "ninfer/context/types.h"
#include "ninfer/hash.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace ninfer::context {

enum class StreamKind : std::uint8_t {
    PagedHistory,
    FixedSlot,
    WarmHint,
};

enum class Residency : std::uint8_t {
    MustResident,
    SparseDemand,
};

enum class Persistence : std::uint8_t {
    DurableCheckpoint,
    ExactBoundedReplay,
    Discardable,
};

struct StateStreamSpec {
    std::string name;
    StreamKind kind                      = StreamKind::PagedHistory;
    Residency residency                  = Residency::MustResident;
    Persistence persistence              = Persistence::DurableCheckpoint;
    std::uint32_t block_tokens           = 64;
    std::uint32_t slot_groups            = 1;
    std::size_t record_bytes             = 0;
    std::size_t alignment                = 256;
    std::uint32_t exact_receptive_tokens = 0;
};

struct ContextSchema {
    std::vector<StateStreamSpec> streams;
    // Optional many-to-one mapping from logical model layers to physical stream indices.
    std::vector<std::uint32_t> logical_layer_to_stream;
};

struct CompiledStreamLayout {
    std::uint32_t stream_id = 0;
    StateStreamSpec spec;
    std::size_t stride_bytes           = 0;
    std::uint32_t slab_chunks          = 0;
    std::size_t slab_bytes             = 0;
    std::uint32_t slots_per_slab       = 0;
    double internal_waste_ratio        = 0.0;
    std::uint32_t category_slot_offset = 0;
};

struct CompiledContextSchema {
    std::vector<CompiledStreamLayout> streams;
    std::vector<std::uint32_t> logical_layer_to_stream;
    std::vector<std::uint32_t> paged_stream_ids;
    std::vector<std::uint32_t> fixed_stream_ids;
    std::vector<std::uint32_t> warm_hint_stream_ids;

    std::uint32_t block_tokens            = 0;
    std::uint32_t paged_total_slots       = 0;
    std::uint32_t fixed_total_slots       = 0;
    std::uint32_t warm_hint_total_slots   = 0;
    bool has_durable_fixed_state          = false;
    bool has_sparse_demand_paged          = false;
    std::uint32_t max_exact_replay_tokens = 0;

    std::size_t device_paged_bytes_per_block = 0;
    std::size_t host_paged_bytes_per_block   = 0;
    std::size_t device_fixed_bytes_per_state = 0;
    std::size_t host_fixed_bytes_per_state   = 0;
    std::size_t warm_hint_bytes_per_state    = 0;
    Hash128 kv_abi_fingerprint{};

    [[nodiscard]] std::uint32_t slot_index(std::uint32_t stream_id, std::uint32_t group = 0) const;
};

[[nodiscard]] CompiledContextSchema compile_schema(const ContextSchema& schema);

} // namespace ninfer::context
