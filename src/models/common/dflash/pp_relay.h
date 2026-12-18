#pragma once

#include "common/dflash/config.h"
#include "ninfer/model/topology.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace ninfer::models::common::dflash {

// Stage-local plan for relaying DFlash target-layer features across PP stages.
// Planes in a stage's relay buffer [H, T_eff, outgoing_slots] BF16 are ordered by
// (owner_stage, target_idx): [0, incoming_slots) come from the previous PP stage
// and [incoming_slots, outgoing_slots) are captured locally on this stage.
struct DFlashPpRelayPlan {
    bool active            = false;
    bool is_first_stage    = true;
    bool is_last_stage     = true;
    bool is_swa_only       = false;
    bool relay_is_identity = true;

    std::uint32_t hidden_size    = 0;
    std::uint32_t swa_capacity   = 0;
    std::uint32_t total_targets  = 0;
    std::uint32_t incoming_slots = 0;
    std::uint32_t local_slots    = 0;
    std::uint32_t outgoing_slots = 0;

    // Indexed by global capture layer id [0, total_model_layers):
    // -1 if not captured on this stage, else plane index in [incoming_slots, outgoing_slots).
    std::vector<std::int32_t> layer_to_relay_slot;

    // Populated on the last PP stage (size == total_targets == outgoing_slots):
    // maps relay plane p -> target_layer_ids index.
    std::vector<std::uint32_t> relay_plane_to_target_idx;

    [[nodiscard]] bool needs_relay_buffer() const noexcept {
        return active && outgoing_slots > 0U;
    }

    [[nodiscard]] bool receives_from_prev() const noexcept {
        return active && !is_first_stage && incoming_slots > 0U;
    }

    [[nodiscard]] bool sends_to_next() const noexcept {
        return active && !is_last_stage && outgoing_slots > 0U;
    }

    [[nodiscard]] std::size_t incoming_bytes(std::size_t tokens) const noexcept {
        return receives_from_prev() ? static_cast<std::size_t>(incoming_slots) * hidden_size *
                                          tokens * sizeof(std::uint16_t)
                                    : 0U;
    }

    [[nodiscard]] std::size_t outgoing_bytes(std::size_t tokens) const noexcept {
        return sends_to_next() ? static_cast<std::size_t>(outgoing_slots) * hidden_size * tokens *
                                     sizeof(std::uint16_t)
                               : 0U;
    }

    [[nodiscard]] std::size_t buffer_bytes(std::size_t tokens) const noexcept {
        return needs_relay_buffer() ? static_cast<std::size_t>(outgoing_slots) * hidden_size *
                                          tokens * sizeof(std::uint16_t)
                                    : 0U;
    }

    [[nodiscard]] std::size_t max_prefill_relay_tokens(std::size_t max_prefill_tokens,
                                                       std::size_t max_batch) const noexcept;
};

[[nodiscard]] DFlashPpRelayPlan
build_dflash_pp_relay_plan(bool enable_dflash, const DFlashConfig& cfg, std::uint32_t hidden_size,
                           std::uint32_t total_model_layers, std::uint32_t capture_layer_offset,
                           const model::ExecutionTopology& topo, model::RankId rank,
                           std::uint32_t swa_capacity);

// Host plan for optionally clipping SWA-only long ragged prefills to each sequence's
// trailing swa_capacity tokens before capturing into the cross-stage relay buffer.
struct DFlashRaggedRelayWindow {
    bool clipped                  = false;
    bool contiguous               = true;
    std::int32_t src_tokens       = 0;
    std::int32_t total_tokens     = 0;
    std::int32_t max_seqlen       = 0;
    std::int32_t contiguous_begin = 0;
    std::vector<std::int32_t> clipped_cu;
    std::vector<std::int32_t> src_starts;
};

[[nodiscard]] DFlashRaggedRelayWindow
plan_dflash_ragged_relay_window(const DFlashPpRelayPlan& plan,
                                std::span<const std::int32_t> host_cu, std::int32_t max_seqlen);

} // namespace ninfer::models::common::dflash
