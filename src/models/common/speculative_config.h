#pragma once

#include "ninfer/model/registry.h"

#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninfer::models::common {

struct SpeculativeCapability {
    model::SpeculativeKind kind        = model::SpeculativeKind::None;
    bool present_in_artifact           = false;
    std::uint32_t default_draft_tokens = 0;
    std::uint32_t max_draft_tokens     = 0; // 0 = no component-imposed upper bound
};

// Validates and resolves `kind` and `draft_tokens` symmetrically against a model family's
// declared speculative capabilities. Any SpeculativeKind absent from `supported` fails closed.
inline void resolve_speculative_config(std::string_view instance_name,
                                       model::SpeculativeKind& kind, std::uint32_t& draft_tokens,
                                       std::span<const SpeculativeCapability> supported) {
    if (kind == model::SpeculativeKind::None) {
        draft_tokens = 0U;
        return;
    }
    for (const auto& cap : supported) {
        if (cap.kind != kind) { continue; }
        const auto name = model::speculative_kind_name(kind);
        if (!cap.present_in_artifact) {
            throw std::invalid_argument(
                std::string(instance_name) + ": --speculative " + std::string(name) +
                " requested but artifact has no " + std::string(name) + " component");
        }
        if (draft_tokens == 0U) { draft_tokens = cap.default_draft_tokens; }
        if (cap.max_draft_tokens > 0U && draft_tokens > cap.max_draft_tokens) {
            throw std::invalid_argument(
                std::string(instance_name) + ": --draft-tokens (" + std::to_string(draft_tokens) +
                ") exceeds " + std::string(name) + " maximum (" +
                std::to_string(cap.max_draft_tokens) + ")");
        }
        return;
    }
    std::string allowed = "none";
    for (const auto& cap : supported) {
        allowed += ", ";
        allowed += model::speculative_kind_name(cap.kind);
    }
    throw std::invalid_argument(std::string(instance_name) + ": --speculative " +
                                std::string(model::speculative_kind_name(kind)) +
                                " is unsupported (supported: " + allowed + ")");
}

} // namespace ninfer::models::common
