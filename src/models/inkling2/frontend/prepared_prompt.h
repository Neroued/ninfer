#pragma once

#include "models/common/context/prefix.h"
#include "models/common/frontend/prefix_identity.h"
#include "models/inkling2/frontend/frontend.h"
#include "models/inkling2/frontend/output.h"

#include <memory>
#include <optional>
#include <vector>

namespace ninfer::models::inkling2 {

using models::frontend::InputPrefixView;
using models::frontend::MediaInputIdentity;
using models::frontend::complete_input_frontier;

struct PromptIdentity {
    bool reusable = true;
    std::optional<models::frontend::RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<MediaInputIdentity> media;
};

struct PreparedPromptData : models::frontend::PromptData {
    PromptIdentity identity;
    PreparedOutput output;
    SamplingPreset sampling;
    std::vector<std::shared_ptr<const models::frontend::PreparedMediaPayload>> media_payloads;
    mutable context::PrefixFingerprints prefix_fingerprints;

    [[nodiscard]] InputPrefixView prefix_view() const noexcept {
        return {token_ids, identity.media};
    }
};

class PreparedPromptAccess {
public:
    static const PreparedPromptData& view(const PreparedPrompt& prompt);
    static PreparedPromptData take(PreparedPrompt&& prompt);
};

} // namespace ninfer::models::inkling2
