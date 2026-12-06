#pragma once

#include "core/linear_attention_state.h"
#include "core/cyclic_kv_cache.h"
#include "models/qwen4/state/continuation.h"
#include "models/qwen4/config.h"
#include "ninfer/ops/qsa.h"
#include "ninfer/ops/ple.h"

namespace ninfer::models::qwen4 {
struct QsaTailLayout {
    StateField raw_keys, first_rope;
};

struct StateLayout {
    StateImageLayout images;
    LinearAttentionStateLayout gdn;
    QsaTailLayout main_qsa;
    std::optional<StateField> ple_history;
    StateField sample_hidden;
    std::optional<StateField> conditioning;
    std::optional<QsaTailLayout> mtp_qsa;
    std::optional<CyclicKVCacheLayout> draft;
};

[[nodiscard]] StateLayout plan_state_image(const Config&, const GdnConfig&,
                                           LinearStateDType = LinearStateDType::Float32);

class StateViews {
public:
    StateViews(MemorySpan, const StateLayout&);

    [[nodiscard]] StateImageStorage& storage() { return storage_; }

    [[nodiscard]] const StateImageStorage& storage() const { return storage_; }

    [[nodiscard]] const LinearAttentionStateView& gdn() const { return gdn_; }

    [[nodiscard]] ops::QsaTailStateView main_tail(Tensor offsets) const;
    [[nodiscard]] ops::QsaTailStateView main_tail(std::uint32_t layer, Tensor offsets) const;
    [[nodiscard]] ops::QsaTailStateView mtp_tail(Tensor offsets) const;
    [[nodiscard]] ops::PleConvStateView ple(Tensor offsets) const;
    [[nodiscard]] StateFieldView sample_hidden(Tensor offsets) const;
    [[nodiscard]] Tensor sample_hidden(std::int64_t offset) const;
    [[nodiscard]] StateFieldView conditioning(Tensor offsets) const;
    [[nodiscard]] Tensor conditioning(std::int64_t offset) const;

    [[nodiscard]] const CyclicKVCacheView& draft() const;
    [[nodiscard]] CyclicKVCacheLayerView draft_layer(std::uint32_t layer,
                                                     const Tensor& offsets) const;

private:
    StateLayout layout_;
    StateImageStorage storage_;
    LinearAttentionStateView gdn_;
    std::optional<CyclicKVCacheView> draft_;
};
} // namespace ninfer::models::qwen4
