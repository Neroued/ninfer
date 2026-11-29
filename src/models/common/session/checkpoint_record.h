#pragma once

#include "models/common/context/checkpoint_store.h"
#include "models/common/context/snapshot.h"
#include "runtime/contract/execution.h"

#include <cstdint>
#include <memory>

namespace ninfer::models::session {

template <class ContinuationMetadata>
struct CheckpointRecord {
    context::ContextSnapshot<ContinuationMetadata> snapshot;
    runtime::CheckpointRole role;
    runtime::CheckpointOrigin origin = runtime::CheckpointOrigin::Semantic;
    SharedCandidateEvidence evidence = SharedCandidateEvidence::None;

    mutable std::weak_ptr<const runtime::RecoveryWork> recovery_work_cache;

    [[nodiscard]] std::uint32_t frontier() const {
        return snapshot.continuation().metadata.main_frontier;
    }
};

template <class ContinuationMetadata>
using CheckpointStoreFor = context::CheckpointStore<CheckpointRecord<ContinuationMetadata>>;

} // namespace ninfer::models::session
