#pragma once

#include "runtime/domain/step_contract.h"

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninfer::runtime::domain {

// Coordinates CausalScoring (`score_tokens()`) across a multi-replica ExecutionDomain.
// Preserves the public Engine's serial scoring semantics on the primary replica (index 0) while
// automatically dispatching matching lightweight `auto_retire = true` ZeroSource steps on all
// coupled EP peer replicas (indices 1..M-1) so collective MoE layers complete cleanly without
// hanging or paying extra ResultReady -> Commit RTTs!
template <class PrimaryScorer, class PeerService>
class DomainScoringCoordinator {
public:
    DomainScoringCoordinator(PrimaryScorer& primary, std::vector<PeerService*> coupled_peers = {})
        : primary_(primary), peers_(std::move(coupled_peers)) {}

    template <class PreparedPrompt>
    [[nodiscard]] std::vector<float> score_serial(PreparedPrompt prompt,
                                                  std::uint32_t first_target) {
        // Primary replica runs the scoring chunks; each time the primary submits a collective
        // compute chunk, `notify_collective_chunk()` dispatches lightweight ZeroSource steps to
        // all coupled peers so every EP rank participates in exact submit_seq order!
        return primary_.score_with_peer_hook(
            std::move(prompt), first_target,
            [this](std::uint32_t layer_step_count) { dispatch_peer_zero_sources(layer_step_count); });
    }

    void dispatch_peer_zero_sources(std::uint32_t count = 1) {
        for (std::uint32_t step = 0; step < count; ++step) {
            ReplicaStepDecision decision;
            decision.mode        = StepMode::ZeroSource;
            decision.auto_retire = true;
            for (auto* peer : peers_) {
                if (!peer) throw std::logic_error("null peer in DomainScoringCoordinator");
                decision.replica_id = peer->replica_id();
                peer->submit_zero_source(decision);
            }
        }
    }

    [[nodiscard]] std::size_t coupled_peer_count() const noexcept { return peers_.size(); }

private:
    PrimaryScorer& primary_;
    std::vector<PeerService*> peers_;
};

} // namespace ninfer::runtime::domain
