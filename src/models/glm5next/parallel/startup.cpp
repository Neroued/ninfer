#include "models/glm5next/parallel/startup.h"

#include "models/glm5next/startup.h"

#include <algorithm>

namespace ninfer::models::glm5next {

ParallelStartup::ParallelStartup(const artifact::Reader& reader, const EngineOptions& options)
    : definition_(read_definition(reader, load_options(options))),
      parallel_(plan_parallel(*definition_, *options.deployment)),
      index_format_(index_format_from_environment()) {}

Frontend ParallelStartup::frontend(const EngineOptions& options) const {
    return create_frontend(*definition_, options);
}

std::vector<distributed::wire::Bytes> ParallelStartup::requests(const EngineOptions& options,
                                                                bool narrow_targets) const {
    std::vector<distributed::wire::Bytes> payloads;
    const auto tp      = parallel_.ranks.front().size;
    const auto batches = make_batch_execution_spec(
        options.max_concurrency, tp,
        options.use_cuda_graph && options.purpose == EnginePurpose::Generation);
    const auto control =
        std::find_if(parallel_.ranks.begin(), parallel_.ranks.end(), [&](const auto& r) {
            return parallel_.topology.rank(r.rank).node == options.deployment->coordinator_node;
        });
    const auto media = options.enable_vision ? options.media_live_bytes : 0;
    for (const auto& rank : parallel_.ranks) {
        const bool control_owner = control != parallel_.ranks.end() && control->rank == rank.rank;
        distributed::wire::Encoder out;
        encode_rank_load(out, {.artifact               = definition_->artifact_id(),
                               .rank                   = rank,
                               .options                = options,
                               .batches                = batches,
                               .index_format           = index_format_,
                               .host_reservation_bytes = control_owner ? media : 0,
                               .control_owner          = control_owner,
                               .narrow_dflash_targets  = narrow_targets});
        payloads.push_back(std::move(out).take());
    }
    return payloads;
}

bool ParallelStartup::narrow_targets(const EngineOptions& options) const noexcept {
    return can_narrow_dflash_targets(options);
}

std::vector<distributed::wire::Bytes>
ParallelStartup::reconfigure_requests(const EngineOptions&, bool narrow) const {
    return std::vector<distributed::wire::Bytes>(
        parallel_.ranks.size(), distributed::wire::Bytes{std::byte(narrow ? 1 : 0)});
}

void ParallelStartup::resolve(std::span<const distributed::wire::Payload> descriptions,
                              EngineOptions& options) {
    ranks_.clear();
    for (const auto& bytes : descriptions) {
        distributed::wire::Decoder in(bytes);
        ranks_.push_back(decode_rank_resources(in));
        in.finish();
    }
    for (const auto& rep : parallel_.topology.replicas)
        (void)plan_group_context(parallel_, ranks_, rep.replica_id);
    options.prefill_chunk                     = ranks_.front().shape.prefill_chunk;
    options.context_cache.host_capacity_bytes = 0;
    checkpoint_interval_                      = options.context_cache.checkpoint_interval;
}

PreparedSession ParallelStartup::session() const { return replica_session(0); }

PreparedSession ParallelStartup::replica_session(std::uint32_t replica_id) const {
    return prepare_session(definition_, prepare_context(parallel_, ranks_, replica_id),
                           checkpoint_interval_);
}

ParallelStartup::Codec ParallelStartup::codec() const { return replica_codec(0); }

ParallelStartup::Codec ParallelStartup::replica_codec(std::uint32_t replica_id) const {
    const auto& rep = parallel_.topology.replica(replica_id);
    return {*definition_, ranks_.at(rep.output_rank), parallel_.topology};
}

std::vector<RankSnapshot> ParallelStartup::observations() const {
    std::vector<RankSnapshot> result;
    for (const auto& rank : ranks_) result.push_back(rank.observation);
    return result;
}

std::vector<RankMemoryBudget> ParallelStartup::memory_budgets() const {
    std::vector<RankMemoryBudget> result;
    for (const auto& rank : ranks_) result.push_back(rank.budget);
    return result;
}

std::string ParallelStartup::prefill_signature(std::uint32_t chunk) const {
    return glm5next::prefill_signature(*definition_, chunk, parallel_.ranks.front().size,
                                       parallel_.ranks.front().ep_size);
}
} // namespace ninfer::models::glm5next
