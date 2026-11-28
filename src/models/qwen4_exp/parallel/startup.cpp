#include "models/qwen4_exp/parallel/startup.h"
#include "runtime/observability/snapshot.h"

#include <algorithm>

namespace ninfer::models::qwen4_exp {

ParallelStartup::ParallelStartup(const artifact::Reader& reader, const EngineOptions& options)
    : definition_(read_definition(reader, load_options(options))),
      parallel_(plan_parallel(*definition_, *options.deployment, options.ple_placement)),
      batches_(std::make_shared<const BatchExecutionPlan>(make_batch_execution_spec(
          options.max_concurrency, 1,
          options.use_cuda_graph && options.purpose == EnginePurpose::Generation &&
              options.deployment->parallel.pp == 1 &&
              options.deployment->parallel.ep <= options.deployment->parallel.tp))) {}

qwen::Frontend ParallelStartup::frontend(const EngineOptions& options) const {
    return create_frontend(*definition_, options);
}

std::vector<distributed::wire::Bytes>
ParallelStartup::requests(const EngineOptions& options) const {
    std::vector<distributed::wire::Bytes> payloads;
    const auto control =
        std::find_if(parallel_.ranks.begin(), parallel_.ranks.end(), [&](const auto& r) {
            return parallel_.topology.rank(r.rank).node == options.deployment->coordinator_node;
        });
    const auto media = options.enable_vision ? options.media_live_bytes : 0;
    for (const auto& rank : parallel_.ranks) {
        const bool control_owner = control != parallel_.ranks.end() && control->rank == rank.rank;
        distributed::wire::Encoder out;
        encode_rank_load(out, {definition_->artifact_id(), rank, options, batches_->spec(),
                               control_owner ? media : 0, control_owner});
        payloads.push_back(std::move(out).take());
    }
    return payloads;
}

void ParallelStartup::resolve(std::span<const distributed::wire::Payload> descriptions,
                              EngineOptions& options) {
    ranks_.clear();
    for (const auto& bytes : descriptions) {
        distributed::wire::Decoder in(bytes);
        ranks_.push_back(decode_rank_execution(in));
        in.finish();
    }
    replica_plans_.clear();
    replica_plans_.reserve(parallel_.topology.replicas.size());
    for (const auto& rep : parallel_.topology.replicas)
        replica_plans_.push_back(plan_group_execution(parallel_, ranks_, rep.replica_id));
    plan_                                     = replica_plans_.front();
    options.prefill_chunk                     = plan_.session.shape.prefill_chunk;
    options.context_cache.host_capacity_bytes = 0;
}

PreparedSession ParallelStartup::session() const { return replica_session(0); }

ParallelStartup::Codec ParallelStartup::codec() const { return replica_codec(0); }

PreparedSession ParallelStartup::replica_session(std::uint32_t replica_id) const {
    return prepare_session(definition_, replica_plans_.at(replica_id).session);
}

ParallelStartup::Codec ParallelStartup::replica_codec(std::uint32_t replica_id) const {
    const auto& rep  = parallel_.topology.replica(replica_id);
    auto description = ranks_.at(rep.output_rank);
    description.session = replica_plans_.at(replica_id).session;
    return {*definition_, description, parallel_.topology};
}

std::string ParallelStartup::prefill_signature(std::uint32_t chunk) const {
    const auto& first = parallel_.ranks.front();
    return qwen4_exp::prefill_signature(*definition_, nullptr, chunk) +
           ";dp=" + std::to_string(first.dp_size) + ";pp=" + std::to_string(first.pp_size) +
           ";tp=" + std::to_string(first.size) + ";ep=" + std::to_string(first.ep_size);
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

} // namespace ninfer::models::qwen4_exp
