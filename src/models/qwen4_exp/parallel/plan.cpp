#include "models/qwen4_exp/parallel/plan.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ninfer::models::qwen4_exp {
namespace {

struct ResolvedPleChoice {
    ple::Placement placement = ple::Placement::Disk;
    bool sharded             = false;
};

ResolvedPleChoice resolve_ple_choice(PlePlacementPolicy policy, std::uint32_t world_size,
                                     std::uint32_t tp_size, bool owns_ple) {
    if (!owns_ple) return {ple::Placement::Disk, false};
    switch (policy) {
    case PlePlacementPolicy::Auto:
        if (world_size == 1) return {ple::Placement::Disk, false};
        if (tp_size > 1) return {ple::Placement::Device, true};
        return {ple::Placement::Device, false};
    case PlePlacementPolicy::Disk:
        return {ple::Placement::Disk, false};
    case PlePlacementPolicy::DeviceReplicated:
        return {ple::Placement::Device, false};
    case PlePlacementPolicy::DeviceSharded:
        return {ple::Placement::Device, tp_size > 1};
    }
    throw std::invalid_argument("unknown PlePlacementPolicy");
}

RankPlan build_rank_plan(const ModelDefinition& definition, const distributed::RankIdentity& id,
                         std::uint32_t world_size, std::uint32_t replica_id,
                         std::uint32_t domain_id, distributed::StageLayerRange stage_layers,
                         PlePlacementPolicy ple_policy, MtpExpertPolicy mtp_policy) {
    const auto& c         = definition.config().text;
    const auto& w         = definition.weights();
    const auto tp_size    = id.tp.size;
    const auto tp_rank    = id.tp.rank;
    const auto ep_size    = id.ep.size;
    const auto ep_rank    = id.ep.rank;
    const auto pp_size    = id.pp.size;
    const auto pp_rank    = id.pp.rank;
    const auto vtp_size   = id.vocab_tp.size;
    const auto vtp_rank   = id.vocab_tp.rank;
    const bool coupled_ep = ep_size > tp_size;
    const auto mtp_ep_size =
        (coupled_ep && mtp_policy == MtpExpertPolicy::ReplicaLocal) ? tp_size : ep_size;
    const auto mtp_ep_rank =
        (coupled_ep && mtp_policy == MtpExpertPolicy::ReplicaLocal) ? tp_rank : ep_rank;

    RankPlan p;
    p.rank           = id.rank;
    p.world_size     = world_size;
    p.size           = tp_size;
    p.tp_rank        = tp_rank;
    p.ep_rank        = ep_rank;
    p.ep_size        = ep_size;
    p.dp_rank        = id.dp.rank;
    p.dp_size        = id.dp.size;
    p.pp_rank        = pp_rank;
    p.pp_size        = pp_size;
    p.vocab_tp_rank  = vtp_rank;
    p.vocab_tp_size  = vtp_size;
    p.mtp_ep_rank    = mtp_ep_rank;
    p.mtp_ep_size    = mtp_ep_size;
    p.replica_id     = replica_id;
    p.domain_id      = domain_id;
    p.layer_begin    = stage_layers.begin;
    p.layer_end      = stage_layers.end;
    p.owns_embedding = (pp_rank == 0);
    p.owns_vision    = w.vision.has_value() && (pp_rank == 0);
    p.owns_ple       = (stage_layers.begin <= c.ple.layer && c.ple.layer < stage_layers.end);
    p.owns_head      = (pp_rank + 1 == pp_size);
    p.owns_mtp       = w.mtp.has_value() && (pp_rank + 1 == pp_size);

    const auto ple_choice = resolve_ple_choice(ple_policy, world_size, tp_size, p.owns_ple);
    p.ple_placement       = ple_choice.placement;
    p.ple_sharded         = ple_choice.sharded;

    p.gdn_keys    = partition_range(c.gdn.key_heads, tp_size, tp_rank);
    p.gdn_values  = partition_range(c.gdn.value_heads, tp_size, tp_rank);
    p.qsa_queries = partition_range(c.qsa.query_heads, tp_size, tp_rank);
    p.qsa_kv      = partition_range(c.qsa.kv_heads, tp_size, tp_rank);
    p.vocabulary  = p.owns_head ? partition_vocabulary_range(c.vocabulary, vtp_size, vtp_rank, 128)
                                : IndexRange{0, 0};
    if (p.owns_ple && p.ple_placement == ple::Placement::Device) {
        p.ple_shards = p.ple_sharded ? partition_range(c.ple.shards, tp_size, tp_rank)
                                     : IndexRange{0, c.ple.shards};
    } else {
        p.ple_shards = {0, 0};
    }
    p.shared_intermediate =
        coupled_ep ? c.moe.shared_intermediate
                   : partition_range(c.moe.shared_intermediate, tp_size, tp_rank).size;

    // Validate EP divisibility and build stage-local expert partitions.
    (void)partition_range(c.moe.experts, ep_size, ep_rank);
    const std::uint32_t tp_expert_parts = (ep_size < tp_size) ? (tp_size / ep_size) : 1U;
    const std::uint32_t tp_expert_rank  = tp_rank % tp_expert_parts;

    p.experts.resize(definition.expert_banks().size());
    const auto fill_bank = [&](std::size_t bank_index, std::size_t priority_layer,
                               std::uint32_t bank_ep_size, std::uint32_t bank_ep_rank) {
        auto& bank = p.experts.at(bank_index);
        const std::uint32_t bank_tp_parts =
            (bank_ep_size < tp_size) ? (tp_size / bank_ep_size) : 1U;
        const std::uint32_t bank_tp_rank = tp_rank % bank_tp_parts;
        bank.intermediate = partition_range(c.moe.intermediate, bank_tp_parts, bank_tp_rank);
        if (bank_ep_size == 1) {
            bank.ids.resize(c.moe.experts);
            std::iota(bank.ids.begin(), bank.ids.end(), 0U);
        } else if (priority_layer < w.text.layers.size()) {
            const auto placement = expert_placement_for_layer(
                c, static_cast<std::uint32_t>(priority_layer), bank_ep_size, tp_size, tp_rank);
            for (std::uint32_t e = 0; e < c.moe.experts; ++e) {
                for (auto owner : placement.entries[e].ep_ranks) {
                    if (owner == bank_ep_rank) {
                        bank.ids.push_back(e);
                        break;
                    }
                }
            }
        } else {
            for (std::uint32_t index = bank_ep_rank; index < c.moe.experts; index += bank_ep_size)
                bank.ids.push_back(index);
            std::sort(bank.ids.begin(), bank.ids.end());
        }
    };
    for (std::uint32_t layer = p.layer_begin; layer < p.layer_end; ++layer)
        fill_bank(w.text.layers[layer].moe.bank.index, layer, ep_size, ep_rank);
    if (p.owns_mtp) {
        fill_bank(w.mtp->layer.moe.bank.index, w.text.layers.size(), mtp_ep_size, mtp_ep_rank);
    }

    const auto vocab_rows = [&](WeightId param_id) {
        const auto& shape = definition.parameter(param_id).shape;
        const auto k      = shape.at(1);
        const auto r      = p.vocabulary;
        ParameterAssembly a;
        a.shape = {r.size, k};
        a.slices.push_back({param_id, r.begin, 0, r.size, k, 0, 0});
        a.bindings.push_back({param_id, {r.size, k}, 0, std::uint64_t(r.size) * k});
        p.assemblies.push_back(std::move(a));
    };

    if (tp_size == 1) {
        if (vtp_size > 1) {
            if (p.owns_head) vocab_rows(w.text.head);
            if (p.owns_mtp) vocab_rows(w.mtp->head);
        }
        return p;
    }

    const auto rows = [&](std::initializer_list<std::pair<WeightId, bool>> parameters) {
        ParameterAssembly a;
        std::uint64_t n = 0, k = 0;
        for (const auto& [param_id, split] : parameters) {
            const auto& shape = definition.parameter(param_id).shape;
            k                 = shape.at(1);
            const auto r      = partition_range(dimension(shape[0]), split ? tp_size : 1,
                                                split ? tp_rank : 0);
            a.slices.push_back({param_id, r.begin, 0, r.size, k, n, 0});
            a.bindings.push_back({param_id, {r.size, k}, n * k, (n + r.size) * k});
            n += r.size;
        }
        a.shape = {n, k};
        p.assemblies.push_back(std::move(a));
    };
    const auto columns = [&](WeightId param_id) {
        const auto& shape = definition.parameter(param_id).shape;
        const auto n      = shape.size() == 1 ? 1 : shape.at(0);
        const auto r      = partition_range(dimension(shape.back()), tp_size, tp_rank);
        ParameterAssembly a;
        a.shape = shape.size() == 1 ? artifact::Shape{r.size} : artifact::Shape{n, r.size};
        a.slices.push_back({param_id, 0, r.begin, n, r.size});
        a.bindings.push_back({param_id, a.shape, 0, n * r.size});
        p.assemblies.push_back(std::move(a));
    };
    const auto block = [&](const BlockWeights& b, bool mtp) {
        if (const auto* g = std::get_if<GdnWeights>(&b.mixer)) {
            rows({{g->query, true}, {g->key, true}, {g->value, true}, {g->z, true}});
            rows({{g->a, true}, {g->b, true}});
            columns(g->a_log);
            columns(g->dt_bias);
            columns(g->output);
            ParameterAssembly conv;
            const auto k         = c.gdn.conv_channels() / tp_size;
            conv.shape           = {c.gdn.conv_width, k};
            std::uint64_t source = 0, destination = 0;
            for (const auto width : {c.gdn.key_width(), c.gdn.key_width(), c.gdn.value_width()}) {
                conv.slices.push_back({g->convolution, 0, source + tp_rank * (width / tp_size),
                                       c.gdn.conv_width, width / tp_size, 0, destination});
                source += width;
                destination += width / tp_size;
            }
            conv.bindings.push_back({g->convolution, conv.shape, 0, c.gdn.conv_width * k});
            p.assemblies.push_back(std::move(conv));
        } else {
            const auto& q = std::get<QsaWeights>(b.mixer);
            if (mtp)
                rows({{q.key, true},
                      {q.value, true},
                      {q.index_key, false},
                      {q.query, true},
                      {q.gate, true},
                      {q.index_query, false}});
            else {
                rows({{q.query, true}, {q.gate, true}});
                rows(
                    {{q.key, true}, {q.value, true}, {q.index_query, false}, {q.index_key, false}});
            }
            columns(q.output);
        }
        const auto& m           = b.moe;
        const bool shard_shared = mtp ? (mtp_ep_size <= tp_size) : !coupled_ep;
        rows({{m.router, false}, {m.shared_score, false}});
        if (shard_shared) {
            rows({{m.shared_gate, true}, {m.shared_up, true}});
            columns(m.shared_down);
        } else {
            rows({{m.shared_gate, false}, {m.shared_up, false}});
        }
    };
    for (std::uint32_t layer = p.layer_begin; layer < p.layer_end; ++layer)
        block(w.text.layers[layer], false);
    if (p.owns_head && vtp_size > 1) vocab_rows(w.text.head);
    if (p.owns_mtp) {
        block(w.mtp->layer, true);
        if (vtp_size > 1) vocab_rows(w.mtp->head);
    }
    return p;
}

} // namespace

ExpertPlacementTable expert_placement_for_layer(const TextConfig& c, std::uint32_t global_layer,
                                                std::uint32_t ep_size, std::uint32_t tp_size,
                                                std::uint32_t tp_rank) {
    if (!ep_size) throw std::invalid_argument("expert_placement_for_layer: ep_size must be > 0");
    (void)partition_range(c.moe.experts, ep_size, 0);
    const std::uint32_t tp_expert_parts = (ep_size < tp_size) ? (tp_size / ep_size) : 1U;
    const std::uint32_t tp_expert_rank  = tp_rank % tp_expert_parts;
    const auto inter = partition_range(c.moe.intermediate, tp_expert_parts, tp_expert_rank);

    ExpertPlacementTable table;
    table.expert_count      = c.moe.experts;
    table.intermediate_size = c.moe.intermediate;
    table.ep_size           = ep_size;
    table.entries.resize(c.moe.experts);
    const auto priority = global_layer < c.layers.size()
                              ? default_expert_priority(c, global_layer)
                              : std::span<const std::uint32_t>{};
    for (std::uint32_t index = 0; index < c.moe.experts; ++index) {
        const std::uint32_t expert_id = priority.empty() ? index : priority[index];
        const std::uint32_t owner     = index % ep_size;
        table.entries.at(expert_id)   = ExpertPlacementEntry{
            .logical_expert = expert_id, .intermediate = inter, .ep_ranks = {owner}};
    }
    validate_expert_placement(table);
    return table;
}

RankPlan plan_single_rank(const ModelDefinition& definition, PlePlacementPolicy ple_policy) {
    const auto total_layers = static_cast<std::uint32_t>(definition.config().text.layers.size());
    distributed::RankIdentity id;
    id.rank = 0;
    id.tp   = {0, 1};
    id.ep   = {0, 1};
    id.dp   = {0, 1};
    id.pp       = {0, 1};
    id.adp      = {0, 1};
    id.vocab_tp = {0, 1};
    return build_rank_plan(definition, id, 1, 0, 0, {0, total_layers}, ple_policy,
                           MtpExpertPolicy::Auto);
}

ParallelPlan plan_parallel(const ModelDefinition& definition, const DeploymentOptions& deployment,
                           PlePlacementPolicy ple_policy) {
    const auto& c           = definition.config().text;
    const auto& o           = deployment.parallel;
    const auto world        = static_cast<std::uint32_t>(deployment.ranks.size());
    const auto total_layers = static_cast<std::uint32_t>(c.layers.size());

    validate_parallel_geometry(o, world);
    if (o.adp != 1)
        throw std::invalid_argument("Qwen4Exp requires ADP=1 (GDN/QSA heads use TP sharding)");
    if (o.pp > total_layers)
        throw std::invalid_argument("Qwen4Exp PP stages exceed layer count");
    if (o.pp > 1 && o.ep > o.tp)
        throw std::invalid_argument(
            "Qwen4Exp does not combine PP>1 with cross-replica EP>TP");
    if (o.pp > 1 && definition.options().mtp())
        throw std::invalid_argument("Qwen4Exp pipeline parallelism requires --spec none");

    std::vector<distributed::StageLayerRange> stage_layers;
    stage_layers.reserve(o.pp);
    std::uint32_t ple_stage = 0;
    for (std::uint32_t s = 0; s < o.pp; ++s) {
        const auto range = partition_pipeline_layers(total_layers, o.pp, s, o.stage_layers);
        stage_layers.push_back({range.begin, range.begin + range.size});
        if (range.begin <= c.ple.layer && c.ple.layer < range.begin + range.size) ple_stage = s;
    }

    ParallelPlan out;
    out.topology = distributed::build_cluster_topology(deployment, stage_layers);

    const auto vtp = resolved_vocab_tp(o);
    // Register Compute & Pipeline roles; PLE Transfer role is attached explicitly below ONLY when
    // DeviceSharded so its Transfer CUDA stream NEVER contends with Compute stream NCCL comms!
    distributed::add_standard_roles(out.topology,
                                    {.include_tensor     = o.tp > 1,
                                     .include_expert     = o.ep > 1,
                                     .include_attention  = false,
                                     .include_vocabulary = vtp > 1,
                                     .include_context    = false,
                                     .include_pipeline   = o.pp > 1,
                                     .include_vision     = definition.options().vision && o.tp > 1,
                                     .include_ple        = false});

    const auto ple_choice = resolve_ple_choice(ple_policy, world, o.tp, true);
    if (ple_choice.sharded && o.tp > 1) {
        for (const auto& rep : out.topology.replicas) {
            const auto span = rep.stage_ranks(ple_stage);
            std::vector<distributed::RankId> members(span.begin(), span.end());
            (void)out.topology.add_role("ple", std::move(members), distributed::GroupUsage::General,
                                        distributed::StreamDomain::Transfer);
        }
    }

    out.ranks.reserve(world);
    for (const auto& id : out.topology.ranks) {
        const auto& rep = out.topology.replica_of(id.rank);
        const auto& dom = out.topology.domain_of_rank(id.rank);
        out.ranks.push_back(build_rank_plan(definition, id, world, rep.replica_id, dom.domain_id,
                                            stage_layers.at(id.pp.rank), ple_policy,
                                            o.mtp_expert_policy));
    }

    // Validate 128-aligned vocabulary coverage across every vocabulary group (or single-rank head).
    if (vtp <= 1) {
        for (const auto& rep : out.topology.replicas)
            for (auto r : rep.stage_ranks(o.pp - 1))
                validate_vocabulary_partition(c.vocabulary, {&out.ranks.at(r).vocabulary, 1}, 128);
    } else {
        for (const auto& role : out.topology.roles) {
            if (role.role != "vocabulary") continue;
            std::vector<IndexRange> vocab_slices;
            for (auto r : out.topology.group(role.group).members)
                vocab_slices.push_back(out.ranks.at(r).vocabulary);
            validate_vocabulary_partition(c.vocabulary, vocab_slices, 128);
        }
    }

    // Compute deterministic plan identity combining topology digest and exact weight/expert layout.
    std::uint64_t identity = out.topology.compute_digest();
    const auto mix         = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) {
            identity ^= (value >> (i * 8)) & 255;
            identity *= 1099511628211ULL;
        }
    };
    for (const auto byte : definition.artifact_id()) mix(std::to_integer<unsigned>(byte));
    mix(world);
    mix(o.tp);
    mix(o.ep);
    mix(o.dp);
    mix(o.pp);
    mix(static_cast<std::uint64_t>(ple_policy));
    mix(definition.options().vision);
    mix(static_cast<std::uint64_t>(definition.options().purpose));
    mix(static_cast<std::uint64_t>(definition.options().speculative));
    mix(static_cast<std::uint64_t>(definition.options().proposal_head));
    for (const auto& rank : out.ranks) {
        mix(rank.rank);
        mix(rank.layer_begin);
        mix(rank.layer_end);
        mix(static_cast<std::uint64_t>(rank.ple_placement));
        mix(rank.ple_sharded ? 1ULL : 0ULL);
        mix(rank.ple_shards.begin);
        mix(rank.ple_shards.size);
        mix(rank.vocabulary.begin);
        mix(rank.vocabulary.size);
        for (const auto& bank : rank.experts) {
            mix(bank.intermediate.begin);
            mix(bank.intermediate.size);
            for (auto expert : bank.ids) mix(expert);
        }
        for (const auto& a : rank.assemblies) {
            for (auto dim : a.shape) mix(dim);
            for (const auto& s : a.slices) {
                mix(s.parameter.index);
                mix(s.row);
                mix(s.column);
                mix(s.rows);
                mix(s.columns);
                mix(s.destination_row);
                mix(s.destination_column);
            }
        }
    }
    out.topology.plan = identity ? identity : 1;
    out.topology.validate(deployment);
    return out;
}

} // namespace ninfer::models::qwen4_exp
