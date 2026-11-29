#include "models/glm5next/parallel/plan.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace ninfer::models::glm5next {
namespace {

std::uint32_t dimension(std::uint64_t value) {
    if (value > UINT32_MAX) throw artifact::ArtifactError("GLM parallel dimension exceeds uint32");
    return static_cast<std::uint32_t>(value);
}

std::uint32_t vocabulary_alignment(std::uint32_t vocabulary, std::uint32_t tp_size) noexcept {
    if (tp_size <= 1) return 1U;
    return (vocabulary >= 128U * tp_size && vocabulary % 128U == 0) ? 128U : 1U;
}

RankPlan build_rank_plan(const ModelDefinition& definition, const distributed::RankIdentity& id,
                         std::uint32_t world_size, std::uint32_t replica_id,
                         std::uint32_t domain_id, distributed::StageLayerRange stage_layers,
                         MtpExpertPolicy mtp_policy) {
    const auto& c         = definition.config().text;
    const auto& w         = definition.weights();
    const auto tp_size    = id.tp.size;
    const auto tp_rank    = id.tp.rank;
    const auto ep_size    = id.ep.size;
    const auto ep_rank    = id.ep.rank;
    const auto pp_size    = id.pp.size;
    const auto pp_rank    = id.pp.rank;
    const auto adp_size   = id.adp.size;
    const auto adp_rank   = id.adp.rank;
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
    p.adp_rank       = adp_rank;
    p.adp_size       = adp_size;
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
    p.owns_head      = (pp_rank + 1 == pp_size);
    p.owns_mtp       = w.mtp.has_value() && (pp_rank + 1 == pp_size);
    p.owns_draft     = w.draft.has_value() && (pp_rank + 1 == pp_size);

    p.kda_heads        = partition_range(c.kda.heads, tp_size, tp_rank);
    const auto v_align = vocabulary_alignment(c.vocabulary, vtp_size);
    p.vocabulary =
        p.owns_head ? partition_vocabulary_range(c.vocabulary, vtp_size, vtp_rank, v_align)
                    : IndexRange{0, 0};
    p.dense_intermediate = partition_range(c.dense_intermediate, tp_size, tp_rank);
    // When DistributedMoeBackend handles MoE layers (ep > tp), keep the shared expert unsharded
    // so execute() returns semantically complete FFN output without a redundant TP reduce_output().
    p.shared_intermediate =
        coupled_ep ? IndexRange{0, dimension(c.moe.shared_intermediate())}
                   : partition_range(dimension(c.moe.shared_intermediate()), tp_size, tp_rank);
    if (const auto& draft = definition.config().draft; draft && p.owns_draft) {
        p.draft = {partition_range(c.hidden, tp_size, tp_rank),
                   partition_range(draft->attention.num_attention_heads, tp_size, tp_rank),
                   partition_range(draft->attention.num_key_value_heads, tp_size, tp_rank),
                   partition_range(draft->intermediate_size, tp_size, tp_rank)};
    }

    const auto main_placement = expert_placement_for_layer(c, ep_size, tp_size, tp_rank);
    const auto main_experts   = expert_partition_for_rank(main_placement, ep_rank);

    p.experts.resize(definition.expert_banks().size());
    for (std::uint32_t layer = p.layer_begin; layer < p.layer_end; ++layer) {
        if (const auto* m = std::get_if<MoeWeights>(&w.text.layers[layer].ffn)) {
            p.experts.at(m->bank.index) = main_experts;
        }
    }
    if (p.owns_mtp) {
        const auto mtp_place = expert_placement_for_layer(c, mtp_ep_size, tp_size, tp_rank);
        p.experts.at(w.mtp->moe.bank.index) = expert_partition_for_rank(mtp_place, mtp_ep_rank);
    }

    const auto vocab_rows = [&](WeightId wid) {
        const auto& shape = definition.parameter(wid).shape;
        const auto k      = shape.at(1);
        const auto r      = p.vocabulary;
        ParameterAssembly a;
        a.shape = {r.size, k};
        a.slices.push_back({wid, r.begin, 0, r.size, k, 0, 0});
        a.bindings.push_back({wid, {r.size, k}, 0, std::uint64_t(r.size) * k});
        p.assemblies.push_back(std::move(a));
    };

    if (tp_size == 1) {
        if (vtp_size > 1) {
            if (p.owns_head) vocab_rows(w.text.head);
            if (p.owns_mtp) vocab_rows(w.mtp->head);
            if (p.owns_draft) vocab_rows(w.draft->output_head);
        }
        return p;
    }

    const auto rows =
        [&](std::initializer_list<std::pair<WeightId, bool>> weights) -> ParameterAssembly& {
        ParameterAssembly a;
        std::uint64_t n = 0, k = 0;
        for (const auto& [wid, split] : weights) {
            const auto& shape = definition.parameter(wid).shape;
            k                 = shape.at(1);
            const auto r =
                partition_range(dimension(shape.at(0)), split ? tp_size : 1, split ? tp_rank : 0);
            a.slices.push_back({wid, r.begin, 0, r.size, k, n, 0});
            a.bindings.push_back({wid, {r.size, k}, n * k, (n + r.size) * k});
            n += r.size;
        }
        a.shape = {n, k};
        p.assemblies.push_back(std::move(a));
        return p.assemblies.back();
    };
    const auto columns = [&](WeightId wid) {
        const auto& shape = definition.parameter(wid).shape;
        const auto n      = shape.size() == 1 ? 1 : shape.at(0);
        const auto r      = partition_range(dimension(shape.back()), tp_size, tp_rank);
        ParameterAssembly a;
        a.shape = shape.size() == 1 ? artifact::Shape{r.size} : artifact::Shape{n, r.size};
        a.slices.push_back({wid, 0, r.begin, n, r.size});
        a.bindings.push_back({wid, a.shape, 0, n * r.size});
        p.assemblies.push_back(std::move(a));
    };
    const auto dense = [&](const DenseWeights& d) {
        rows({{d.gate, true}, {d.up, true}});
        columns(d.down);
    };
    for (std::uint32_t layer_idx = p.layer_begin; layer_idx < p.layer_end; ++layer_idx) {
        const auto& layer = w.text.layers[layer_idx];
        if (const auto* k = std::get_if<KdaWeights>(&layer.mixer)) {
            rows({{k->query, true}, {k->key, true}, {k->value, true}});
            rows({{k->beta, true}, {k->forget_a, false}, {k->gate_a, false}});
            rows({{k->forget_b, true}});
            rows({{k->gate_b, true}});
            columns(k->output);
            columns(k->a_log);
            columns(k->dt_bias);
            ParameterAssembly conv;
            const auto width = c.kda.width();
            const auto local = width / tp_size;
            conv.shape       = {c.kda.conv_width, 3 * local};
            for (std::uint64_t field = 0; field < 3; ++field)
                conv.slices.push_back({k->convolution, 0, field * width + tp_rank * local,
                                       c.kda.conv_width, local, 0, field * local});
            conv.bindings.push_back(
                {k->convolution, conv.shape, 0, std::uint64_t(c.kda.conv_width) * 3 * local});
            p.assemblies.push_back(std::move(conv));
        }
        if (const auto* d = std::get_if<DenseWeights>(&layer.ffn))
            dense(*d);
        else if (!coupled_ep)
            dense(std::get<MoeWeights>(layer.ffn).shared);
    }
    if (p.owns_head && vtp_size > 1) vocab_rows(w.text.head);
    if (p.owns_mtp) {
        if (mtp_ep_size <= tp_size) dense(w.mtp->moe.shared);
        if (vtp_size > 1) vocab_rows(w.mtp->head);
    }
    if (p.owns_draft) {
        rows({{w.draft->feature_projection, true}});
        for (const auto& layer : w.draft->layers) {
            const auto& a    = layer.attention;
            auto& projection = rows({{a.key, true}, {a.value, true}, {a.query, true}});
            auto key         = projection.bindings[0];
            auto value       = projection.bindings[1];
            key.parameter    = a.context_key;
            value.parameter  = a.context_value;
            projection.bindings.push_back(std::move(key));
            projection.bindings.push_back(std::move(value));
            columns(a.output);
            dense(layer.mlp);
        }
        if (vtp_size > 1) vocab_rows(w.draft->output_head);
    }
    return p;
}

} // namespace

ExpertPlacementTable expert_placement_for_layer(const TextConfig& c, std::uint32_t ep_size,
                                                std::uint32_t tp_size, std::uint32_t tp_rank) {
    const std::uint32_t tp_expert_parts = (ep_size < tp_size) ? (tp_size / ep_size) : 1U;
    const std::uint32_t tp_expert_rank  = tp_rank % tp_expert_parts;
    return make_uniform_expert_placement(c.moe.experts, c.moe.intermediate, ep_size,
                                         tp_expert_parts, tp_expert_rank);
}

RankPlan plan_single_rank(const ModelDefinition& definition) {
    distributed::RankIdentity id;
    const auto total_layers = static_cast<std::uint32_t>(definition.config().text.layers.size());
    return build_rank_plan(definition, id, 1, 0, 0, {0, total_layers}, MtpExpertPolicy::Auto);
}

ParallelPlan plan_parallel(const ModelDefinition& definition, const DeploymentOptions& deployment) {
    const auto& o           = deployment.parallel;
    const auto& c           = definition.config().text;
    const auto total_layers = static_cast<std::uint32_t>(c.layers.size());
    if (!o.pp || o.pp > total_layers)
        throw std::invalid_argument("GLM5Next PP stage count must be in [1, total_layers]");

    std::vector<distributed::StageLayerRange> stage_layers(o.pp);
    for (std::uint32_t stage = 0; stage < o.pp; ++stage) {
        const auto r        = partition_pipeline_layers(total_layers, o.pp, stage, o.stage_layers);
        stage_layers[stage] = {r.begin, r.begin + r.size};
    }

    ParallelPlan out;
    out.topology = distributed::build_cluster_topology(deployment, stage_layers);

    distributed::StandardRoleOptions role_opts;
    role_opts.include_tensor     = true;
    role_opts.include_expert     = true;
    role_opts.include_attention  = true;
    role_opts.include_vocabulary = true;
    role_opts.include_vision     = definition.weights().vision.has_value();
    role_opts.include_context    = (o.adp > 1);
    role_opts.include_ple        = false;
    role_opts.include_pipeline   = (o.pp > 1);
    distributed::add_standard_roles(out.topology, role_opts);

    const auto world_size = static_cast<std::uint32_t>(out.topology.ranks.size());
    out.ranks.reserve(world_size);
    for (const auto& id : out.topology.ranks) {
        const auto& rep    = out.topology.replica_of(id.rank);
        const auto& domain = out.topology.domain_of_replica(rep.replica_id);
        out.ranks.push_back(build_rank_plan(definition, id, world_size, rep.replica_id,
                                            domain.domain_id, stage_layers.at(id.pp.rank),
                                            o.mtp_expert_policy));
    }

    const auto vtp     = resolved_vocab_tp(o);
    const auto v_align = vocabulary_alignment(c.vocabulary, vtp);
    if (vtp <= 1) {
        for (const auto& rep : out.topology.replicas)
            for (auto r : rep.stage_ranks(o.pp - 1))
                validate_vocabulary_partition(c.vocabulary, {&out.ranks.at(r).vocabulary, 1}, 1);
    } else {
        for (const auto& role : out.topology.roles) {
            if (role.role != "vocabulary") continue;
            std::vector<IndexRange> vocab_slices;
            for (auto r : out.topology.group(role.group).members)
                vocab_slices.push_back(out.ranks.at(r).vocabulary);
            validate_vocabulary_partition(c.vocabulary, vocab_slices, v_align);
        }
    }

    // Mix artifact + topology + rank-local placement into a deterministic plan identity.
    std::uint64_t identity = out.topology.compute_digest();
    const auto mix         = [&](std::uint64_t value) {
        for (unsigned i = 0; i < 8; ++i) {
            identity ^= (value >> (i * 8)) & 255;
            identity *= 1099511628211ULL;
        }
    };
    for (const auto byte : definition.artifact_id()) mix(std::to_integer<unsigned>(byte));
    mix(definition.options().vision);
    mix(static_cast<std::uint64_t>(definition.options().purpose));
    mix(static_cast<std::uint64_t>(definition.options().speculative));
    mix(static_cast<std::uint64_t>(definition.options().proposal_head));
    for (const auto& rank : out.ranks) {
        mix(rank.rank);
        mix(rank.layer_begin);
        mix(rank.layer_end);
        mix(rank.vocabulary.begin);
        mix(rank.vocabulary.size);
        for (const auto& bank : rank.experts) {
            mix(bank.intermediate.begin);
            mix(bank.intermediate.size);
            for (auto expert : bank.ids) mix(expert);
        }
    }
    out.topology.plan = identity ? identity : 1;
    out.topology.validate(deployment);
    return out;
}

} // namespace ninfer::models::glm5next
