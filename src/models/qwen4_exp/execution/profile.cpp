#include "models/qwen4_exp/execution/profile.h"
#include "models/qwen4_exp/definition.h"
#include "models/qwen4_exp/parallel/plan.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/linear_split.h"

#include <array>

namespace ninfer::models::qwen4_exp::execution {
namespace {
class Describe {
public:
    Describe(const ModelDefinition& source, std::span<const BoundWeight> weights,
             std::span<const std::optional<moe::ExpertDescription>> experts)
        : source_(source), weights_(weights), experts_(experts) {}

    ops::WeightInput input(WeightId id) const { return weight_input(weights_, id); }

    ops::LinearProfile linear(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> inputs;
        for (const auto id : ids) inputs.push_back(input(id));
        return ops::describe_linear_weight(inputs);
    }

    ops::HcBf16MixProfile hc(const HcWeights& w) const {
        return {linear({w.down, w.injection.value()}), linear({w.up})};
    }

    ops::HcBf16FinalMixProfile final_hc(const HcWeights& w) const {
        return {linear({w.down}), linear({w.up})};
    }

    ops::ProjectionProfile projection(std::initializer_list<WeightId> ids) const {
        std::vector<ops::WeightInput> inputs;
        for (const auto id : ids) inputs.push_back(input(id));
        return ops::describe_projection_weights(inputs);
    }

    std::int32_t rows(WeightId id) const { return dimension(input(id).weight.shape[0]); }

    MtpHistoryProfile history(const BlockWeights& w) const {
        const auto& q = std::get<QsaWeights>(w.mixer);
        return {final_hc(w.attention_hc),
                linear({q.key, q.value, q.index_key}),
                {rows(q.key), rows(q.value), rows(q.index_key)}};
    }

    BlockProfile block(const BlockWeights& w, bool mtp) const {
        BlockProfile out;
        out.attention_hc = hc(w.attention_hc);
        out.moe_hc       = hc(w.moe_hc);
        if (const auto* g = std::get_if<GdnWeights>(&w.mixer)) {
            out.mixer = GdnProfile{
                projection({g->query, g->key, g->value, g->z}),
                projection({g->a, g->b}),
                {dimension(std::uint64_t(rows(g->query)) + rows(g->key) + rows(g->value)),
                 rows(g->z)},
                linear({g->output})};
        } else {
            const auto& q = std::get<QsaWeights>(w.mixer);
            QsaProfile profile;
            profile.output_rows = {rows(q.key),   rows(q.value), rows(q.index_key),
                                   rows(q.query), rows(q.gate),  rows(q.index_query)};
            if (mtp)
                profile.input =
                    linear({q.key, q.value, q.index_key, q.query, q.gate, q.index_query});
            else
                profile.input = MainQsaProjectionProfile{
                    linear({q.query, q.gate}),
                    linear({q.key, q.value, q.index_query, q.index_key}),
                    {rows(q.query), rows(q.gate)},
                    {rows(q.key), rows(q.value), rows(q.index_query), rows(q.index_key)}};
            profile.output = linear({q.output});
            (void)qsa_projection_workspace_bytes(profile, 1, 1);
            out.mixer = profile;
        }
        const auto& m    = w.moe;
        const auto& bank = source_.expert_banks()[m.bank.index];
        ops::ExpertInputUsage gu, down;
        gu.include(input(m.gate));
        gu.include(input(m.up));
        down.include(input(m.down));
        const bool has_local_expert =
            m.bank.index < experts_.size() && experts_[m.bank.index].has_value();
        const auto routed =
            !has_local_expert
                ? ops::routed_swiglu_profile(bank.gate_up.layout, bank.down.layout,
                                             source_.config().text.moe.top_k, gu.policy(),
                                             down.policy())
                : moe::describe_experts(*experts_[m.bank.index], source_.config().text.moe.top_k,
                                        gu.policy(), down.policy());
        out.moe = {
            {routed,
             ops::swiglu_profile(linear({m.shared_gate, m.shared_up}), linear({m.shared_down}))},
            m.bank,
            {gu.calibration(routed.ffn.gate_up_type), down.calibration(routed.ffn.down_type)},
            !has_local_expert ? ops::ExpertSubsetKind::All : experts_[m.bank.index]->subset};
        return out;
    }
private:
    const ModelDefinition& source_;
    std::span<const BoundWeight> weights_;
    std::span<const std::optional<moe::ExpertDescription>> experts_;
};

std::shared_ptr<const ModelProfile>
describe(const ModelDefinition& source, std::span<const BoundWeight> weights,
         std::span<const std::optional<moe::ExpertDescription>> experts, const RankPlan& rank) {
    const auto& c = source.config().text;
    const auto layer_begin = rank.layer_begin;
    const auto layer_end   = rank.layer_end ? rank.layer_end
                                            : static_cast<std::uint32_t>(c.layers.size());
    if (rank.world_size > 1 && experts.size() != source.expert_banks().size())
        throw std::invalid_argument("Qwen4Exp local expert descriptions are incomplete");
    std::uint32_t gdn_begin = 0, gdn_count = 0, qsa_begin = 0, qsa_count = 0;
    bool gdn_seen = false, qsa_seen = false;
    for (std::uint32_t i = layer_begin; i < layer_end; ++i) {
        const auto& lc = c.layers[i];
        if (lc.mixer == MixerKind::Gdn) {
            if (!gdn_seen) {
                gdn_begin = lc.state_index;
                gdn_seen  = true;
            }
            ++gdn_count;
        } else {
            if (!qsa_seen) {
                qsa_begin = lc.state_index;
                qsa_seen  = true;
            }
            ++qsa_count;
        }
    }

    auto out                   = std::make_shared<ModelProfile>();
    out->config                = source.config();
    out->options               = source.options();
    out->ple_placement         = rank.ple_placement;
    out->local.gdn             = out->config.text.gdn;
    out->local.qsa             = out->config.text.qsa;
    out->local.vocabulary_begin = rank.vocabulary.begin;
    out->local.vocabulary      = rank.vocabulary.size;
    out->local.rank            = rank.rank;
    out->local.size            = rank.size;
    out->local.world_size      = rank.world_size;
    out->local.tp_rank         = rank.tp_rank;
    out->local.ep_rank         = rank.ep_rank;
    out->local.ep_size         = rank.ep_size;
    out->local.dp_rank         = rank.dp_rank;
    out->local.dp_size         = rank.dp_size;
    out->local.pp_rank         = rank.pp_rank;
    out->local.pp_size         = rank.pp_size;
    out->local.vocab_tp_rank   = rank.vocab_tp_rank;
    out->local.vocab_tp_size   = rank.vocab_tp_size;
    out->local.mtp_ep_rank     = rank.mtp_ep_rank;
    out->local.mtp_ep_size     = rank.mtp_ep_size;
    out->local.layer_begin     = layer_begin;
    out->local.layer_end       = layer_end;
    out->local.gdn_layer_begin = gdn_begin;
    out->local.gdn_layers      = gdn_count;
    out->local.qsa_layer_begin = qsa_begin;
    out->local.qsa_layers      = qsa_count;
    out->local.owns_embedding  = rank.owns_embedding;
    out->local.owns_ple        = rank.owns_ple;
    out->local.owns_head       = rank.owns_head;
    out->local.owns_mtp        = rank.owns_mtp;
    out->local.owns_vision     = rank.owns_vision;
    out->local.ple_sharded     = rank.ple_sharded;
    out->local.gdn.key_heads   = rank.gdn_keys.size;
    out->local.gdn.value_heads = rank.gdn_values.size;
    out->local.qsa.query_heads = rank.qsa_queries.size;
    out->local.qsa.kv_heads    = rank.qsa_kv.size;
    out->public_tokens         = source.resources().text.public_token_count;
    out->control_token_limit   = source.resources().text.control_tokens->size();
    const Describe d(source, weights, experts);
    const auto& w = source.weights();
    for (std::uint32_t i = layer_begin; i < layer_end; ++i)
        out->text.layers.push_back(d.block(w.text.layers[i], false));
    if (rank.owns_head) {
        out->text.final_hc = d.final_hc(w.text.final_hc);
        out->text.head     = d.linear({w.text.head});
    }
    if (rank.owns_ple) out->text.ple = d.linear({w.text.ple.key, w.text.ple.value});
    if (w.mtp && rank.owns_mtp) {
        const auto& m = *w.mtp;
        out->mtp      = {d.linear({m.fc_embedding}), d.linear({m.fc_hidden}), d.linear({m.head}),
                         d.block(m.layer, true),     d.final_hc(m.final_hc),  d.history(m.layer)};
    }
    if (w.vision && rank.owns_vision)
        out->vision = qwen::describe_vision(*w.vision,
                                            [&](WeightId id) { return weight_input(weights, id); });
    if (rank.world_size == 1 && rank.ple_placement == ple::Placement::Disk)
        for (const auto& b : source.expert_banks())
            out->banks.push_back({b.gate_up.layout, b.down.layout});
    return out;
}

} // namespace

std::shared_ptr<const ModelProfile> describe_model(const ModelDefinition& source) {
    return describe(source, source.weight_data(), {}, plan_single_rank(source));
}

std::shared_ptr<const ModelProfile>
describe_model(const ModelDefinition& source, std::span<const BoundWeight> weights,
               std::span<const std::optional<moe::ExpertDescription>> experts,
               const RankPlan& rank) {
    return describe(source, weights, experts, rank);
}

std::size_t qsa_projection_workspace_bytes(const QsaProfile& p, std::int32_t first,
                                           std::int32_t last) {
    if (const auto* main = std::get_if<MainQsaProjectionProfile>(&p.input)) {
        return std::max(ops::linear_split_workspace_capacity_bytes(
                            {main->query_gate, {}}, main->query_gate_rows, first, last),
                        ops::linear_split_workspace_capacity_bytes(
                            {main->kv_index, {}}, main->kv_index_rows, first, last));
    }
    return ops::linear_split_workspace_capacity_bytes({std::get<ops::LinearProfile>(p.input), {}},
                                                      p.output_rows, first, last);
}
} // namespace ninfer::models::qwen4_exp::execution
