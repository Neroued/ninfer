#include "models/glm5next/load.h"

#include <algorithm>
#include <unordered_set>

namespace ninfer::models::glm5next {
namespace {

void collect_mhc(const MhcWeights& w, std::vector<WeightId>& out) {
    out.push_back(w.projection);
    out.push_back(w.base);
    out.push_back(w.scale);
}

void collect_dense(const DenseWeights& w, std::vector<WeightId>& out) {
    out.push_back(w.gate);
    out.push_back(w.up);
    out.push_back(w.down);
}

void collect_kda(const KdaWeights& w, std::vector<WeightId>& out) {
    for (auto id : {w.query, w.key, w.value, w.output, w.beta, w.forget_a, w.forget_b, w.gate_a,
                    w.gate_b, w.convolution, w.a_log, w.dt_bias, w.norm})
        out.push_back(id);
}

void collect_mla(const MlaWeights& w, std::vector<WeightId>& out) {
    for (auto id : {w.latent, w.index_key, w.pool_gate, w.query_a, w.index_weight, w.query_b,
                    w.index_query, w.key_up, w.value_up, w.output, w.query_norm, w.latent_norm,
                    w.index_norm, w.index_bias, w.pool_ape})
        out.push_back(id);
}

void collect_moe(const MoeWeights& w, std::vector<WeightId>& out) {
    out.push_back(w.router);
    out.push_back(w.correction_bias);
    collect_dense(w.shared, out);
    out.push_back(w.gate);
    out.push_back(w.up);
    out.push_back(w.down);
}

void collect_block(const BlockWeights& b, std::vector<WeightId>& out) {
    out.push_back(b.input_norm);
    out.push_back(b.post_attention_norm);
    collect_mhc(b.attention_hc, out);
    collect_mhc(b.mlp_hc, out);
    if (const auto* k = std::get_if<KdaWeights>(&b.mixer))
        collect_kda(*k, out);
    else
        collect_mla(std::get<MlaWeights>(b.mixer), out);
    if (const auto* d = std::get_if<DenseWeights>(&b.ffn))
        collect_dense(*d, out);
    else
        collect_moe(std::get<MoeWeights>(b.ffn), out);
}

void collect_vision(const VisionWeights& v, std::vector<WeightId>& out) {
    for (auto id : {v.patch_embedding, v.patch_embedding_bias, v.post_norm, v.downsample,
                    v.downsample_bias, v.merger_projection, v.merger_norm_weight,
                    v.merger_norm_bias})
        out.push_back(id);
    collect_dense(v.merger, out);
    for (const auto& l : v.layers) {
        for (auto id : {l.input_norm, l.post_attention_norm, l.query, l.key, l.value, l.query_bias,
                        l.key_bias, l.value_bias, l.query_norm, l.key_norm, l.output, l.output_bias,
                        l.gate_bias, l.up_bias, l.down_bias})
            out.push_back(id);
        collect_dense(l.mlp, out);
    }
}

void collect_mtp(const MtpWeights& m, std::vector<WeightId>& out) {
    for (auto id : {m.embedding, m.head, m.embedding_norm, m.hidden_norm, m.fc, m.final_norm,
                    m.input_norm, m.post_attention_norm})
        out.push_back(id);
    collect_mla(m.attention, out);
    collect_moe(m.moe, out);
}

void collect_draft(const dflash::Weights& d, std::vector<WeightId>& out) {
    for (auto id : {d.feature_projection, d.context_norm, d.final_norm, d.token_embedding,
                    d.output_head})
        out.push_back(id);
    if (d.selector) {
        out.push_back(d.selector->hidden_projection);
        out.push_back(d.selector->predecessor_codebook);
        out.push_back(d.selector->successor_codebook);
    }
    for (const auto& l : d.layers) {
        for (auto id : {l.input_norm, l.post_attention_norm, l.attention.query, l.attention.key,
                        l.attention.value, l.attention.context_key, l.attention.context_value,
                        l.attention.query_norm, l.attention.key_norm, l.attention.output})
            out.push_back(id);
        collect_dense(l.mlp, out);
        if (l.attention_conv) {
            out.push_back(l.attention_conv->base_kernel);
            out.push_back(l.attention_conv->kernel_projection);
        }
        if (l.mlp_conv) {
            out.push_back(l.mlp_conv->base_kernel);
            out.push_back(l.mlp_conv->kernel_projection);
        }
    }
}

} // namespace

ResolvedLoadPlan::ResolvedLoadPlan(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   SelectedWeights selection,
                                   artifact::MaterializationPlan materialization, Device device)
    : reader_(&reader), definition_(std::move(definition)), rank_(std::move(rank)),
      selection_(std::move(selection)), materialization_(std::move(materialization)),
      device_(device) {
    parents_.reserve(materialization_.tensors.size());
    for (const auto& tensor : materialization_.tensors)
        parents_.push_back({tensor.geometry, device_, nullptr, {}});
    descriptions_ = bind_selected_weights(definition_->weight_data(), selection_,
                                          materialization_.requests, parents_);
}

ResolvedLoadPlan resolve_rank_load(const artifact::Reader& reader,
                                   std::shared_ptr<const ModelDefinition> definition, RankPlan rank,
                                   Device device) {
    if (!definition || definition->artifact_id() != reader.artifact_id())
        throw artifact::ArtifactError("GLM5Next definition belongs to another artifact");
    if (device.type() != DeviceType::CUDA)
        throw artifact::ArtifactError("GLM5Next rank weights require a CUDA device");
    if (rank.experts.size() != definition->expert_banks().size())
        throw artifact::ArtifactError("GLM5Next rank expert ownership differs from its definition");

    const auto& w          = definition->weights();
    const auto layer_begin = rank.layer_begin;
    const auto layer_end =
        rank.layer_end ? rank.layer_end : static_cast<std::uint32_t>(w.text.layers.size());

    std::vector<WeightId> raw_omitted;
    if (!rank.owns_embedding) raw_omitted.push_back(w.text.embedding);
    if (w.vision && !rank.owns_vision) collect_vision(*w.vision, raw_omitted);
    if (!rank.owns_head) {
        raw_omitted.push_back(w.text.final_norm);
        raw_omitted.push_back(w.text.head);
    }
    if (w.mtp && !rank.owns_mtp) collect_mtp(*w.mtp, raw_omitted);
    if (w.draft && !rank.owns_draft) collect_draft(*w.draft, raw_omitted);

    std::vector<ExpertWeightPartition> experts;
    experts.reserve(definition->expert_banks().size());
    const auto append_expert = [&](const MoeWeights& m) {
        experts.push_back({definition->expert_banks()[m.bank.index],
                           {m.gate, m.up, m.down},
                           rank.experts.at(m.bank.index)});
    };
    for (std::uint32_t i = 0; i < w.text.layers.size(); ++i) {
        if (i < layer_begin || i >= layer_end) {
            collect_block(w.text.layers[i], raw_omitted);
            continue;
        }
        if (const auto* m = std::get_if<MoeWeights>(&w.text.layers[i].ffn)) append_expert(*m);
    }
    if (w.mtp && rank.owns_mtp) append_expert(w.mtp->moe);

    // Deduplicate omitted WeightIds cleanly before strict three-state classification.
    std::vector<WeightId> omitted;
    omitted.reserve(raw_omitted.size());
    std::unordered_set<std::size_t> seen_omitted;
    for (auto id : raw_omitted) {
        if (seen_omitted.insert(id.index).second) omitted.push_back(id);
    }

    const auto plan = make_default_whole_plan(definition->parameters().size(), rank.assemblies,
                                              std::move(experts), std::move(omitted));
    auto selection  = select_weights(reader, definition->parameters(), definition->weight_data(),
                                     plan, device);
    auto storage    = artifact::plan_materialization(reader, selection.requests);
    return {
        reader, std::move(definition), std::move(rank), std::move(selection), std::move(storage),
        device};
}

std::unique_ptr<ModelShard> materialize_model(ResolvedLoadPlan&& plan, DeviceContext& device,
                                              const StartupObserver* observer) {
    if (!plan.definition_) throw artifact::ArtifactError("GLM5Next load plan was already consumed");
    if (plan.device_ != device.device())
        throw artifact::ArtifactError("GLM5Next materialization device differs from its plan");
    auto definition         = std::move(plan.definition_);
    const auto parent_count = plan.materialization_.tensors.size();
    auto requests           = std::move(plan.materialization_.requests);
    auto backing            = artifact::materialize(*plan.reader_, std::move(plan.materialization_),
                                                    device.transfer_view(), observer);
    auto out                = std::unique_ptr<ModelShard>(
        new ModelShard(std::move(definition), std::move(plan.rank_), std::move(backing)));
    out->parents_.reserve(parent_count);
    for (std::size_t i = 0; i < parent_count; ++i)
        out->parents_.push_back(out->backing_.parent({i}, device.device()));
    out->weights_ = bind_selected_weights(out->definition_->weight_data(), plan.selection_,
                                          requests, out->parents_);
    out->experts_ =
        bind_selected_experts(plan.selection_, requests, out->parents_, device.device());
    out->expert_descriptions_ = std::move(plan.selection_.expert_descriptions);
    return out;
}

} // namespace ninfer::models::glm5next
