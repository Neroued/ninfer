#include "models/qwen4_exp/parallel/weights.h"

#include "artifact/reader.h"

namespace ninfer::models::qwen4_exp {
namespace {

void omit_hc(std::vector<WeightId>& omitted, const HcWeights& hc) {
    omitted.push_back(hc.norm);
    omitted.push_back(hc.down);
    omitted.push_back(hc.up);
    if (hc.injection) omitted.push_back(*hc.injection);
}

void omit_block(std::vector<WeightId>& omitted, const BlockWeights& b) {
    omit_hc(omitted, b.attention_hc);
    omit_hc(omitted, b.moe_hc);
    if (const auto* g = std::get_if<GdnWeights>(&b.mixer)) {
        for (auto id : {g->query, g->key, g->value, g->z, g->a, g->b, g->a_log, g->dt_bias,
                        g->convolution, g->norm, g->output})
            omitted.push_back(id);
    } else {
        const auto& q = std::get<QsaWeights>(b.mixer);
        for (auto id : {q.query, q.key, q.gate, q.value, q.index_query, q.index_key, q.query_norm,
                        q.key_norm, q.index_query_norm, q.index_key_norm, q.output})
            omitted.push_back(id);
    }
    const auto& m = b.moe;
    for (auto id : {m.router, m.shared_score, m.shared_gate, m.shared_up, m.shared_down, m.gate,
                    m.up, m.down})
        omitted.push_back(id);
}

void omit_vision(std::vector<WeightId>& omitted, const qwen::VisionWeights& v) {
    for (auto id : {v.patch_embedding, v.patch_embedding_bias, v.position_embedding,
                    v.merger_norm.weight, v.merger_norm.bias, v.merger_fc1, v.merger_fc1_bias,
                    v.merger_fc2, v.merger_fc2_bias})
        omitted.push_back(id);
    for (const auto& l : v.layers) {
        for (auto id : {l.norm1.weight, l.norm1.bias, l.norm2.weight, l.norm2.bias, l.query, l.key,
                        l.value, l.query_bias, l.key_bias, l.value_bias, l.output, l.output_bias,
                        l.fc1, l.fc1_bias, l.fc2, l.fc2_bias})
            omitted.push_back(id);
    }
}

} // namespace

WeightSelection select_weights(const artifact::Reader& reader, const ModelDefinition& definition,
                               const RankPlan& rank, Device device) {
    const auto& w = definition.weights();
    std::vector<ExpertWeightPartition> partitions;
    std::vector<std::size_t> bank_ids;
    std::vector<WeightId> omitted;

    if (!rank.owns_embedding) omitted.push_back(w.text.embedding);
    if (!rank.owns_head) {
        omitted.push_back(w.text.head);
        omit_hc(omitted, w.text.final_hc);
    }
    if (!rank.owns_ple) {
        const auto& p = w.text.ple;
        for (auto id : {p.key, p.value, p.norm_key, p.norm_query, p.norm_conv, p.convolution})
            omitted.push_back(id);
    }

    const auto append_expert = [&](const MoeWeights& moe) {
        const auto index = moe.bank.index;
        partitions.push_back({definition.expert_banks()[index],
                              {moe.gate, moe.up, moe.down},
                              rank.experts.at(index)});
        bank_ids.push_back(index);
    };

    for (std::uint32_t i = 0; i < w.text.layers.size(); ++i) {
        if (i < rank.layer_begin || i >= rank.layer_end) {
            omit_block(omitted, w.text.layers[i]);
        } else {
            append_expert(w.text.layers[i].moe);
        }
    }

    if (w.mtp) {
        if (!rank.owns_mtp) {
            const auto& m = *w.mtp;
            for (auto id : {m.embedding, m.head, m.embedding_norm, m.hidden_norm, m.fc_embedding,
                            m.fc_hidden})
                omitted.push_back(id);
            omit_block(omitted, m.layer);
            omit_hc(omitted, m.final_hc);
        } else {
            append_expert(w.mtp->layer.moe);
        }
    }

    if (w.vision && !rank.owns_vision) omit_vision(omitted, *w.vision);

    WeightSelection out;
    out.expert_bank_ids = std::move(bank_ids);
    const auto plan     = models::make_default_whole_plan(
        definition.parameters().size(), rank.assemblies, std::move(partitions), std::move(omitted));
    out.weights = models::select_weights(reader, definition.parameters(), definition.weight_data(),
                                         plan, device);
    if (rank.owns_ple && rank.ple_placement == ple::Placement::Device) {
        for (std::uint32_t i = rank.ple_shards.begin;
             i < rank.ple_shards.begin + rank.ple_shards.size; ++i) {
            out.ple.push_back(out.weights.requests.size());
            out.weights.requests.push_back(
                {artifact::whole_tensor(reader, definition.ple_parameters().shards.at(i).object),
                 device, artifact::HostAccess::CpuOnly, 0});
        }
    }
    return out;
}

} // namespace ninfer::models::qwen4_exp
