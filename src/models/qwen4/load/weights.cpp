#include "models/qwen4/load/bindings.h"

#include <algorithm>

namespace ninfer::models::qwen4::loading {
namespace {
HcWeights hc(Bindings& b, const TextConfig& c, const std::string& p, bool final = false) {
    HcWeights out{
        b.direct(p + "norm", {c.residual_width()}),
        b.parameter(p + "down", {c.hc.lowrank, c.residual_width()}, {p + "normalized_streams"}),
        b.parameter(p + "up", {c.residual_width(), c.hc.lowrank}, {p + "lowrank_activation"}),
        {}};
    if (!final)
        out.injection = b.parameter(p + "inject", {c.hc.streams, c.residual_width()},
                                    {p + "normalized_streams"});
    return out;
}

GdnWeights gdn(Bindings& b, const TextConfig& c, const std::string& p) {
    const auto& g     = c.gdn;
    const auto prefix = p + "gdn/", input = p + "attention_input";
    const auto projection = [&](const char* name, std::uint64_t width) {
        return b.parameter(prefix + name, {width, c.hidden}, {input});
    };
    return {projection("query", g.key_width()),
            projection("key", g.key_width()),
            projection("value", g.value_width()),
            projection("z", g.value_width()),
            projection("a_projection", g.value_heads),
            projection("b_projection", g.value_heads),
            b.direct(prefix + "a_log", {g.value_heads}, QType::FP32),
            b.direct(prefix + "dt_bias", {g.value_heads}, QType::FP32),
            b.direct(prefix + "convolution", {g.conv_width, g.conv_channels()}),
            b.direct(prefix + "norm", {g.value_dim}),
            b.parameter(prefix + "output", {c.hidden, g.value_width()}, {prefix + "gated_output"})};
}

QsaWeights qsa(Bindings& b, const TextConfig& c, const std::string& p) {
    const auto& q     = c.qsa;
    const auto prefix = p + "attention/", input = p + "attention_input";
    const auto projection = [&](const char* name, std::uint64_t width) {
        return b.parameter(prefix + name, {width, c.hidden}, {input});
    };
    return {projection("query", q.query_width()),
            projection("key", q.kv_width()),
            projection("output_gate", q.query_width()),
            projection("value", q.kv_width()),
            projection("index_query", q.index_query_width()),
            projection("index_key", q.index_key_width()),
            b.direct(prefix + "query_norm", {q.head_dim}),
            b.direct(prefix + "key_norm", {q.head_dim}),
            b.direct(prefix + "index_query_norm", {q.index_dim}),
            b.direct(prefix + "index_key_norm", {q.index_dim}),
            b.parameter(prefix + "output", {c.hidden, q.query_width()}, {prefix + "gated_output"})};
}

MoeWeights moe_weights(Bindings& b, const TextConfig& c, const std::string& p) {
    const auto& m     = c.moe_ffn();
    const auto prefix = p + "moe/", input = p + "moe_input";
    return {b.parameter(prefix + "router", {m.experts, c.hidden}, {input}),
            b.parameter(prefix + "shared_score", {1, c.hidden}, {input}),
            b.parameter(prefix + "shared/gate", {m.shared_intermediate, c.hidden}, {input}),
            b.parameter(prefix + "shared/up", {m.shared_intermediate, c.hidden}, {input}),
            b.parameter(prefix + "shared/down", {c.hidden, m.shared_intermediate},
                        {prefix + "shared/product"}),
            b.parameter(prefix + "experts/gate", {m.experts, m.intermediate, c.hidden}, {input}),
            b.parameter(prefix + "experts/up", {m.experts, m.intermediate, c.hidden}, {input}),
            b.parameter(prefix + "experts/down", {m.experts, c.hidden, m.intermediate},
                        {prefix + "experts/product"}),
            {}};
}

BlockWeights block(Bindings& b, const TextConfig& c, const std::string& p, MixerKind kind) {
    BlockWeights out;
    out.attention_hc = hc(b, c, p + "attention_hc/");
    out.ffn_hc       = hc(b, c, p + (c.is_moe() ? "moe_hc/" : "ffn_hc/"));
    if (kind == MixerKind::Gdn)
        out.mixer = gdn(b, c, p);
    else
        out.mixer = qsa(b, c, p);
    if (c.is_moe())
        out.ffn = moe_weights(b, c, p);
    else {
        const auto width = c.dense_ffn().intermediate;
        const auto f     = p + "ffn/";
        out.ffn = DenseWeights{b.parameter(f + "gate", {width, c.hidden}, {p + "ffn_input"}),
                               b.parameter(f + "up", {width, c.hidden}, {p + "ffn_input"}),
                               b.parameter(f + "down", {c.hidden, width}, {f + "product"})};
    }
    return out;
}
} // namespace

TextWeights bind_text(Bindings& b, const TextConfig& c) {
    TextWeights out;
    out.embedding = b.parameter("text/token_embedding", {c.vocabulary, c.hidden}, {});
    out.head     = b.parameter("text/output_head", {c.vocabulary, c.hidden}, {"text/final_hidden"});
    out.final_hc = hc(b, c, "text/final_hc/", true);
    for (std::size_t l = 0; l < c.layers.size(); ++l)
        out.layers.push_back(
            block(b, c, "text/layers/" + std::to_string(l) + "/", c.layers[l].mixer));
    if (!c.ple) return out;
    const auto p = "text/layers/" + std::to_string(c.ple->layer) + "/ple/";
    out.ple = {b.parameter(p + "key", {c.residual_width(), c.ple->embedding}, {p + "embedding"}),
               b.parameter(p + "value", {c.hidden, c.ple->embedding}, {p + "embedding"}),
               b.direct(p + "norm_key", {c.residual_width()}),
               b.direct(p + "norm_query", {c.residual_width()}),
               b.direct(p + "norm_conv", {c.residual_width()}),
               b.direct(p + "convolution", {c.ple->conv_width, c.residual_width()})};
    return out;
}

namespace {
WeightId bind_proposal_head(Bindings& b, const TextConfig& c, WeightId main_head,
                            const std::string& component, ProposalHead head) {
    const auto full = component + "/output_head";
    const auto use  = component + "/final_hidden";
    require_shared_binding(b.binder.parameter(full, {c.vocabulary, c.hidden}),
                           b.at(main_head).reference);
    switch (head) {
    case ProposalHead::Full:
        return b.parameter(full, {c.vocabulary, c.hidden}, {use});
    case ProposalHead::Optimized: {
        const auto& proposal = b.binder.reader().directory().component("text").proposal;
        if (!proposal || proposal->indexed)
            throw artifact::ArtifactError("Qwen4 requires a full-vocabulary proposal head");
        return b.parameter("proposal/head", {c.vocabulary, c.hidden}, {use});
    }
    }
    throw artifact::ArtifactError("invalid Qwen4 proposal head selection");
}
} // namespace

MtpWeights bind_mtp(Bindings& b, const TextConfig& c, const TextWeights& main,
                    ProposalHead proposal_head) {
    MtpWeights out;
    out.embedding = b.parameter("mtp/token_embedding", {c.vocabulary, c.hidden}, {});
    require_shared_binding(b.at(out.embedding).reference, b.at(main.embedding).reference);
    out.head           = bind_proposal_head(b, c, main.head, "mtp", proposal_head);
    out.embedding_norm = b.direct("mtp/pre_fc_embedding_norm", {c.hidden});
    out.hidden_norm    = b.direct("mtp/pre_fc_hidden_norm", {c.residual_width()});
    out.fc_embedding =
        b.parameter("mtp/fc_embedding", {c.hidden, c.hidden}, {"mtp/normalized_embedding"});
    out.fc_hidden =
        b.parameter("mtp/fc_hidden", {c.hidden, c.hidden}, {"mtp/normalized_hidden_streams"});
    out.layer    = block(b, c, "mtp/layers/0/", MixerKind::Qsa);
    out.final_hc = hc(b, c, "mtp/final_hc/", true);
    return out;
}

dflash::Weights bind_dflash2(Bindings& b, const Config& config, const TextWeights& main,
                             ProposalHead head) {
    const auto& c = config.text;
    auto out      = dflash::bind_weights(
        b, *config.draft, {c.hidden, c.vocabulary, static_cast<std::uint32_t>(c.layers.size())},
        "dflash2");
    out.token_embedding = b.parameter("dflash2/token_embedding", {c.vocabulary, c.hidden}, {});
    require_shared_binding(b.at(out.token_embedding).reference, b.at(main.embedding).reference);
    out.output_head     = bind_proposal_head(b, c, main.head, "dflash2", head);
    out.output_head_use = b.use(out.output_head, "dflash2/final_hidden");
    for (const auto& layer : out.layers) {
        const auto& a = layer.attention;
        require_shared_binding(b.at(a.context_key).reference, b.at(a.key).reference);
        require_shared_binding(b.at(a.context_value).reference, b.at(a.value).reference);
    }
    return out;
}

qwen::FrontendResources bind_resources(artifact::Binder& binder, const Config& c) {
    const auto resource = [&](const char* component, const char* name) {
        const auto bytes = binder.resource_bytes(binder.resource(component, name));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    qwen::FrontendResources out;
    out.text.tokenizer_json         = resource("text", "tokenizer.json");
    out.text.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.text.generation_config_json = resource("text", "generation_config.json");
    out.text.chat_template_jinja    = resource("text", "chat_template.jinja");
    std::optional<qwen::MediaGeometry> media;
    if (c.vision) {
        out.preprocessor_config_json       = resource("vision", "preprocessor_config.json");
        out.video_preprocessor_config_json = resource("vision", "video_preprocessor_config.json");
        media = {c.vision->patch_size, c.vision->temporal_patch_size, c.vision->spatial_merge_size};
    }
    qwen::parse_resources(out, c.text.vocabulary, media);
    return out;
}
} // namespace ninfer::models::qwen4::loading
