#include "artifact/fixture.h"
#include "models/common/moe/weights.h"
#include "models/qwen4/config.h"
#include "models/registry.h"

#include <bit>
#include <iostream>

namespace {
using namespace ninfer;
using namespace test::artifact_fixture;

void bank_binding() {
    Fixture f;
    constexpr std::size_t gu_bytes = 55308, dn_bytes = 27660, dn_offset = 55552;
    f.payload.assign(dn_offset + dn_bytes, std::byte{0});
    f.root["objects"]    = Json::array({{{"id", "gu"},
                                         {"kind", "tensor"},
                                         {"shape", {3, 256, 128}},
                                         {"format", "nvfp4"},
                                         {"layout", "batched_block_scale_k16_m128x4_v1"},
                                         {"offset", 0},
                                         {"bytes", gu_bytes}},
                                        {{"id", "dn"},
                                         {"kind", "tensor"},
                                         {"shape", {3, 128, 128}},
                                         {"format", "nvfp4"},
                                         {"layout", "batched_block_scale_k16_m128x4_v1"},
                                         {"offset", dn_offset},
                                         {"bytes", dn_bytes}}});
    f.root["components"] = {{"text", {{"config", Json::object()}}}};
    f.root["bindings"]   = Json::object();
    f.root["uses"]       = Json::array();
    f.root["files"]      = Json::array({{{"path", nullptr}, {"payload_bytes", f.payload.size()}}});
    for (const char* role : {"gate", "up", "down"}) {
        auto parts = Json::array();
        for (unsigned e = 0; e < 3; ++e) {
            const auto begin =
                (std::string_view(role) == "down" ? e : e * 2 + (std::string_view(role) == "up")) *
                16384;
            parts.push_back({{"object", std::string_view(role) == "down" ? "dn" : "gu"},
                             {"range", {begin, begin + 16384}}});
        }
        f.root["bindings"][role] = {{"parts", parts}};
    }
    for (unsigned e = 0; e < 3; ++e) {
        put_word(f.payload, 55296 + e * 4, std::bit_cast<std::uint32_t>(float(1U << e)), 4);
        put_word(f.payload, dn_offset + 27648 + e * 4, std::bit_cast<std::uint32_t>(float(8U << e)),
                 4);
    }
    f.write();
    artifact::Reader reader(f.entry);
    artifact::Binder binder(reader);
    auto g          = binder.parameter("gate", {3, 128, 128});
    auto u          = binder.parameter("up", {3, 128, 128});
    auto d          = binder.parameter("down", {3, 128, 128});
    const auto bank = models::moe::describe_bank(reader, models::moe::ExpertBinding{g, u, d});
    require(bank.gate_up.layout.codes.expert_stride == 16384 &&
                bank.gate_up.layout.scales.expert_stride == 2048 &&
                bank.gate_up.layout.matrix_scale_stride == 1 &&
                bank.down.layout.codes.expert_stride == 8192,
            "rank-3 bank plane strides");
    const std::array requests{artifact::PlacementRequest{bank.gate_up.object, Device::cpu()},
                              artifact::PlacementRequest{bank.down.object, Device::cpu()}};
    auto storage = artifact::materialize(reader, artifact::plan_materialization(reader, requests));
    const std::array devices{Device::cpu()};
    const auto sources = models::moe::bind_banks({&bank, 1}, storage, devices);
    for (unsigned e = 0; e < 3; ++e) {
        const auto gu = matrix_weight(sources[0].gate_up, e);
        const auto dn = matrix_weight(sources[0].down, e);
        require(gu.weight_scale == float(1U << e) && dn.weight_scale == float(8U << e),
                "per-expert divisors collapsed");
        require(static_cast<const std::byte*>(gu.qdata) - sources[0].gate_up.parent->data ==
                    e * 16384,
                "expert codes offset");
    }
    std::swap(u.binding.parts[0], u.binding.parts[1]);
    rejects([&] { (void)models::moe::describe_bank(reader, models::moe::ExpertBinding{g, u, d}); },
            "out-of-order experts admitted");
}

void config_compatibility() {
    auto make_dir = [](const char* text_arch, const char* text_type, const char* vision_type,
                       const char* mtp_arch, const char* mtp_type) {
        artifact::Directory dir;
        const Json text{
            {"architectures", Json::array({text_arch})},
            {"model_type", text_type},
            {"hidden_act", "silu"},
            {"output_gate_type", "sigmoid"},
            {"tie_word_embeddings", false},
            {"attention_bias", false},
            {"mamba_ssm_dtype", "float32"},
            {"norm_topk_prob", true},
            {"hidden_size", 2048},
            {"vocab_size", 248320},
            {"max_position_embeddings", 1048576},
            {"rms_norm_eps", 1e-6},
            {"hc_count", 4},
            {"hc_lowrank", 256},
            {"linear_num_key_heads", 16},
            {"linear_num_value_heads", 32},
            {"linear_key_head_dim", 128},
            {"linear_value_head_dim", 128},
            {"linear_conv_kernel_dim", 4},
            {"num_attention_heads", 16},
            {"num_key_value_heads", 2},
            {"head_dim", 256},
            {"indexer_n_heads", 4},
            {"indexer_kv_heads", 1},
            {"indexer_head_dim", 128},
            {"indexer_compress_ratio", 4},
            {"indexer_budget", 2048},
            {"num_experts", 256},
            {"num_experts_per_tok", 8},
            {"moe_intermediate_size", 512},
            {"shared_expert_intermediate_size", 512},
            {"num_hidden_layers", 4},
            {"layer_types", Json::array({"linear_attention", "linear_attention", "linear_attention",
                                         "indexed_attention"})},
            {"ple_layer_ids", Json::array({1})},
            {"ple_shard_shape", Json::array({1250028, 128})},
            {"eos_token_id", 248044},
            {"split_ngram_parts", 128},
            {"ple_embed_dim", 2048},
            {"ngram_size", 3},
            {"heads_per_ngram", 8},
            {"ple_conv_kernel_size", 4},
            {"ple_conv_dilation", 3},
            {"rope_parameters",
             {{"rope_type", "default"},
              {"rope_theta", 10000000},
              {"partial_rotary_factor", 0.25},
              {"mrope_interleaved", true},
              {"mrope_section", Json::array({11, 11, 10})}}},
        };
        const Json vision{
            {"model_type", vision_type},
            {"hidden_act", "gelu_pytorch_tanh"},
            {"in_channels", 3},
            {"out_hidden_size", 2048},
            {"deepstack_visual_indexes", Json::array()},
            {"depth", 27},
            {"hidden_size", 1152},
            {"intermediate_size", 4304},
            {"num_heads", 16},
            {"patch_size", 16},
            {"temporal_patch_size", 2},
            {"spatial_merge_size", 2},
            {"num_position_embeddings", 2304},
        };
        const Json mtp{
            {"architectures", Json::array({mtp_arch})},
            {"model_type", mtp_type},
            {"num_hidden_layers", 1},
            {"hybrid", true},
            {"layer_types", Json::array({"indexed_attention"})},
            {"mtp_use_hidden_state_from_layer", nullptr},
            {"rope_theta", 10000000},
        };
        dir.components.emplace("text", artifact::Component{text, {}, {}, {}});
        dir.components.emplace("vision", artifact::Component{vision, "text", {}, {}});
        dir.components.emplace("mtp", artifact::Component{mtp, "text", {}, {}});
        return dir;
    };

    models::LoadOptions options;
    options.vision      = true;
    options.speculative = SpeculativeBackend::Mtp;

    const auto official =
        models::qwen4::parse_config(make_dir("Qwen4MoeForCausalLM", "qwen4_moe_text",
                                             "qwen4_moe_vision", "Qwen4MoeMTP", "qwen4_moe_mtp"),
                                    options);
    require(official.text.hidden == 2048 && official.text.hc.lowrank == 256 &&
                official.text.qsa.query_heads == 16 && official.text.qsa.kv_heads == 2 &&
                official.text.moe.experts == 256 && official.text.moe.top_k == 8 &&
                official.text.ple.row_width == 128 && official.vision && official.mtp,
            "official Qwen4 config parsing");

    const auto legacy =
        models::qwen4::parse_config(make_dir("Qwen4ExpForCausalLM", "qwen4_exp_text",
                                             "qwen4_exp_vision", "Qwen4ExpMTP", "qwen4_exp_mtp"),
                                    options);
    require(legacy.text.hidden == 2048 && legacy.vision && legacy.mtp,
            "legacy Qwen4Exp config compatibility");

    rejects(
        [&] {
            (void)models::qwen4::parse_config(make_dir("Qwen4MoeForCausalLM", "qwen4_exp_text",
                                                       "qwen4_moe_vision", "Qwen4MoeMTP",
                                                       "qwen4_moe_mtp"),
                                              options);
        },
        "mismatched Qwen4 text arch/model_type admitted");
    rejects(
        [&] {
            (void)models::qwen4::parse_config(make_dir("Qwen4MoeForCausalLM", "qwen4_moe_text",
                                                       "qwen4_moe_vision", "Qwen4MoeMTP",
                                                       "qwen4_exp_mtp"),
                                              options);
        },
        "mismatched Qwen4 MTP arch/model_type admitted");
}

} // namespace

int main() {
    try {
        bank_binding();
        config_compatibility();
        require(models::resolve_architecture("Qwen4MoeForCausalLM", "qwen4_moe_text") ==
                    models::Architecture::Qwen4,
                "official Qwen4 architecture identity");
        require(models::resolve_architecture("Qwen4ExpForCausalLM", "qwen4_exp_text") ==
                    models::Architecture::Qwen4,
                "legacy Qwen4Exp architecture compatibility");
        require(models::architecture_name(models::Architecture::Qwen4) == "Qwen4MoeForCausalLM",
                "official Qwen4 architecture name");
        rejects<std::invalid_argument>(
            [] { (void)models::resolve_architecture("Qwen4MoeForCausalLM", "qwen4_exp_text"); },
            "mismatched Qwen4 architecture/model_type admitted");
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
