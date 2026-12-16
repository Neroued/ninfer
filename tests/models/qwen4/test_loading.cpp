#include "artifact/fixture.h"
#include "models/common/moe/weights.h"
#include "models/qwen4/config.h"
#include "models/registry.h"
#include "ninfer/ops/gated_residual.h"
#include "ninfer/ops/weight_input.h"

#include <array>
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
                official.text.moe_ffn().experts == 256 && official.text.moe_ffn().top_k == 8 &&
                official.text.ple->row_width == 128 && official.vision && official.mtp,
            "official Qwen4 config parsing");

    auto dense = make_dir("Qwen4ForCausalLM", "qwen4_text", "qwen4", "Qwen4MTP", "qwen4_mtp");
    auto& t    = dense.components.at("text").config;
    t["ple_layer_ids"] = Json::array();
    for (const char* key :
         {"eos_token_id", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
          "shared_expert_intermediate_size", "output_gate_type", "norm_topk_prob"})
        t.erase(key);
    t["intermediate_size"] = 1792;
    t["layer_types"][3]    = "full_attention";
    t["hc_lowrank"]        = 72;
    t["indexer_head_dim"]  = 96;
    t["indexer_n_heads"]   = 6;
    auto& m                = dense.components.at("mtp").config;
    m.erase("num_hidden_layers");
    m.erase("layer_types");
    m["num_mtp_layers"]  = 1;
    m["mtp_layer_types"] = {"full_attention"};
    for (const std::string gate : {"", "silu", "sigmoid"}) {
        if (!gate.empty()) t["output_gate_type"] = gate;
        const auto c = models::qwen4::parse_config(dense, options);
        using namespace models::qwen4;
        require(!c.text.is_moe() && c.text.dense_ffn().intermediate == 1792 && c.mtp && c.vision &&
                    !c.text.ple && c.text.sp_start_layer() == 0 &&
                    c.text.layers.back().mixer == MixerKind::Qsa && c.text.qsa.index_dim == 96 &&
                    c.text.qsa.index_heads == 6 && c.text.hc.lowrank == 72 &&
                    c.text.gdn.output_gate_type ==
                        (gate == "sigmoid" ? GdnOutputGate::Sigmoid : GdnOutputGate::Silu),
                "Dense no-PLE config lost a model axis");
    }
    m.erase("num_mtp_layers");
    m["mtp_num_hidden_layers"] = 1;
    require(models::qwen4::parse_config(dense, options).mtp, "MTP layer count spelling");
    t["output_gate_type"] = "relu";
    rejects([&] { (void)models::qwen4::parse_config(dense, options); }, "accepted invalid gate");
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

void hc_and_qsa_layouts() {
    const auto make_parent = [](QType format, QuantLayout layout, std::uint64_t rows,
                                std::uint64_t cols) {
        const std::array<std::uint64_t, 2> shape{rows, cols};
        return WeightParent{.geometry = weight_geometry(format, layout, shape)};
    };
    const auto bf16_down_inj = make_parent(QType::BF16, QuantLayout::Contiguous, 260, 8192);
    const auto bf16_up       = make_parent(QType::BF16, QuantLayout::Contiguous, 8192, 256);
    WeightView down_bf16{{256, 8192}, {{&bf16_down_inj, 0, 256 * 8192}}};
    WeightView inj_bf16{{4, 8192}, {{&bf16_down_inj, 256 * 8192, 260 * 8192}}};
    WeightView up_bf16{{8192, 256}, {{&bf16_up, 0, 8192 * 256}}};
    const auto bf16_profile = ops::describe_hc_mix({down_bf16, ops::LinearPolicy::A16Only},
                                                   {up_bf16, ops::LinearPolicy::A16Only},
                                                   {inj_bf16, ops::LinearPolicy::A16Only});
    require(std::holds_alternative<ops::HcBf16MixProfile>(bf16_profile) &&
                std::get<ops::HcBf16MixProfile>(bf16_profile).down_injection.n == 260,
            "BF16 HC mix profile");

    const auto fp8_down = make_parent(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 256, 8192);
    const auto fp8_up   = make_parent(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 8192, 256);
    const auto separate_inj = make_parent(QType::BF16, QuantLayout::Contiguous, 4, 8192);
    WeightView down_fp8{{256, 8192}, {{&fp8_down, 0, 256 * 8192}}};
    WeightView up_fp8{{8192, 256}, {{&fp8_up, 0, 8192 * 256}}};
    WeightView inj_sep{{4, 8192}, {{&separate_inj, 0, 4 * 8192}}};
    const auto fp8_profile = ops::describe_hc_mix({down_fp8, ops::LinearPolicy::AllowA8},
                                                  {up_fp8, ops::LinearPolicy::AllowA8},
                                                  {inj_sep, ops::LinearPolicy::AllowA8});
    require(std::holds_alternative<ops::HcFp8MixProfile>(fp8_profile) &&
                std::get<ops::HcFp8MixProfile>(fp8_profile).down.policy ==
                    ops::LinearPolicy::AllowA8 &&
                std::get<ops::HcFp8MixProfile>(fp8_profile).injection.policy ==
                    ops::LinearPolicy::A16Only,
            "FP8 HC mix profile");
    require(std::holds_alternative<ops::HcFp8FinalMixProfile>(ops::describe_hc_mix(
                {down_fp8, ops::LinearPolicy::AllowA8}, {up_fp8, ops::LinearPolicy::AllowA8})),
            "FP8 HC final mix profile");
    rejects<std::invalid_argument>(
        [&] {
            (void)ops::describe_hc_mix({down_fp8, ops::LinearPolicy::AllowA8},
                                       {up_bf16, ops::LinearPolicy::A16Only},
                                       {inj_sep, ops::LinearPolicy::A16Only});
        },
        "mixed FP8/BF16 HC down/up admitted");

    const auto qsa_all = make_parent(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, 9856, 2048);
    WeightView k{{512, 2048}, {{&qsa_all, 0, 512 * 2048}}};
    WeightView v{{512, 2048}, {{&qsa_all, 512 * 2048, 1024 * 2048}}};
    WeightView ik{{128, 2048}, {{&qsa_all, 1024 * 2048, 1152 * 2048}}};
    WeightView q{{4096, 2048}, {{&qsa_all, 1152 * 2048, 5248 * 2048}}};
    WeightView g{{4096, 2048}, {{&qsa_all, 5248 * 2048, 9344 * 2048}}};
    WeightView iq{{512, 2048}, {{&qsa_all, 9344 * 2048, 9856 * 2048}}};
    const std::array<ops::WeightInput, 6> contiguous_qsa{{{k, ops::LinearPolicy::AllowA8},
                                                          {v, ops::LinearPolicy::AllowA8},
                                                          {ik, ops::LinearPolicy::AllowA8},
                                                          {q, ops::LinearPolicy::AllowA8},
                                                          {g, ops::LinearPolicy::AllowA8},
                                                          {iq, ops::LinearPolicy::AllowA8}}};
    require(ops::linear_rows_are_contiguous(contiguous_qsa), "1-parent QSA contiguous detection");

    const auto other_parent = make_parent(QType::BF16, QuantLayout::Contiguous, 512, 2048);
    WeightView k_split{{512, 2048}, {{&other_parent, 0, 512 * 2048}}};
    const std::array<ops::WeightInput, 6> split_qsa{{{k_split, ops::LinearPolicy::A16Only},
                                                     {v, ops::LinearPolicy::AllowA8},
                                                     {ik, ops::LinearPolicy::AllowA8},
                                                     {q, ops::LinearPolicy::AllowA8},
                                                     {g, ops::LinearPolicy::AllowA8},
                                                     {iq, ops::LinearPolicy::AllowA8}}};
    require(!ops::linear_rows_are_contiguous(split_qsa), "2-parent QSA split detection");
}
} // namespace

int main() {
    try {
        bank_binding();
        config_compatibility();
        hc_and_qsa_layouts();
        require(models::resolve_architecture("Qwen4MoeForCausalLM", "qwen4_moe_text") ==
                    models::Architecture::Qwen4,
                "official Qwen4 architecture identity");
        require(models::resolve_architecture("Qwen4ExpForCausalLM", "qwen4_exp_text") ==
                    models::Architecture::Qwen4,
                "legacy Qwen4Exp architecture compatibility");
        require(models::architecture_name(models::Architecture::Qwen4) == "Qwen4ForCausalLM",
                "official Qwen4 architecture name");
        rejects<std::invalid_argument>(
            [] { (void)models::resolve_architecture("Qwen4MoeForCausalLM", "qwen4_exp_text"); },
            "mismatched Qwen4 architecture/model_type admitted");
        try {
            (void)models::resolve_architecture("NInferTableOverride", "ninfer_table_override");
            throw std::runtime_error("standalone table override admitted as base model");
        } catch (const std::invalid_argument& e) {
            require(std::string_view(e.what()).find("--ngram-table") != std::string_view::npos,
                    "override-as-base diagnostic omitted --ngram-table guidance");
        }
        std::cout << "PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
