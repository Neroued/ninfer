#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "models/qwen3_5/config.h"
#include "models/qwen3_5/context_schema.h"
#include "models/qwen3_5/sharding.h"
#include "models/qwen3_5/weights.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/core/device.h"
#include "ninfer/model/topology.h"

#include <array>
#include <filesystem>
#include <iostream>
#include <string>
#include <string_view>
#include <cstdlib>

namespace {
ninfer::model::ParallelConfig make_pcfg(std::uint32_t dp, std::uint32_t pp, std::uint32_t pcp,
                                        std::uint32_t tp, std::uint32_t adp = 1,
                                        std::uint32_t ep = 1, std::uint32_t etp = 0,
                                        std::uint32_t vtp = 1) {
    ninfer::model::ParallelConfig c{};
    c.dp_size       = dp;
    c.pp_size       = pp;
    c.pcp_size      = pcp;
    c.tp_size       = tp;
    c.adp_size      = adp;
    c.ep_size       = ep;
    c.etp_size      = etp;
    c.vocab_tp_size = vtp;
    return c;
}

std::filesystem::path resolve_artifact(std::string_view filename) {
    if (const char* env_dir = std::getenv("NINFER_ARTIFACT_DIR");
        env_dir != nullptr && *env_dir != '\0') {
        return std::filesystem::path(env_dir) / filename;
    }
    const std::filesystem::path primary = std::filesystem::path("/home/neroued/ninfer/out") / filename;
    if (std::filesystem::exists(primary)) {
        return primary;
    }
    return std::filesystem::path("/home/neroued/models/Qwen3.5-NInfer") / filename;
}

} // namespace

TEST_CASE("Qwen3.5 config + 9-axis sharding + context schema across all 5 real artifacts") {
    const std::array<std::string, 5> files = {
        resolve_artifact("qwen3_6_35b_a3b.ninfer").string(),
        resolve_artifact("qwen3_6_27b.ninfer").string(),
        resolve_artifact("qwen3_6_27b_nvfp4.ninfer").string(),
        resolve_artifact("qwen3_8_27b.ninfer").string(),
        resolve_artifact("qwen3_8_27b_nvfp4.ninfer").string(),
    };

    const std::array<ninfer::model::ParallelConfig, 8> configs = {{
        make_pcfg(1, 1, 1, 1),          // Single GPU
        make_pcfg(1, 1, 1, 2, 1, 1, 0, 2), // D1: TP2 + VTP2
        make_pcfg(1, 2, 1, 1),          // D2: PP2
        make_pcfg(1, 1, 1, 2, 1, 2, 1, 2), // D3: TP2 + EP2 + VTP2
        make_pcfg(1, 1, 1, 2, 1, 1, 2, 2), // D4: TP2 + ETP2 + VTP2
        make_pcfg(2, 1, 1, 1, 1, 2, 1, 2), // D5: DP2 + EP2 + VTP2
        make_pcfg(1, 1, 1, 2, 2, 2, 1, 2), // D7: TP2 + ADP2 + EP2
        make_pcfg(1, 1, 2, 1),          // D8a: PCP2
    }};

    for (const auto& f : files) {
        REQUIRE(std::filesystem::exists(f));
        ninfer::artifact::Reader reader(f);
        CHECK(ninfer::models::qwen3_5::is_qwen3_5_artifact(reader));
        const auto cfg = ninfer::models::qwen3_5::parse_config(reader);
        CHECK(cfg.text.hidden_size > 0U);
        CHECK(cfg.text.vocab_size == 248320U);
        CHECK(cfg.vision.has_value());
        CHECK(cfg.mtp.present);
        CHECK(cfg.text.has_indexed_proposal);

        const auto res = ninfer::models::qwen3_5::load_embedded_resources(reader);
        CHECK(!res.tokenizer_json.empty());
        CHECK(!res.chat_template_jinja.empty());

        for (const auto& pcfg : configs) {
            if (!cfg.text.is_moe && (pcfg.ep_size > 1U || pcfg.etp_size > 1U)) { continue; }
            auto pcfg_copy = pcfg;
            if (pcfg_copy.pp_size == 2U) {
                const auto mid         = cfg.text.num_hidden_layers / 2U;
                pcfg_copy.stage_layers = {{0, mid}, {mid, cfg.text.num_hidden_layers}};
            }
            const auto topo = ninfer::model::build_topology(pcfg_copy);
            const auto plan = ninfer::models::qwen3_5::build_sharding_plan(reader, cfg, topo);
            CHECK(!plan.device_specs.empty());
            for (ninfer::model::RankId r = 0; r < topo.world_size(); ++r) {
                const auto rplan = ninfer::model::plan_rank_weights(plan.device_specs, topo, r);
                CHECK(rplan.assignments.size() == plan.device_specs.size());
                ninfer::models::qwen3_5::ContextBuildOptions copts{};
                copts.enable_mtp    = cfg.mtp.present;
                copts.enable_dflash = cfg.dflash.present;
                copts.kv_quant      = (f.find("qwen3_8") != std::string::npos)
                                          ? ninfer::models::qwen3_5::KvQuantMode::Fp8G128
                                          : ninfer::models::qwen3_5::KvQuantMode::Int8G64;
                const auto ctx = ninfer::models::qwen3_5::build_context_layout(cfg, topo, r, copts);
                CHECK(ctx.compiled.block_tokens == 64U);
                CHECK(ctx.compiled.device_state_bytes > 0U);
            }
        }
        std::cout << "[test_qwen3_5_load] verified config/sharding/schema for "
                  << std::filesystem::path(f).filename()
                  << " L=" << cfg.text.num_hidden_layers
                  << " moe=" << cfg.text.is_moe
                  << " dflash=" << (cfg.dflash.present ? (cfg.dflash.is_v2 ? "v2" : "v1") : "no")
                  << "\n";
    }
}

TEST_CASE("Qwen3.5 real GPU weight load (qwen3_8_27b_nvfp4 PP2 + qwen3_6_35b_a3b TP2+EP2+VTP2)") {
    ninfer::DeviceContext dev(0);
    auto exec = dev.compute_view();

    {
        ninfer::artifact::Reader reader(resolve_artifact("qwen3_8_27b_nvfp4.ninfer").string());
        const auto cfg = ninfer::models::qwen3_5::parse_config(reader);
        auto pcfg      = make_pcfg(1, 2, 1, 1);
        pcfg.stage_layers = {{0, 32}, {32, 64}};
        const auto topo   = ninfer::model::build_topology(pcfg);
        {
            auto w0 = ninfer::models::qwen3_5::load_weights(reader, cfg, topo, 0, 0, exec);
            CHECK(w0.owns_embedding);
            CHECK(!w0.owns_lm_head);
            CHECK(w0.vision.has_value());
            CHECK(!w0.mtp.loaded);
            CHECK(!w0.dflash.loaded);
            CHECK(w0.layers.size() == 32U);
            CHECK(w0.layers[0].dense.gate_up.weight.input_scale > 0.0F);
            CHECK(w0.layers[0].dense.gate_up.policy == ninfer::ops::ActivationPolicy::AllowA4);
            std::cout << "[load] 3.8-27B-NVFP4 PP2 rank0 bytes="
                      << (w0.device_weight_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
        }
        {
            auto w1 = ninfer::models::qwen3_5::load_weights(reader, cfg, topo, 1, 0, exec);
            CHECK(!w1.owns_embedding);
            CHECK(w1.owns_lm_head);
            CHECK(!w1.vision.has_value());
            CHECK(w1.mtp.loaded);
            CHECK(w1.dflash.loaded);
            CHECK(w1.dflash.is_v2);
            CHECK(w1.proposal.loaded);
            CHECK(w1.layers.size() == 32U);
            std::cout << "[load] 3.8-27B-NVFP4 PP2 rank1 bytes="
                      << (w1.device_weight_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
        }
    }

    {
        ninfer::artifact::Reader reader(resolve_artifact("qwen3_6_35b_a3b.ninfer").string());
        const auto cfg  = ninfer::models::qwen3_5::parse_config(reader);
        const auto topo = ninfer::model::build_topology(make_pcfg(1, 1, 1, 2, 1, 2, 1, 2));
        auto w0         = ninfer::models::qwen3_5::load_weights(reader, cfg, topo, 0, 0, exec);
        CHECK(w0.owns_embedding);
        CHECK(w0.owns_lm_head);
        CHECK(w0.vocab_shard_rows == 124160);
        CHECK(w0.layers.size() == 40U);
        CHECK(w0.layers[0].moe.device_experts.count == 256U);
        CHECK(w0.layers[0].moe.device_experts.gate_up.physical_count == 128U);
        CHECK(w0.layers[0].moe.device_experts.gate_up.expert_indices != nullptr);
        CHECK(w0.dflash.loaded);
        CHECK(!w0.dflash.is_v2);
        CHECK(w0.dflash.layers.size() == 6U);
        std::cout << "[load] 3.6-35B-A3B TP2+EP2+VTP2 rank0 bytes="
                  << (w0.device_weight_bytes() / (1024.0 * 1024.0 * 1024.0)) << " GiB\n";
    }
}
