#include <doctest.h>

#include "common/runtime_assembly.h"
#include "ninfer/error.h"

#include <stdexcept>
#include <string>
#include <vector>

namespace ninfer::runtime {

TEST_CASE("Launch model flags override TOML and reject malformed input") {
    ServeLaunchConfig cfg;
    parse_serve_toml(R"(
[server]
host = "localhost"
[model]
linear_state_dtype = "BF16"
ngram_placement = "disk"
[engine]
prefix_cache = false
warmup = false
[memory]
device_memory_budget = "8GiB"
vision_memory_budget = "128MiB"
[pd]
rdma_hcas = ["hca0", "hca1"]
)",
                     cfg);
    auto& opt = cfg.driver.rank0_options;
    CHECK(cfg.serving.http.bind_host == "localhost");
    CHECK(opt.linear_state_dtype == DType::BF16);
    CHECK(opt.ngram_placement == model::NgramPlacement::Disk);
    CHECK_FALSE(opt.enable_prefix_cache);
    CHECK_FALSE(opt.enable_warmup);
    CHECK(opt.memory.device_memory_budget == (8ULL << 30));
    CHECK(opt.memory.vision_memory_budget == (128ULL << 20));
    CHECK(opt.pd_transfer.rdma_hcas == std::vector<std::string>{"hca0", "hca1"});

    const auto apply = [&](std::string flag, std::string value) {
        char* argv[] = {flag.data(), value.data()};
        int i        = 0;
        return parse_model_load_cli_arg(i, 2, argv, opt);
    };
    for (auto [text, dtype] : {std::pair{"fp32", DType::FP32}, std::pair{"FP32", DType::FP32},
                               std::pair{"bf16", DType::BF16}, std::pair{"BF16", DType::BF16}}) {
        REQUIRE(apply("--linear-state-dtype", text));
        CHECK(opt.linear_state_dtype == dtype);
    }
    for (const auto text : {"fp16", "Bf16", ""}) {
        CHECK_THROWS_AS(apply("--linear-state-dtype", text), std::invalid_argument);
        CHECK_THROWS_AS(
            parse_serve_toml(std::string("[model]\nlinear_state_dtype='") + text + "'", cfg),
            std::invalid_argument);
    }
    REQUIRE(apply("--prefix-cache", "true"));
    CHECK(opt.enable_prefix_cache);
    for (const auto flag : {"--graph", "--warmup", "--vision", "--overlap", "--prefix-cache"}) {
        for (const auto value : {"0", "1", "true", "false"}) CHECK(apply(flag, value));
        for (const auto value : {"2", "1x", "typo", ""}) {
            CHECK_THROWS_AS(apply(flag, value), std::invalid_argument);
        }
    }
    CHECK_THROWS_AS(parse_serve_toml("[engine]\nprefix_cache=2", cfg), ConfigError);
    CHECK_THROWS_AS(parse_serve_toml("[engine]\nwarmup='true'", cfg), ConfigError);
}

} // namespace ninfer::runtime
