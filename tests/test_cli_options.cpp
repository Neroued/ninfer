#include "product/config/options.h"
#include "product/logging/configuration.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
using ninfer::product::ConstraintKind;

ninfer::product::CliOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    return ninfer::product::parse_cli_options(static_cast<int>(argv.size()), argv.data());
}

ninfer::product::ServeOptions serve(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    return ninfer::product::parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

ninfer::product::ParsedLaunchOptions parse_launch(std::vector<std::string> arguments,
                                                  ninfer::product::EntryPoint entry) {
    std::vector<char*> argv;
    for (auto& argument : arguments) argv.push_back(argument.data());
    return ninfer::product::parse_launch_options(static_cast<int>(argv.size()), argv.data(), entry);
}

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template <class Function>
std::string rejection(Function&& function) {
    try {
        function();
    } catch (const std::invalid_argument& error) { return error.what(); }
    throw std::runtime_error("invalid configuration was accepted");
}

struct Files {
    fs::path root = fs::path(NINFER_SOURCE_DIR) / ".agent-tmp" /
                    ("config-test-" +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

    Files() { fs::create_directories(root); }

    ~Files() {
        std::error_code error;
        fs::remove_all(root, error);
    }

    fs::path write(std::string_view source) const {
        const auto path = root / "test.toml";
        std::ofstream file(path);
        file << source;
        if (!file) throw std::runtime_error("cannot write configuration fixture");
        return path;
    }
};

void test_ple_placement(const Files& files) {
    const auto path = files.write("[model]\npath = \"model.ninfer\"\n"
                                  "ngram_table = \"override.ngram-q8.ninfer\"\n"
                                  "[engine]\nple_placement = \"host\"\n");
    using ninfer::PlePlacement;
    const auto defaults = parse({"ninfer", "model.ninfer", "--prompt", "hello"});
    require(defaults.launch.engine.ple_placement == PlePlacement::Auto,
            "default PLE placement differs");
    require(defaults.launch.engine.ngram_table_path.empty(),
            "default ngram_table_path should be empty");
    const auto config = parse({"ninfer", "--config", path.string(), "--prompt", "hello"});
    require(config.launch.engine.ple_placement == PlePlacement::Host, "TOML did not select Host");
    require(config.launch.engine.ngram_table_path ==
                (files.root / "override.ngram-q8.ninfer").lexically_normal(),
            "TOML did not resolve relative ngram_table path");
    using namespace ninfer::product;
    const auto rendered = format_configuration(configuration_view(config));
    require(rendered.find("ple_placement") != std::string::npos &&
                rendered.find("host", rendered.find("ple_placement")) != std::string::npos,
            "startup config omitted Host placement");
    require(rendered.find("ngram_table") != std::string::npos &&
                rendered.find("override.ngram-q8.ninfer") != std::string::npos,
            "startup config omitted ngram_table");
    const auto cleared = parse({"ninfer", "--config", path.string(), "--prompt", "hello",
                                "--ngram-table", ""});
    require(cleared.launch.engine.ngram_table_path.empty(),
            "CLI empty --ngram-table did not clear TOML override");
    for (const auto [name, expected] : {std::pair{"auto", PlePlacement::Auto},
                                        {"device", PlePlacement::Device},
                                        {"host", PlePlacement::Host},
                                        {"disk", PlePlacement::Disk}}) {
        require(parse({"ninfer", "--config", path.string(), "--prompt", "hello", "--ple-placement",
                       name})
                        .launch.engine.ple_placement == expected,
                "CLI PLE placement did not override TOML");
    }
    const auto perplexity = parse_launch(
        {"ninfer-perplexity", "model.ninfer", "--ngram-table", "q8.ninfer", "--ple-placement",
         "device"},
        ninfer::product::EntryPoint::Perplexity);
    require(perplexity.launch.engine.ple_placement == PlePlacement::Device &&
                perplexity.launch.engine.ngram_table_path.filename() == "q8.ninfer",
            "Perplexity entry point did not accept --ngram-table and --ple-placement device");
    require(rejection([] {
                (void)parse(
                    {"ninfer", "model.ninfer", "--prompt", "hello", "--ple-placement", "gpu"});
            }).find("ple-placement") != std::string::npos,
            "invalid PLE placement lacked an option diagnostic");
}

void test_arguments() {
    const auto defaults = parse({"ninfer", "--prompt", "hello", "model.ninfer"});
    const auto& engine  = defaults.launch.engine;
    require(engine.max_context == 8192 &&
                engine.linear_state_dtype == ninfer::LinearStateDType::Float32 &&
                engine.context_capacity.mode == ninfer::ContextCapacityMode::Automatic &&
                engine.memory_headroom_bytes == (512ULL << 20),
            "shared context defaults differ");
    require(!engine.context_cache.enabled && engine.context_cache.host_capacity_bytes == 0,
            "CLI cache defaults differ");
    require(defaults.launch.generation.max_tokens == 128 &&
                defaults.launch.generation.sampling.seed == 0,
            "CLI generation defaults differ");
    const auto resources =
        parse({"ninfer", "model.ninfer", "--prompt", "hello", "--max-concurrency", "4",
               "--context-capacity", "2GiB", "--host-cache-capacity", "64MiB", "--prefix-reuse",
               "--preserve-thinking", "--cuda-graph=false", "--linear-state-dtype", "bf16"});
    require(resources.launch.engine.context_capacity.explicit_bytes == (2ULL << 30) &&
                resources.launch.engine.context_cache.host_capacity_bytes == (64ULL << 20) &&
                resources.launch.engine.context_cache.enabled &&
                resources.launch.engine.linear_state_dtype == ninfer::LinearStateDType::BFloat16 &&
                !resources.launch.engine.use_cuda_graph &&
                resources.launch.generation.preserve_thinking == true,
            "explicit resources were overwritten");
    require(parse({"ninfer", "--config", "does-not-exist.toml", "--help"}).help_requested,
            "help accessed the configuration file");
    require(parse({"ninfer", "model.ninfer", "--prompt", "--help"}).prompt == "--help",
            "an option value was interpreted as help");
    require(parse({"ninfer", "--prompt", "x", "--", "-model.ninfer"})
                    .launch.engine.artifact_path.filename() == "-model.ninfer",
            "option terminator did not preserve positional input");
    for (auto suffix :
         std::vector<std::vector<std::string>>{{"--prefill-chunk", "0"},
                                               {"--prefill-chunk", "129"},
                                               {"--prefill-chunk", "auto"},
                                               {"--thinking-budget", "0"},
                                               {"--thinking-budget", "8", "--no-thinking"},
                                               {"--reasoning-effort", "high", "--no-thinking"},
                                               {"--regex", "a", "--choice", "b"},
                                               {"--prompt", "other", "--messages", "messages.json"},
                                               {"--seed", "18446744073709551616"},
                                               {"--temperature", "nan"},
                                               {"--linear-state-dtype", "fp16"},
                                               {"--spec", "dflash2", "--draft-tokens", "16"}}) {
        std::vector<std::string> args{"ninfer", "model.ninfer", "--prompt", "hello"};
        args.insert(args.end(), suffix.begin(), suffix.end());
        rejection([&] { parse(args); });
    }
    const auto literals = parse({"ninfer", "model.ninfer", "--prompt", "hello", "--choice", "",
                                 "--choice", "a|b", "--choice", "你好"});
    require(literals.constraint.kind == ConstraintKind::Choice &&
                literals.constraint.choices == std::vector<std::string>{"", "a|b", "你好"},
            "literal choices changed");
    require(parse({"ninfer", "model.ninfer", "--prompt", "x", "--regex", ""}).constraint.kind ==
                ConstraintKind::Regex,
            "empty regex was treated as absent");
    for (const auto* backend : {"mtp", "dflash", "dflash2"}) {
        const auto configured = parse({"ninfer", "model.ninfer", "--prompt", "x", "--spec", backend,
                                       "--draft-tokens", "3", "--vision"});
        require(configured.launch.engine.speculative.draft_tokens == 3 &&
                    configured.launch.engine.enable_vision,
                "speculative and Vision controls were not retained");
    }
}

void test_speculative_length_policy(const Files& files) {
    using ninfer::SpeculativeLengthPolicy;
    using namespace ninfer::product;
    require(ninfer::EngineOptions{}.speculative.length_policy == SpeculativeLengthPolicy::Adaptive,
            "C++ length policy default differs");
    const auto path = files.write(R"(
model.path = 'model.ninfer'
cli.prompt = 'hello'
speculative.backend = 'mtp'
speculative.draft_tokens = 3
)");
    for (const auto entry : {EntryPoint::Cli, EntryPoint::Serve, EntryPoint::Bench}) {
        const auto parse_shared = [&](std::vector<std::string> arguments) {
            std::vector<char*> argv;
            for (auto& argument : arguments) argv.push_back(argument.data());
            return parse_launch_options(static_cast<int>(argv.size()), argv.data(), entry).launch;
        };
        const auto expected = entry == EntryPoint::Cli ? SpeculativeLengthPolicy::Fixed
                                                       : SpeculativeLengthPolicy::Adaptive;
        const auto other    = entry == EntryPoint::Cli ? "adaptive" : "fixed";
        const auto defaults = parse_shared({"ninfer", "--config", path.string()});
        require(defaults.engine.speculative.length_policy == expected,
                "entry-point length policy default differs");
        const auto override =
            parse_shared({"ninfer", "--config", path.string(), "--spec-length-policy", other});
        require(override.engine.speculative.length_policy != expected,
                "entry-point parser ignored the policy override");
        const auto view = configuration_view(override, entry);
        const auto head =
            std::ranges::find(view.items, "speculative.proposal_head", &ConfigurationItem::key);
        const auto policy =
            std::ranges::find(view.items, "speculative.length_policy", &ConfigurationItem::key);
        require(head != view.items.end() && policy != view.items.end() && policy == head + 1 &&
                    std::get<std::string>(policy->value) == other &&
                    policy->source.kind == ConfigSourceKind::CommandLine,
                "configuration view lost the effective policy, order, or source");
    }

    for (const auto* value : {"adaptive", "fixed"}) {
        const auto message = rejection([&] {
            parse({"ninfer", "--config", path.string(), "--spec", "none", "--spec-length-policy",
                   value});
        });
        require(message.find("--spec-length-policy") != std::string::npos &&
                    message.find("disabled speculative backend requires default length policy") !=
                        std::string::npos,
                "same-layer conflict lost the length policy diagnostic");
    }
    const auto invalid = rejection(
        [&] { parse({"ninfer", "--config", path.string(), "--spec-length-policy", "auto"}); });
    require(invalid.find("--spec-length-policy") != std::string::npos,
            "invalid length policy lost the field diagnostic");
    const auto disabled = parse(
        {"ninfer", "--config", path.string(), "--spec", "none", "--spec-length-policy", "default"});
    require(disabled.launch.engine.speculative.length_policy == SpeculativeLengthPolicy::Fixed,
            "default policy was rejected or failed to resolve with disabled speculation");

    files.write(R"(
model.path = 'model.ninfer'
cli.prompt = 'hello'
speculative.backend = 'none'
speculative.length_policy = 'fixed'
)");
    const auto conflict = rejection([&] { parse({"ninfer", "--config", path.string()}); });
    require(conflict.find("speculative.length_policy") != std::string::npos &&
                conflict.find("disabled speculative backend requires default length policy") !=
                    std::string::npos,
            "file policy conflict lost the length policy diagnostic");
}

void test_memory_headroom(const Files& files) {
    using namespace ninfer::product;
    const auto path = files.write(R"(
model.path = 'model.ninfer'
engine.context_capacity = '2GiB'
engine.memory_headroom = '768MiB'
cli.prompt = 'hello'
)");
    for (const auto entry :
         {EntryPoint::Cli, EntryPoint::Serve, EntryPoint::Bench, EntryPoint::Perplexity}) {
        const auto parse_shared = [&](std::vector<std::string> arguments) {
            std::vector<char*> argv;
            for (auto& argument : arguments) argv.push_back(argument.data());
            return parse_launch_options(static_cast<int>(argv.size()), argv.data(), entry);
        };
        const auto file = parse_shared({"ninfer", "--config", path.string()});
        require(file.launch.engine.memory_headroom_bytes == (768ULL << 20) &&
                    file.launch.engine.context_capacity.explicit_bytes == (2ULL << 30),
                "file headroom was lost with explicit Context capacity");
        for (const auto* capacity : {"auto", "2GiB"}) {
            const auto overridden =
                parse_shared({"ninfer", "--config", path.string(), "--memory-headroom", "0B",
                              "--context-capacity", capacity});
            require(overridden.launch.engine.memory_headroom_bytes == 0,
                    "Context policy reset explicit zero headroom");
            bool shown = false;
            for (const auto& item : configuration_view(overridden.launch, entry).items) {
                if (item.key != "engine.memory_headroom") continue;
                shown = std::get<std::uint64_t>(item.value) == 0 &&
                        item.unit == ConfigurationUnit::Bytes &&
                        item.source.kind == ConfigSourceKind::CommandLine;
            }
            require(shown, "startup configuration lost effective headroom or its source");
        }
        const auto fractional =
            parse_shared({"ninfer", "--config", path.string(), "--memory-headroom", "0.25GiB"});
        require(fractional.launch.engine.memory_headroom_bytes == (256ULL << 20),
                "headroom quantity lost exact bytes");
    }
    for (const auto* value : {"-1", "auto", "1.1B", "18446744073709551616B"}) {
        rejection([&] { serve({"ninfer-serve", "model.ninfer", "--memory-headroom", value}); });
    }
}

void test_file_merge(const Files& files) {
    const auto path = files.write(R"(
[model]
path = "weights/model.ninfer"
vision = true
[vision]
memory_budget = "512MiB"
[engine]
max_context = 16384
linear_state_dtype = "bf16"
context_capacity = "1.5GiB"
prefill_chunk = 4096
cuda_graph = true
[context_cache]
host_capacity = "0.0625MiB"
[speculative]
backend = "mtp"
draft_tokens = 3
proposal_head = "optimized"
length_policy = "adaptive"
[generation]
thinking = true
[generation.sampling]
temperature = 0.8
seed = "18446744073709551615"
[cli]
prompt = "file prompt"
reasoning_effort = "high"
stop_token_ids = [42]
stop = ["END"]
[cli.constraint]
kind = "regex"
regex = "file"
)");
    const auto base = parse({"ninfer", "--config", path.string()});
    require(base.launch.engine.artifact_path == files.root / "weights/model.ninfer",
            "file-relative model path changed");
    require(base.launch.engine.context_capacity.explicit_bytes == (1536ULL << 20) &&
                base.launch.engine.linear_state_dtype == ninfer::LinearStateDType::BFloat16 &&
                base.launch.engine.context_cache.host_capacity_bytes == 65536 &&
                base.launch.engine.vision_memory_budget_bytes == (512ULL << 20),
            "file values or exact capacity conversion failed");
    require(base.launch.engine.speculative.length_policy ==
                ninfer::SpeculativeLengthPolicy::Adaptive,
            "file length policy was ignored");
    const auto reset =
        parse({"ninfer", "--config", path.string(), "--spec-length-policy", "default"});
    require(reset.launch.engine.speculative.length_policy == ninfer::SpeculativeLengthPolicy::Fixed,
            "explicit policy reset retained the file value");
    require(base.launch.generation.sampling.seed == UINT64_MAX,
            "uint64 seed string lost precision");
    const auto replaced = parse({"ninfer",
                                 "--max-context=32768",
                                 "--linear-state-dtype",
                                 "fp32",
                                 "--config",
                                 path.string(),
                                 "--messages",
                                 "local.json",
                                 "--no-vision",
                                 "--vision-memory-budget",
                                 "768MiB",
                                 "--spec",
                                 "none",
                                 "--temperature",
                                 "model",
                                 "--seed",
                                 "default",
                                 "--no-thinking",
                                 "--context-capacity",
                                 "auto",
                                 "--host-cache-capacity",
                                 "default",
                                 "--choice",
                                 "",
                                 "--clear-stops",
                                 "--reasoning-stop",
                                 "FIN"});
    require(replaced.launch.engine.max_context == 32768 &&
                replaced.launch.engine.linear_state_dtype == ninfer::LinearStateDType::Float32 &&
                replaced.launch.engine.context_capacity.mode ==
                    ninfer::ContextCapacityMode::Automatic &&
                !replaced.launch.engine.enable_vision &&
                replaced.launch.engine.vision_memory_budget_bytes == (768ULL << 20),
            "command-line overrides were applied before the file");
    require(replaced.prompt.empty() && replaced.messages_path == fs::absolute("local.json"),
            "input choice or argv path base failed");
    require(replaced.launch.engine.speculative.backend == ninfer::SpeculativeBackend::None &&
                replaced.launch.engine.speculative.draft_tokens == 0 &&
                replaced.launch.engine.speculative.proposal_head == ninfer::ProposalHead::Full &&
                replaced.launch.engine.speculative.length_policy ==
                    ninfer::SpeculativeLengthPolicy::Fixed,
            "disabled backend retained dependent settings");
    require(!replaced.launch.generation.sampling.temperature &&
                replaced.launch.generation.sampling.seed == 0 &&
                replaced.launch.engine.context_cache.host_capacity_bytes == 0,
            "explicit reset inherited lower-priority values");
    require(replaced.launch.generation.enable_thinking == false && !replaced.reasoning_effort,
            "higher-priority thinking did not replace the effort");
    require(replaced.constraint.kind == ConstraintKind::Choice &&
                replaced.constraint.choices == std::vector<std::string>{""},
            "constraint selection did not replace the whole group");
    require(replaced.stop_token_ids.empty() && replaced.stop_strings.size() == 1 &&
                replaced.stop_strings[0].text == "FIN" &&
                replaced.stop_strings[0].channel == ninfer::OutputChannel::Reasoning,
            "clear-stops did not reset all three lists");
    const auto lists = parse({"ninfer", "--config", path.string(), "--stop", "A", "--stop", "B",
                              "--constraint", "none"});
    require(lists.stop_token_ids == std::vector<ninfer::TokenId>{42} &&
                lists.stop_strings.size() == 2 && lists.stop_strings.front().text == "A" &&
                lists.constraint.kind == ConstraintKind::None,
            "first list occurrence did not replace only its inherited list");
    const auto rendered =
        ninfer::product::format_configuration(ninfer::product::configuration_view(replaced));
    require(rendered.find("[argv:") != std::string::npos &&
                rendered.find("[file:") != std::string::npos,
            "configuration display lost provenance");
}

void test_file_errors_and_example(const Files& files) {
    for (const auto* extra :
         {"[unknown]\n", "[engine]\ndevice = '0'\n", "[engine]\nmax_context = 1.5\n",
          "[model]\nvision = 'false'\n", "[engine]\ndevice = -1\n",
          "[generation.sampling]\ntemperature = inf\n", "[engine]\ndevice = 0\ndevice = 1\n",
          "[engine]\ncontext_capacity = 0\n", "[speculative]\nbackend = 'mtp'\n"}) {
        const auto path =
            files.write(std::string("model.path = 'model.ninfer'\ncli.prompt = 'x'\n") + extra);
        const auto message = rejection([&] { parse({"ninfer", "--config", path.string()}); });
        require(message.find(path.string() + ":") != std::string::npos,
                "file diagnostic lost source location");
    }
    const auto inactive = files.write("model.path = 'model.ninfer'\ncli.prompt = 'x'\ncli.messages "
                                      "= 'missing.json'\ncli.constraint.kind = 'grammar'\n");
    require(serve({"ninfer-serve", "--config", inactive.string()}).launch.engine.max_context ==
                8192,
            "inactive CLI paths were opened or required");
    const auto example = fs::path(NINFER_SOURCE_DIR) / "ninfer.example.toml";
    const auto cli     = parse({"ninfer", "--config", example.string()});
    const auto server  = serve({"ninfer-serve", "--config", example.string()});
    require(cli.launch.engine.artifact_path ==
                fs::path(NINFER_SOURCE_DIR) / "out/qwen3_8_flash_next.ninfer",
            "root example path is not relative to its file");
    require(
        cli.launch.generation.max_tokens == 128 && server.launch.generation.max_tokens == 8192 &&
            cli.launch.engine.linear_state_dtype == ninfer::LinearStateDType::Float32 &&
            server.launch.engine.linear_state_dtype == ninfer::LinearStateDType::Float32 &&
            !cli.launch.engine.context_cache.enabled && server.launch.engine.context_cache.enabled,
        "shared example did not select entry-specific defaults");
}

void test_deployment(const Files& files) {
    const std::string source = R"(
model.path = 'model.ninfer'
cli.prompt = 'hello'
[distributed]
coordinator_node = 10
control_host = '192.168.100.51'
connect_timeout = '15s'
shutdown_timeout = '2s'
[distributed.parallel]
tp = 2
ep = 2
[[distributed.nodes]]
id = 10
worker = '/home/neroued/ninfer/build/apps/ninfer-worker'
artifact = '/home/neroued/ninfer/out/model.ninfer'
[[distributed.nodes]]
id = 20
ssh = 'neroued@192.168.100.50'
worker = '/home/neroued/ninfer/build/apps/ninfer-worker'
artifact = '/home/neroued/ninfer/out/model.ninfer'
[distributed.nodes.environment]
NCCL_SOCKET_IFNAME = '=enp1s0f0np0'
[[distributed.ranks]]
rank = 0
node = 10
device = 0
[[distributed.ranks]]
rank = 1
node = 20
device = 0
)";
    const auto path          = files.write(source);
    const auto cli           = parse({"ninfer", "--config", path.string()});
    const auto server        = serve({"ninfer-serve", "--config", path.string()});
    require(cli.launch.engine.deployment && server.launch.engine.deployment,
            "entry lost deployment configuration");
    const auto& d = *cli.launch.engine.deployment;
    require(d.coordinator_node == 10 && d.parallel.tp == 2 && d.parallel.ep == 2 &&
                d.parallel.dp == 1 && d.parallel.adp == 1 && d.ranks.size() == 2 &&
                d.connect_timeout_ms == 15000 && d.shutdown_timeout_ms == 2000 &&
                d.control_port == 0 &&
                d.nodes[1].environment.at("NCCL_SOCKET_IFNAME") == "=enp1s0f0np0",
            "deployment values differ");
    const auto printed =
        ninfer::product::format_configuration(ninfer::product::configuration_view(cli));
    require(printed.find("nodes[1].ssh") != std::string::npos &&
                printed.find("192.168.100.50") != std::string::npos &&
                printed.find("parallel.adp") != std::string::npos,
            "deployment is missing from startup display");
    auto adp_source                        = source;
    constexpr std::string_view adp_setting = "adp = 2\n";
    adp_source.insert(adp_source.find("[[distributed.nodes]]"), adp_setting);
    const auto adp_path   = files.write(adp_source);
    const auto adp_cli    = parse({"ninfer", "--config", adp_path.string()});
    const auto adp_server = serve({"ninfer-serve", "--config", adp_path.string()});
    require(adp_cli.launch.engine.deployment->parallel.adp == 2 &&
                adp_server.launch.engine.deployment->parallel.adp == 2 &&
                adp_cli.launch.engine.deployment->parallel.dp == 1,
            "attention DP was not preserved independently of full-model replicas");
    adp_source.replace(adp_source.find(adp_setting), adp_setting.size(), "adp = 0\n");
    const auto invalid_adp = files.write(adp_source);
    const auto adp_error = rejection([&] { parse({"ninfer", "--config", invalid_adp.string()}); });
    require(adp_error.find(invalid_adp.string() + ":") != std::string::npos,
            "attention DP diagnostic lost its source location");
    for (const auto& [before, after] :
         std::vector<std::pair<std::string, std::string>>{{"rank = 1", "rank = 0"},
                                                          {"node = 20", "node = 99"},
                                                          {"tp = 2", "tp = 0"},
                                                          {"connect_timeout", "connect_timout"},
                                                          {"worker = '/", "worker = '"}}) {
        auto invalid = source;
        invalid.replace(invalid.find(before), before.size(), after);
        const auto file  = files.write(invalid);
        const auto error = rejection([&] { parse({"ninfer", "--config", file.string()}); });
        require(error.find(file.string() + ":") != std::string::npos,
                "deployment diagnostic lost its source location");
    }

    // Per-node ngram_table parsing, validation, display, and CLI override precedence.
    auto ngram_source = source;
    const auto first_art = ngram_source.find("artifact = '/home/neroued/ninfer/out/model.ninfer'");
    ngram_source.insert(
        first_art + std::string("artifact = '/home/neroued/ninfer/out/model.ninfer'").size(),
        "\nngram_table = '/home/neroued/ninfer/out/node0.ngram-q8.ninfer'");
    const auto second_art = ngram_source.rfind("artifact = '/home/neroued/ninfer/out/model.ninfer'");
    ngram_source.insert(
        second_art + std::string("artifact = '/home/neroued/ninfer/out/model.ninfer'").size(),
        "\nngram_table = '/home/neroued/ninfer/out/node1.ngram-q8.ninfer'");
    const auto ngram_path = files.write(ngram_source);
    const auto ngram_cli  = parse({"ninfer", "--config", ngram_path.string()});
    require(ngram_cli.launch.engine.deployment->nodes[0].ngram_table ==
                "/home/neroued/ninfer/out/node0.ngram-q8.ninfer" &&
                ngram_cli.launch.engine.deployment->nodes[1].ngram_table ==
                    "/home/neroued/ninfer/out/node1.ngram-q8.ninfer",
            "per-node ngram_table was not parsed");
    const auto ngram_printed =
        ninfer::product::format_configuration(ninfer::product::configuration_view(ngram_cli));
    require(ngram_printed.find("nodes[0].ngram_table") != std::string::npos &&
                ngram_printed.find("node1.ngram-q8.ninfer") != std::string::npos,
            "per-node ngram_table missing from startup display");
    const auto cleared_cli =
        parse({"ninfer", "--config", ngram_path.string(), "--ngram-table", ""});
    require(cleared_cli.launch.engine.ngram_table_path.empty() &&
                cleared_cli.launch.engine.deployment->nodes[0].ngram_table.empty() &&
                cleared_cli.launch.engine.deployment->nodes[1].ngram_table.empty(),
            "CLI --ngram-table \"\" did not clear per-node TOML ngram_table");
    const auto overridden_cli = parse(
        {"ninfer", "--config", ngram_path.string(), "--ngram-table", "/tmp/cli.ngram-bf16.ninfer"});
    require(overridden_cli.launch.engine.ngram_table_path == "/tmp/cli.ngram-bf16.ninfer" &&
                overridden_cli.launch.engine.deployment->nodes[0].ngram_table.empty() &&
                overridden_cli.launch.engine.deployment->nodes[1].ngram_table.empty(),
            "CLI --ngram-table did not override per-node TOML ngram_table");
    for (const auto& [before, after] : std::vector<std::pair<std::string, std::string>>{
             {"ngram_table = '/home/neroued/ninfer/out/node0.ngram-q8.ninfer'",
              "ngram_table = 'relative.ninfer'"},
             {"ngram_table = '/home/neroued/ninfer/out/node0.ngram-q8.ninfer'",
              "ngram_table = '/home/neroued/ninfer/out/node0.bin'"}}) {
        auto invalid = ngram_source;
        invalid.replace(invalid.find(before), before.size(), after);
        const auto file  = files.write(invalid);
        const auto error = rejection([&] { parse({"ninfer", "--config", file.string()}); });
        require(error.find(file.string() + ":") != std::string::npos,
                "invalid per-node ngram_table diagnostic lost its source location");
    }
}

void test_context_display() {
    ninfer::EngineDescription description;
    description.ranks.resize(2);
    description.max_context                     = 262144;
    description.context_token_capacity_estimate = 1048576;
    description.context_pools = {{0, ninfer::ContextMemoryDomain::Device, 8ULL << 30, 1ULL << 20},
                                 {1, ninfer::ContextMemoryDomain::Device, 6ULL << 30, 1ULL << 20},
                                 {0, ninfer::ContextMemoryDomain::Host, 1ULL << 30, 1ULL << 20}};
    const auto text           = ninfer::product::format_context_capacity(description);
    require(text.find("across 2 ranks") != std::string::npos &&
                text.find("host ") != std::string::npos &&
                text.find("KV ~1,048,576 tokens") != std::string::npos &&
                text.find("~4.0 x 262144-token contexts") != std::string::npos &&
                text.find('\n') == std::string::npos,
            "Context display lost the shared estimate or expanded beyond one line");
}

void test_swa_and_dspark_options(const Files& files) {
    const auto def = parse({"ninfer", "m.ninfer", "--prompt", "hi"});
    require(def.launch.engine.swa_kv_cache == ninfer::KvCacheStorage::BFloat16,
            "default swa_kv_dtype must be bf16");
    const auto fp8 = parse({"ninfer", "m.ninfer", "--prompt", "hi", "--swa-kv-dtype", "fp8",
                            "--spec", "dspark"});
    require(fp8.launch.engine.swa_kv_cache == ninfer::KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 &&
                fp8.launch.engine.speculative.backend == ninfer::SpeculativeBackend::DSpark &&
                fp8.launch.engine.speculative.draft_tokens == 7,
            "swa-kv-dtype fp8 and dspark default draft_tokens=7 failed");
    const auto custom = parse({"ninfer", "m.ninfer", "--prompt", "hi", "--spec", "dspark",
                               "--draft-tokens", "4"});
    require(custom.launch.engine.speculative.draft_tokens == 4,
            "dspark explicit draft_tokens failed");
    const auto toml = files.write(
        "model.path = 'm.ninfer'\ncli.prompt = 'hi'\n"
        "[engine]\nswa_kv_dtype = 'fp8'\n[speculative]\nbackend = 'dspark'\ndraft_tokens = 5\n");
    const auto from_file = parse({"ninfer", "--config", toml.string()});
    require(from_file.launch.engine.swa_kv_cache == ninfer::KvCacheStorage::Fp8E4m3fnGroup128Ue8m0 &&
                from_file.launch.engine.speculative.backend == ninfer::SpeculativeBackend::DSpark &&
                from_file.launch.engine.speculative.draft_tokens == 5,
            "TOML swa_kv_dtype / dspark failed");
    (void)rejection([&] {
        parse({"ninfer", "m.ninfer", "--prompt", "hi", "--swa-kv-dtype", "nvfp4"});
    });
    (void)rejection([&] {
        parse({"ninfer", "m.ninfer", "--prompt", "hi", "--spec", "dspark", "--draft-tokens", "8"});
    });
    (void)rejection([&] {
        parse({"ninfer", "m.ninfer", "--prompt", "hi", "--spec", "dspark", "--draft-tokens", "0"});
    });
}

} // namespace

int main() {
    try {
        Files files;
        test_arguments();
        test_ple_placement(files);
        test_speculative_length_policy(files);
        test_memory_headroom(files);
        test_file_merge(files);
        test_file_errors_and_example(files);
        test_deployment(files);
        test_context_display();
        test_swa_and_dspark_options(files);
        std::cout << "ok\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
