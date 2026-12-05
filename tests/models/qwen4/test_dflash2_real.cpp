#include "ninfer/engine.h"
#include "core/platform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ninfer;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

std::filesystem::path artifact_path() {
    if (const auto* path = std::getenv("NINFER_TEST_QWEN4_DFLASH2_MODEL"); path && *path)
        return std::filesystem::is_regular_file(path) ? path : std::filesystem::path{};
    for (auto root = std::filesystem::current_path();; root = root.parent_path()) {
        auto candidate = root / "out/qwen4_35b_a3b.ninfer";
        if (std::filesystem::is_regular_file(candidate)) return candidate;
        if (root == root.root_path()) return {};
    }
}

RequestOptions greedy(unsigned tokens, bool reuse = false) {
    RequestOptions request;
    request.execution.requested_output_tokens = tokens;
    request.execution.sampling.temperature    = 0;
    request.execution.allow_prefix_reuse      = reuse;
    request.stop.include_model_defaults       = false;
    return request;
}

PreparedPrompt chat(Engine& engine, std::string text, bool thinking) {
    PromptInput input;
    input.options.enable_thinking = thinking;
    input.messages.push_back({.role  = ChatRole::User,
                              .parts = {{.kind = MessagePartKind::Text, .text = std::move(text)}}});
    return engine.prepare(std::move(input));
}

void check_speculation(const GenerationResult& result, std::size_t tokens) {
    const auto& stats = result.stats.speculative;
    require(result.generated_token_ids.size() == tokens &&
                result.finish_reason == FinishReason::OutputLimit,
            "DFlash2 did not generate the requested number of tokens");
    require(stats.enabled && stats.backend == SpeculativeBackend::DFlash2 && stats.rounds &&
                stats.drafted_tokens && stats.accepted_tokens <= stats.drafted_tokens,
            "DFlash2 did not verify a proposal");
}

double measure(Engine& engine, std::string_view name, std::string_view workload,
               PreparedPrompt prompt) {
    constexpr unsigned tokens = 96;
    const auto result         = engine.generate(std::move(prompt), greedy(tokens));
    check_speculation(result, tokens);
    const auto& stats    = result.stats.speculative;
    const double al      = 1.0 + double(stats.accepted_tokens) / stats.rounds;
    const double seconds = result.stats.timings.generation_wall_seconds;
    require(seconds > 0 && std::isfinite(seconds), "invalid generation time");
    std::cout << name << " workload=" << workload << " tokens=" << tokens
              << " rounds=" << stats.rounds << " drafted=" << stats.drafted_tokens
              << " accepted=" << stats.accepted_tokens << std::fixed << std::setprecision(6)
              << " AL=" << al << " tok/s=" << double(tokens - 1) / seconds << std::endl;
    return al;
}

void packed_and_reuse(Engine& engine) {
    // Run one long segment alongside distinctly sized short segments in a single prefill budget.
    const auto prose = engine.tokenize_text(
        "When the sun rose, the road was still quiet. A cyclist passed the orchard. ");
    require(!prose.empty(), "artifact tokenizer returned no tokens");
    const std::array lengths{2176U, 137U, 251U, 379U};
    std::array<std::vector<TokenId>, lengths.size()> inputs;
    std::vector<PreparedPrompt> prompts;
    for (std::size_t b = 0; b < lengths.size(); ++b) {
        auto& input = inputs[b];
        for (unsigned j = 0; j < lengths[b]; ++j) input.push_back(prose[(j + b) % prose.size()]);
        prompts.push_back(engine.prepare_tokens(input));
    }
    const auto dense = engine.generate(engine.prepare_tokens(inputs.front(), false), greedy(24));
    check_speculation(dense, 24);
    require(dense.stats.computed_prefill_tokens == lengths.front() &&
                dense.stats.timings.prefill_seconds > 0,
            "single-sequence prefill did not cross the draft window");
    const auto before = engine.begin_measurement();
    std::vector<GenerationHandle> handles;
    for (auto& prompt : prompts)
        handles.push_back(engine.submit(std::move(prompt), greedy(32, true)));
    std::vector<GenerationResult> results;
    for (auto& handle : handles) {
        results.push_back(handle.wait());
        check_speculation(results.back(), 32);
    }
    const auto after    = engine.end_measurement();
    const auto& prefill = after.executions[static_cast<std::size_t>(ExecutionKind::Prefill)];
    const auto& prior   = before.executions[static_cast<std::size_t>(ExecutionKind::Prefill)];
    require(prefill.rows - prior.rows > prefill.units - prior.units,
            "requests did not exercise packed ragged prefill");
    require(after.decode_by_batch.size() >= inputs.size() &&
                after.decode_by_batch[inputs.size() - 1].units > 0,
            "requests did not exercise four-row decode");

    auto continued        = inputs.front();
    const auto& generated = results.front().generated_token_ids;
    continued.insert(continued.end(), generated.begin(), generated.end() - 1);
    const auto frontier = continued.size();
    const auto result =
        engine.generate(engine.prepare_tokens(std::move(continued)), greedy(32, true));
    require(result.stats.prefix_reuse_path == PrefixReusePath::Checkpoint &&
                result.stats.reused_prompt_tokens == frontier &&
                result.stats.computed_prefill_tokens == 0,
            "long DFlash2 continuation did not reuse its exact checkpoint");
    check_speculation(result, 32);
    std::cout << "dense prefill=" << lengths.front()
              << " tokens, packed prefill rows=" << prefill.rows - prior.rows
              << " steps=" << prefill.units - prior.units
              << ", four-row decode, exact prefix reuse=" << frontier << " tokens" << std::endl;
}

void constrained(Engine& engine) {
    constexpr std::string_view answer =
        "One red kite crossed the green field and vanished over the hill.";
    PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(
        {.role  = ChatRole::User,
         .parts = {{.kind = MessagePartKind::Text, .text = "Describe what happened."}}});
    // Budget covers worst-case subword splits of the 64-byte grammar plus stop token.
    auto request                        = greedy(96);
    request.stop.include_model_defaults = true;
    request.constraint = OutputConstraint::grammar("root ::= \"" + std::string(answer) + "\"");
    // Exercise count commits and the sparse stochastic acceptance path with a singleton grammar.
    request.execution.sampling.temperature      = 0.8F;
    request.execution.sampling.presence_penalty = 0.5F;
    request.execution.sampling.seed             = 42;
    const auto result = engine.generate(engine.prepare(std::move(input)), std::move(request));
    require(result.content == answer && result.finish_reason == FinishReason::StopToken &&
                result.stats.speculative.rounds,
            "constrained DFlash2 generation failed");
}

void run(const std::filesystem::path& path, std::string_view mode) {
    const bool adaptive = mode == "adaptive";
    const bool eager    = mode == "eager";
    const auto head     = mode == "full" ? ProposalHead::Full : ProposalHead::Optimized;
    EngineOptions options;
    options.artifact_path   = path;
    options.max_context     = adaptive ? 3072 : 512;
    options.prefill_chunk   = adaptive ? 3072 : 512;
    options.max_concurrency = adaptive ? 4 : 1;
    options.kv_cache        = KvCacheStorage::Fp8E4m3fnGroup128Ue8m0;
    options.ple_placement =
        eager || NINFER_SHARED_PHYSICAL_MEMORY ? PlePlacement::Auto : PlePlacement::Host;
    options.use_cuda_graph                    = !eager;
    options.context_cache.host_capacity_bytes = 0;
    if (!adaptive)
        options.context_capacity = ContextCapacityPolicy::explicit_capacity(512ULL << 20);
    options.speculative = {SpeculativeBackend::DFlash2, 7, head,
                           adaptive ? SpeculativeLengthPolicy::Adaptive
                                    : SpeculativeLengthPolicy::Fixed};
    std::cout << "Qwen4 DFlash2 " << mode << std::endl;
    Engine engine(options);
    const auto& ple = engine.startup_report().load.ple;
    require(ple.has_value(), "calibrated Qwen4 artifact did not load PLE");
    if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0)
        require(ple->placement == ResolvedPlePlacement::Device, "DFlash2 did not use Device PLE");
    std::cout << "PLE placement="
              << (ple->placement == ResolvedPlePlacement::Host     ? "Host"
                  : ple->placement == ResolvedPlePlacement::Device ? "Device"
                                                                   : "Disk")
              << std::endl;
    require(engine.description().kv_pools.size() == 1,
            "DFlash2 allocated an additional paged KV pool");
    if (adaptive) {
        const auto& startup = engine.startup_report().speculative;
        require(startup && startup->calibrated &&
                    startup->target_widths == std::vector<std::uint32_t>{1, 4, 8},
                "DFlash2 adaptive target widths were not calibrated");
        std::cout << "adaptive calibration anchors=" << startup->calibration_anchors << std::endl;
        packed_and_reuse(engine);
    } else {
        const auto reasoning_al = measure(
            engine, mode, "reasoning",
            chat(engine,
                 "A school is planning a field trip. There are 176 students and 14 teachers. "
                 "Each bus has room for 42 people, costs $355, and the museum charges $13 "
                 "per student and $17 per teacher. The school received a $700 grant. What "
                 "is the remaining cost per student, rounded to the nearest cent, if "
                 "teachers do not pay? Explain the calculation step by step.",
                 true));
        require(reasoning_al >= 2.5, "DFlash2 reasoning acceptance length fell below 2.5");
        measure(engine, mode, "essay",
                chat(engine,
                     "Write a 600-word essay explaining how a compiler turns source code "
                     "into a working program. Begin with the lexical analysis phase.",
                     false));
        if (mode != "full") constrained(engine);
    }
}
} // namespace

int main(int argc, char** argv) {
    const auto path = artifact_path();
    if (path.empty()) {
        std::cout << "Qwen4 DFlash2 artifact unavailable (NINFER_TEST_QWEN4_DFLASH2_MODEL)\n";
        return 77;
    }
    try {
        const std::array<std::string_view, 4> modes{"full", "optimized", "eager", "adaptive"};
        if (argc == 1) {
            for (auto mode : modes) run(path, mode);
        } else if (argc == 2 && std::ranges::find(modes, argv[1]) != modes.end()) {
            run(path, argv[1]);
        } else {
            throw std::invalid_argument("expected full, optimized, eager or adaptive");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
