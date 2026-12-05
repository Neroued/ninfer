#include "ninfer/engine.h"
#include "core/platform.h"

#include <array>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
using namespace ninfer;

void check_round(Engine& engine, unsigned constrained, bool speculative) {
    const std::array<std::string, 4> answers{
        "One red kite crossed the green field.", "Two blue boats entered the harbor.",
        "Three gray horses ran past the gate.", "Four black birds landed on the roof."};
    PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back(
        {.role  = ChatRole::User,
         .parts = {{.kind = MessagePartKind::Text, .text = "Describe what happened."}}});
    std::vector<PreparedPrompt> prompts;
    for (std::size_t i = 0; i < answers.size(); ++i) prompts.push_back(engine.prepare(input));
    std::vector<GenerationHandle> handles;
    for (std::size_t i = 0; i < answers.size(); ++i) {
        RequestOptions request;
        request.execution.requested_output_tokens   = 24;
        request.execution.sampling.temperature      = 0;
        request.execution.sampling.presence_penalty = i % 2 ? 0.5F : 0;
        if (constrained & (1U << i))
            request.constraint = OutputConstraint::grammar("root ::= \"" + answers[i] + "\"");
        handles.push_back(engine.submit(std::move(prompts[i]), std::move(request)));
    }
    for (std::size_t i = 0; i < answers.size(); ++i) {
        const auto result = handles[i].wait();
        if (result.generated_token_ids.empty() ||
            ((constrained & (1U << i)) &&
             (result.content != answers[i] || result.finish_reason != FinishReason::StopToken)))
            throw std::runtime_error("incorrect token result after graph decision selection");
        if (speculative && (constrained & (1U << i)) && !result.stats.speculative.rounds)
            throw std::runtime_error("masked verification did not run");
    }
}
} // namespace

int main(int argc, char** argv) {
    const char* path = std::getenv("NINFER_QWEN4_TEST_ARTIFACT");
    if (!path || !*path) return 77;
    try {
        if (argc != 2) throw std::invalid_argument("expected ordinary or mtp");
        const bool speculative = std::string_view(argv[1]) == "mtp";
        EngineOptions options;
        options.artifact_path   = path;
        options.max_context     = 256;
        options.prefill_chunk   = 128;
        options.max_concurrency = 4;
        options.enable_vision   = false;
        options.ple_placement =
            NINFER_SHARED_PHYSICAL_MEMORY ? PlePlacement::Auto : PlePlacement::Host;
        options.use_cuda_graph = true;
        if (speculative)
            options.speculative = {SpeculativeBackend::Mtp, 3, ProposalHead::Optimized,
                                   SpeculativeLengthPolicy::Fixed};
        Engine engine(options);
        if constexpr (NINFER_SHARED_PHYSICAL_MEMORY != 0) {
            const auto& ple = engine.startup_report().load.ple;
            if (!ple || ple->placement != ResolvedPlePlacement::Device)
                throw std::runtime_error("graph decision test did not use Device PLE");
        }
        for (auto mask : {0U, 0b1011U, 0U}) check_round(engine, mask, speculative);
        const auto snapshot = engine.snapshot();
        if (snapshot.decode_by_batch.size() < 4 || !snapshot.decode_by_batch[3].units)
            throw std::runtime_error("four-row decode was not exercised");
        std::cout << snapshot.decode_by_batch[3].units << " four-row decode steps\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
