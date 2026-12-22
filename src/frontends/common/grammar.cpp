#include "ninfer/frontend/grammar.h"
#include "ninfer/error.h"

#include <stdexcept>

namespace ninfer::frontend {

std::unique_ptr<FrontendGrammarCompiler> qwen_grammar(text::GrammarCompiler&, std::string_view);
std::unique_ptr<FrontendGrammarCompiler> glm_grammar(text::GrammarCompiler&, std::string_view);
std::unique_ptr<FrontendGrammarCompiler> deepseek_grammar(text::GrammarCompiler&, std::string_view);

namespace {
class GenericGrammar final : public FrontendGrammarCompiler {
public:
    using FrontendGrammarCompiler::FrontendGrammarCompiler;

    std::unique_ptr<text::GrammarSession> compile(const PreparedPrompt& prompt) const override {
        return compile_impl(prompt, false);
    }

    std::unique_ptr<text::GrammarSession> compile_async(const PreparedPrompt& prompt) const override {
        return compile_impl(prompt, true);
    }

private:
    std::unique_ptr<text::GrammarSession> compile_impl(const PreparedPrompt& prompt, bool async) const {
        if (prompt.tool_contract)
            throw RequestError(RequestErrorKind::InvalidToolConstraint,
                               "generic frontend cannot enforce tool constraints");
        if (!prompt.constraint) return {};
        if (async)
            return compiler.compile_async(*prompt.constraint, prompt.reasoning_close, prompt.continuation);
        return compiler.compile(*prompt.constraint, prompt.reasoning_close, prompt.continuation);
    }
};
} // namespace

FrontendGrammarRegistry& FrontendGrammarRegistry::instance() {
    static FrontendGrammarRegistry registry;
    return registry;
}

FrontendGrammarRegistry::FrontendGrammarRegistry() {
    register_factory("generic",
                     [](text::GrammarCompiler& compiler,
                        std::string_view) -> std::unique_ptr<FrontendGrammarCompiler> {
                         return std::make_unique<GenericGrammar>(compiler);
                     });
    register_factory("qwen", qwen_grammar);
    register_factory("glm", glm_grammar);
    register_factory("deepseek", deepseek_grammar);
}

void FrontendGrammarRegistry::register_factory(std::string family, Factory factory) {
    if (family.empty() || !factory || !factories_.emplace(family, factory).second)
        throw std::invalid_argument("invalid or duplicate frontend grammar: " + family);
}

std::unique_ptr<FrontendGrammarCompiler>
FrontendGrammarRegistry::create(std::string_view family, text::GrammarCompiler& compiler,
                                std::string_view tokenizer_config_json) const {
    const auto it = factories_.find(family);
    if (it == factories_.end())
        throw std::invalid_argument("unknown frontend grammar: " + std::string(family));
    return it->second(compiler, tokenizer_config_json);
}

} // namespace ninfer::frontend
