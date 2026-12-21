#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/text/grammar.h"

#include <memory>

namespace ninfer::frontend {

// One immutable dialect binding per loaded frontend. Each compilation creates a new session.
class FrontendGrammarCompiler {
public:
    explicit FrontendGrammarCompiler(text::GrammarCompiler& source) : compiler(source) {}

    virtual ~FrontendGrammarCompiler() = default;
    [[nodiscard]] virtual std::unique_ptr<text::GrammarSession>
    compile(const PreparedPrompt& prepared) const = 0;

    [[nodiscard]] virtual std::unique_ptr<text::GrammarSession>
    compile_async(const PreparedPrompt& prepared) const {
        return compile(prepared);
    }

    [[nodiscard]] std::unique_ptr<text::GrammarSession>
    compile_thinking_budget(std::uint32_t budget, std::string_view close,
                            std::vector<TokenId> close_tokens) const {
        return compiler.compile_thinking_budget(budget, close, std::move(close_tokens));
    }

protected:
    text::GrammarCompiler& compiler;
};

class FrontendGrammarRegistry {
public:
    using Factory = std::unique_ptr<FrontendGrammarCompiler> (*)(text::GrammarCompiler&,
                                                                 std::string_view);
    static FrontendGrammarRegistry& instance();
    void register_factory(std::string family, Factory factory);
    [[nodiscard]] std::unique_ptr<FrontendGrammarCompiler>
    create(std::string_view family, text::GrammarCompiler& compiler,
           std::string_view tokenizer_config_json) const;

private:
    FrontendGrammarRegistry();
    std::map<std::string, Factory, std::less<>> factories_;
};

} // namespace ninfer::frontend
