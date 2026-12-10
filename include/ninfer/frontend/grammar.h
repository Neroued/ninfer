#pragma once

#include "ninfer/frontend/frontend.h"
#include "ninfer/text/grammar.h"

#include <memory>

namespace ninfer::frontend {

// Compiles a request's grammar (Qwen tool contract and/or OutputConstraint) once on a frontend
// worker thread. Returns nullptr when the request requires no grammar enforcement.
[[nodiscard]] std::unique_ptr<text::GrammarSession>
compile_frontend_grammar(text::GrammarCompiler& compiler, const PreparedPrompt& prepared);

} // namespace ninfer::frontend
