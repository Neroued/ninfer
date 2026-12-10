#pragma once

#include "ninfer/text/grammar.h"

#include <xgrammar/xgrammar.h>

namespace ninfer::text::detail {

[[nodiscard]] CompiledGrammarSpec wrap_xgrammar(xgrammar::Grammar g);
[[nodiscard]] xgrammar::Grammar build_json_xgrammar(const OutputConstraint& constraint);

} // namespace ninfer::text::detail
