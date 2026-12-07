#pragma once

#include "ninfer/text/json_schema.h"

namespace xgrammar {
class Grammar;
}

namespace ninfer::text {

xgrammar::Grammar build_json_grammar(const OutputConstraint& constraint);

} // namespace ninfer::text
