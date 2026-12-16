#include "ninfer/frontend/tool_contract.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"
#include "ninfer/text/json_schema.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_set>
#include <utility>

namespace ninfer::frontend {
namespace {

using Contract = ToolCallOutputContract;

[[noreturn]] void fail_tool_constraint(std::string message, std::string path = {}) {
    throw RequestError(RequestErrorKind::InvalidToolConstraint, std::move(message),
                       std::move(path));
}

} // namespace

std::shared_ptr<ToolCallOutputContract>
build_tool_call_output_contract(std::span<const protocol::ToolDefinition> tools) {
    if (tools.empty()) return {};
    auto result = std::make_shared<Contract>();
    result->tools.reserve(tools.size());
    std::unordered_set<std::string_view> seen_names;
    for (std::size_t i = 0; i < tools.size(); ++i) {
        const auto& def = tools[i];
        if (!seen_names.insert(def.name).second) {
            fail_tool_constraint("duplicate tool name: " + def.name, "/tools/" + std::to_string(i));
        }
        Contract::Tool tool;
        tool.declaration_index = i;
        tool.name              = def.name;
        tool.description       = def.description;
        tool.wire_namespace    = def.wire_namespace;
        tool.wire_name         = def.wire_name;
        tool.schema_json = def.parameters_json.empty() ? R"({"type":"object","properties":{}})"
                                                       : def.parameters_json;
        tool.strict      = def.strict;

        try {
            const json::Doc doc  = json::Doc::parse(tool.schema_json);
            const json::Val root = doc.root();
            if (root.is_object()) {
                const json::Val props = root.find("properties");
                if (props.is_object()) {
                    for (const auto& [name, prop] : props.object()) {
                        Contract::Parameter param;
                        param.name = std::string(name);
                        (void)text::read_schema_types(prop, root, param.types);
                        tool.parameters.push_back(std::move(param));
                    }
                }
            }
        } catch (const std::exception& e) {
            fail_tool_constraint("invalid parameters JSON for tool '" + def.name + "': " + e.what(),
                                 "/tools/" + std::to_string(i) + "/parameters");
        }
        result->tools.push_back(std::move(tool));
    }
    return result;
}

std::shared_ptr<ToolCallOutputContract>
select_tool_call_contract(std::shared_ptr<ToolCallOutputContract> declarations,
                          const protocol::ToolChoice& choice,
                          protocol::ToolStrictLevel strict_level) {
    const auto tools = declarations ? std::span<const Contract::Tool>(declarations->tools)
                                    : std::span<const Contract::Tool>{};

    if (choice.allowed_names.has_value()) {
        for (const auto& name : *choice.allowed_names) {
            if (std::none_of(tools.begin(), tools.end(),
                             [&](const Contract::Tool& t) { return t.name == name; })) {
                fail_tool_constraint("tool_choice refers to undeclared tool: " + name,
                                     "/tool_choice");
            }
        }
    }

    const bool required = (choice.mode == protocol::ToolChoiceMode::Required);
    std::vector<std::size_t> indices;
    if (choice.mode != protocol::ToolChoiceMode::None) {
        for (std::size_t i = 0; i < tools.size(); ++i) {
            if (!choice.allowed_names.has_value() ||
                std::find(choice.allowed_names->begin(), choice.allowed_names->end(),
                          tools[i].name) != choice.allowed_names->end()) {
                indices.push_back(i);
            }
        }
    }

    if (indices.empty()) {
        if (required) {
            fail_tool_constraint("required tool_choice has no callable tools", "/tool_choice");
        }
        if (tools.empty()) return {};
        // tool_choice == None (or empty allowed_tools subset) with declared tools in prompt:
        // keep tools in prompt for prefix cache, and return constrained empty contract so
        // the frontend can forbid tool calls.
        auto blocked         = std::make_shared<Contract>();
        blocked->required    = false;
        blocked->parallel    = choice.parallel;
        blocked->constrained = true;
        return blocked;
    }

    const bool force_param_strict = (strict_level == protocol::ToolStrictLevel::Parameter);
    const bool force_fn_strict    = (strict_level >= protocol::ToolStrictLevel::Function);
    const bool any_strict =
        force_param_strict ||
        std::any_of(indices.begin(), indices.end(), [&](std::size_t i) { return tools[i].strict; });

    const bool constrained = required || !choice.parallel || choice.allowed_names.has_value() ||
                             force_fn_strict || any_strict;

    if (!constrained && declarations && indices.size() == tools.size()) { return declarations; }

    auto selected         = std::make_shared<Contract>();
    selected->required    = required;
    selected->parallel    = choice.parallel;
    selected->constrained = constrained;
    selected->tools.reserve(indices.size());
    for (std::size_t i : indices) {
        Contract::Tool t = tools[i];
        if (force_param_strict) t.strict = true;
        selected->tools.push_back(std::move(t));
    }

    return selected;
}

std::string new_tool_call_id() {
    static constexpr char kAlphabet[] =
        "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
    thread_local std::mt19937_64 rng([] {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }());
    std::string out;
    out.reserve(29);
    out.append("call_");
    for (int i = 0; i < 24; ++i) { out.push_back(kAlphabet[rng() % 62U]); }
    return out;
}

} // namespace ninfer::frontend
