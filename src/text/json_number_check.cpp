#include "ninfer/text/json_number_check.h"

#include "json_number.h"
#include "json_tree.h"

#include <unordered_set>

namespace ninfer::text {
namespace {
using detail::child;

void collect(json::Val raw, json::Val value, std::string& path, std::vector<std::string>& inexact) {
    const auto parent_size = path.size();
    if (value.is_real()) {
        if (!xgrammar::NumberSpellingPreserved(raw.as_raw(), value.as_f64()))
            inexact.push_back(path);
    } else if (value.is_object()) {
        auto spelling = raw.object().begin();
        for (const auto& [key, item] : value.object()) {
            detail::append_pointer_component(path, key);
            collect((*spelling++).second, item, path, inexact);
            path.resize(parent_size);
        }
    } else if (value.is_array()) {
        auto spelling     = raw.array().begin();
        std::size_t index = 0;
        for (auto item : value.array()) {
            detail::append_pointer_component(path, std::to_string(index++));
            collect(*spelling++, item, path, inexact);
            path.resize(parent_size);
        }
    }
}

using InexactPaths = std::unordered_set<std::string_view>;

std::optional<std::string> find_inexact(json::MutVal node, const std::string& path,
                                        const InexactPaths& inexact, bool literal = false) {
    if (node.is_number()) {
        if (inexact.contains(path)) return path;
        return {};
    }
    if (literal) {
        if (node.is_object()) {
            for (const auto& [key, value] : node.object())
                if (auto found = find_inexact(value, child(path, key), inexact, true)) return found;
        } else if (node.is_array()) {
            std::size_t index = 0;
            for (auto value : node.array())
                if (auto found =
                        find_inexact(value, child(path, std::to_string(index++)), inexact, true))
                    return found;
        }
        return {};
    }
    if (!node.is_object()) return {};
    for (const char* key :
         {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "const", "enum"})
        if (auto value = node.find(key))
            if (auto found = find_inexact(value, child(path, key), inexact, true)) return found;
    for (const char* key :
         {"properties", "$defs", "definitions", "anyOf", "oneOf", "allOf", "prefixItems"}) {
        const auto values = node.find(key);
        if (values.is_object()) {
            for (const auto& [name, value] : values.object())
                if (auto found = find_inexact(value, child(child(path, key), name), inexact))
                    return found;
        } else if (values.is_array()) {
            std::size_t index = 0;
            for (auto value : values.array())
                if (auto found = find_inexact(
                        value, child(child(path, key), std::to_string(index++)), inexact))
                    return found;
        }
    }
    for (const char* key : {"items", "additionalItems", "additionalProperties"}) {
        const auto value = node.find(key);
        if (value.is_array()) {
            std::size_t index = 0;
            for (auto item : value.array())
                if (auto found = find_inexact(
                        item, child(child(path, key), std::to_string(index++)), inexact))
                    return found;
        } else if (auto found = find_inexact(value, child(path, key), inexact)) {
            return found;
        }
    }
    return {};
}
} // namespace

ParsedJsonNumbers parse_json_numbers(std::string_view source) {
    source     = detail::without_utf8_bom(source);
    auto value = json::Doc::parse(source);
    auto raw   = json::Doc::parse(source, {.raw_numbers = true});
    if (detail::has_duplicate_members(raw.root())) {
        // Normalize before pairing nodes so shadowed subtrees contribute neither values nor paths.
        const auto unique = detail::unique_members(raw.root());
        value             = json::Doc::parse(unique);
        raw               = json::Doc::parse(unique, {.raw_numbers = true});
    }
    std::string path;
    std::vector<std::string> inexact;
    collect(raw.root(), value.root(), path, inexact);
    return {json::MutDoc::from(value.root()), std::move(inexact)};
}

std::optional<std::string> inexact_schema_number(const ParsedJsonNumbers& parsed,
                                                 std::string_view schema_pointer) {
    if (parsed.inexact_numbers.empty()) return {};
    auto node = parsed.value.ptr(schema_pointer);
    if (!node) return {};
    const InexactPaths inexact(parsed.inexact_numbers.begin(), parsed.inexact_numbers.end());
    return find_inexact(node, std::string(schema_pointer), inexact);
}

} // namespace ninfer::text
