#include "schema_composition.h"
#include "json_tree.h"
#include "text_unicode.h"

#include "grammar_functor.h"
#include "json_string_grammar.h"
#include "json_number.h"
#include <algorithm>
#include <cmath>
#include <map>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace ninfer::text {
namespace {
using json::MutVal;
using detail::child;
using Kind              = RequestErrorKind;
constexpr unsigned kNull    = static_cast<unsigned>(SchemaType::Null);
constexpr unsigned kBoolean = static_cast<unsigned>(SchemaType::Boolean);
constexpr unsigned kInteger = static_cast<unsigned>(SchemaType::Integer);
constexpr unsigned kNumber  = static_cast<unsigned>(SchemaType::Number);
constexpr unsigned kString  = static_cast<unsigned>(SchemaType::String);
constexpr unsigned kObject  = static_cast<unsigned>(SchemaType::Object);
constexpr unsigned kArray   = static_cast<unsigned>(SchemaType::Array);
constexpr unsigned kAll     = kNull | kBoolean | kInteger | kNumber | kString | kObject | kArray;
constexpr const char* kTypeNames[] = {"null",   "boolean", "integer", "number",
                                      "string", "object",  "array"};

bool annotation(std::string_view key) {
    static const std::set<std::string_view> keys{
        "title",    "description", "default", "examples", "$comment", "deprecated",
        "readOnly", "writeOnly",   "$schema", "$id",      "$defs",    "definitions"};
    return keys.contains(key);
}

xgrammar::NumberRange number_range(MutVal node) {
    xgrammar::NumberRange range;
    for (const char* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"}) {
        if (!node.contains(key)) continue;
        auto value = xgrammar::DecimalNumber::Parse(node.at(key).dump());
        const std::string_view name(key);
        if (name == "minimum" || name == "exclusiveMinimum")
            range.Lower(std::move(value), name.starts_with("exclusive"));
        else
            range.Upper(std::move(value), name.starts_with("exclusive"));
    }
    return range;
}

unsigned types(MutVal schema) {
    if (schema.is_bool()) return schema.as_bool() ? kAll : 0;
    if (!schema.contains("type")) return kAll;
    unsigned result = 0;
    const auto add  = [&](MutVal value) {
        for (unsigned i = 0; i < 7; ++i)
            if (value.try_string() == kTypeNames[i]) result |= (1u << i) | ((1u << i) == kNumber ? kInteger : 0);
    };
    if (schema.at("type").is_array())
        for (auto type : schema.at("type").array()) add(type);
    else
        add(schema.at("type"));
    return result;
}

unsigned value_type(MutVal value) {
    if (value.is_null()) return kNull;
    if (value.is_bool()) return kBoolean;
    if (value.is_string()) return kString;
    if (value.is_int()) return kInteger;
    if (value.is_real()) return std::floor(value.as_f64()) == value.as_f64() ? kInteger : kNumber;
    return value.is_array() ? kArray : kObject;
}

bool equal_value(MutVal a, MutVal b) {
    // Schema literals compare by their published decimals, including mixed integer/real leaves.
    if (a.is_number() && b.is_number()) {
        return xgrammar::DecimalNumber::Parse(a.dump()).Compare(
                   xgrammar::DecimalNumber::Parse(b.dump())) == 0;
    }
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) return false;
        auto right = b.array().begin();
        for (auto left : a.array())
            if (!equal_value(left, *right++)) return false;
        return true;
    }
    if (a.is_object()) {
        if (!b.is_object() || a.size() != b.size()) return false;
        for (const auto& [key, value] : a.object())
            if (!equal_value(value, b.find(key))) return false;
        return true;
    }
    return MutVal::equals(a, b);
}

bool needs_composition(MutVal node) {
    if (!node.is_object()) return false;
    for (const char* key : {"minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"})
        if (node.contains(key)) return true;
    for (const char* op : {"$ref", "const", "enum", "anyOf", "oneOf", "allOf"}) {
        if (!node.contains(op)) continue;
        if (std::string_view(op) == "allOf" && node.at(op).size() > 1) return true;
        for (const auto& [key, value] : node.object())
            if (key != op && !annotation(key) &&
                !(key == "type" &&
                  (std::string_view(op) == "const" || std::string_view(op) == "enum")))
                return true;
    }
    for (const char* map : {"properties", "$defs", "definitions"})
        if (node.contains(map))
            for (const auto& [name, value] : node.at(map).object())
                if (needs_composition(value)) return true;
    for (const char* array : {"anyOf", "oneOf", "allOf", "prefixItems"})
        if (node.contains(array))
            for (auto value : node.at(array).array())
                if (needs_composition(value)) return true;
    for (const char* key : {"items", "additionalProperties"})
        if (node.contains(key) && needs_composition(node.at(key))) return true;
    return false;
}

struct Part {
    MutVal value;
    std::string path;
};

class Composition {
public:
    explicit Composition(MutVal source, bool draft7) : source_(source), draft7_(draft7) {}

    NormalizedSchema run() {
        auto root = join({{source_, ""}});
        if (!root.is_bool()) doc_.obj_put(root, "$defs", definitions_);
        doc_.set_root(root);
        return {std::move(doc_), std::move(origins_)};
    }

private:
    const char* prefix_key(MutVal schema) const {
        if (draft7_)
            return schema.contains("items") && schema.at("items").is_array() ? "items" : nullptr;
        return schema.contains("prefixItems") ? "prefixItems" : nullptr;
    }

    Part item_at(const Part& part, std::size_t position) const {
        const auto* prefix = prefix_key(part.value);
        if (prefix && position < part.value.at(prefix).size())
            return {part.value.at(prefix).at(position),
                    child(child(part.path, prefix), std::to_string(position))};
        const char* tail = draft7_ && prefix ? "additionalItems" : "items";
        return part.value.contains(tail) ? Part{part.value.at(tail), child(part.path, tail)}
                                         : Part{true_, part.path};
    }

    [[noreturn]] void fail(const std::string& path, const std::string& message) const {
        throw RequestError(Kind::UnsupportedJsonSchema,
                           message + " at " + (path.empty() ? "/" : path), path);
    }

    void expand(const Part& part, std::vector<Part>& output, std::set<std::string_view> refs = {}) {
        if (!part.value.is_object()) {
            output.push_back(part);
            return;
        }
        if (const auto reference = part.value.find("$ref")) {
            const auto ref = reference.as_string();
            if (!refs.insert(ref).second)
                fail(part.path, "reference cycle does not descend into a value");
            expand({source_.ptr(ref.substr(1)), std::string(ref.substr(1))}, output, refs);
        }
        if (const auto branches = part.value.find("allOf")) {
            std::size_t index = 0;
            for (auto branch : branches.array())
                expand({branch, child(child(part.path, "allOf"), std::to_string(index++))}, output,
                       refs);
        }
        auto own = doc_.obj();
        for (const auto& [name, value] : part.value.object())
            if (name != "$ref" && name != "allOf" && !annotation(name))
                doc_.obj_put(own, name, doc_.copy(value));
        if (!own.empty()) output.push_back({own, part.path});
    }

    MutVal resolve(MutVal node) const {
        std::set<std::string_view> seen;
        while (const auto ref = node.find("$ref")) {
            const auto name = ref.as_string().substr(8);
            if (!seen.insert(name).second) break;
            node = definitions_.at(name);
        }
        return node;
    }

    MutVal reference(std::string_view name) {
        auto ref = doc_.obj();
        doc_.obj_put(ref, "$ref", doc_.str("#/$defs/" + std::string(name)));
        return ref;
    }

    MutVal typed(std::string_view name) {
        auto value = doc_.obj();
        doc_.obj_put(value, "type", doc_.str(name));
        return value;
    }

    MutVal alternatives(std::string_view keyword, MutVal array) {
        auto value = doc_.obj();
        doc_.obj_put(value, keyword, array);
        return value;
    }

    bool is_false(MutVal value) const {
        const auto& node = resolve(value);
        return node.is_bool() && !node.as_bool();
    }

    bool matches(MutVal schema, MutVal value, std::size_t depth = 0) {
        if (depth > 256) fail({}, "finite-value validation exceeds schema depth limit");
        if (schema.is_bool()) return schema.as_bool();
        if (schema.contains("$ref") &&
            !matches(source_.ptr(schema.at("$ref").as_string().substr(1)), value, depth + 1))
            return false;
        if (!(types(schema) & value_type(value))) return false;
        if (schema.contains("const") && !equal_value(schema.at("const"), value)) return false;
        if (schema.contains("enum") &&
            std::none_of(schema.at("enum").array().begin(), schema.at("enum").array().end(),
                         [&](const auto& v) { return equal_value(v, value); }))
            return false;
        for (const char* op : {"anyOf", "oneOf", "allOf"}) {
            if (!schema.contains(op)) continue;
            std::size_t accepted = 0;
            for (auto branch : schema.at(op).array()) accepted += matches(branch, value, depth + 1);
            if ((std::string_view(op) == "anyOf" && accepted == 0) ||
                (std::string_view(op) == "oneOf" && accepted != 1) ||
                (std::string_view(op) == "allOf" && accepted != schema.at(op).size()))
                return false;
        }
        if (value.is_string()) {
            const auto& text  = value.as_string();
            std::size_t count = 0;
            for (std::size_t pos = 0; pos < text.size(); ++count)
                pos += unicode_internal::utf8_codepoint_at(text, pos, "schema literal").length;
            if (schema.contains("minLength") && count < schema.at("minLength").as_u64())
                return false;
            if (schema.contains("maxLength") && count > schema.at("maxLength").as_u64())
                return false;
            if (schema.contains("pattern")) {
                const std::string pattern(schema.at("pattern").as_string());
                auto found = patterns_.find(pattern);
                if (found == patterns_.end()) {
                    auto parsed = xgrammar::GrammarFSMBuilder::Regex(
                        xgrammar::SchemaStringPattern(pattern), false);
                    if (parsed.IsErr()) fail({}, std::move(parsed).UnwrapErr().what());
                    found = patterns_.emplace(pattern, std::move(parsed).Unwrap()).first;
                }
                if (!found->second.AcceptString(std::string(text))) return false;
            }
        }
        if (value.is_number()) {
            if (!number_range(schema).Contains(xgrammar::DecimalNumber::Parse(value.dump())))
                return false;
        }
        if (value.is_array()) {
            if (schema.contains("minItems") && value.size() < schema.at("minItems").as_u64())
                return false;
            if (schema.contains("maxItems") && value.size() > schema.at("maxItems").as_u64())
                return false;
            std::size_t index = 0;
            for (auto item : value.array())
                if (!matches(item_at({schema, {}}, index++).value, item, depth + 1)) return false;
        }
        if (value.is_object()) {
            if (schema.contains("required"))
                for (auto key : schema.at("required").array())
                    if (!value.contains(key.as_string())) return false;
            for (const auto& [key, item] : value.object()) {
                if (schema.contains("properties") && schema.at("properties").contains(key)) {
                    if (!matches(schema.at("properties").at(key), item, depth + 1)) return false;
                } else if (schema.contains("additionalProperties") &&
                           !matches(schema.at("additionalProperties"), item, depth + 1))
                    return false;
            }
        }
        return true;
    }

    static std::vector<MutVal> finite_values(MutVal value) {
        if (auto choices = value.find("enum")) {
            const auto array = choices.array();
            return {array.begin(), array.end()};
        }
        if (auto constant = value.find("const")) return {constant};
        return {};
    }

    static bool contains_value(MutVal array, MutVal needle) {
        return std::any_of(array.array().begin(), array.array().end(),
                           [&](auto value) { return MutVal::equals(value, needle); });
    }

    bool disjoint(MutVal lhs, MutVal rhs) const {
        const auto& a = resolve(lhs);
        const auto& b = resolve(rhs);
        if (!(types(a) & types(b))) return true;
        const auto av = finite_values(a), bv = finite_values(b);
        if (!av.empty() && !bv.empty()) {
            for (auto x : av)
                for (auto y : bv)
                    if (equal_value(x, y)) return false;
            return true;
        }
        if (!av.empty() || !bv.empty()) {
            for (auto value : av.empty() ? bv : av)
                if (value_type(value) & types(av.empty() ? a : b)) return false;
            return true;
        }
        if (!a.is_object() || !b.is_object() || !a.contains("required") || !b.contains("required"))
            return false;
        for (auto key : a.at("required").array()) {
            if (!contains_value(b.at("required"), key)) continue;
            const auto name = key.as_string();
            if (!a.contains("properties") || !b.contains("properties") ||
                !a.at("properties").contains(name) || !b.at("properties").contains(name))
                continue;
            const auto x = finite_values(resolve(a.at("properties").at(name))),
                       y = finite_values(resolve(b.at("properties").at(name)));
            if (x.empty() || y.empty()) continue;
            bool overlap = false;
            for (auto v : x)
                for (auto w : y) overlap |= equal_value(v, w);
            if (!overlap) return true;
        }
        return false;
    }

    MutVal join(const std::vector<Part>& incoming) {
        if (++operations_ > 16384)
            fail(incoming.empty() ? "" : incoming[0].path,
                 "schema conjunction exceeds compilation limit");
        std::vector<Part> parts;
        for (const auto& part : incoming) expand(part, parts);
        std::string key;
        std::set<std::string> seen;
        for (auto it = parts.begin(); it != parts.end();) {
            if (it->value.is_bool()) {
                if (!it->value.as_bool()) return doc_.boolean(false);
                it = parts.erase(it);
                continue;
            }
            const auto text = it->value.dump();
            if (!seen.insert(text).second) {
                it = parts.erase(it);
                continue;
            }
            key += std::to_string(text.size()) + ":" + text;
            ++it;
        }
        if (parts.empty()) return doc_.boolean(true);
        if (auto found = memo_.find(key); found != memo_.end()) return reference(found->second);
        const auto name = "s" + std::to_string(memo_.size());
        memo_[key]      = name;
        doc_.obj_put(definitions_, name, doc_.boolean(true));
        origins_.emplace_back("/$defs/" + name, parts.front().path);
        auto result = reduce(parts);
        if (result.is_object()) {
            for (const auto& [field, value] : result.object()) {
                for (const auto& part : parts) {
                    if (part.value.contains(field) && MutVal::equals(part.value.at(field), value)) {
                        origins_.emplace_back(child("/$defs/" + name, field),
                                              child(part.path, field));
                        break;
                    }
                }
            }
        }
        doc_.obj_put(definitions_, name, result);
        auto ref = reference(name);
        return is_false(ref) ? doc_.boolean(false) : ref;
    }

    MutVal reduce(const std::vector<Part>& parts) {
        for (const auto& part : parts) {
            if (!part.value.contains("const") && !part.value.contains("enum")) continue;
            const auto constant   = part.value.find("const");
            const auto candidates = constant ? std::vector{constant} : finite_values(part.value);
            auto admitted         = doc_.arr();
            for (auto candidate : candidates)
                if (std::all_of(parts.begin(), parts.end(),
                                [&](const auto& p) { return matches(p.value, candidate); }) &&
                    std::none_of(admitted.array().begin(), admitted.array().end(),
                                 [&](const auto& v) { return equal_value(v, candidate); }))
                    doc_.arr_push(admitted, doc_.copy(candidate));
            if (admitted.empty()) return doc_.boolean(false);
            return alternatives("enum", admitted);
        }
        for (std::size_t i = 0; i < parts.size(); ++i)
            for (const char* op : {"anyOf", "oneOf"}) {
                auto terms = parts[i].value.find(op);
                if (!terms) continue;
                auto common     = parts;
                common[i].value = doc_.copy(parts[i].value);
                doc_.obj_remove(common[i].value, op);
                auto branches = doc_.arr();
                std::vector<MutVal> surviving;
                std::size_t index = 0;
                for (auto term : terms.array()) {
                    auto selected = common;
                    selected.push_back(
                        {term, child(child(parts[i].path, op), std::to_string(index++))});
                    auto branch = join(selected);
                    if (!is_false(branch)) {
                        surviving.push_back(branch);
                        doc_.arr_push(branches, branch);
                    }
                }
                if (std::string_view(op) == "oneOf")
                    for (std::size_t a = 0; a < surviving.size(); ++a)
                        for (std::size_t b = 0; b < a; ++b)
                            if (!disjoint(surviving[a], surviving[b]))
                                fail(child(parts[i].path, op),
                                     "oneOf branches are not provably disjoint after conjunction");
                if (branches.empty()) return doc_.boolean(false);
                return alternatives("anyOf", branches);
            }
        unsigned domain = kAll;
        for (const auto& part : parts) domain &= types(part.value);
        if (!domain) return doc_.boolean(false);
        std::vector<unsigned> kinds;
        for (unsigned i = 0; i < 7; ++i)
            if ((domain & (1u << i)) && !((1u << i) == kInteger && (domain & kNumber))) kinds.push_back(i);
        if (kinds.size() > 1) {
            auto branches = doc_.arr();
            for (auto kind : kinds) {
                auto selected = parts;
                selected.push_back({typed(kTypeNames[kind]), parts[0].path});
                auto branch = join(selected);
                if (!is_false(branch)) doc_.arr_push(branches, branch);
            }
            return branches.empty() ? doc_.boolean(false) : alternatives("anyOf", branches);
        }
        const auto kind     = kinds.front();
        const auto kind_bit = 1u << kind;
        auto result         = typed(kTypeNames[kind]);
        const auto bound = [&](const char* name, bool lower) {
            for (const auto& part : parts)
                if (part.value.contains(name)) {
                    const int cmp =
                        !result.contains(name)
                            ? (lower ? 1 : -1)
                            : xgrammar::DecimalNumber::Parse(part.value.at(name).dump())
                                  .Compare(xgrammar::DecimalNumber::Parse(result.at(name).dump()));
                    if (lower ? cmp > 0 : cmp < 0)
                        doc_.obj_put(result, name, doc_.copy(part.value.at(name)));
                }
        };
        if (kind_bit == kString || kind_bit == kArray) {
            const char* lo = kind_bit == kString ? "minLength" : "minItems";
            const char* hi = kind_bit == kString ? "maxLength" : "maxItems";
            bound(lo, true);
            bound(hi, false);
            if (result.contains(lo) && result.contains(hi) &&
                result.at(lo).as_u64() > result.at(hi).as_u64())
                return doc_.boolean(false);
        }
        if (kind_bit == kString) {
            std::vector<std::string_view> patterns;
            for (const auto& part : parts)
                if (const auto pattern = part.value.find("pattern").try_string();
                    pattern &&
                    std::find(patterns.begin(), patterns.end(), *pattern) == patterns.end())
                    patterns.push_back(*pattern);
            if (patterns.size() == 1) {
                doc_.obj_put(result, "pattern", doc_.str(patterns.front()));
            } else if (patterns.size() > 1) {
                auto terms = doc_.arr();
                doc_.arr_push(terms, result);
                for (auto pattern : patterns) {
                    auto term = typed("string");
                    doc_.obj_put(term, "pattern", doc_.str(pattern));
                    doc_.arr_push(terms, term);
                }
                result = alternatives("allOf", terms);
            }
        }
        if (kind_bit == kInteger || kind_bit == kNumber) {
            for (const auto* name : {"minimum", "exclusiveMinimum"}) bound(name, true);
            for (const auto* name : {"maximum", "exclusiveMaximum"}) bound(name, false);
            const auto range = number_range(result);
            if (range.Empty()) return doc_.boolean(false);
            if (kind_bit == kInteger && (range.lower || range.upper)) {
                const auto integers = range.Integers();
                if (!integers) {
                    // Distinguish an interval between integers from one beyond the int64 domain.
                    const auto first = xgrammar::DecimalNumber::Parse("-9223372036854775808");
                    const auto last  = xgrammar::DecimalNumber::Parse("9223372036854775807");
                    if ((range.lower && range.lower->value.Compare(last) >= 0) ||
                        (range.upper && range.upper->value.Compare(first) <= 0))
                        fail(parts.front().path, "integer interval exceeds signed 64-bit range");
                    return doc_.boolean(false);
                }
                result = typed("integer");
                doc_.obj_put(result, "minimum", doc_.i64(integers->first));
                doc_.obj_put(result, "maximum", doc_.i64(integers->second));
            }
        }
        if (kind_bit == kArray) {
            std::size_t prefix_size = 0;
            for (const auto& part : parts)
                if (const auto* key = prefix_key(part.value))
                    prefix_size = std::max(prefix_size, part.value.at(key).size());
            auto prefix = doc_.arr();
            for (std::size_t i = 0; i <= prefix_size; ++i) {
                std::vector<Part> conditions;
                for (const auto& part : parts) conditions.push_back(item_at(part, i));
                auto item = join(conditions);
                if (is_false(item)) {
                    // An impossible position caps the length; it need not occur at all.
                    const auto cap = static_cast<std::uint64_t>(i);
                    if (result.find("minItems").try_u64().value_or(0) > cap)
                        return doc_.boolean(false);
                    if (!result.contains("maxItems") || result.at("maxItems").as_u64() > cap)
                        doc_.obj_put(result, "maxItems", doc_.u64(cap));
                    doc_.obj_put(result, "items", doc_.boolean(false));
                    break;
                }
                if (i == prefix_size)
                    doc_.obj_put(result, "items", item);
                else
                    doc_.arr_push(prefix, item);
            }
            if (!prefix.empty()) doc_.obj_put(result, "prefixItems", prefix);
        }
        if (kind_bit == kObject) {
            auto properties = doc_.obj();
            auto required   = doc_.arr();
            std::vector<std::string_view> names;
            std::unordered_set<std::string_view> property_names, required_names;
            for (const auto& part : parts) {
                if (const auto declared = part.value.find("properties"))
                    for (const auto& [name, value] : declared.object())
                        if (property_names.insert(name).second) names.push_back(name);
                if (const auto mandatory = part.value.find("required"))
                    for (auto key : mandatory.array())
                        if (required_names.insert(key.as_string()).second)
                            doc_.arr_push(required, doc_.copy(key));
            }
            for (auto key : required.array())
                if (property_names.insert(key.as_string()).second) names.push_back(key.as_string());
            for (auto key : names) {
                std::vector<Part> conditions;
                for (const auto& part : parts) {
                    if (const auto declared = part.value.find("properties").find(key))
                        conditions.push_back(
                            {declared, child(child(part.path, "properties"), key)});
                    else if (const auto extra = part.value.find("additionalProperties"))
                        conditions.push_back({extra, child(part.path, "additionalProperties")});
                }
                auto value = join(conditions);
                if (is_false(value) && required_names.contains(key)) return doc_.boolean(false);
                doc_.obj_put(properties, key, value);
            }
            std::vector<Part> extra;
            for (const auto& part : parts)
                if (part.value.contains("additionalProperties"))
                    extra.push_back({part.value.at("additionalProperties"),
                                     child(part.path, "additionalProperties")});
            doc_.obj_put(result, "properties", properties);
            doc_.obj_put(result, "required", required);
            doc_.obj_put(result, "additionalProperties", join(extra));
        }
        return result;
    }

    MutVal source_;
    bool draft7_;
    json::MutDoc doc_;
    MutVal definitions_ = doc_.obj();
    MutVal true_        = doc_.boolean(true);
    std::unordered_map<std::string, std::string> memo_;
    std::map<std::string, xgrammar::FSMWithStartEnd> patterns_;
    std::vector<std::pair<std::string, std::string>> origins_;
    unsigned operations_ = 0;
};
} // namespace

NormalizedSchema normalize_schema_composition(MutVal source, bool draft7) {
    if (draft7 || needs_composition(source)) return Composition(source, draft7).run();
    json::MutDoc doc;
    doc.set_root(doc.copy(source));
    return {std::move(doc), {}};
}
} // namespace ninfer::text
