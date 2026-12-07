#include "value.h"

#include "ninfer/json/json.h"

namespace jinja {
string value_float_t::as_string() const {
    if (std::isnan(val_flt)) return std::string("nan");
    if (std::isinf(val_flt)) return std::string(val_flt < 0 ? "-inf" : "inf");
    return ninfer::json::format_f64(val_flt);
}

namespace {

void write_json(std::string& out, const value& input, std::size_t level, int indent,
                std::string_view item_separator, std::string_view key_separator, bool ensure_ascii,
                bool sort_keys, std::vector<const value_t*>& ancestors) {
    if (is_val<value_none>(input))
        out += "null";
    else if (is_val<value_bool>(input))
        out += (input->as_bool() ? "true" : "false");
    else if (is_val<value_int>(input))
        ninfer::json::Writer(out).val_i64(input->as_int());
    else if (is_val<value_float>(input)) {
        const auto number = input->as_float();
        if (std::isnan(number))
            out += "NaN";
        else if (std::isinf(number))
            out += (number < 0 ? "-Infinity" : "Infinity");
        else
            out += ninfer::json::format_f64(number);
    } else if (is_val<value_string>(input)) {
        ninfer::json::Writer(out).val_str(input->as_string().str(), ensure_ascii);
    } else if (is_val<value_array>(input) || is_val<value_object>(input)) {
        if (std::find(ancestors.begin(), ancestors.end(), input.get()) != ancestors.end()) {
            throw std::runtime_error("Circular value cannot be serialized to JSON");
        }
        ancestors.push_back(input.get());
        const bool object = is_val<value_object>(input);
        std::vector<std::pair<value, value>> sorted;
        const auto* entries = object ? &input->as_ordered_object() : nullptr;
        if (object && sort_keys) {
            sorted = *entries;
            std::stable_sort(sorted.begin(), sorted.end(), [](const auto& a, const auto& b) {
                return value_compare(a.first, b.first, lt);
            });
            entries = &sorted;
        }
        const auto size = object ? entries->size() : input->as_array().size();
        out += (object ? '{' : '[');
        for (size_t i = 0; i < size; ++i) {
            if (i) out += item_separator;
            if (indent >= 0) {
                out += '\n';
                out.append((level + 1) * static_cast<std::size_t>(indent), ' ');
            }
            if (object) {
                const auto& key = (*entries)[i].first;
                std::string name;
                if (is_val<value_string>(key))
                    name = key->as_string().str();
                else if (is_val<value_bool>(key))
                    name = key->as_bool() ? "true" : "false";
                else if (key->is_none())
                    name = "null";
                else if (key->is_numeric())
                    name = key->as_string().str();
                else
                    throw std::runtime_error("Invalid JSON object key: " + key->type());
                ninfer::json::Writer(out).val_str(name, ensure_ascii);
                out += key_separator;
            }
            write_json(out, object ? (*entries)[i].second : input->as_array()[i], level + 1, indent,
                       item_separator, key_separator, ensure_ascii, sort_keys, ancestors);
        }
        if (size && indent >= 0) {
            out += '\n';
            out.append(level * static_cast<std::size_t>(indent), ' ');
        }
        out += (object ? '}' : ']');
        ancestors.pop_back();
    } else {
        throw std::runtime_error("Cannot serialize " + input->type() + " to JSON");
    }
}

} // namespace

std::string value_to_json(const value& input, int indent, std::string_view item_separator,
                          std::string_view key_separator, bool ensure_ascii, bool sort_keys) {
    std::string out;
    std::vector<const value_t*> ancestors;
    write_json(out, input, 0, indent, item_separator, key_separator, ensure_ascii, sort_keys,
               ancestors);
    return out;
}

} // namespace jinja
