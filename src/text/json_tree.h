#pragma once

#include "ninfer/json/json.h"

#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ninfer::text::detail {

inline std::string_view without_utf8_bom(std::string_view source) {
    constexpr std::string_view bom = "\xef\xbb\xbf";
    if (source.starts_with(bom)) source.remove_prefix(bom.size());
    return source;
}

inline void append_pointer_component(std::string& path, std::string_view key) {
    path += '/';
    for (char c : key) {
        if (c == '~')
            path += "~0";
        else if (c == '/')
            path += "~1";
        else
            path += c;
    }
}

inline std::string child(std::string path, std::string_view key) {
    append_pointer_component(path, key);
    return path;
}

inline bool has_duplicate_members(json::Val node) {
    if (node.is_object()) {
        std::unordered_set<std::string_view> names;
        if (node.size() > 1) names.reserve(node.size());
        for (const auto& [key, value] : node.object()) {
            if (node.size() > 1 && !names.insert(key).second) return true;
            if (has_duplicate_members(value)) return true;
        }
    } else if (node.is_array()) {
        for (auto value : node.array())
            if (has_duplicate_members(value)) return true;
    }
    return false;
}

// Keep each key's original position and its final value, including inside literal data.
inline void write_unique_members(json::Writer& writer, json::Val node) {
    if (node.is_object()) {
        std::vector<std::pair<std::string_view, json::Val>> ordered;
        std::unordered_map<std::string_view, std::size_t> positions;
        ordered.reserve(node.size());
        positions.reserve(node.size());
        for (const auto& [key, value] : node.object()) {
            auto [position, inserted] = positions.try_emplace(key, ordered.size());
            if (inserted)
                ordered.emplace_back(key, value);
            else
                ordered[position->second].second = value;
        }
        writer.begin_obj();
        for (const auto& [key, value] : ordered) {
            writer.key(key);
            write_unique_members(writer, value);
        }
        writer.end_obj();
    } else if (node.is_array()) {
        writer.begin_arr();
        for (auto value : node.array()) write_unique_members(writer, value);
        writer.end_arr();
    } else if (node.is_raw()) {
        writer.val_raw_json(node.as_raw());
    } else if (node.is_string()) {
        writer.val_str(node.as_string());
    } else if (node.is_bool()) {
        writer.val_bool(node.as_bool());
    } else if (node.is_uint()) {
        writer.val_u64(node.as_u64());
    } else if (node.is_int()) {
        writer.val_i64(node.as_i64());
    } else if (node.is_real()) {
        writer.val_f64(node.as_f64());
    } else {
        writer.val_null();
    }
}

inline std::string unique_members(json::Val node) {
    std::string source;
    json::Writer writer(source);
    write_unique_members(writer, node);
    return source;
}

} // namespace ninfer::text::detail
