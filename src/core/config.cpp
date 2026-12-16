#include "ninfer/core/config.h"

#include "ninfer/error.h"

#include <toml.hpp>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <limits>
#include <utility>

namespace ninfer::config {

std::string expand_env_vars(std::string_view input) {
    if (input.find("${") == std::string_view::npos) { return std::string(input); }
    std::string out;
    out.reserve(input.size());
    std::size_t i = 0;
    while (i < input.size()) {
        if (i + 1U < input.size() && input[i] == '$' && input[i + 1U] == '{') {
            const std::size_t close = input.find('}', i + 2U);
            if (close == std::string_view::npos) {
                throw ConfigError("unterminated environment variable reference in '" +
                                  std::string(input) + "'");
            }
            const std::string_view expr = input.substr(i + 2U, close - (i + 2U));
            std::string_view var_name   = expr;
            std::optional<std::string_view> fallback;
            if (const std::size_t sep = expr.find(":-"); sep != std::string_view::npos) {
                var_name = expr.substr(0U, sep);
                fallback = expr.substr(sep + 2U);
            }
            if (var_name.empty()) {
                throw ConfigError("empty environment variable name in '" + std::string(input) + "'");
            }
            const std::string key_str(var_name);
            const char* val = std::getenv(key_str.c_str());
            if (val != nullptr && val[0] != '\0') {
                out.append(val);
            } else if (fallback.has_value()) {
                out.append(*fallback);
            } else {
                throw ConfigError("environment variable '" + key_str + "' is not set (referenced in '" +
                                  std::string(input) + "')",
                                  key_str);
            }
            i = close + 1U;
            continue;
        }
        out.push_back(input[i++]);
    }
    return out;
}

std::size_t parse_byte_size(std::string_view text) {
    auto trim = [](std::string_view sv) {
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.front()))) {
            sv.remove_prefix(1);
        }
        while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
            sv.remove_suffix(1);
        }
        return sv;
    };
    const std::string_view s = trim(text);
    if (s.empty()) { throw ConfigError("empty byte size string"); }
    std::string lower;
    lower.reserve(s.size());
    for (char c : s) { lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c)))); }
    if (lower == "auto") { return 0U; }

    std::size_t num_end = 0;
    while (num_end < lower.size() &&
           std::isdigit(static_cast<unsigned char>(lower[num_end]))) {
        ++num_end;
    }
    if (num_end == 0U) {
        throw ConfigError("invalid byte size '" + std::string(text) + "'");
    }
    const std::string_view num_part = std::string_view(lower).substr(0U, num_end);
    const std::string_view unit     = trim(std::string_view(lower).substr(num_end));

    std::uint64_t base = 0;
    try {
        base = std::stoull(std::string(num_part));
    } catch (...) {
        throw ConfigError("byte size integer overflow in '" + std::string(text) + "'");
    }

    std::uint64_t mult = 1ULL;
    if (unit.empty() || unit == "b") {
        mult = 1ULL;
    } else if (unit == "k" || unit == "kb" || unit == "kib") {
        mult = 1ULL << 10;
    } else if (unit == "m" || unit == "mb" || unit == "mib") {
        mult = 1ULL << 20;
    } else if (unit == "g" || unit == "gb" || unit == "gib") {
        mult = 1ULL << 30;
    } else if (unit == "t" || unit == "tb" || unit == "tib") {
        mult = 1ULL << 40;
    } else {
        throw ConfigError("unknown byte size unit '" + std::string(unit) + "' in '" +
                          std::string(text) + "'");
    }
    if (base > std::numeric_limits<std::size_t>::max() / mult) {
        throw ConfigError("byte size overflow in '" + std::string(text) + "'");
    }
    return static_cast<std::size_t>(base * mult);
}

struct ConfigNode::Impl {
    std::shared_ptr<toml::table> root_owner;
    const toml::table* tbl = nullptr;
    std::string prefix;

    std::string full_key(std::string_view k) const {
        if (prefix.empty()) return std::string(k);
        return prefix + "." + std::string(k);
    }

    const toml::node* find(std::string_view key) const noexcept {
        if (!tbl) return nullptr;
        return tbl->get(key);
    }
};

ConfigNode::ConfigNode() = default;
ConfigNode::ConfigNode(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}
ConfigNode::~ConfigNode()                                = default;
ConfigNode::ConfigNode(ConfigNode&&) noexcept            = default;
ConfigNode& ConfigNode::operator=(ConfigNode&&) noexcept = default;

bool ConfigNode::valid() const noexcept { return impl_ && impl_->tbl != nullptr; }

bool ConfigNode::contains(std::string_view key) const noexcept {
    return impl_ && impl_->find(key) != nullptr;
}

bool ConfigNode::is_auto(std::string_view key) const {
    if (!impl_) return false;
    const auto* n = impl_->find(key);
    if (!n) return false;
    const auto sv = n->value<std::string>();
    if (!sv) return false;
    std::string expanded = expand_env_vars(*sv);
    std::size_t beg = 0;
    while (beg < expanded.size() && std::isspace(static_cast<unsigned char>(expanded[beg]))) ++beg;
    std::size_t end = expanded.size();
    while (end > beg && std::isspace(static_cast<unsigned char>(expanded[end - 1]))) --end;
    if (end - beg != 4U) return false;
    std::string lower;
    for (std::size_t i = beg; i < end; ++i) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(expanded[i]))));
    }
    return lower == "auto";
}

std::string ConfigNode::path() const { return impl_ ? impl_->prefix : std::string{}; }

std::vector<std::string> ConfigNode::keys() const {
    std::vector<std::string> out;
    if (!impl_ || !impl_->tbl) return out;
    out.reserve(impl_->tbl->size());
    for (const auto& [k, _] : *impl_->tbl) { out.emplace_back(k.str()); }
    std::sort(out.begin(), out.end());
    return out;
}

void ConfigNode::reject_unknown_keys(std::span<const std::string_view> allowed) const {
    if (!impl_ || !impl_->tbl) return;
    for (const auto& [k, _] : *impl_->tbl) {
        const std::string_view ks = k.str();
        const bool ok             = std::any_of(allowed.begin(), allowed.end(),
                                                [&](std::string_view a) { return a == ks; });
        if (!ok) {
            std::string valid_list;
            for (std::size_t i = 0; i < allowed.size(); ++i) {
                if (i > 0U) valid_list += ", ";
                valid_list.append(allowed[i]);
            }
            const std::string fk = impl_->full_key(ks);
            throw ConfigError("unknown configuration key '" + fk + "' (allowed: " + valid_list +
                              ")",
                              fk);
        }
    }
}

std::optional<std::string> ConfigNode::try_string(std::string_view key) const {
    if (!impl_) return std::nullopt;
    const auto* n = impl_->find(key);
    if (!n) return std::nullopt;
    if (const auto v = n->value<std::string>()) return expand_env_vars(*v);
    throw ConfigError("expected string for key '" + impl_->full_key(key) + "'",
                      impl_->full_key(key));
}

std::optional<std::int64_t> ConfigNode::try_i64(std::string_view key) const {
    if (!impl_) return std::nullopt;
    const auto* n = impl_->find(key);
    if (!n) return std::nullopt;
    if (const auto v = n->value<std::int64_t>()) return *v;
    throw ConfigError("expected integer for key '" + impl_->full_key(key) + "'",
                      impl_->full_key(key));
}

std::optional<std::uint64_t> ConfigNode::try_u64(std::string_view key) const {
    const auto v = try_i64(key);
    if (!v) return std::nullopt;
    if (*v < 0) {
        throw ConfigError("expected non-negative integer for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    return static_cast<std::uint64_t>(*v);
}

std::optional<double> ConfigNode::try_f64(std::string_view key) const {
    if (!impl_) return std::nullopt;
    const auto* n = impl_->find(key);
    if (!n) return std::nullopt;
    if (const auto v = n->value<double>()) return *v;
    if (const auto iv = n->value<std::int64_t>()) return static_cast<double>(*iv);
    throw ConfigError("expected number for key '" + impl_->full_key(key) + "'",
                      impl_->full_key(key));
}

std::optional<bool> ConfigNode::try_bool(std::string_view key) const {
    if (!impl_) return std::nullopt;
    const auto* n = impl_->find(key);
    if (!n) return std::nullopt;
    if (const auto v = n->value_exact<bool>()) return *v;
    throw ConfigError("expected boolean for key '" + impl_->full_key(key) + "'",
                      impl_->full_key(key));
}

std::string ConfigNode::string_or(std::string_view key, std::string fallback) const {
    if (auto v = try_string(key)) return *v;
    return fallback;
}

std::uint64_t ConfigNode::u64_or(std::string_view key, std::uint64_t fallback) const {
    if (auto v = try_u64(key)) return *v;
    return fallback;
}

std::uint32_t ConfigNode::u32_or(std::string_view key, std::uint32_t fallback) const {
    const auto v = try_u64(key);
    if (!v) return fallback;
    if (*v > std::numeric_limits<std::uint32_t>::max()) {
        throw ConfigError("uint32 overflow for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    return static_cast<std::uint32_t>(*v);
}

double ConfigNode::f64_or(std::string_view key, double fallback) const {
    if (auto v = try_f64(key)) return *v;
    return fallback;
}

bool ConfigNode::bool_or(std::string_view key, bool fallback) const {
    if (auto v = try_bool(key)) return *v;
    return fallback;
}

std::size_t ConfigNode::bytes_or(std::string_view key, std::size_t fallback) const {
    if (!impl_) return fallback;
    const auto* n = impl_->find(key);
    if (!n) return fallback;
    if (const auto iv = n->value<std::int64_t>()) {
        if (*iv < 0) {
            throw ConfigError("expected non-negative byte size for key '" + impl_->full_key(key) +
                              "'",
                              impl_->full_key(key));
        }
        return static_cast<std::size_t>(*iv);
    }
    if (const auto sv = n->value<std::string>()) {
        try {
            return parse_byte_size(expand_env_vars(*sv));
        } catch (const ConfigError& e) {
            throw ConfigError("invalid byte size for key '" + impl_->full_key(key) +
                              "': " + e.what(),
                              impl_->full_key(key));
        }
    }
    throw ConfigError("expected integer or byte-size string for key '" + impl_->full_key(key) + "'",
                      impl_->full_key(key));
}

ConfigNode ConfigNode::table(std::string_view key) const {
    if (!impl_) return ConfigNode{};
    const auto* n = impl_->find(key);
    if (!n) return ConfigNode{};
    const auto* sub = n->as_table();
    if (!sub) {
        throw ConfigError("expected table for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    auto child        = std::make_unique<Impl>();
    child->root_owner = impl_->root_owner;
    child->tbl        = sub;
    child->prefix     = impl_->full_key(key);
    return ConfigNode(std::move(child));
}

std::vector<ConfigNode> ConfigNode::array_of_tables(std::string_view key) const {
    std::vector<ConfigNode> out;
    if (!impl_) return out;
    const auto* n = impl_->find(key);
    if (!n) return out;
    const auto* arr = n->as_array();
    if (!arr) {
        throw ConfigError("expected array of tables for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    out.reserve(arr->size());
    std::size_t idx = 0;
    for (const auto& elem : *arr) {
        const auto* t = elem.as_table();
        if (!t) {
            throw ConfigError("expected table element in '" + impl_->full_key(key) + "'",
                              impl_->full_key(key));
        }
        auto child        = std::make_unique<Impl>();
        child->root_owner = impl_->root_owner;
        child->tbl        = t;
        child->prefix     = impl_->full_key(key) + "[" + std::to_string(idx++) + "]";
        out.push_back(ConfigNode(std::move(child)));
    }
    return out;
}

std::vector<std::string> ConfigNode::string_array(std::string_view key) const {
    std::vector<std::string> out;
    if (!impl_) return out;
    const auto* n = impl_->find(key);
    if (!n) return out;
    const auto* arr = n->as_array();
    if (!arr) {
        throw ConfigError("expected string array for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    out.reserve(arr->size());
    for (const auto& elem : *arr) {
        const auto v = elem.value<std::string>();
        if (!v) {
            throw ConfigError("expected string element in '" + impl_->full_key(key) + "'",
                              impl_->full_key(key));
        }
        out.push_back(expand_env_vars(*v));
    }
    return out;
}

std::vector<std::uint32_t> ConfigNode::u32_array(std::string_view key) const {
    std::vector<std::uint32_t> out;
    if (!impl_) return out;
    const auto* n = impl_->find(key);
    if (!n) return out;
    const auto* arr = n->as_array();
    if (!arr) {
        throw ConfigError("expected integer array for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    out.reserve(arr->size());
    for (const auto& elem : *arr) {
        if (const auto iv = elem.value<std::int64_t>()) {
            if (*iv < 0 || *iv > static_cast<std::int64_t>(std::numeric_limits<std::uint32_t>::max())) {
                throw ConfigError("uint32 out of range in '" + impl_->full_key(key) + "'",
                                  impl_->full_key(key));
            }
            out.push_back(static_cast<std::uint32_t>(*iv));
        } else if (const auto sv = elem.value<std::string>()) {
            const std::string exp = expand_env_vars(*sv);
            try {
                std::size_t pos       = 0;
                const unsigned long v = std::stoul(exp, &pos);
                if (pos != exp.size() || v > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::out_of_range("bad u32");
                }
                out.push_back(static_cast<std::uint32_t>(v));
            } catch (...) {
                throw ConfigError("expected unsigned integer element in '" + impl_->full_key(key) +
                                  "'",
                                  impl_->full_key(key));
            }
        } else {
            throw ConfigError("expected integer element in '" + impl_->full_key(key) + "'",
                              impl_->full_key(key));
        }
    }
    return out;
}

std::vector<std::pair<std::string, std::string>> ConfigNode::string_map(std::string_view key) const {
    std::vector<std::pair<std::string, std::string>> out;
    if (!impl_) return out;
    const auto* n = impl_->find(key);
    if (!n) return out;
    const auto* sub = n->as_table();
    if (!sub) {
        throw ConfigError("expected table for key '" + impl_->full_key(key) + "'",
                          impl_->full_key(key));
    }
    out.reserve(sub->size());
    for (const auto& [k, v] : *sub) {
        const auto sv = v.value<std::string>();
        if (!sv) {
            throw ConfigError("expected string value for key '" + impl_->full_key(key) + "." +
                              std::string(k.str()) + "'",
                              impl_->full_key(key));
        }
        out.emplace_back(std::string(k.str()), expand_env_vars(*sv));
    }
    std::sort(out.begin(), out.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    return out;
}

ConfigNode ConfigNode::parse_toml(std::string_view source) {
    try {
        auto parsed       = std::make_shared<toml::table>(toml::parse(source));
        auto impl         = std::make_unique<Impl>();
        impl->tbl         = parsed.get();
        impl->root_owner  = std::move(parsed);
        return ConfigNode(std::move(impl));
    } catch (const toml::parse_error& e) {
        throw ConfigError(std::string("TOML parse error: ") + std::string(e.description()));
    }
}

ConfigNode ConfigNode::load_file(const std::filesystem::path& path) {
    try {
        auto parsed      = std::make_shared<toml::table>(toml::parse_file(path.string()));
        auto impl        = std::make_unique<Impl>();
        impl->tbl        = parsed.get();
        impl->root_owner = std::move(parsed);
        return ConfigNode(std::move(impl));
    } catch (const toml::parse_error& e) {
        throw ConfigError("failed to parse TOML file '" + path.string() +
                          "': " + std::string(e.description()));
    }
}

} // namespace ninfer::config
