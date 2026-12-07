#include "ninfer/core/config.h"

#include "ninfer/error.h"

#include <toml.hpp>

#include <limits>
#include <utility>

namespace ninfer::config {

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

std::optional<std::string> ConfigNode::try_string(std::string_view key) const {
    if (!impl_) return std::nullopt;
    const auto* n = impl_->find(key);
    if (!n) return std::nullopt;
    if (const auto v = n->value<std::string>()) return *v;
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
    if (const auto v = n->value<bool>()) return *v;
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
        out.push_back(*v);
    }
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
