#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninfer::config {

// Opaque read-only view over a TOML table (zero toml++ leakage in public headers).
class ConfigNode {
public:
    ConfigNode();
    ~ConfigNode();
    ConfigNode(const ConfigNode&)            = delete;
    ConfigNode& operator=(const ConfigNode&) = delete;
    ConfigNode(ConfigNode&&) noexcept;
    ConfigNode& operator=(ConfigNode&&) noexcept;

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] bool contains(std::string_view key) const noexcept;

    [[nodiscard]] std::optional<std::string> try_string(std::string_view key) const;
    [[nodiscard]] std::optional<std::int64_t> try_i64(std::string_view key) const;
    [[nodiscard]] std::optional<std::uint64_t> try_u64(std::string_view key) const;
    [[nodiscard]] std::optional<double> try_f64(std::string_view key) const;
    [[nodiscard]] std::optional<bool> try_bool(std::string_view key) const;

    [[nodiscard]] std::string string_or(std::string_view key, std::string fallback) const;
    [[nodiscard]] std::uint64_t u64_or(std::string_view key, std::uint64_t fallback) const;
    [[nodiscard]] std::uint32_t u32_or(std::string_view key, std::uint32_t fallback) const;
    [[nodiscard]] double f64_or(std::string_view key, double fallback) const;
    [[nodiscard]] bool bool_or(std::string_view key, bool fallback) const;

    [[nodiscard]] ConfigNode table(std::string_view key) const;
    [[nodiscard]] std::vector<ConfigNode> array_of_tables(std::string_view key) const;
    [[nodiscard]] std::vector<std::string> string_array(std::string_view key) const;

    [[nodiscard]] static ConfigNode parse_toml(std::string_view source);
    [[nodiscard]] static ConfigNode load_file(const std::filesystem::path& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit ConfigNode(std::unique_ptr<Impl> impl) noexcept;
};

} // namespace ninfer::config
