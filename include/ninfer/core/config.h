#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninfer::config {

// Expands `${VAR}` (throws ConfigError if unset) and `${VAR:-default}` (uses default if unset/empty).
[[nodiscard]] std::string expand_env_vars(std::string_view input);

// Parses byte sizes: "auto" -> 0, integer bytes ("1048576"), or suffixed
// ("64KiB", "512MiB", "6GiB", "1TiB", "64KB", "512MB", "6GB", case-insensitive).
[[nodiscard]] std::size_t parse_byte_size(std::string_view text);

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
    // True iff key exists as a string equal to "auto" (case-insensitive); never throws on numbers.
    [[nodiscard]] bool is_auto(std::string_view key) const;
    [[nodiscard]] std::string path() const;
    [[nodiscard]] std::vector<std::string> keys() const;

    // Throws ConfigError if this table contains any key not present in `allowed`.
    void reject_unknown_keys(std::span<const std::string_view> allowed) const;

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
    // Accepts either non-negative integer bytes or human-readable byte string ("6GiB", "auto").
    [[nodiscard]] std::size_t bytes_or(std::string_view key, std::size_t fallback) const;

    [[nodiscard]] ConfigNode table(std::string_view key) const;
    [[nodiscard]] std::vector<ConfigNode> array_of_tables(std::string_view key) const;
    [[nodiscard]] std::vector<std::string> string_array(std::string_view key) const;
    // Accepts integer array ([0, 1]) or string-encoded integer array (["0", "1"]).
    [[nodiscard]] std::vector<std::uint32_t> u32_array(std::string_view key) const;
    // Reads a flat table of string -> string entries (e.g. env = { K = "V" }).
    [[nodiscard]] std::vector<std::pair<std::string, std::string>>
    string_map(std::string_view key) const;

    [[nodiscard]] static ConfigNode parse_toml(std::string_view source);
    [[nodiscard]] static ConfigNode load_file(const std::filesystem::path& path);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit ConfigNode(std::unique_ptr<Impl> impl) noexcept;
};

} // namespace ninfer::config
