#pragma once

#include <string>
#include <string_view>

namespace ninfer {

// Git-tag-derived build version (e.g. "2.0.0", "2.0.0+47.g1a2b3c4", or "dev+g1a2b3c4").
[[nodiscard]] std::string_view version_string() noexcept;

// Abbreviated Git commit hash captured at build time ("unknown" when unavailable).
[[nodiscard]] std::string_view git_sha() noexcept;

// Configured CMake hardware target (e.g. "rtx5090", "spark", "cpu-only").
[[nodiscard]] std::string_view build_target() noexcept;

// Single-line CLI banner for `--version` / `-V`.
[[nodiscard]] std::string format_version_line(std::string_view binary_name);

} // namespace ninfer
