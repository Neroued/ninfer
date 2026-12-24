#pragma once

#include <cstdint>
#include <filesystem>

namespace ninfer::test {
void check_live_eplb(const std::filesystem::path& artifact_path, std::uint32_t hidden,
                     std::uint32_t intermediate);
}
