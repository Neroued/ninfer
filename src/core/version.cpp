#include "ninfer/version.h"

#include "ninfer_version_info.h"

namespace ninfer {

std::string_view version_string() noexcept { return NINFER_VERSION_STRING; }

std::string_view git_sha() noexcept { return NINFER_GIT_SHA; }

std::string_view build_target() noexcept { return NINFER_BUILD_TARGET; }

std::string format_version_line(std::string_view binary_name) {
    const std::string_view ver    = version_string();
    const std::string_view sha    = git_sha();
    const std::string_view target = build_target();

    std::string out;
    out.reserve(binary_name.size() + ver.size() + target.size() + sha.size() + 12U);
    out.append(binary_name);
    out.push_back(' ');
    out.append(ver);
    out.append(" (");
    out.append(target);
    if (sha != "unknown" && !sha.empty() && ver.find(sha) == std::string_view::npos) {
        out.append(", g");
        out.append(sha);
    }
    out.push_back(')');
    return out;
}

} // namespace ninfer
