#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>

namespace ninfer::log {

enum class Level : std::uint8_t {
    Trace = 0,
    Debug = 1,
    Info  = 2,
    Warn  = 3,
    Error = 4,
    Off   = 5,
};

struct Context {
    std::string_view trace_id{};
    std::uint64_t request_id = 0;
    std::int32_t rank        = -1;
};

using SinkCallback = std::function<void(Level, std::string_view component, std::string_view line)>;

void set_level(Level level) noexcept;
[[nodiscard]] Level level() noexcept;
[[nodiscard]] Level parse_level(std::string_view name);

// Optional test/integration observer callback (invoked alongside spdlog output).
void set_observer(SinkCallback cb);

void emit(Level lvl, std::string_view component, std::string_view message,
          const Context& ctx = {});

inline void trace(std::string_view comp, std::string_view msg, const Context& ctx = {}) {
    emit(Level::Trace, comp, msg, ctx);
}
inline void debug(std::string_view comp, std::string_view msg, const Context& ctx = {}) {
    emit(Level::Debug, comp, msg, ctx);
}
inline void info(std::string_view comp, std::string_view msg, const Context& ctx = {}) {
    emit(Level::Info, comp, msg, ctx);
}
inline void warn(std::string_view comp, std::string_view msg, const Context& ctx = {}) {
    emit(Level::Warn, comp, msg, ctx);
}
inline void error(std::string_view comp, std::string_view msg, const Context& ctx = {}) {
    emit(Level::Error, comp, msg, ctx);
}

} // namespace ninfer::log
