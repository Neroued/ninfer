#include "ninfer/core/log.h"

#include "ninfer/error.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <memory>
#include <mutex>
#include <string>

namespace ninfer::log {
namespace {

spdlog::level::level_enum to_spdlog(Level lvl) noexcept {
    switch (lvl) {
    case Level::Trace: return spdlog::level::trace;
    case Level::Debug: return spdlog::level::debug;
    case Level::Info: return spdlog::level::info;
    case Level::Warn: return spdlog::level::warn;
    case Level::Error: return spdlog::level::err;
    case Level::Off: return spdlog::level::off;
    }
    return spdlog::level::info;
}

struct LogState {
    std::shared_ptr<spdlog::logger> logger;
    std::atomic<Level> min_level{Level::Info};
    std::mutex obs_mu;
    SinkCallback observer;

    LogState() {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        logger    = std::make_shared<spdlog::logger>("ninfer", std::move(sink));
        logger->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%^%l%$] %v");
        logger->set_level(spdlog::level::info);
    }
};

LogState& state() {
    static LogState s;
    return s;
}

std::string format_structured(std::string_view comp, std::string_view msg, const Context& ctx) {
    std::string out;
    out.reserve(comp.size() + msg.size() + 64);
    out.push_back('[');
    out.append(comp);
    out.push_back(']');
    if (!ctx.trace_id.empty()) {
        out.append(" trace=");
        out.append(ctx.trace_id);
    }
    if (ctx.request_id != 0) {
        out.append(" req=");
        out.append(std::to_string(ctx.request_id));
    }
    if (ctx.rank >= 0) {
        out.append(" rank=");
        out.append(std::to_string(ctx.rank));
    }
    out.push_back(' ');
    out.append(msg);
    return out;
}

} // namespace

void set_level(Level lvl) noexcept {
    auto& s = state();
    s.min_level.store(lvl, std::memory_order_release);
    s.logger->set_level(to_spdlog(lvl));
}

Level level() noexcept { return state().min_level.load(std::memory_order_acquire); }

Level parse_level(std::string_view name) {
    std::string lower(name);
    std::ranges::transform(lower, lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "trace") return Level::Trace;
    if (lower == "debug") return Level::Debug;
    if (lower == "info") return Level::Info;
    if (lower == "warn" || lower == "warning") return Level::Warn;
    if (lower == "error" || lower == "err") return Level::Error;
    if (lower == "off" || lower == "none") return Level::Off;
    throw ConfigError("unknown log level: " + std::string(name), "log.level");
}

void set_observer(SinkCallback cb) {
    auto& s = state();
    std::lock_guard lk(s.obs_mu);
    s.observer = std::move(cb);
}

void emit(Level lvl, std::string_view component, std::string_view message, const Context& ctx) {
    auto& s = state();
    if (lvl == Level::Off ||
        static_cast<std::uint8_t>(lvl) <
            static_cast<std::uint8_t>(s.min_level.load(std::memory_order_acquire))) {
        return;
    }
    const std::string line = format_structured(component, message, ctx);
    s.logger->log(to_spdlog(lvl), "{}", line);
    SinkCallback obs;
    {
        std::lock_guard lk(s.obs_mu);
        obs = s.observer;
    }
    if (obs) obs(lvl, component, line);
}

} // namespace ninfer::log
