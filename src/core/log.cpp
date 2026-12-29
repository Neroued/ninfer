#include "ninfer/core/log.h"

#include "ninfer/error.h"
#include "ninfer/json/json.h"

#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <ctime>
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

std::string iso8601_now() {
    using namespace std::chrono;
    const auto now = system_clock::now();
    const auto ms  = duration_cast<milliseconds>(now.time_since_epoch()) % 1000;
    const std::time_t tt = system_clock::to_time_t(now);
    std::tm tm_local{};
    localtime_r(&tt, &tm_local);
    char buf[40];
    const int n = std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02d.%03d",
                                tm_local.tm_year + 1900, tm_local.tm_mon + 1, tm_local.tm_mday,
                                tm_local.tm_hour, tm_local.tm_min, tm_local.tm_sec,
                                static_cast<int>(ms.count()));
    return (n > 0) ? std::string(buf, static_cast<std::size_t>(n)) : std::string{};
}

struct LogState {
    std::shared_ptr<spdlog::logger> pretty_logger;
    std::shared_ptr<spdlog::logger> raw_logger;
    std::atomic<Level> min_level{Level::Info};
    std::atomic<Format> format{Format::Pretty};
    std::mutex obs_mu;
    SinkCallback observer;

    LogState() {
        auto pretty_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        pretty_logger    = std::make_shared<spdlog::logger>("ninfer_pretty", std::move(pretty_sink));
        pretty_logger->set_pattern("%H:%M:%S.%e %^%-7l%$ %v");
        pretty_logger->set_level(spdlog::level::info);

        auto raw_sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        raw_logger    = std::make_shared<spdlog::logger>("ninfer_raw", std::move(raw_sink));
        raw_logger->set_pattern("%v");
        raw_logger->set_level(spdlog::level::info);
    }
};

LogState& state() {
    static LogState s;
    return s;
}

void write_field_value(json::Writer& w, const Field::Value& val) {
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::string>) {
                w.val_str(v);
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                w.val_i64(v);
            } else if constexpr (std::is_same_v<T, std::uint64_t>) {
                w.val_u64(v);
            } else if constexpr (std::is_same_v<T, double>) {
                w.val_f64(v);
            } else if constexpr (std::is_same_v<T, bool>) {
                w.val_bool(v);
            }
        },
        val);
}

void write_fields(json::Writer& w, std::span<const Field> fields) {
    w.begin_obj();
    for (const auto& field : fields) {
        w.key(field.key);
        write_field_value(w, field.value);
    }
    w.end_obj();
}

void append_field_pretty(std::string& out, const Field& f) {
    out.push_back(' ');
    out.append(f.key);
    out.push_back('=');
    std::visit(
        [&](const auto& v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::string>) {
                out.append(v);
            } else if constexpr (std::is_same_v<T, std::int64_t>) {
                out.append(std::to_string(v));
            } else if constexpr (std::is_same_v<T, std::uint64_t>) {
                out.append(std::to_string(v));
            } else if constexpr (std::is_same_v<T, double>) {
                char buf[32];
                std::snprintf(buf, sizeof(buf), "%.2f", v);
                out.append(buf);
            } else if constexpr (std::is_same_v<T, bool>) {
                out.append(v ? "true" : "false");
            }
        },
        f.value);
}

std::string format_pretty(std::string_view comp, std::string_view msg,
                          std::span<const Field> fields, const Context& ctx) {
    constexpr std::size_t kTagColWidth = 10; // e.g. "[engine]  "
    std::string out;
    out.reserve(comp.size() + msg.size() + 80);
    out.push_back('[');
    out.append(comp);
    out.push_back(']');
    const std::size_t bracketed = comp.size() + 2;
    if (bracketed < kTagColWidth) {
        out.append(kTagColWidth - bracketed, ' ');
    } else {
        out.push_back(' ');
    }
    if (!ctx.trace_id.empty()) {
        out.append("trace=");
        out.append(ctx.trace_id);
        out.push_back(' ');
    }
    if (ctx.request_id != 0) {
        out.append("request=");
        out.append(std::to_string(ctx.request_id));
        out.push_back(' ');
    }
    if (ctx.rank >= 0) {
        out.append("rank=");
        out.append(std::to_string(ctx.rank));
        out.push_back(' ');
    }
    out.append(msg);
    for (const auto& f : fields) { append_field_pretty(out, f); }
    return out;
}

std::string format_json(Level lvl, std::string_view comp, std::string_view event,
                        std::string_view msg, std::span<const Field> fields, const Context& ctx,
                        std::string_view raw_payload = {}) {
    std::string out;
    out.reserve(128 + comp.size() + msg.size() + raw_payload.size());
    json::Writer w(out);
    w.begin_obj();
    w.key("timestamp");
    w.val_str(iso8601_now());
    w.key("level");
    w.val_str(level_name(lvl));
    w.key("component");
    w.val_str(comp);
    if (!event.empty()) {
        w.key("event");
        w.val_str(event);
    }
    if (event.empty() && !msg.empty()) {
        w.key("message");
        w.val_str(msg);
    }
    const bool structured = !event.empty() && raw_payload.empty();
    if (structured || !ctx.trace_id.empty()) {
        w.key("trace_id");
        w.val_str(ctx.trace_id);
    }
    if (structured || ctx.request_id != 0) {
        w.key("request_id");
        w.val_u64(ctx.request_id);
    }
    if (structured || ctx.rank >= 0) {
        w.key("rank");
        w.val_i64(ctx.rank);
    }
    if (structured || !fields.empty()) {
        w.key("fields");
        write_fields(w, fields);
    }
    if (!raw_payload.empty()) {
        w.key("summary");
        w.val_raw_json(raw_payload);
    }
    w.end_obj();
    return out;
}

void notify_observer(LogState& s, Level lvl, std::string_view comp, std::string_view line) {
    SinkCallback obs;
    {
        std::lock_guard lk(s.obs_mu);
        obs = s.observer;
    }
    if (obs) obs(lvl, comp, line);
}

bool should_log(const LogState& s, Level lvl) noexcept {
    return lvl != Level::Off &&
           static_cast<std::uint8_t>(lvl) >=
               static_cast<std::uint8_t>(s.min_level.load(std::memory_order_acquire));
}

} // namespace

std::string_view level_name(Level lvl) noexcept {
    switch (lvl) {
    case Level::Trace:
        return "trace";
    case Level::Debug:
        return "debug";
    case Level::Info:
        return "info";
    case Level::Warn:
        return "warn";
    case Level::Error:
        return "error";
    case Level::Off:
        return "off";
    }
    return "info";
}

std::string encode_fields_json(std::span<const Field> fields) {
    std::string out;
    json::Writer writer(out);
    write_fields(writer, fields);
    return out;
}

void set_level(Level lvl) noexcept {
    auto& s = state();
    s.min_level.store(lvl, std::memory_order_release);
    const auto sl = to_spdlog(lvl);
    s.pretty_logger->set_level(sl);
    s.raw_logger->set_level(sl);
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

void set_format(Format fmt) noexcept { state().format.store(fmt, std::memory_order_release); }

Format format() noexcept { return state().format.load(std::memory_order_acquire); }

Format parse_format(std::string_view name) {
    std::string lower(name);
    std::ranges::transform(lower, lower.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower == "pretty" || lower == "text") return Format::Pretty;
    if (lower == "json" || lower == "jsonl" || lower == "ndjson") return Format::Json;
    throw ConfigError("unknown log format: " + std::string(name) + " (expected: pretty | json)",
                      "log.format");
}

void set_observer(SinkCallback cb) {
    auto& s = state();
    std::lock_guard lk(s.obs_mu);
    s.observer = std::move(cb);
}

void emit(Level lvl, std::string_view component, std::string_view message, const Context& ctx) {
    emit_event(lvl, component, {}, message, {}, ctx);
}

void emit_event(Level lvl, std::string_view component, std::string_view event,
                std::string_view message, std::span<const Field> fields, const Context& ctx) {
    auto& s = state();
    if (!should_log(s, lvl)) return;
    const Format fmt = s.format.load(std::memory_order_acquire);
    if (fmt == Format::Json) {
        const std::string line = format_json(lvl, component, event, message, fields, ctx);
        s.raw_logger->log(to_spdlog(lvl), "{}", line);
        notify_observer(s, lvl, component, line);
    } else {
        const std::string line = format_pretty(component, message, fields, ctx);
        s.pretty_logger->log(to_spdlog(lvl), "{}", line);
        notify_observer(s, lvl, component, line);
    }
}

void emit_summary(Level lvl, std::string_view component, std::string_view event,
                  std::string_view pretty_block, std::string_view json_payload,
                  const Context& ctx) {
    auto& s = state();
    if (!should_log(s, lvl)) return;
    const Format fmt = s.format.load(std::memory_order_acquire);
    if (fmt == Format::Json) {
        const std::string line =
            format_json(lvl, component, event, {}, {}, ctx, json_payload);
        s.raw_logger->log(to_spdlog(lvl), "{}", line);
        notify_observer(s, lvl, component, line);
    } else if (pretty_block.find('\n') == std::string_view::npos) {
        const std::string line = format_pretty(component, pretty_block, {}, ctx);
        s.pretty_logger->log(to_spdlog(lvl), "{}", line);
        notify_observer(s, lvl, component, line);
    } else {
        s.raw_logger->log(to_spdlog(lvl), "{}", pretty_block);
        notify_observer(s, lvl, component, pretty_block);
    }
}

} // namespace ninfer::log
