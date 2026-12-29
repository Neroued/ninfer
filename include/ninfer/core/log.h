#pragma once

#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace ninfer::log {

enum class Level : std::uint8_t {
    Trace = 0,
    Debug = 1,
    Info  = 2,
    Warn  = 3,
    Error = 4,
    Off   = 5,
};

enum class Format : std::uint8_t {
    Pretty = 0,
    Json   = 1,
};

struct Context {
    std::string_view trace_id{};
    std::uint64_t request_id = 0;
    std::int32_t rank        = -1;
};

struct Field {
    using Value = std::variant<std::string, std::int64_t, std::uint64_t, double, bool>;

    std::string_view key{};
    Value value{std::string{}};

    Field(std::string_view k, std::string v) : key(k), value(std::move(v)) {}
    Field(std::string_view k, std::string_view v) : key(k), value(std::string(v)) {}
    Field(std::string_view k, const char* v) : key(k), value(std::string(v ? v : "")) {}
    Field(std::string_view k, std::int64_t v) : key(k), value(v) {}
    Field(std::string_view k, int v) : key(k), value(static_cast<std::int64_t>(v)) {}
    Field(std::string_view k, std::uint64_t v) : key(k), value(v) {}
    Field(std::string_view k, std::uint32_t v) : key(k), value(static_cast<std::uint64_t>(v)) {}
    Field(std::string_view k, double v) : key(k), value(v) {}
    Field(std::string_view k, bool v) : key(k), value(v) {}
};

using SinkCallback = std::function<void(Level, std::string_view component, std::string_view line)>;

[[nodiscard]] std::string_view level_name(Level level) noexcept;
[[nodiscard]] std::string encode_fields_json(std::span<const Field> fields);

void set_level(Level level) noexcept;
[[nodiscard]] Level level() noexcept;
[[nodiscard]] Level parse_level(std::string_view name);

void set_format(Format fmt) noexcept;
[[nodiscard]] Format format() noexcept;
[[nodiscard]] Format parse_format(std::string_view name);

// Optional test/integration observer callback (invoked alongside spdlog output).
void set_observer(SinkCallback cb);

void emit(Level lvl, std::string_view component, std::string_view message,
          const Context& ctx = {});

void emit_event(Level lvl, std::string_view component, std::string_view event,
                std::string_view message, std::span<const Field> fields = {},
                const Context& ctx = {});

// Emits a pre-formatted structured JSON payload in Json format, or a multi-line pretty block in
// Pretty format. Guarantees Json format always produces single-line parseable NDJSON.
void emit_summary(Level lvl, std::string_view component, std::string_view event,
                  std::string_view pretty_block, std::string_view json_payload,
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
