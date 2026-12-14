#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninfer {

enum class ErrorDomain : std::uint8_t {
    Request,
    Config,
    Io,
    System,
    Engine,
    Device,
    Artifact,
    Comm,
};

class Error : public std::runtime_error {
public:
    Error(ErrorDomain domain, std::string message)
        : std::runtime_error(std::move(message)), domain_(domain) {}

    [[nodiscard]] ErrorDomain domain() const noexcept { return domain_; }

private:
    ErrorDomain domain_;
};

class ConfigError final : public Error {
public:
    ConfigError(std::string message, std::string key_path = {})
        : Error(ErrorDomain::Config, std::move(message)), key_path_(std::move(key_path)) {}

    [[nodiscard]] const std::string& key_path() const noexcept { return key_path_; }

private:
    std::string key_path_;
};

class IoError final : public Error {
public:
    IoError(std::string message, int err_no = 0)
        : Error(ErrorDomain::Io, std::move(message)), err_no_(err_no) {}

    [[nodiscard]] int err_no() const noexcept { return err_no_; }

private:
    int err_no_;
};

class SystemError final : public Error {
public:
    explicit SystemError(std::string message) : Error(ErrorDomain::System, std::move(message)) {}
};

enum class RequestErrorKind : std::uint8_t {
    InvalidRequest,
    ConflictingPromptOptions,
    UnsupportedPromptContinuation,
    UnsupportedOutputCombination,
    InvalidToolConstraint,
    InvalidToolOutput,
    InvalidGrammar,
    InvalidChoice,
    InvalidRegex,
    InvalidJsonSchema,
    UnsupportedJsonSchema,
    UnsatisfiableJsonSchema,
    ConstraintDeadEnd,
    ContextLengthExceeded,
    ThinkingBudgetCapacityInsufficient,
    MediaBudgetExceeded,
    InvalidMedia,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
    ModelNotFound,
    NotFound,
    PayloadTooLarge,
};

enum class RequestErrorSource : std::uint8_t {
    Request,
    OutputConstraint,
    Tools,
    Frontend,
    Engine,
};

class RequestError final : public Error {
public:
    RequestError(RequestErrorKind kind, std::string message, std::string pointer = {},
                 RequestErrorSource source = RequestErrorSource::OutputConstraint)
        : Error(ErrorDomain::Request, std::move(message)), kind_(kind), pointer_(std::move(pointer)),
          source_(source) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

    [[nodiscard]] RequestErrorSource source() const noexcept { return source_; }

    [[nodiscard]] const std::string& pointer() const noexcept { return pointer_; }

private:
    RequestErrorKind kind_;
    std::string pointer_;
    RequestErrorSource source_;
};

} // namespace ninfer
