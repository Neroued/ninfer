#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

struct yyjson_doc;
struct yyjson_val;
struct yyjson_mut_doc;
struct yyjson_mut_val;

namespace ninfer::json {

class JsonError : public std::runtime_error {
public:
    static constexpr std::size_t no_position = std::string_view::npos;

    explicit JsonError(std::string_view message, std::size_t position = no_position);

    [[nodiscard]] std::size_t position() const noexcept { return position_; }

private:
    std::size_t position_;
};

struct ParseOptions {
    bool raw_numbers           = false;
    bool allow_trailing_commas = false;
};

struct DumpOptions {
    bool pretty       = false;
    bool ensure_ascii = false;
};

[[nodiscard]] std::string format_f64(double value);

namespace detail {

template <class Value, bool Object>
class View;

template <class Value, class Native>
class BasicVal {
public:
    [[nodiscard]] bool valid() const noexcept { return value_ != nullptr; }

    explicit operator bool() const noexcept { return valid(); }

    [[nodiscard]] bool is_null() const noexcept;
    [[nodiscard]] bool is_bool() const noexcept;
    // is_int() covers signed and unsigned integers.
    [[nodiscard]] bool is_int() const noexcept;
    [[nodiscard]] bool is_uint() const noexcept;
    [[nodiscard]] bool is_real() const noexcept;
    [[nodiscard]] bool is_number() const noexcept;
    [[nodiscard]] bool is_raw() const noexcept;
    [[nodiscard]] bool is_string() const noexcept;
    [[nodiscard]] bool is_array() const noexcept;
    [[nodiscard]] bool is_object() const noexcept;

    [[nodiscard]] bool as_bool() const;
    [[nodiscard]] std::int64_t as_i64() const;
    [[nodiscard]] std::uint64_t as_u64() const;
    [[nodiscard]] double as_f64() const;
    [[nodiscard]] std::string_view as_raw() const;
    [[nodiscard]] std::string_view as_string() const;
    [[nodiscard]] std::optional<bool> try_bool() const noexcept;
    [[nodiscard]] std::optional<std::int64_t> try_i64() const noexcept;
    [[nodiscard]] std::optional<std::uint64_t> try_u64() const noexcept;
    [[nodiscard]] std::optional<double> try_f64() const noexcept;
    [[nodiscard]] std::optional<std::string_view> try_string() const noexcept;

    // Container entry count. Scalars and invalid views have size zero.
    [[nodiscard]] std::size_t size() const noexcept;

    [[nodiscard]] bool empty() const noexcept { return size() == 0; }

    [[nodiscard]] bool contains(std::string_view key) const noexcept { return find(key).valid(); }

    [[nodiscard]] Value find(std::string_view key) const noexcept;
    [[nodiscard]] Value at(std::string_view key) const;
    [[nodiscard]] Value at(std::size_t index) const;
    [[nodiscard]] Value ptr(std::string_view pointer) const noexcept;

    [[nodiscard]] View<Value, false> array() const;
    [[nodiscard]] View<Value, true> object() const;

    // Tests whether both views refer to the same node in a document.
    [[nodiscard]] bool same_node(Value other) const noexcept {
        return valid() && value_ == other.value_;
    }

    // Raw values compare by spelling. Numeric values compare by their exact represented value.
    [[nodiscard]] static bool equals(Value a, Value b) noexcept;
    [[nodiscard]] std::string dump(DumpOptions opts = {}) const;

protected:
    BasicVal() = default;

    explicit BasicVal(Native* value) noexcept : value_(value) {}

    ~BasicVal() = default;

    Native* value_ = nullptr;

private:
    [[nodiscard]] Value wrap(Native* value) const noexcept {
        return static_cast<const Value&>(*this).wrap_value(value);
    }

    [[nodiscard]] Value first(bool object) const noexcept;
    [[nodiscard]] Value next(bool object) const noexcept;
    [[nodiscard]] Value object_value() const noexcept;
    template <class, bool>
    friend class View;
};

template <class Value, bool Object>
class View {
public:
    class iterator {
    public:
        using value_type = std::conditional_t<Object, std::pair<std::string_view, Value>, Value>;
        using difference_type   = std::ptrdiff_t;
        using iterator_category = std::forward_iterator_tag;

        iterator() = default;

        [[nodiscard]] value_type operator*() const {
            if constexpr (Object)
                return {current_.as_string(), current_.object_value()};
            else
                return current_;
        }

        iterator& operator++() noexcept {
            current_ = --remaining_ ? current_.next(Object) : Value{};
            return *this;
        }

        iterator operator++(int) noexcept {
            auto previous = *this;
            ++*this;
            return previous;
        }

        bool operator==(const iterator& other) const noexcept {
            return current_.value_ == other.current_.value_ && remaining_ == other.remaining_;
        }

    private:
        friend class View;

        iterator(Value value, std::size_t remaining) noexcept
            : current_(value), remaining_(remaining) {}

        Value current_;
        std::size_t remaining_ = 0;
    };

    [[nodiscard]] iterator begin() const noexcept {
        return size() ? iterator(container_.first(Object), size()) : end();
    }

    [[nodiscard]] iterator end() const noexcept { return {}; }

    [[nodiscard]] std::size_t size() const noexcept { return container_.size(); }

    [[nodiscard]] bool empty() const noexcept { return container_.empty(); }

private:
    friend BasicVal<Value, typename Value::NativeType>;

    explicit View(Value container) noexcept : container_(container) {}

    Value container_;
};

} // namespace detail

// Views and borrowed strings are valid while the owning document's arena is alive.
class Val : public detail::BasicVal<Val, yyjson_val> {
public:
    Val() = default;

private:
    using NativeType = yyjson_val;
    friend class detail::BasicVal<Val, yyjson_val>;
    template <class, bool>
    friend class detail::View;
    friend class Doc;
    friend class MutDoc;

    explicit Val(yyjson_val* value) noexcept : BasicVal(value) {}

    [[nodiscard]] Val wrap_value(yyjson_val* value) const noexcept { return Val(value); }
};

using ArrayView  = detail::View<Val, false>;
using ObjectView = detail::View<Val, true>;

class Doc {
public:
    ~Doc();
    Doc(Doc&& other) noexcept;
    Doc& operator=(Doc&& other) noexcept;
    Doc(const Doc&)            = delete;
    Doc& operator=(const Doc&) = delete;

    [[nodiscard]] static Doc parse(std::string_view source, ParseOptions opts = {});
    [[nodiscard]] static Doc parse_insitu(std::string&& source, ParseOptions opts = {});
    [[nodiscard]] Val root() const noexcept;

    [[nodiscard]] Val ptr(std::string_view pointer) const noexcept { return root().ptr(pointer); }

private:
    Doc(yyjson_doc* doc, std::unique_ptr<std::string> buffer = {}) noexcept;
    yyjson_doc* doc_;
    std::unique_ptr<std::string> buffer_;
};

class MutVal : public detail::BasicVal<MutVal, yyjson_mut_val> {
public:
    MutVal() = default;

private:
    using NativeType = yyjson_mut_val;
    friend class detail::BasicVal<MutVal, yyjson_mut_val>;
    template <class, bool>
    friend class detail::View;
    friend class MutDoc;

    MutVal(yyjson_mut_val* value, yyjson_mut_doc* doc) noexcept : BasicVal(value), doc_(doc) {}

    [[nodiscard]] MutVal wrap_value(yyjson_mut_val* value) const noexcept {
        return MutVal(value, doc_);
    }

    yyjson_mut_doc* doc_ = nullptr;
};

using MutArrayView  = detail::View<MutVal, false>;
using MutObjectView = detail::View<MutVal, true>;

class MutDoc {
public:
    MutDoc();
    ~MutDoc();
    MutDoc(MutDoc&& other) noexcept;
    MutDoc& operator=(MutDoc&& other) noexcept;
    MutDoc(const MutDoc&)            = delete;
    MutDoc& operator=(const MutDoc&) = delete;

    [[nodiscard]] static MutDoc from(Val src);
    [[nodiscard]] static MutDoc parse(std::string_view source, ParseOptions opts = {});
    [[nodiscard]] MutVal null();
    [[nodiscard]] MutVal boolean(bool value);
    [[nodiscard]] MutVal i64(std::int64_t value);
    [[nodiscard]] MutVal u64(std::uint64_t value);
    [[nodiscard]] MutVal f64(double value);
    [[nodiscard]] MutVal str(std::string_view value);
    // Inserts a trusted, already encoded JSON value verbatim.
    [[nodiscard]] MutVal raw(std::string_view value);
    [[nodiscard]] MutVal arr();
    [[nodiscard]] MutVal obj();
    [[nodiscard]] MutVal copy(Val value);
    [[nodiscard]] MutVal copy(MutVal value);

    // Insertions attach detached values from this document. Use copy() to reuse a
    // previously inserted value. Container mutations invalidate its iterators.
    void obj_put(MutVal obj, std::string_view key, MutVal val);
    bool obj_remove(MutVal obj, std::string_view key);
    void arr_push(MutVal arr, MutVal val);
    void set_root(MutVal val);

    [[nodiscard]] MutVal root() const noexcept;

    [[nodiscard]] MutVal ptr(std::string_view pointer) const noexcept {
        return root().ptr(pointer);
    }

    [[nodiscard]] std::string dump(DumpOptions opts = {}) const { return root().dump(opts); }

private:
    [[nodiscard]] MutVal detached(yyjson_mut_val* value);
    void check_attachment(MutVal container, MutVal val) const;
    yyjson_mut_doc* doc_;
};

// Appends a single JSON value. All containers must be ended before consuming the output.
class Writer {
public:
    explicit Writer(std::string& out) noexcept : out_(out) {}

    Writer(const Writer&)            = delete;
    Writer& operator=(const Writer&) = delete;

    void begin_obj();
    void end_obj();
    void begin_arr();
    void end_arr();
    void key(std::string_view name);
    void val_null();
    void val_bool(bool value);
    void val_i64(std::int64_t value);
    void val_u64(std::uint64_t value);
    void val_f64(double value);
    void val_str(std::string_view value, bool ensure_ascii = false);
    // The caller supplies one valid JSON value.
    void val_raw_json(std::string_view value);

private:
    enum class Frame : std::uint8_t { ArrayFirst, ArrayNext, ObjectFirst, ObjectNext, ObjectValue };

    [[nodiscard]] bool value_needs_comma() const;
    void finish_value(std::size_t depth) noexcept;
    void begin(Frame frame, char token);
    void end(bool object, char token);

    [[nodiscard]] std::size_t depth() const noexcept { return depth_; }
    [[nodiscard]] Frame& top_frame() noexcept {
        return depth_ <= kInlineDepth ? inline_stack_[depth_ - 1]
                                      : overflow_stack_[depth_ - 1 - kInlineDepth];
    }
    [[nodiscard]] Frame top_frame() const noexcept {
        return depth_ <= kInlineDepth ? inline_stack_[depth_ - 1]
                                      : overflow_stack_[depth_ - 1 - kInlineDepth];
    }
    void push_frame(Frame f) {
        if (depth_ < kInlineDepth) {
            inline_stack_[depth_] = f;
        } else {
            overflow_stack_.push_back(f);
        }
        ++depth_;
    }
    void pop_frame() noexcept {
        if (depth_ > kInlineDepth) overflow_stack_.pop_back();
        --depth_;
    }

    static constexpr std::size_t kInlineDepth = 32;
    std::string& out_;
    std::array<Frame, kInlineDepth> inline_stack_{};
    std::vector<Frame> overflow_stack_;
    std::size_t depth_ = 0;
    bool has_root_     = false;
};

} // namespace ninfer::json
