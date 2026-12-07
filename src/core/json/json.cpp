#include "ninfer/json/json.h"

#include <yyjson.h>

#include <charconv>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <new>

namespace ninfer::json {
namespace {

const char* data(std::string_view text) noexcept { return text.empty() ? "" : text.data(); }

yyjson_read_flag read_flags(ParseOptions opts) noexcept {
    yyjson_read_flag flags = 0;
    if (opts.raw_numbers) flags |= YYJSON_READ_NUMBER_AS_RAW;
    if (opts.allow_trailing_commas) flags |= YYJSON_READ_ALLOW_TRAILING_COMMAS;
    return flags;
}

yyjson_write_flag write_flags(DumpOptions opts) noexcept {
    yyjson_write_flag flags = 0;
    if (opts.pretty) flags |= YYJSON_WRITE_PRETTY;
    if (opts.ensure_ascii) flags |= YYJSON_WRITE_ESCAPE_UNICODE;
    return flags;
}

yyjson_doc* read_doc(char* source, std::size_t length, yyjson_read_flag flags) {
    yyjson_read_err error{};
    if (auto* doc = yyjson_read_opts(source, length, flags, nullptr, &error)) return doc;
    throw JsonError(error.msg, error.pos);
}

template <auto Read, auto MutRead, class Native, class... Args>
decltype(auto) call(Native* value, Args... args) noexcept {
    if constexpr (std::is_same_v<Native, yyjson_val>)
        return Read(value, args...);
    else
        return MutRead(value, args...);
}

template <class T>
T required(std::optional<T> value, const char* message) {
    if (!value) throw JsonError(message);
    return *value;
}

constexpr std::size_t number_buffer_size = 40;

void require_finite(double value) {
    if (!std::isfinite(value)) throw std::invalid_argument("JSON number must be finite");
}

std::string_view write_f64(double value, char (&buffer)[number_buffer_size]) {
    require_finite(value);
    yyjson_mut_val number{};
    yyjson_mut_set_real(&number, value);
    const auto* end = yyjson_mut_write_number(&number, buffer);
    if (!end) throw std::logic_error("cannot serialize finite JSON number");
    return {buffer, end};
}

// Compare a real with an integer without first rounding the integer to double.
template <class Integer>
bool integer_equals_real(Integer integer, double real) noexcept {
    constexpr auto digits = std::numeric_limits<Integer>::digits;
    constexpr auto limit  = static_cast<double>(std::uint64_t{1} << (digits - 1)) * 2;
    constexpr auto lower  = std::numeric_limits<Integer>::is_signed ? -limit : 0.0;
    return real >= lower && real < limit && std::trunc(real) == real &&
           static_cast<Integer>(real) == integer;
}

template <class Value>
bool numeric_equal(Value a, Value b) noexcept {
    if (a.is_real()) {
        if (b.is_real()) return *a.try_f64() == *b.try_f64();
        if (b.is_uint()) return integer_equals_real(*b.try_u64(), *a.try_f64());
        return integer_equals_real(*b.try_i64(), *a.try_f64());
    }
    if (b.is_real()) return numeric_equal(b, a);
    if (a.is_uint() || b.is_uint()) return a.try_u64() == b.try_u64();
    return a.try_i64() == b.try_i64();
}

bool includes_node(yyjson_mut_val* tree, const yyjson_mut_val* node) noexcept {
    if (tree == node) return true;
    std::size_t index, count;
    yyjson_mut_val* key;
    yyjson_mut_val* child;
    if (yyjson_mut_is_arr(tree)) {
        yyjson_mut_arr_foreach(tree, index, count, child) {
            if (includes_node(child, node)) return true;
        }
    } else if (yyjson_mut_is_obj(tree)) {
        yyjson_mut_obj_foreach(tree, index, count, key, child) {
            if (includes_node(child, node)) return true;
        }
    }
    return false;
}

} // namespace

JsonError::JsonError(std::string_view message, std::size_t position)
    : std::runtime_error(std::string(message)), position_(position) {}

std::string format_f64(double value) {
    char buffer[number_buffer_size];
    return std::string(write_f64(value, buffer));
}

namespace detail {

#define NINFER_JSON_READ(name, ...)                                                                \
    call<yyjson_##name, yyjson_mut_##name>(value_ __VA_OPT__(, ) __VA_ARGS__)
#define NINFER_JSON_PREDICATE(api, native)                                                         \
    template <class Value, class Native>                                                           \
    bool BasicVal<Value, Native>::api() const noexcept {                                           \
        return NINFER_JSON_READ(native);                                                           \
    }

NINFER_JSON_PREDICATE(is_null, is_null)
NINFER_JSON_PREDICATE(is_bool, is_bool)
NINFER_JSON_PREDICATE(is_int, is_int)
NINFER_JSON_PREDICATE(is_uint, is_uint)
NINFER_JSON_PREDICATE(is_real, is_real)
NINFER_JSON_PREDICATE(is_number, is_num)
NINFER_JSON_PREDICATE(is_raw, is_raw)
NINFER_JSON_PREDICATE(is_string, is_str)
NINFER_JSON_PREDICATE(is_array, is_arr)
NINFER_JSON_PREDICATE(is_object, is_obj)

#undef NINFER_JSON_PREDICATE

template <class Value, class Native>
std::optional<bool> BasicVal<Value, Native>::try_bool() const noexcept {
    if (is_bool()) return NINFER_JSON_READ(get_bool);
    return std::nullopt;
}

template <class Value, class Native>
std::optional<std::int64_t> BasicVal<Value, Native>::try_i64() const noexcept {
    if (is_uint()) {
        const auto number = NINFER_JSON_READ(get_uint);
        if (number <= static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            return static_cast<std::int64_t>(number);
    } else if (is_int()) {
        return NINFER_JSON_READ(get_sint);
    }
    return std::nullopt;
}

template <class Value, class Native>
std::optional<std::uint64_t> BasicVal<Value, Native>::try_u64() const noexcept {
    if (is_uint()) return NINFER_JSON_READ(get_uint);
    if (is_int()) {
        const auto number = NINFER_JSON_READ(get_sint);
        if (number >= 0) return static_cast<std::uint64_t>(number);
    }
    return std::nullopt;
}

template <class Value, class Native>
std::optional<double> BasicVal<Value, Native>::try_f64() const noexcept {
    if (is_number()) return NINFER_JSON_READ(get_num);
    return std::nullopt;
}

template <class Value, class Native>
std::optional<std::string_view> BasicVal<Value, Native>::try_string() const noexcept {
    if (is_string()) return std::string_view(NINFER_JSON_READ(get_str), NINFER_JSON_READ(get_len));
    return std::nullopt;
}

template <class Value, class Native>
bool BasicVal<Value, Native>::as_bool() const {
    return required(try_bool(), "expected JSON boolean");
}

template <class Value, class Native>
std::int64_t BasicVal<Value, Native>::as_i64() const {
    return required(try_i64(), "expected JSON integer in signed 64-bit range");
}

template <class Value, class Native>
std::uint64_t BasicVal<Value, Native>::as_u64() const {
    return required(try_u64(), "expected JSON integer in unsigned 64-bit range");
}

template <class Value, class Native>
double BasicVal<Value, Native>::as_f64() const {
    return required(try_f64(), "expected JSON number");
}

template <class Value, class Native>
std::string_view BasicVal<Value, Native>::as_raw() const {
    if (!is_raw()) throw JsonError("expected raw JSON");
    return {NINFER_JSON_READ(get_raw), NINFER_JSON_READ(get_len)};
}

template <class Value, class Native>
std::string_view BasicVal<Value, Native>::as_string() const {
    return required(try_string(), "expected JSON string");
}

template <class Value, class Native>
std::size_t BasicVal<Value, Native>::size() const noexcept {
    return is_array() || is_object() ? NINFER_JSON_READ(get_len) : 0;
}

template <class Value, class Native>
Value BasicVal<Value, Native>::find(std::string_view key) const noexcept {
    return wrap(NINFER_JSON_READ(obj_getn, data(key), key.size()));
}

template <class Value, class Native>
Value BasicVal<Value, Native>::at(std::string_view key) const {
    if (!is_object()) throw JsonError("expected JSON object");
    if (auto value = find(key)) return value;
    throw JsonError("missing JSON object key");
}

template <class Value, class Native>
Value BasicVal<Value, Native>::at(std::size_t index) const {
    if (!is_array()) throw JsonError("expected JSON array");
    if (auto value = wrap(NINFER_JSON_READ(arr_get, index))) return value;
    throw JsonError("JSON array index out of range");
}

template <class Value, class Native>
Value BasicVal<Value, Native>::ptr(std::string_view pointer) const noexcept {
    return wrap(NINFER_JSON_READ(ptr_getn, data(pointer), pointer.size()));
}

template <class Value, class Native>
View<Value, false> BasicVal<Value, Native>::array() const {
    if (!is_array()) throw JsonError("expected JSON array");
    return View<Value, false>(wrap(value_));
}

template <class Value, class Native>
View<Value, true> BasicVal<Value, Native>::object() const {
    if (!is_object()) throw JsonError("expected JSON object");
    return View<Value, true>(wrap(value_));
}

template <class Value, class Native>
Value BasicVal<Value, Native>::first(bool object) const noexcept {
    if constexpr (std::is_same_v<Native, yyjson_val>) {
        return wrap(unsafe_yyjson_get_first(value_));
    } else {
        auto* last = static_cast<Native*>(value_->uni.ptr);
        return wrap(object ? last->next->next : last->next);
    }
}

template <class Value, class Native>
Value BasicVal<Value, Native>::next(bool object) const noexcept {
    if constexpr (std::is_same_v<Native, yyjson_val>) {
        return wrap(unsafe_yyjson_get_next(value_ + (object ? 1 : 0)));
    } else {
        return wrap(object ? value_->next->next : value_->next);
    }
}

template <class Value, class Native>
Value BasicVal<Value, Native>::object_value() const noexcept {
    return wrap(NINFER_JSON_READ(obj_iter_get_val));
}

template <class Value, class Native>
bool BasicVal<Value, Native>::equals(Value a, Value b) noexcept {
    static thread_local std::size_t eq_depth = 0;
    constexpr std::size_t kMaxEqualsDepth    = 256;
    if (eq_depth >= kMaxEqualsDepth) return false;
    struct DepthGuard {
        std::size_t& d;
        explicit DepthGuard(std::size_t& v) noexcept : d(v) { ++d; }
        ~DepthGuard() noexcept { --d; }
    } guard(eq_depth);
    if (a.value_ == b.value_) return true;
    if (!a || !b) return false;
    if (a.is_number() && b.is_number()) return numeric_equal(a, b);
    if (a.is_null()) return b.is_null();
    if (a.is_bool()) return a.try_bool() == b.try_bool();
    if (a.is_string()) return a.try_string() == b.try_string();
    if (a.is_raw()) return b.is_raw() && a.as_raw() == b.as_raw();
    if (a.size() != b.size()) return false;
    if (a.is_array()) {
        if (!b.is_array()) return false;
        auto right = b.array().begin();
        for (auto left : a.array()) {
            if (!equals(left, *right++)) return false;
        }
        return true;
    }
    if (!a.is_object() || !b.is_object()) return false;

    // A parallel walk covers the common case of identical insertion order.
    auto right         = b.object().begin();
    bool ordered_match = true;
    for (auto [key, value] : a.object()) {
        const auto [other_key, other_value] = *right++;
        if (key != other_key || !equals(value, other_value)) {
            ordered_match = false;
            break;
        }
    }
    if (ordered_match) return true;

    // Objects with duplicate names are compared as multisets of key/value pairs.
    auto count_matches = [](Value obj, std::string_view key, Value value) {
        std::size_t count = 0;
        for (const auto& [name, item] : obj.object())
            if (name == key && equals(value, item)) ++count;
        return count;
    };
    for (auto [key, value] : a.object()) {
        if (a.find(key).value_ == value.value_ && equals(value, b.find(key))) continue;
        if (count_matches(a, key, value) != count_matches(b, key, value)) return false;
    }
    return true;
}

template <class Value, class Native>
std::string BasicVal<Value, Native>::dump(DumpOptions opts) const {
    if (!valid()) throw JsonError("cannot serialize an invalid JSON view");
    std::size_t length = 0;
    yyjson_write_err error{};
    std::unique_ptr<char, decltype(&std::free)> text(
        NINFER_JSON_READ(val_write_opts, write_flags(opts), nullptr, &length, &error), &std::free);
    if (!text) throw JsonError(error.msg);
    return std::string(text.get(), length);
}

#undef NINFER_JSON_READ

template class BasicVal<Val, yyjson_val>;
template class BasicVal<MutVal, yyjson_mut_val>;

} // namespace detail

Doc::Doc(yyjson_doc* doc, std::unique_ptr<std::string> buffer) noexcept
    : doc_(doc), buffer_(std::move(buffer)) {}

Doc::~Doc() { yyjson_doc_free(doc_); }

Doc::Doc(Doc&& other) noexcept
    : doc_(std::exchange(other.doc_, nullptr)), buffer_(std::move(other.buffer_)) {}

Doc& Doc::operator=(Doc&& other) noexcept {
    if (this != &other) {
        yyjson_doc_free(doc_);
        doc_    = std::exchange(other.doc_, nullptr);
        buffer_ = std::move(other.buffer_);
    }
    return *this;
}

Doc Doc::parse(std::string_view source, ParseOptions opts) {
    return Doc(read_doc(const_cast<char*>(data(source)), source.size(), read_flags(opts)));
}

Doc Doc::parse_insitu(std::string&& source, ParseOptions opts) {
    auto buffer     = std::make_unique<std::string>(std::move(source));
    const auto size = buffer->size();
    if (size > buffer->max_size() - YYJSON_PADDING_SIZE)
        throw std::length_error("JSON source has no room for in-situ padding");
    buffer->resize(size + YYJSON_PADDING_SIZE, '\0');
    auto* doc = read_doc(buffer->data(), size, read_flags(opts) | YYJSON_READ_INSITU);
    return Doc(doc, std::move(buffer));
}

Val Doc::root() const noexcept { return Val(yyjson_doc_get_root(doc_)); }

MutDoc::MutDoc() : doc_(yyjson_mut_doc_new(nullptr)) {
    if (!doc_) throw std::bad_alloc();
}

MutDoc::~MutDoc() { yyjson_mut_doc_free(doc_); }

MutDoc::MutDoc(MutDoc&& other) noexcept : doc_(std::exchange(other.doc_, nullptr)) {}

MutDoc& MutDoc::operator=(MutDoc&& other) noexcept {
    if (this != &other) {
        yyjson_mut_doc_free(doc_);
        doc_ = std::exchange(other.doc_, nullptr);
    }
    return *this;
}

MutDoc MutDoc::from(Val src) {
    MutDoc doc;
    doc.set_root(doc.copy(src));
    return doc;
}

MutDoc MutDoc::parse(std::string_view source, ParseOptions opts) {
    return from(Doc::parse(source, opts).root());
}

MutVal MutDoc::detached(yyjson_mut_val* value) {
    if (!value) throw std::bad_alloc();
    value->next = nullptr;
    return MutVal(value, doc_);
}

MutVal MutDoc::null() { return detached(yyjson_mut_null(doc_)); }

MutVal MutDoc::boolean(bool value) { return detached(yyjson_mut_bool(doc_, value)); }

MutVal MutDoc::i64(std::int64_t value) { return detached(yyjson_mut_sint(doc_, value)); }

MutVal MutDoc::u64(std::uint64_t value) { return detached(yyjson_mut_uint(doc_, value)); }

MutVal MutDoc::f64(double value) {
    require_finite(value);
    return detached(yyjson_mut_real(doc_, value));
}

MutVal MutDoc::str(std::string_view value) {
    return detached(yyjson_mut_strncpy(doc_, data(value), value.size()));
}

MutVal MutDoc::raw(std::string_view value) {
    return detached(yyjson_mut_rawncpy(doc_, data(value), value.size()));
}

MutVal MutDoc::arr() { return detached(yyjson_mut_arr(doc_)); }

MutVal MutDoc::obj() { return detached(yyjson_mut_obj(doc_)); }

MutVal MutDoc::copy(Val value) {
    if (!value) throw JsonError("cannot copy an invalid JSON view");
    return detached(yyjson_val_mut_copy(doc_, value.value_));
}

MutVal MutDoc::copy(MutVal value) {
    if (!value) throw JsonError("cannot copy an invalid JSON view");
    return detached(yyjson_mut_val_mut_copy(doc_, value.value_));
}

void MutDoc::check_attachment(MutVal container, MutVal val) const {
    if (!val || val.doc_ != doc_ || val.value_ == container.value_ || val.value_->next ||
        val.value_ == yyjson_mut_doc_get_root(doc_))
        throw JsonError("JSON insertion requires a detached value from this document");

    // Only an already linked destination can be a descendant of this value.
    if (container.value_->next && includes_node(val.value_, container.value_))
        throw JsonError("JSON insertion would create a cycle");
}

void MutDoc::obj_put(MutVal obj, std::string_view key, MutVal val) {
    if (obj.doc_ != doc_ || !obj.is_object())
        throw JsonError("expected this document's JSON object");
    check_attachment(obj, val);
    yyjson_mut_obj_put(obj.value_, str(key).value_, val.value_);
}

bool MutDoc::obj_remove(MutVal obj, std::string_view key) {
    if (obj.doc_ != doc_ || !obj.is_object())
        throw JsonError("expected this document's JSON object");
    return yyjson_mut_obj_remove_strn(obj.value_, data(key), key.size()) != nullptr;
}

void MutDoc::arr_push(MutVal arr, MutVal val) {
    if (arr.doc_ != doc_ || !arr.is_array()) throw JsonError("expected this document's JSON array");
    check_attachment(arr, val);
    yyjson_mut_arr_append(arr.value_, val.value_);
}

void MutDoc::set_root(MutVal val) {
    if (!val || val.doc_ != doc_ || val.value_->next)
        throw JsonError("JSON root requires a detached value from this document");
    yyjson_mut_doc_set_root(doc_, val.value_);
}

MutVal MutDoc::root() const noexcept { return MutVal(yyjson_mut_doc_get_root(doc_), doc_); }

namespace {

void append_unicode_escape(std::string& out, std::uint32_t unit) {
    constexpr char hex[] = "0123456789abcdef";
    const char encoded[] = {
        '\\',          'u', hex[(unit >> 12) & 15], hex[(unit >> 8) & 15], hex[(unit >> 4) & 15],
        hex[unit & 15]};
    out.append(encoded, sizeof(encoded));
}

std::uint32_t read_codepoint(std::string_view text, std::size_t& pos) {
    const auto lead = static_cast<unsigned char>(text[pos++]);
    std::size_t extra;
    std::uint32_t codepoint, minimum;
    if (lead >= 0xc2 && lead <= 0xdf) {
        extra     = 1;
        codepoint = lead & 0x1f;
        minimum   = 0x80;
    } else if (lead >= 0xe0 && lead <= 0xef) {
        extra     = 2;
        codepoint = lead & 0x0f;
        minimum   = 0x800;
    } else if (lead >= 0xf0 && lead <= 0xf4) {
        extra     = 3;
        codepoint = lead & 0x07;
        minimum   = 0x10000;
    } else {
        throw JsonError("invalid UTF-8 in JSON string", pos - 1);
    }
    const auto start = pos - 1;
    if (text.size() - pos < extra) throw JsonError("truncated UTF-8 in JSON string", start);
    while (extra--) {
        const auto next = static_cast<unsigned char>(text[pos++]);
        if ((next & 0xc0) != 0x80) throw JsonError("invalid UTF-8 in JSON string", pos - 1);
        codepoint = (codepoint << 6) | (next & 0x3f);
    }
    if (codepoint < minimum || codepoint > 0x10ffff || (codepoint >= 0xd800 && codepoint <= 0xdfff))
        throw JsonError("invalid Unicode scalar in JSON string", start);
    return codepoint;
}

void append_string(std::string& out, std::string_view text, bool ascii) {
    out.push_back('"');
    std::size_t pos = 0, start = 0;
    while (pos < text.size()) {
        const auto ch = static_cast<unsigned char>(text[pos]);
        if (ch >= 0x80) {
            const auto utf8_start = pos;
            auto cp               = read_codepoint(text, pos);
            if (ascii) {
                out.append(text.substr(start, utf8_start - start));
                if (cp <= 0xffff) {
                    append_unicode_escape(out, cp);
                } else {
                    cp -= 0x10000;
                    append_unicode_escape(out, 0xd800 + (cp >> 10));
                    append_unicode_escape(out, 0xdc00 + (cp & 0x3ff));
                }
                start = pos;
            }
            continue;
        }
        if (ch < 0x20 || (ascii && ch == 0x7f) || ch == '"' || ch == '\\') {
            out.append(text.substr(start, pos - start));
            switch (ch) {
            case '"':
                out.append("\\\"");
                break;
            case '\\':
                out.append("\\\\");
                break;
            case '\b':
                out.append("\\b");
                break;
            case '\f':
                out.append("\\f");
                break;
            case '\n':
                out.append("\\n");
                break;
            case '\r':
                out.append("\\r");
                break;
            case '\t':
                out.append("\\t");
                break;
            default:
                append_unicode_escape(out, ch);
                break;
            }
            start = pos + 1;
        }
        ++pos;
    }
    out.append(text.substr(start));
    out.push_back('"');
}

template <class Append>
void append_token(std::string& out, bool comma, Append append) {
    const auto length = out.size();
    try {
        if (comma) out.push_back(',');
        append();
    } catch (...) {
        out.resize(length);
        throw;
    }
}

} // namespace

bool Writer::value_needs_comma() const {
    if (depth_ == 0) {
        if (has_root_) throw JsonError("JSON writer already has a root value");
        return false;
    }
    const auto frame = top_frame();
    if (frame == Frame::ObjectFirst || frame == Frame::ObjectNext)
        throw JsonError("JSON object value requires a key");
    return frame == Frame::ArrayNext;
}

void Writer::finish_value(std::size_t depth) noexcept {
    if (depth == 0) {
        has_root_ = true;
    } else {
        auto& frame = depth <= kInlineDepth ? inline_stack_[depth - 1]
                                            : overflow_stack_[depth - 1 - kInlineDepth];
        frame       = frame == Frame::ObjectValue ? Frame::ObjectNext : Frame::ArrayNext;
    }
}

void Writer::begin(Frame frame, char token) {
    const auto depth = depth_;
    append_token(out_, value_needs_comma(), [&] {
        out_.push_back(token);
        push_frame(frame);
    });
    finish_value(depth);
}

void Writer::end(bool object, char token) {
    if (depth_ == 0 || top_frame() == Frame::ObjectValue)
        throw JsonError("JSON container end has no matching complete container");
    const auto frame = top_frame();
    if (object != (frame == Frame::ObjectFirst || frame == Frame::ObjectNext))
        throw JsonError("mismatched JSON container end");
    out_.push_back(token);
    pop_frame();
}

void Writer::begin_obj() { begin(Frame::ObjectFirst, '{'); }

void Writer::end_obj() { end(true, '}'); }

void Writer::begin_arr() { begin(Frame::ArrayFirst, '['); }

void Writer::end_arr() { end(false, ']'); }

void Writer::key(std::string_view name) {
    if (depth_ == 0 ||
        (top_frame() != Frame::ObjectFirst && top_frame() != Frame::ObjectNext))
        throw JsonError("JSON key must appear in an object before its value");
    append_token(out_, top_frame() == Frame::ObjectNext, [&] {
        append_string(out_, name, false);
        out_.push_back(':');
    });
    top_frame() = Frame::ObjectValue;
}

void Writer::val_null() { val_raw_json("null"); }

void Writer::val_bool(bool value) { val_raw_json(value ? "true" : "false"); }

void Writer::val_i64(std::int64_t value) {
    char text[std::numeric_limits<std::int64_t>::digits10 + 2];
    val_raw_json(std::string_view(text, std::to_chars(text, text + sizeof(text), value).ptr));
}

void Writer::val_u64(std::uint64_t value) {
    char text[std::numeric_limits<std::uint64_t>::digits10 + 1];
    val_raw_json(std::string_view(text, std::to_chars(text, text + sizeof(text), value).ptr));
}

void Writer::val_f64(double value) {
    char text[number_buffer_size];
    val_raw_json(write_f64(value, text));
}

void Writer::val_str(std::string_view value, bool ensure_ascii) {
    append_token(out_, value_needs_comma(), [&] { append_string(out_, value, ensure_ascii); });
    finish_value(depth_);
}

void Writer::val_raw_json(std::string_view value) {
    append_token(out_, value_needs_comma(), [&] { out_.append(value); });
    finish_value(depth_);
}

} // namespace ninfer::json
