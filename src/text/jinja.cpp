#include "ninfer/text/jinja.h"

#include "ninfer/text/unicode.h"

#include <jinja/parser.h>

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::text {
namespace {

// Interpreter error decoration must not change request cancellation/deadline errors.
struct Interrupted {
    std::exception_ptr error;
};

std::string pointer_component(std::string_view component) {
    std::string value(component);
    jinja::string_replace_all(value, "~", "~0");
    jinja::string_replace_all(value, "/", "~1");
    return value;
}

template <class Value>
jinja::value convert(Value input, const std::string& pointer,
                     const std::unordered_map<std::string, std::uint32_t>& tags, bool literal,
                     std::uint32_t inherited_origin = 0) {
    using namespace jinja;
    const auto found  = tags.find(pointer);
    const auto origin = found == tags.end() ? inherited_origin : found->second;
    value result;
    if (input.is_null())
        result = mk_val<value_none>();
    else if (input.is_bool())
        result = mk_val<value_bool>(input.as_bool());
    else if (input.is_real())
        result = mk_val<value_float>(input.as_f64());
    else if (input.is_uint()) {
        const auto number = input.as_u64();
        if (number > INT64_MAX) throw std::invalid_argument("Template integer exceeds int64");
        result = mk_val<value_int>(static_cast<std::int64_t>(number));
    } else if (input.is_int())
        result = mk_val<value_int>(input.as_i64());
    else if (input.is_string())
        result = mk_val<value_string>(string(std::string(input.as_string()), 0, literal));
    else if (input.is_array()) {
        auto array        = mk_val<value_array>();
        std::size_t index = 0;
        for (auto item : input.array()) {
            array->push_back(
                convert(item, pointer + "/" + std::to_string(index++), tags, literal, origin));
        }
        result = std::move(array);
    } else if (input.is_object()) {
        auto object = mk_val<value_object>();
        for (const auto& [name, item] : input.object()) {
            auto key = string(std::string(name), 0, literal);
            if (origin) key.tag(origin, false);
            object->insert(
                mk_val<value_string>(std::move(key)),
                convert(item, pointer + "/" + pointer_component(name), tags, literal, origin));
        }
        result = std::move(object);
    } else
        throw std::invalid_argument("Unsupported template JSON value");
    if (origin) {
        result->origin = origin;
        if (is_val<value_string>(result))
            cast_val<value_string>(result)->val_str.tag(origin, found != tags.end());
    }
    return result;
}

} // namespace

struct JinjaTemplate::Impl {
    std::string source_name;
    std::string source;
    jinja::program program;

    Impl(std::string text, std::string name) : source_name(std::move(name)) {
        try {
            unicode_internal::utf8_codepoints(text, "chat template");
            auto tokens   = jinja::lexer().tokenize(text);
            source        = std::move(tokens.source);
            tokens.source = source;
            program       = jinja::parse_from_tokens(tokens);
        } catch (const std::exception& error) {
            throw std::invalid_argument(source_name + ": " + error.what());
        }
    }
};

JinjaTemplate::JinjaTemplate(std::string source, std::string source_name)
    : impl_(std::make_shared<Impl>(std::move(source), std::move(source_name))) {}

template <class Value>
TemplateOutput JinjaTemplate::render_value(Value input,
                                           const TemplateRenderOptions& options) const {
    if (!input.is_object()) throw std::invalid_argument("Template context must be an object");
    if (options.checkpoint) options.checkpoint();
    try {
        jinja::context context(impl_->source);
        context.current_time = options.timestamp;
        std::size_t steps    = 0;
        if (options.checkpoint) {
            context.checkpoint = [&] {
                if ((++steps & 255) != 0) return;
                try {
                    options.checkpoint();
                } catch (...) { throw Interrupted{std::current_exception()}; }
            };
        }
        std::unordered_map<std::string, std::uint32_t> tags;
        for (const auto& region : options.regions) tags.emplace(region.pointer, region.tag);
        for (const auto& [name, item] : input.object()) {
            const bool literal =
                std::find(options.control_variables.begin(), options.control_variables.end(),
                          name) == options.control_variables.end();
            context.set_val(std::string(name),
                            convert(item, "/" + pointer_component(name), tags, literal));
        }
        jinja::runtime runtime(context);
        const auto rendered = jinja::runtime::gather_string_parts(runtime.execute(impl_->program));
        TemplateOutput result;
        for (const auto& part : rendered->val_str.parts) {
            const auto begin = result.text.size();
            if (part.collapsed_source_end) {
                result.boundary_mappings.push_back(
                    {part.origin, *part.source_offset, *part.collapsed_source_end, begin});
                continue;
            }
            result.text += part.val;
            if (part.literal && !part.val.empty()) {
                if (!result.literal_spans.empty() && result.literal_spans.back().end == begin)
                    result.literal_spans.back().end = result.text.size();
                else
                    result.literal_spans.push_back({begin, result.text.size()});
            }
            if (part.origin)
                result.regions.push_back(
                    {part.origin, begin, result.text.size(), part.source_offset});
        }
        if (context.checkpoint) {
            try {
                options.checkpoint();
            } catch (...) { throw Interrupted{std::current_exception()}; }
        }
        return result;
    } catch (const Interrupted& interrupted) {
        std::rethrow_exception(interrupted.error);
    } catch (const std::exception& error) {
        throw std::invalid_argument(impl_->source_name + ": " + error.what());
    }
}

TemplateOutput JinjaTemplate::render(json::Val input, const TemplateRenderOptions& options) const {
    return render_value(input, options);
}

TemplateOutput JinjaTemplate::render(json::MutVal input,
                                     const TemplateRenderOptions& options) const {
    return render_value(input, options);
}

} // namespace ninfer::text
