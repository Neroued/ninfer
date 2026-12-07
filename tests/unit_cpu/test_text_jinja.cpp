#include "ninfer/text/jinja.h"

#include <doctest.h>
#include <jinja/value.h>

#include <array>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using ninfer::json::Doc;
using ninfer::json::MutDoc;
using namespace ninfer::text;

TEST_CASE("Jinja renders Python string and JSON filter contracts") {
    struct Case {
        std::string_view source;
        std::string_view context;
        std::string_view expected;
    };

    constexpr Case cases[]{
        {R"({{ text|length }}|{{ text[-1] }}|{{ text[::-1] }})", R"({"text":"北京🌏"})",
         "3|🌏|🌏京北"},
        {R"({{ text|trim }}|{{ text.split()|tojson }}|{{ text.rsplit(none,1)|tojson }})",
         R"({"text":"\u0085北京\u3000two\tend\u001c"})",
         "北京　two\tend|[\"北京\", \"two\", \"end\"]|[\"\u0085北京　two\", \"end\"]"},
        {R"({{ text.strip(chars) }}|{{ text.lstrip(chars) }}|{{ text.rstrip(chars) }})",
         R"({"text":"北🌏x🌏北","chars":"🌏北"})", "x|x🌏北|北🌏x"},
        {R"({{ value|tojson(ensure_ascii=true,sort_keys=true,separators=(',',':')) }})",
         R"({"value":{"z":"🌏\u007f","é":false,"a":"\u0000"}})",
         R"({"a":"\u0000","z":"\ud83c\udf0f\u007f","\u00e9":false})"},
        {R"({{ value|tojson(indent=2,separators=(',',': ')) }})",
         R"({"value":{"b":[1,{}],"a":[]}})", "{\n  \"b\": [\n    1,\n    {}\n  ],\n  \"a\": []\n}"},
        {R"({{ value|tojson(indent=0) }})", R"({"value":[true,null]})", "[\ntrue,\nnull\n]"},
        {R"({{ a }}|{{ b }}|{{ c }}|{{ [a,b,c,d,e]|tojson }})",
         R"({"a":-0.0,"b":1e-7,"c":5e-324,"d":0.1,"e":1.2345678901234567})",
         "-0.0|1e-7|5e-324|[-0.0, 1e-7, 5e-324, 0.1, 1.2345678901234567]"},
        {R"({% set a='nan'|float %}{% set b='inf'|float %}{% set c='-inf'|float %}{{ a }}|{{ b }}|{{ c }}|{{ [a,b,c]|tojson }})",
         "{}", "nan|inf|-inf|[NaN, Infinity, -Infinity]"},
        {R"({% macro wrap() %}[{{ caller('value') }}]{% endmacro %}{% call(x) wrap() %}{{ x }}{% endcall %})",
         "{}", "[value]"},
    };
    for (const auto& item : cases) {
        CAPTURE(item.source);
        const auto doc = Doc::parse(item.context);
        const JinjaTemplate renderer(std::string(item.source), "contract");
        CHECK(renderer.render(doc.root()).text == item.expected);
        const auto mutable_doc = MutDoc::from(doc.root());
        CHECK(renderer.render(mutable_doc.root()).text == item.expected);
    }
}

TEST_CASE("Jinja JSON serialization rejects a circular value") {
    auto array = jinja::mk_val<jinja::value_array>();
    array->push_back(array);
    CHECK_THROWS_WITH_AS(jinja::value_to_json(array), "Circular value cannot be serialized to JSON",
                         std::runtime_error);
    array->pop_at(0);
    CHECK(jinja::value_to_json(array) == "[]");
}

TEST_CASE("Jinja preserves literals and source byte coordinates") {
    const auto doc = Doc::parse(R"({"text":"　北🌏　","token":"<s>","obj":{"a/b~c":"é"}})");
    const std::array<TemplateInputRegion, 3> regions{
        {{"/text", 7}, {"/obj", 8}, {"/obj/a~1b~0c", 9}}};
    const std::array<std::string, 1> controls{"token"};
    const TemplateRenderOptions options{
        .timestamp = 0, .checkpoint = {}, .regions = regions, .control_variables = controls};
    const JinjaTemplate renderer(
        R"({{ token }}{{ text|trim }}|{{ obj['a/b~c'] }}|{{ obj|tojson }})", "regions");
    const auto rendered = renderer.render(doc.root(), options);
    CHECK(rendered.text == "<s>北🌏|é|{\"a/b~c\": \"é\"}");
    REQUIRE(rendered.literal_spans.size() == 3);
    CHECK(rendered.literal_spans[0].begin == 3);
    CHECK(rendered.literal_spans[0].end == 10);
    CHECK(rendered.literal_spans[1].begin == 11);
    CHECK(rendered.literal_spans[1].end == 13);
    CHECK(rendered.literal_spans[2].begin == 14);
    CHECK(rendered.literal_spans[2].end == rendered.text.size());

    REQUIRE(rendered.regions.size() == 3);
    const auto& trimmed = rendered.regions[0];
    CHECK(trimmed.tag == 7);
    CHECK(trimmed.begin == 3);
    CHECK(trimmed.end == 10);
    CHECK(trimmed.source_offset == 3);
    const auto& child = rendered.regions[1];
    CHECK(child.tag == 9);
    CHECK(child.begin == 11);
    CHECK(child.end == 13);
    CHECK(child.source_offset == 0);
    const auto& transformed = rendered.regions[2];
    CHECK(transformed.tag == 8);
    CHECK(transformed.begin == 14);
    CHECK_FALSE(transformed.source_offset.has_value());

    REQUIRE(rendered.boundary_mappings.size() == 2);
    const auto& left  = rendered.boundary_mappings[0];
    const auto& right = rendered.boundary_mappings[1];
    CHECK(left.tag == 7);
    CHECK(left.source_begin == 0);
    CHECK(left.source_end == 3);
    CHECK(left.offset == 3);
    CHECK(right.tag == 7);
    CHECK(right.source_begin == 10);
    CHECK(right.source_end == 13);
    CHECK(right.offset == 10);
    CHECK(renderer.render(doc.root()).regions.empty());
}

TEST_CASE("Jinja reports template errors and propagates checkpoint exceptions") {
    const auto empty = Doc::parse("{}");
    for (const char* source : {"{{ none + 'x' }}", "{{ 'abc'[::0] }}", "{{ missing|tojson }}",
                               "{% macro 1() %}x{% endmacro %}"}) {
        CAPTURE(source);
        CHECK_THROWS_WITH_AS(JinjaTemplate(source, "diagnostic").render(empty.root()),
                             doctest::Contains("diagnostic:"), std::invalid_argument);
    }
    const auto invalid = std::string("before") + '\x80' + "after";
    MutDoc context;
    context.set_root(context.obj());
    context.obj_put(context.root(), "text", context.str(invalid));
    CHECK_THROWS_AS(JinjaTemplate("{{ text|trim }}", "trim").render(context.root()),
                    std::invalid_argument);

    struct Cancelled : std::runtime_error {
        using std::runtime_error::runtime_error;
    };

    int calls = 0;
    TemplateRenderOptions options;
    options.timestamp  = 0;
    options.checkpoint = [&] {
        if (++calls == 3) throw Cancelled("cancelled");
    };
    CHECK_THROWS_AS(JinjaTemplate("{% for i in range(10000) %}{{ i }}{% endfor %}", "loop")
                        .render(empty.root(), options),
                    Cancelled);
    CHECK(calls == 3);

    options.checkpoint = {};
    const JinjaTemplate clock("{{ strftime_now('%Y') }}", "clock");
    options.timestamp = 946728000;
    CHECK(clock.render(empty.root(), options).text == "2000");
    options.timestamp = 978350400;
    CHECK(clock.render(empty.root(), options).text == "2001");
}
} // namespace
