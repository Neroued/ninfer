#include "ninfer/json/json.h"

#include <doctest.h>
#include <json_number.h>

#include <algorithm>
#include <array>
#include <bit>
#include <limits>
#include <ranges>

using namespace ninfer::json;
using namespace std::string_view_literals;

static_assert(sizeof(Val) == 8);
static_assert(std::ranges::forward_range<ArrayView>);
static_assert(std::ranges::forward_range<ObjectView>);
static_assert(std::ranges::forward_range<MutArrayView>);
static_assert(std::ranges::forward_range<MutObjectView>);

TEST_CASE("Immutable JSON queries preserve borrowed strings, order and pointer escapes") {
    const auto doc = Doc::parse(
        R"({"a/b":{"~name":[true,null,-42,18446744073709551615]},"":9,"x\u0000y":"a\u0000b"})");
    const auto root = doc.root();
    CHECK(doc.ptr({}).is_object());
    CHECK(doc.ptr("/").as_i64() == 9);
    CHECK(doc.ptr("/a~1b/~0name/0").as_bool());
    CHECK(doc.ptr("/a~1b/~0name/1").is_null());
    CHECK(doc.ptr("/a~1b/~0name/2").as_f64() == -42);
    const auto largest = root.ptr("/a~1b/~0name/3");
    CHECK(largest.is_uint());
    CHECK(largest.as_u64() == std::numeric_limits<std::uint64_t>::max());
    CHECK_FALSE(largest.try_i64());
    CHECK_FALSE(doc.ptr("/a~1b/~0name/01"));
    CHECK_FALSE(doc.ptr("/a~2b"));
    CHECK_FALSE(doc.ptr("/missing"));
    CHECK_FALSE(root.find("missing"));
    CHECK_THROWS_AS((void)root.at("missing"), JsonError);
    CHECK_THROWS_AS((void)root.at("a/b").at("~name").at(4), JsonError);

    const auto with_nul = "x\0y"sv;
    CHECK(root.contains(with_nul));
    CHECK(root.ptr("/x\0y"sv).as_string() == "a\0b"sv);
    std::vector<std::string_view> keys;
    for (const auto& [key, value] : root.object()) {
        CHECK(value.valid());
        keys.push_back(key);
    }
    CHECK(keys == std::vector<std::string_view>{"a/b", "", with_nul});
}

TEST_CASE("JSON parse flags preserve literal spelling and report source byte positions") {
    constexpr auto input = R"([1,-0.000,1E+003,18446744073709551616,])"sv;
    CHECK_THROWS_AS((void)Doc::parse(input), JsonError);
    const auto doc = Doc::parse(input, {.raw_numbers = true, .allow_trailing_commas = true});
    auto expected  = std::array{"1"sv, "-0.000"sv, "1E+003"sv, "18446744073709551616"sv};
    REQUIRE(doc.root().size() == expected.size());
    for (auto value : doc.root().array()) {
        CHECK(value.is_raw());
        CHECK_FALSE(value.try_f64());
    }
    CHECK(std::ranges::equal(doc.root().array(), expected, {}, &Val::as_raw));
    const auto mutable_doc =
        MutDoc::parse(input, {.raw_numbers = true, .allow_trailing_commas = true});
    CHECK(std::ranges::equal(mutable_doc.root().array(), expected, {}, &MutVal::as_raw));

    try {
        (void)Doc::parse(R"({"a":]})");
        FAIL_CHECK("malformed JSON was accepted");
    } catch (const JsonError& error) { CHECK(error.position() == 5); }
}

TEST_CASE("In-situ parse owns fully padded input across document moves") {
    for (const auto length : {0U, 1U, 15U, 16U, 31U, 32U, 4095U, 4096U}) {
        std::string text(length, 'x');
        auto doc       = Doc::parse_insitu("\"" + text + "\\u0000\"");
        const Val view = doc.root();
        auto target    = Doc::parse_insitu("[]");
        target         = std::move(doc);
        auto moved     = std::move(target);
        text.push_back('\0');
        CHECK(moved.root().as_string() == text);
        CHECK(view.as_string() == text);
        CHECK_FALSE(doc.root());
        CHECK_FALSE(target.root());
    }
    auto raw = Doc::parse_insitu("1e+00", {.raw_numbers = true});
    CHECK(raw.root().as_raw() == "1e+00");
}

TEST_CASE("Mutable JSON preserves key insertion order and owns strings and copied trees") {
    MutDoc doc;
    const auto obj = doc.obj();
    const auto arr = doc.arr();
    auto text      = std::string("caf\xc3\xa9 \xf0\x9f\x98\x80");
    doc.obj_put(obj, "last", doc.i64(-1));
    doc.obj_put(obj, "first", arr);
    doc.obj_put(obj, "last", doc.u64(1));
    doc.obj_put(obj, "remove", doc.null());
    doc.obj_put(obj, {}, doc.boolean(false));
    doc.arr_push(arr, doc.str(text));
    doc.arr_push(arr, doc.raw("2e+0"));
    text.clear();
    CHECK(doc.obj_remove(obj, "remove"));
    CHECK_FALSE(doc.obj_remove(obj, "remove"));
    doc.set_root(obj);
    CHECK(doc.ptr("/first/0").as_string() == "caf\xc3\xa9 \xf0\x9f\x98\x80");
    CHECK(doc.ptr("/first/1").as_raw() == "2e+0");
    CHECK_FALSE(doc.root().at("").as_bool());
    CHECK(doc.dump() == R"({"last":1,"first":["café 😀",2e+0],"":false})");
    CHECK(doc.dump({.ensure_ascii = true}) ==
          R"({"last":1,"first":["caf\u00E9 \uD83D\uDE00",2e+0],"":false})");
    CHECK(doc.dump({.pretty = true}).find('\n') != std::string::npos);

    auto copy = MutDoc::from(Doc::parse(doc.dump()).root());
    CHECK(copy.ptr("/first/1").as_f64() == 2);
    CHECK_THROWS_AS(copy.obj_put(copy.root(), "foreign", doc.i64(3)), JsonError);
    copy.obj_put(copy.root(), "copy", copy.copy(arr));
    CHECK(MutVal::equals(copy.ptr("/copy"), arr));
    CHECK_THROWS_AS(doc.arr_push(arr, doc.root()), JsonError);

    const auto parent = doc.arr();
    const auto child  = doc.arr();
    doc.arr_push(parent, child);
    CHECK_THROWS_AS(doc.arr_push(child, parent), JsonError);
}

TEST_CASE("Deep equality compares represented numbers and object members independently of order") {
    struct Example {
        std::string_view left, right;
        bool equal;
    };

    constexpr Example cases[] = {
        {R"({"a":[1,-0.0,true],"b":"x"})", R"({"b":"x","a":[1.0,0,true]})", true},
        {"[0,1]", "[1,0]", false},
        {R"({"x":1,"x":2})", R"({"x":2,"x":1.0})", true},
        {R"({"x":1,"x":1})", R"({"x":1,"y":1})", false},
        {R"({"x":1,"y":2})", R"({"x":2,"x":1})", false},
        {"9007199254740993", "9007199254740992.0", false},
        {"9007199254740992", "9007199254740992.0", true},
        {"18446744073709551615", "18446744073709551616.0", false},
        {"-9223372036854775808", "-9223372036854775808.0", true},
        {"1", "true", false},
        {"[]", "{}", false},
    };
    for (const auto& [left, right, equal] : cases) {
        CAPTURE(left);
        CAPTURE(right);
        const auto a = Doc::parse(left);
        const auto b = Doc::parse(right);
        CHECK(Val::equals(a.root(), b.root()) == equal);
        CHECK(Val::equals(b.root(), a.root()) == equal);
        CHECK(MutVal::equals(MutDoc::from(a.root()).root(), MutDoc::from(b.root()).root()) ==
              equal);
    }
    CHECK(Doc::parse(R"("😀")").root().dump({.ensure_ascii = true}) == R"("\uD83D\uDE00")");
}

TEST_CASE("Writer appends nested JSON and escapes ASCII controls and UTF-8") {
    std::string output = "prefix";
    Writer writer(output);
    writer.begin_obj();
    writer.key("x\0y"sv);
    writer.begin_arr();
    writer.val_null();
    writer.val_bool(true);
    writer.val_i64(std::numeric_limits<std::int64_t>::min());
    writer.val_u64(std::numeric_limits<std::uint64_t>::max());
    writer.val_f64(-0.0);
    writer.val_str("é😀");
    writer.begin_obj();
    writer.key("escaped");
    writer.val_str("é😀\0\"\\\n\x1f"sv, true);
    writer.end_obj();
    writer.val_raw_json("[1,2]");
    CHECK_THROWS_AS(writer.end_obj(), JsonError);
    CHECK_THROWS_AS(writer.val_str("\xf0\x9f"sv), JsonError);
    writer.end_arr();
    writer.end_obj();
    CHECK_THROWS_AS(writer.val_null(), JsonError);

    CHECK(
        output ==
        R"(prefix{"x\u0000y":[null,true,-9223372036854775808,18446744073709551615,-0.0,"é😀",{"escaped":"\u00e9\ud83d\ude00\u0000\"\\\n\u001f"},[1,2]]})");
    const auto doc = Doc::parse(std::string_view(output).substr(6));
    CHECK(doc.root().at("x\0y"sv).at(6).at("escaped").as_string() == "é😀\0\"\\\n\x1f"sv);

    std::string del_utf8;
    Writer(del_utf8).val_str("a\x7f"sv, false);
    CHECK(del_utf8 == "\"a\x7f\""sv);
    std::string del_ascii;
    Writer(del_ascii).val_str("a\x7f"sv, true);
    CHECK(del_ascii == R"("a\u007f")");
}

TEST_CASE("Finite decimal formatting round-trips and agrees with the published decimal contract") {
    constexpr std::array numbers{
        0.0,
        -0.0,
        0.1,
        1.0000000000000002,
        9007199254740992.0,
        std::numeric_limits<double>::denorm_min(),
        std::numeric_limits<double>::min(),
        std::numeric_limits<double>::max(),
    };
    for (double number : numbers) {
        const auto text   = format_f64(number);
        const auto parsed = Doc::parse(text).root().as_f64();
        CHECK(std::bit_cast<std::uint64_t>(parsed) == std::bit_cast<std::uint64_t>(number));
        CHECK(xgrammar::DecimalNumber::Parse(text).Compare(
                  xgrammar::DecimalNumber::Published(number)) == 0);
    }
    CHECK(format_f64(0.1) == "0.1");
    CHECK(format_f64(std::numeric_limits<double>::denorm_min()) == "5e-324");
    CHECK_THROWS_AS((void)format_f64(std::numeric_limits<double>::infinity()),
                    std::invalid_argument);
    std::string output;
    Writer writer(output);
    CHECK_THROWS_AS(writer.val_f64(std::numeric_limits<double>::quiet_NaN()),
                    std::invalid_argument);
    CHECK(output.empty());
}
