#include "models/common/qwen/frontend/frontend.h"
#include "models/common/qwen/frontend/resources.h"
#include "core/cpu/system.h"

#include "models/common/qwen/frontend/chat_template.h"
#include "models/common/frontend/digest.h"
#include "models/common/frontend/media_cache.h"
#include "models/common/qwen/frontend/processor.h"
#include "models/common/qwen/frontend/test_access.h"
#include "text/tokenizer.h"
#include "text/grammar.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <iostream>
#include <iterator>
#include <locale>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

using Frontend        = ninfer::models::qwen::Frontend;
using FrontendFactory = ninfer::models::qwen::FrontendTestAccess;

struct FrontendResources {
    std::string tokenizer_json, tokenizer_config_json, chat_template_jinja, generation_config_json;
    std::string preprocessor_config_json, video_preprocessor_config_json;
};

Frontend make_frontend(const FrontendResources& source,
                       ninfer::models::frontend::FrontendOptions options) {
    ninfer::models::qwen::FrontendResources parsed{
        .text = {source.tokenizer_json, source.tokenizer_config_json, source.chat_template_jinja,
                 source.generation_config_json},
        .preprocessor_config_json       = source.preprocessor_config_json,
        .video_preprocessor_config_json = source.video_preprocessor_config_json};
    parsed.text.tokenizer = std::make_shared<const ninfer::text::Tokenizer>(
        ninfer::text::TokenizerResources{source.tokenizer_json, source.tokenizer_config_json});
    parsed.text.public_token_count =
        static_cast<std::uint32_t>(parsed.text.tokenizer->vocab_size());
    parsed.text.stop_token_ids = ninfer::models::frontend::parse_stop_tokens(
        source.generation_config_json, *parsed.text.tokenizer);
    if (options.vision_enabled)
        parsed.processor = ninfer::models::qwen::parse_processor_options(
            source.preprocessor_config_json, source.video_preprocessor_config_json);
    ninfer::models::qwen::prepare_control_tokens(parsed.text);
    return ninfer::models::qwen::make_frontend(
        parsed, options,
        {.thinking     = {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F},
         .non_thinking = {
             .temperature = 0.7F, .top_k = 20, .top_p = 0.8F, .presence_penalty = 1.5F}});
}

Frontend make_frontend(const FrontendResources& source, bool vision = true) {
    ninfer::models::frontend::FrontendOptions options;
    options.vision_enabled = vision;
    options.max_context    = std::numeric_limits<std::uint32_t>::max();
    return make_frontend(source, options);
}

using PublishedOutput = ninfer::models::frontend::PublishedOutput;
namespace fi          = ninfer::models::qwen::frontend;

constexpr std::string_view kThinkingControlGuidance =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n";
constexpr std::string_view kThinkingControl =
    "\n\n Considering the limited time by the user, I have to give the solution based on the "
    "thinking directly now.\n</think>\n\n";
constexpr std::string_view kUtf8Replacement = "\xef\xbf\xbd";

constexpr ninfer::TokenId kFixtureByteTokenBase = 1'000;

constexpr ninfer::TokenId fixture_byte_token(std::uint8_t byte) {
    // Preserve IDs already used by the output-session fixtures. All other bytes live outside the
    // added-token range so the synthetic tokenizer can encode arbitrary UTF-8 test input.
    switch (byte) {
    case static_cast<std::uint8_t>('x'):
        return 0;
    case 0xe4:
        return 10;
    case 0xb8:
        return 11;
    case 0xad:
        return 12;
    case 0x80:
        return 13;
    case 0xe0:
        return 14;
    case 0xed:
        return 15;
    case 0xa0:
        return 16;
    case 0xf4:
        return 17;
    case 0x90:
        return 18;
    case 0xf5:
        return 19;
    case 0xf0:
        return 20;
    case 0x9f:
        return 21;
    case 0x98:
        return 22;
    case 0xc2:
        return 23;
    case 0xa2:
        return 24;
    default:
        return kFixtureByteTokenBase + byte;
    }
}

constexpr ninfer::TokenId kByte80Token = fixture_byte_token(0x80);
constexpr ninfer::TokenId kByteE0Token = fixture_byte_token(0xe0);
constexpr ninfer::TokenId kByteEDToken = fixture_byte_token(0xed);
constexpr ninfer::TokenId kByteA0Token = fixture_byte_token(0xa0);
constexpr ninfer::TokenId kByteF4Token = fixture_byte_token(0xf4);
constexpr ninfer::TokenId kByte90Token = fixture_byte_token(0x90);
constexpr ninfer::TokenId kByteF5Token = fixture_byte_token(0xf5);
constexpr ninfer::TokenId kByteF0Token = fixture_byte_token(0xf0);
constexpr ninfer::TokenId kByte9FToken = fixture_byte_token(0x9f);
constexpr ninfer::TokenId kByte98Token = fixture_byte_token(0x98);
constexpr ninfer::TokenId kByteC2Token = fixture_byte_token(0xc2);
constexpr ninfer::TokenId kByteA2Token = fixture_byte_token(0xa2);

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

float bf16_value(std::uint16_t bits) {
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16U);
}

std::uint16_t bf16_bits(float value) {
    std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    bits += 0x7fffU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>(bits >> 16U);
}

std::string read_file(const char* path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) { throw std::runtime_error(std::string("failed to open test resource: ") + path); }
    return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

// These integration fixtures explicitly select the maintained template files.
// Rendering semantics belong to those files, not to Frontend construction.
std::string read_template_fixture(const char* path) { return read_file(path); }

const std::string& thinking_toggle_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_6.jinja");
    return source;
}

const std::string& reasoning_effort_template_source() {
    static const std::string source =
        read_template_fixture(NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_8.jinja");
    return source;
}

const fi::CompiledChatTemplate& thinking_toggle_template() {
    static const fi::CompiledChatTemplate value =
        fi::CompiledChatTemplate::resolve(thinking_toggle_template_source());
    return value;
}

nlohmann::json added(int id, std::string content, bool special = false) {
    return nlohmann::json{{"id", id},
                          {"content", std::move(content)},
                          {"single_word", false},
                          {"lstrip", false},
                          {"rstrip", false},
                          {"normalized", false},
                          {"special", special}};
}

nlohmann::json decoder_added(std::string content, bool special = false) {
    nlohmann::json value = added(0, std::move(content), special);
    value.erase("id");
    return value;
}

std::string byte_level_symbol(std::uint8_t target) {
    std::uint32_t next = 256;
    for (int value = 0; value <= 255; ++value) {
        const bool visible = (value >= 33 && value <= 126) || (value >= 161 && value <= 172) ||
                             (value >= 174 && value <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(value) : next++;
        if (value == target) {
            return ninfer::text::unicode_internal::codepoint_to_utf8(
                static_cast<std::int32_t>(codepoint));
        }
    }
    throw std::logic_error("byte-level test symbol is outside one byte");
}

std::string tokenizer_resource(nlohmann::json value) {
    value["normalizer"]    = {{"type", "NFC"}};
    value["pre_tokenizer"] = nlohmann::json::parse(
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json");
    value["decoder"] = {{"type", "ByteLevel"}};
    return value.dump();
}

FrontendResources resources(const std::string& chat_template = thinking_toggle_template_source()) {
    FrontendResources result;
    result.chat_template_jinja  = chat_template;
    const nlohmann::json tokens = nlohmann::json::array(
        {added(1, "helloST"), added(2, "OPtail"), added(3, "thought</thi"),
         added(4, "nk>\n\nanswer"), added(6, "<eos>", true), added(7, "<0.0 seconds>"),
         added(8, std::string(kThinkingControlGuidance)), added(30, "user\n"),
         added(31, "assistant\n"), added(32, "\n"), added(248045, "<|im_start|>", true),
         added(248046, "<|im_end|>", true), added(248053, "<|vision_start|>", true),
         added(248054, "<|vision_end|>", true), added(248056, "<|image_pad|>", true),
         added(248057, "<|video_pad|>", true), added(248068, "<think>"),
         added(248069, "</think>")});
    nlohmann::json vocab = nlohmann::json::object();
    for (int value = 0; value <= 255; ++value) {
        const auto byte                = static_cast<std::uint8_t>(value);
        vocab[byte_level_symbol(byte)] = fixture_byte_token(byte);
    }
    result.tokenizer_json = tokenizer_resource(nlohmann::json{
        {"model",
         {{"type", "BPE"}, {"vocab", std::move(vocab)}, {"merges", nlohmann::json::array()}}},
        {"added_tokens", tokens}});

    nlohmann::json decoder = nlohmann::json::object();
    for (const nlohmann::json& token : tokens) {
        nlohmann::json value = token;
        const std::string id = std::to_string(value.at("id").get<int>());
        value.erase("id");
        decoder[id] = std::move(value);
    }
    decoder["248070"]            = decoder_added("<|audio_start|>", true);
    decoder["248071"]            = decoder_added("<|audio_end|>", true);
    decoder["248072"]            = decoder_added("<tts_pad>", true);
    decoder["248073"]            = decoder_added("<tts_text_bos>", true);
    decoder["248074"]            = decoder_added("<tts_text_eod>", true);
    decoder["248075"]            = decoder_added("<tts_text_bos_single>", true);
    decoder["248076"]            = decoder_added("<|audio_pad|>", true);
    result.tokenizer_config_json = nlohmann::json{
        {"add_bos_token", false},
        {"add_prefix_space", false},
        {"pad_token", "<|endoftext|>"},
        {"chat_template", result.chat_template_jinja},
        {"added_tokens_decoder",
         std::move(decoder)}}.dump();
    result.generation_config_json = R"({"eos_token_id":[6]})";
    result.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":16777216}})";
    result.video_preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":25165824}})";
    return result;
}

const ninfer::text::Tokenizer& fixture_tokenizer() {
    static const FrontendResources fixture = resources();
    static const ninfer::text::Tokenizer tokenizer(
        {.tokenizer_json        = fixture.tokenizer_json,
         .tokenizer_config_json = fixture.tokenizer_config_json});
    return tokenizer;
}

std::vector<std::uint8_t> gradient_ppm() {
    std::vector<std::uint8_t> ppm;
    const std::string header = "P6\n64 64\n255\n";
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    for (int index = 0; index < 64 * 64; ++index) {
        ppm.push_back(static_cast<std::uint8_t>(index & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 3) & 0xff));
        ppm.push_back(static_cast<std::uint8_t>((index * 7) & 0xff));
    }
    return ppm;
}

std::vector<std::uint8_t> block_ppm(int width, int height, std::uint8_t value) {
    const std::string header =
        "P6\n" + std::to_string(width) + ' ' + std::to_string(height) + "\n255\n";
    std::vector<std::uint8_t> ppm;
    ppm.reserve(header.size() +
                static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3);
    for (const char byte : header) {
        ppm.push_back(static_cast<std::uint8_t>(static_cast<unsigned char>(byte)));
    }
    ppm.insert(ppm.end(), static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3,
               value);
    return ppm;
}

ninfer::PromptInput image_text_input(std::vector<std::uint8_t> bytes, std::string text,
                                     std::string source_name) {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = std::move(bytes);
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = std::move(source_name);

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    if (!text.empty()) {
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Text, .text = std::move(text), .media = {}});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

ninfer::PromptInput image_input() {
    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(image));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    return input;
}

bool near(float actual, float expected) { return std::abs(actual - expected) < 1.0e-6F; }

constexpr std::array<std::uint8_t, 32> kGradientDigest{
    0x1e, 0x8c, 0xd9, 0x22, 0x40, 0xfa, 0x10, 0x62, 0x7b, 0x60, 0x86, 0x8e, 0xe9, 0x66, 0x41, 0xa2,
    0x4d, 0x21, 0xff, 0xc7, 0xe9, 0xa2, 0x2b, 0x34, 0xc0, 0xec, 0x99, 0x84, 0x6c, 0xa9, 0xa4, 0x8a,
};

std::string channel_text(const PublishedOutput& output, ninfer::OutputChannel channel) {
    std::string result;
    for (const auto& event : output) {
        if (const auto* delta = std::get_if<ninfer::OutputDelta>(&event);
            delta && delta->channel == channel)
            result += delta->text;
    }
    return result;
}

fi::ChatMessage chat_message(ninfer::ChatRole role, std::string content) {
    fi::ChatMessage message;
    message.role = role;
    message.parts.push_back(fi::ChatPart::text_part(std::move(content)));
    return message;
}

fi::RenderedChat render_chat(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return thinking_toggle_template().render(messages, std::move(options));
}

std::string render_chat_text(std::vector<fi::ChatMessage> messages,
                             fi::ChatRenderOptions options = {}) {
    return render_chat(std::move(messages), std::move(options)).text;
}

template <class Callable>
bool throws_invalid_argument(Callable&& callable) {
    try {
        callable();
    } catch (const std::invalid_argument&) { return true; }
    return false;
}

int test_tool_history_arguments() {
    const auto frontend = make_frontend(
        resources("{{ messages[1].tool_calls[1].function.arguments|tojson }}"), false);
    ninfer::PromptInput input;
    input.messages = {
        {.role = ninfer::ChatRole::User, .parts = {{.text = "run the tool"}}},
        {.role       = ninfer::ChatRole::Assistant,
         .tool_calls = {{.id = "first", .name = "noop", .arguments_json = "{}"},
                        {.id = "second", .name = "legacy"}}},
        {.role = ninfer::ChatRole::Tool, .parts = {{.text = "done"}}, .tool_call_id = "second"}};
    auto& arguments = input.messages[1].tool_calls[1].arguments_json;
    int failures    = 0;
    for (const auto bad : {R"({"x": nope})", R"({"x":)", "[]", "null", R"({"x":1e99999})"}) {
        arguments     = bad;
        bool rejected = false;
        try {
            (void)frontend.prepare(input);
        } catch (const std::invalid_argument& error) {
            rejected = true;
            const std::string_view message(error.what());
            failures += check(message.find("messages[1].tool_calls[1]") != message.npos &&
                                  message.find("legacy") != message.npos,
                              "invalid tool history lost its message and call identity");
            if (arguments == R"({"x": nope})")
                failures += check(message.find("byte 8") != message.npos,
                                  "invalid tool history lost its JSON error position");
        }
        failures += check(rejected, "invalid tool history was accepted");
    }
    for (const auto valid : {"", "{}", R"({"z":[1,true,null,{"s":"a\nb\"c"}],"a":2})"}) {
        arguments           = valid;
        const auto prepared = frontend.prepare(input);
        const auto rendered =
            fixture_tokenizer().decode(FrontendFactory::inspect(prepared).token_ids);
        const auto expected = arguments.empty() ? nlohmann::ordered_json::object()
                                                : nlohmann::ordered_json::parse(arguments);
        failures += check(nlohmann::ordered_json::parse(rendered).dump() == expected.dump(),
                          "tool history changed argument values or object order");
    }
    return failures;
}

int test_invalid_public_part_enums(const Frontend& frontend) {
    ninfer::ChatMessage invalid_part_message;
    invalid_part_message.role = ninfer::ChatRole::User;
    invalid_part_message.parts.push_back(ninfer::MessagePart{
        .kind = static_cast<ninfer::MessagePartKind>(255), .text = "invalid", .media = {}});
    ninfer::PromptInput invalid_part;
    invalid_part.messages.push_back(std::move(invalid_part_message));

    ninfer::MessagePart media;
    media.kind       = ninfer::MessagePartKind::Media;
    media.media.kind = static_cast<ninfer::MediaKind>(255);
    media.media.bytes.push_back(0);
    ninfer::ChatMessage invalid_media_message;
    invalid_media_message.role = ninfer::ChatRole::User;
    invalid_media_message.parts.push_back(std::move(media));
    ninfer::PromptInput invalid_media;
    invalid_media.messages.push_back(std::move(invalid_media_message));

    int failures =
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_part)); }),
              "invalid public message-part kind was accepted");
    failures +=
        check(throws_invalid_argument([&] { (void)frontend.prepare(std::move(invalid_media)); }),
              "invalid public media kind was accepted as video");
    return failures;
}

template <class Callable>
bool throws_processor_budget(Callable&& callable) {
    try {
        callable();
    } catch (const fi::ProcessorError& error) {
        return error.kind() == fi::ProcessorErrorKind::BudgetExceeded;
    }
    return false;
}

template <class Callable>
bool throws_context_length(Callable&& callable, std::string_view message = {}) {
    try {
        callable();
    } catch (const ninfer::RequestError& error) {
        return error.kind() == ninfer::RequestErrorKind::ContextLengthExceeded &&
               (message.empty() || message == error.what());
    }
    return false;
}

int test_declared_frontend_semantics() {
    auto source                = resources();
    auto tokenizer             = nlohmann::json::parse(source.tokenizer_json);
    tokenizer["normalizer"]    = {{"type", "NFC"}};
    tokenizer["pre_tokenizer"] = nlohmann::json::parse(
        R"json({"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated","invert":false},{"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]})json");
    tokenizer["decoder"]  = {{"type", "ByteLevel"}};
    source.tokenizer_json = tokenizer.dump();
    const ninfer::text::Tokenizer supported({source.tokenizer_json, source.tokenizer_config_json});
    int failures =
        check(supported.encode("ABC e\xcc\x81") ==
                  std::vector<int>{fixture_byte_token('A'), fixture_byte_token('B'),
                                   fixture_byte_token('C'), fixture_byte_token(' '),
                                   fixture_byte_token(0xc3), fixture_byte_token(0xa9)},
              "declared NFC/ByteLevel tokenizer did not preserve case and compose Unicode");
    const auto& ascii = std::use_facet<std::ctype<char>>(std::locale::classic());
    std::string ascii_text;
    for (int codepoint = 0; codepoint < 128; ++codepoint) {
        ascii_text.push_back(static_cast<char>(codepoint));
    }
    for (std::size_t offset = 0; offset < ascii_text.size(); ++offset) {
        namespace unicode = ninfer::text::unicode_internal;
        const auto value  = unicode::utf8_codepoint_at(ascii_text, offset, "ASCII test");
        const auto byte   = ascii_text[offset];
        failures += check(
            value.value == byte && value.offset == offset && value.length == 1 &&
                unicode::is_letter(value.value) == ascii.is(std::ctype_base::alpha, byte) &&
                unicode::is_number(value.value) == ascii.is(std::ctype_base::digit, byte) &&
                unicode::is_whitespace(value.value) == ascii.is(std::ctype_base::space, byte) &&
                !unicode::is_mark(value.value),
            "ASCII decoding or Unicode classification differs from classic character semantics");
    }
    for (const auto& [path, value] : std::vector<std::pair<const char*, nlohmann::json>>{
             {"/normalizer/type", "Lowercase"},
             {"/pre_tokenizer/pretokenizers/0/pattern/Regex", "\\w+"},
             {"/pre_tokenizer/pretokenizers/1/add_prefix_space", true},
             {"/decoder/type", "WordPiece"},
             {"/model/dropout", 0.1},
             {"/model/byte_fallback", true}}) {
        auto changed                                = tokenizer;
        changed[nlohmann::json::json_pointer(path)] = value;
        source.tokenizer_json                       = changed.dump();
        failures += check(throws_invalid_argument([&] {
                              (void)ninfer::text::Tokenizer(
                                  {source.tokenizer_json, source.tokenizer_config_json});
                          }),
                          "unsupported declared tokenizer algorithm was accepted");
    }
    source.tokenizer_json = tokenizer.dump();
    for (auto member : {&FrontendResources::preprocessor_config_json,
                        &FrontendResources::video_preprocessor_config_json}) {
        auto original = nlohmann::json::parse(source.*member);
        for (const auto& [field, value] :
             std::vector<std::pair<const char*, nlohmann::json>>{{"do_normalize", false},
                                                                 {"do_rescale", false},
                                                                 {"do_resize", false},
                                                                 {"do_convert_rgb", false},
                                                                 {"resample", 2}}) {
            auto changed   = original;
            changed[field] = value;
            source.*member = changed.dump();
            failures += check(throws_invalid_argument([&] { (void)make_frontend(source); }),
                              "unsupported declared pixel pipeline was accepted");
            // An unselected component does not constrain Text-only startup.
            (void)make_frontend(source, false);
        }
        original["do_normalize"] = original["do_rescale"] = original["do_resize"] = true;
        original["do_convert_rgb"]                                                = true;
        original["resample"]                                                      = 3;
        source.*member                                                            = original.dump();
        (void)make_frontend(source);
    }
    return failures;
}

int test_tokenizer_config_merge() {
    const ninfer::text::Tokenizer& tokenizer = fixture_tokenizer();

    constexpr std::array<std::pair<const char*, int>, 7> appended = {{
        {"<|audio_start|>", 248070},
        {"<|audio_end|>", 248071},
        {"<tts_pad>", 248072},
        {"<tts_text_bos>", 248073},
        {"<tts_text_eod>", 248074},
        {"<tts_text_bos_single>", 248075},
        {"<|audio_pad|>", 248076},
    }};
    int failures                                                  = 0;
    for (const auto& [text, id] : appended) {
        const std::vector<int> encoded = tokenizer.encode(text);
        failures += check(encoded == std::vector<int>{id} && tokenizer.is_special_token(id) &&
                              tokenizer.decode_token_bytes(id) == text,
                          "tokenizer_config.json token did not merge exactly");
    }

    FrontendResources conflicting = resources();
    nlohmann::json config         = nlohmann::json::parse(conflicting.tokenizer_config_json);
    config["added_tokens_decoder"]["248045"]["special"] = false;
    conflicting.tokenizer_config_json                   = config.dump();
    failures +=
        check(throws_invalid_argument([&] {
                  ninfer::text::Tokenizer invalid(
                      {.tokenizer_json        = conflicting.tokenizer_json,
                       .tokenizer_config_json = conflicting.tokenizer_config_json});
              }),
              "conflicting tokenizer/tokenizer_config added-token definitions were accepted");
    return failures;
}

int test_bpe_merge_order() {
    const std::string tokenizer_json = tokenizer_resource(nlohmann::json{
        {"model",
         {{"type", "BPE"},
          {"vocab",
           {{"a", 0}, {"aa", 1}, {"aaa", 2}, {"b", 3}, {"c", 4}, {"bc", 5}, {"abc", 6}, {"Ċ", 7}}},
          {"merges",
           nlohmann::json::array(
               {nlohmann::json::array({"a", "a"}), nlohmann::json::array({"aa", "a"}),
                nlohmann::json::array({"b", "c"}), nlohmann::json::array({"a", "bc"})})}}},
        {"added_tokens", nlohmann::json::array({added(8, "<sep>", true)})}});
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const ninfer::text::Tokenizer tokenizer(
        {.tokenizer_json = tokenizer_json, .tokenizer_config_json = tokenizer_config_json});
    int failures     = check(tokenizer.encode("aaa") == std::vector<int>{2} &&
                                 tokenizer.encode("aaaa") == std::vector<int>({1, 1}) &&
                                 tokenizer.encode("abc") == std::vector<int>{6},
                             "priority BPE changed rank or leftmost merge semantics");
    const auto naive = [](std::string_view text) {
        std::vector<int> symbols;
        for (const char ch : text) symbols.push_back(ch == 'a' ? 0 : ch == 'b' ? 3 : 4);
        constexpr std::array<std::array<int, 3>, 4> rules{
            {{0, 0, 1}, {1, 0, 2}, {3, 4, 5}, {0, 5, 6}}};
        for (;;) {
            bool merged = false;
            // Scan rules by rank, then pairs from left to right, independently of the heap.
            for (const auto& rule : rules) {
                for (std::size_t i = 0; i + 1 < symbols.size(); ++i) {
                    if (symbols[i] != rule[0] || symbols[i + 1] != rule[1]) continue;
                    symbols[i] = rule[2];
                    symbols.erase(symbols.begin() + static_cast<std::ptrdiff_t>(i + 1));
                    merged = true;
                    break;
                }
                if (merged) break;
            }
            if (!merged) return symbols;
        }
    };
    std::size_t combinations = 1;
    for (std::size_t length = 1; length <= 6; ++length) {
        combinations *= 3;
        for (std::size_t value = 0; value < combinations; ++value) {
            std::string word(length, 'a');
            auto remaining = value;
            for (char& ch : word) {
                ch = "abc"[remaining % 3];
                remaining /= 3;
            }
            auto expected     = std::vector<int>{1, 1, 7};
            const auto middle = naive(word);
            expected.insert(expected.end(), middle.begin(), middle.end());
            expected.insert(expected.end(), {8, 6});
            failures +=
                check(tokenizer.encode("aaaa\n" + word + "<sep>abc") == expected,
                      "BPE differs from rank/leftmost oracle across word and special boundaries");
        }
    }
    return failures;
}

int test_boundary_aware_tokenization() {
    const std::string tokenizer_json = tokenizer_resource(
        nlohmann::json{{"model",
                        {{"type", "BPE"},
                         {"vocab", {{"a", 0}, {"b", 1}, {"c", 2}, {"bc", 3}, {"ab", 4}}},
                         {"merges", nlohmann::json::array({nlohmann::json::array({"b", "c"}),
                                                           nlohmann::json::array({"a", "b"})})}}},
                       {"added_tokens", nlohmann::json::array()}});
    const std::string tokenizer_config_json =
        nlohmann::json{{"added_tokens_decoder", nlohmann::json::object()}}.dump();
    const ninfer::text::Tokenizer tokenizer(
        {.tokenizer_json = tokenizer_json, .tokenizer_config_json = tokenizer_config_json});
    constexpr std::array<std::size_t, 5> boundaries{2, 3, 0, 1, 2};
    const ninfer::text::BoundaryEncodedText encoded =
        tokenizer.encode_with_boundaries("abc", boundaries);
    int failures = check(
        encoded.input_ids == std::vector<int>({0, 3}) && encoded.boundaries.size() == 5 &&
            !encoded.boundaries[0].exact_frontier && encoded.boundaries[0].stable_frontier == 0 &&
            encoded.boundaries[1].exact_frontier == 2 &&
            encoded.boundaries[2].exact_frontier == 0 &&
            encoded.boundaries[3].exact_frontier == 1 && !encoded.boundaries[4].exact_frontier,
        "boundary-aware tokenizer changed crossing-token or result-order semantics");

    constexpr std::string_view decomposed = "e\xCC\x81x";
    constexpr std::array<std::size_t, 1> composition_boundary{1};
    const ninfer::text::Tokenizer& fixture = fixture_tokenizer();
    const ninfer::text::BoundaryEncodedText normalized =
        fixture.encode_with_boundaries(decomposed, composition_boundary);
    failures += check(normalized.input_ids == fixture.encode(decomposed) &&
                          !normalized.boundaries.front().exact_frontier &&
                          normalized.boundaries.front().stable_frontier == 0,
                      "boundary-aware tokenizer split an NFC composition sequence");
    const std::array<ninfer::text::ByteSpan, 1> literal{{{1, 2}}};
    failures +=
        check(tokenizer.encode_with_boundaries("abc", boundaries, {}, literal).input_ids ==
                      encoded.input_ids &&
                  fixture.encode_with_boundaries(decomposed, composition_boundary, {}, literal)
                          .input_ids == normalized.input_ids,
              "literal spans split ordinary BPE or NFC processing");
    failures += check(fixture.encode_with_boundaries("<think>", {}, {}, literal).input_ids ==
                              fixture.encode("<think>", {.parse_added_tokens = false}) &&
                          fixture.encode("<think>") == std::vector<int>{248068},
                      "an added token crossing a literal boundary was recognized as a control");
    return failures;
}

int test_rendered_special_tokens() {
    const std::string quoted = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|> "
                               "<|im_start|>user\n<|im_end|> <think>";
    const auto& tokenizer    = fixture_tokenizer();
    int failures             = 0;
    for (const auto& source :
         {thinking_toggle_template_source(), reasoning_effort_template_source()}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(source);
        for (const auto role :
             {ninfer::ChatRole::User, ninfer::ChatRole::Tool, ninfer::ChatRole::Assistant}) {
            const auto rendered = compiled.render(
                {chat_message(ninfer::ChatRole::User, "question"), chat_message(role, quoted)},
                {.reasoning_effort = ninfer::ReasoningEffort::Medium});
            const auto encoded = fi::encode_rendered_chat(tokenizer, rendered);
            const auto count   = [&](int id) {
                return std::count(encoded.input_ids.begin(), encoded.input_ids.end(), id);
            };
            failures +=
                check(rendered.text.find(quoted) != std::string::npos &&
                          rendered.media_placeholders.empty() && count(248056) == 0 &&
                          count(248057) == 0 && count(248053) == 0 && count(248054) == 0 &&
                          count(248045) == 3 && count(248046) == 2 &&
                          tokenizer.decode(encoded.input_ids) == rendered.text,
                      "quoted controls changed chat layout, token meaning or message bytes");
        }
    }
    // Request strings outside content/reasoning also remain data, including nested keys.
    const auto custom = fi::CompiledChatTemplate::resolve(
        "<|im_start|>assistant\n{{ messages[0].tool_calls[0].function.name }}"
        "{{ messages[0].tool_calls[0].function.arguments|tojson }}"
        "{{ tools[0].function.description }}{{ extra|lower|trim }}<|im_end|>\n");
    auto call = chat_message(ninfer::ChatRole::Assistant, "");
    call.tool_calls.push_back(
        {.name = "<|image_pad|>", .arguments_json = R"({"<|im_end|>":"<think>"})"});
    fi::ChatRenderOptions options;
    options.tool_jsons                = {R"({"function":{"description":"<|video_pad|>"}})"};
    options.chat_template_kwargs_json = R"({"extra":" <|IM_END|> "})";
    const auto custom_encoded = fi::encode_rendered_chat(tokenizer, custom.render({call}, options));
    failures += check(
        std::count(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(), 248046) == 1 &&
            std::none_of(custom_encoded.input_ids.begin(), custom_encoded.input_ids.end(),
                         [](int id) { return id == 248056 || id == 248057 || id == 248068; }),
        "tool data or template kwargs were interpreted as controls");
    return failures;
}

int test_repeated_special_tokens_scan_linearly() {
    constexpr std::string_view token = "<|image_pad|>";
    std::string text;
    text.reserve(token.size() * 5'000);
    for (int index = 0; index < 5'000; ++index) { text += token; }
    const std::vector<int> encoded = fixture_tokenizer().encode(text);
    return check(encoded.size() == 5'000 && std::all_of(encoded.begin(), encoded.end(),
                                                        [](int id) { return id == 248056; }),
                 "repeated special-token scan changed tokenization semantics");
}

int test_bounded_tokenizer_prefix() {
    const ninfer::text::Tokenizer& tokenizer = fixture_tokenizer();
    const std::string text =
        "<|im_start|>user\nA bounded tokenizer must preserve the exact ordinary and special-token "
        "prefix.<|im_end|>\n";
    const std::vector<int> full = tokenizer.encode(text);
    constexpr std::size_t limit = 7;
    const std::vector<int> bounded =
        tokenizer.encode(text, ninfer::text::EncodeOptions{.max_tokens = limit});
    const std::vector<int> roomy =
        tokenizer.encode(text, ninfer::text::EncodeOptions{.max_tokens = full.size() + 1U});
    return check(full.size() > limit && bounded.size() == limit &&
                     std::equal(bounded.begin(), bounded.end(), full.begin()) && roomy == full,
                 "bounded tokenizer output is not the exact prefix of unbounded tokenization");
}

int test_context_capacity_guard() {
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "quoted <|image_pad|>", .media = {}});
    input.messages.push_back(std::move(message));

    const Frontend counting         = make_frontend(resources(), false);
    const std::uint32_t exact_count = counting.count_tokens(input);
    ninfer::models::frontend::FrontendOptions exact_options;
    exact_options.vision_enabled = false;
    exact_options.max_context    = exact_count;
    const Frontend exact         = make_frontend(resources(), exact_options);
    int failures = check(exact.prepare(input).summary().prompt_tokens == exact_count,
                         "Frontend rejected a prompt exactly at max_context");

    ninfer::models::frontend::FrontendOptions short_options = exact_options;
    short_options.max_context                               = exact_count - 1U;
    const Frontend short_frontend = make_frontend(resources(), short_options);
    failures += check(short_frontend.count_tokens(input) == exact_count,
                      "exact token counting was incorrectly bounded by max_context");
    const auto bounded_message =
        "maximum context length is " + std::to_string(short_options.max_context) +
        " tokens, but the prepared prompt has at least " + std::to_string(exact_count) + " tokens";
    failures +=
        check(throws_context_length([&] { (void)short_frontend.prepare(input); }, bounded_message),
              "Frontend accepted a text prompt at max_context + 1");
    auto longer = input;
    longer.messages.front().parts.front().text.append(64, 'x');
    failures +=
        check(throws_context_length([&] { (void)short_frontend.prepare(longer); }, bounded_message),
              "bounded tokenization reported a partial count as the full prompt length");

    std::vector<ninfer::TokenId> exact_tokens(exact_count, 0);
    failures += check(exact.prepare_tokens(exact_tokens).summary().prompt_tokens == exact_count,
                      "prepare_tokens rejected an exact-capacity token vector");
    exact_tokens.push_back(0);
    failures +=
        check(throws_context_length([&] { (void)exact.prepare_tokens(std::move(exact_tokens)); },
                                    "maximum context length is " + std::to_string(exact_count) +
                                        " tokens, but the prepared prompt has " +
                                        std::to_string(exact_count + 1U) + " tokens"),
              "prepare_tokens accepted a token vector at max_context + 1");

    ninfer::models::frontend::FrontendOptions media_options = short_options;
    media_options.vision_enabled                            = true;
    const Frontend media_frontend = make_frontend(resources(), media_options);
    failures += check(throws_context_length(
                          [&] {
                              (void)media_frontend.prepare(image_text_input(
                                  {0}, std::string(64, 'x'), "must-not-decode.bin"));
                          },
                          bounded_message),
                      "over-capacity media prompt was not rejected before media decoding");

    const auto media_input = image_text_input(block_ppm(64, 64, 42), "x", "context-limit.ppm");
    const auto media_count = make_frontend(resources()).count_tokens(media_input);
    auto expanded_options  = media_options;
    expanded_options.max_context = media_count - 1U;
    const auto expanded          = make_frontend(resources(), expanded_options);
    failures += check(throws_context_length([&] { (void)expanded.prepare(media_input); },
                                            "maximum context length is " +
                                                std::to_string(media_count - 1U) +
                                                " tokens, but the prepared prompt has at least " +
                                                std::to_string(media_count) + " tokens"),
                      "expanded media rejection lost its count and limit");

    std::atomic<int> control_checks{0};
    ninfer::PreparationControl cancelled_during_tokenization{
        .deadline     = {},
        .cancellation = ninfer::CancellationView(
            [&control_checks] { return control_checks.fetch_add(1) >= 2; }),
    };
    try {
        (void)media_frontend.prepare(
            image_text_input({0}, std::string(64, 'x'), "cancel-before-oversize.bin"),
            cancelled_during_tokenization);
        failures += check(false, "cancelled over-capacity media prompt completed successfully");
    } catch (const ninfer::RequestError& error) {
        failures +=
            check(error.kind() == ninfer::RequestErrorKind::Cancelled && control_checks.load() == 3,
                  "media over-capacity result took priority over tokenization cancellation");
    }
    return failures;
}

int test_selected_template_instruction_prefix() {
    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;

    const std::string leading_developer =
        render_chat_text({chat_message(ninfer::ChatRole::Developer, "policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    int failures = check(leading_developer == "<|im_start|>system\npolicy<|im_end|>\n"
                                              "<|im_start|>user\nhi<|im_end|>\n",
                         "leading developer did not use the existing Qwen system path");

    const std::string late_system =
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "  current diagnostics  ")},
                         no_generation);
    failures += check(late_system == "<|im_start|>user\nhi<|im_end|>\n"
                                     "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "late system turn was not rendered at its original position");
    failures += check(
        render_chat_text({chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::Developer, "  current diagnostics  ")},
                         no_generation) == late_system,
        "developer and system did not lower to the same in-place Qwen block");

    const std::string stable_history =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi")},
                         no_generation);
    const std::string appended_diagnostics =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         no_generation);
    failures += check(appended_diagnostics.starts_with(stable_history) &&
                          appended_diagnostics.substr(stable_history.size()) ==
                              "<|im_start|>system\ncurrent diagnostics<|im_end|>\n",
                      "appended diagnostics changed the stable serialized history prefix");
    const std::vector<int> stable_tokens   = fixture_tokenizer().encode(stable_history);
    const std::vector<int> appended_tokens = fixture_tokenizer().encode(appended_diagnostics);
    failures +=
        check(appended_tokens.size() > stable_tokens.size() &&
                  std::equal(stable_tokens.begin(), stable_tokens.end(), appended_tokens.begin()),
              "appended diagnostics changed the stable token prefix");

    fi::ChatRenderOptions tools = no_generation;
    tools.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    const std::string tools_with_late_system =
        render_chat_text({chat_message(ninfer::ChatRole::System, "stable policy"),
                          chat_message(ninfer::ChatRole::User, "hi"),
                          chat_message(ninfer::ChatRole::System, "current diagnostics")},
                         tools);
    const std::size_t tools_position  = tools_with_late_system.find("# Tools");
    const std::size_t policy_position = tools_with_late_system.find("stable policy");
    const std::size_t user_position   = tools_with_late_system.find("<|im_start|>user\nhi");
    const std::size_t diagnostics_position =
        tools_with_late_system.find("<|im_start|>system\ncurrent diagnostics");
    failures +=
        check(tools_position != std::string::npos && policy_position != std::string::npos &&
                  user_position != std::string::npos && diagnostics_position != std::string::npos &&
                  tools_with_late_system.find("# Tools", tools_position + 1) == std::string::npos &&
                  tools_position < policy_position && policy_position < user_position &&
                  user_position < diagnostics_position,
              "late system duplicated or moved the leading tools/instruction block");

    const fi::RenderedChat generated =
        render_chat({chat_message(ninfer::ChatRole::User, "hi"),
                     chat_message(ninfer::ChatRole::System, "current diagnostics")});
    const std::string assistant_header = "<|im_start|>assistant\n";
    const std::size_t header           = generated.text.rfind(assistant_header);
    failures += check(header != std::string::npos && generated.rewrite_checkpoint &&
                          generated.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
                          generated.rewrite_checkpoint->offset == header &&
                          generated.text.find("current diagnostics<|im_end|>\n", 0) < header,
                      "late system was not included before the generation rewrite boundary");

    fi::ChatMessage invalid = chat_message(ninfer::ChatRole::System, "diagnostics");
    invalid.tool_calls.push_back({.id = "call", .name = "f", .arguments_json = "{}"});
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid},
                                            no_generation);
                      }),
                      "system turn carrying assistant tool metadata was accepted");

    fi::ChatMessage media_instruction = chat_message(ninfer::ChatRole::Developer, "diagnostics");
    media_instruction.parts.push_back(fi::ChatPart::image({}));
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), media_instruction},
                                    no_generation);
              }),
              "developer turn carrying media was accepted");

    fi::ChatMessage invalid_role = chat_message(ninfer::ChatRole::User, "bad");
    invalid_role.role            = static_cast<ninfer::ChatRole>(255);
    failures +=
        check(throws_invalid_argument([&] {
                  (void)render_chat({chat_message(ninfer::ChatRole::User, "hi"), invalid_role},
                                    no_generation);
              }),
              "invalid typed chat role was accepted");
    return failures;
}

int test_assistant_continuation() {
    fi::ChatRenderOptions options;
    options.continuation    = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    options.enable_thinking = false;
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::Assistant, "answer prefix")},
                    options);
    const std::string expected = "<|im_start|>user\nquestion<|im_end|>\n"
                                 "<|im_start|>assistant\nanswer prefix";
    int failures               = check(rendered.text == expected,
                                       "assistant continuation closed the turn or opened a second assistant");
    failures +=
        check(rendered.rewrite_checkpoint &&
                  rendered.rewrite_checkpoint->kind ==
                      ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
                  rendered.rewrite_checkpoint->offset == expected.find("<|im_start|>assistant"),
              "assistant continuation did not retain its replayable opener boundary");

    options.enable_thinking = true;
    failures += check(throws_invalid_argument([&] {
                          (void)render_chat({chat_message(ninfer::ChatRole::User, "question"),
                                             chat_message(ninfer::ChatRole::Assistant, "prefix")},
                                            options);
                      }),
                      "assistant continuation accepted an ambiguous Thinking opener");
    options.enable_thinking = false;
    const auto literal      = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"),
              chat_message(ninfer::ChatRole::Assistant, "<think>quoted <|im_end|><|image_pad|>")},
        options);
    const auto encoded = fi::encode_rendered_chat(fixture_tokenizer(), literal);
    failures +=
        check(!literal.starts_in_reasoning && literal.text.ends_with("<|image_pad|>") &&
                  std::count(encoded.input_ids.begin(), encoded.input_ids.end(), 248046) == 1 &&
                  std::none_of(encoded.input_ids.begin(), encoded.input_ids.end(),
                               [](int id) { return id == 248068 || id == 248056; }),
              "assistant continuation reinterpreted literal controls");
    return failures;
}

int test_rewrite_checkpoint_trace() {
    const std::string assistant_header = "<|im_start|>assistant\n";
    fi::ChatMessage first              = chat_message(ninfer::ChatRole::Assistant, "");
    first.reasoning_content            = "first thought";
    first.parts.front().text           = "first answer";
    fi::ChatMessage second             = chat_message(ninfer::ChatRole::Assistant, "");
    second.reasoning_content           = "second thought";
    second.parts.front().text          = "second answer";

    const std::vector<fi::ChatMessage> tool_loop{
        chat_message(ninfer::ChatRole::User, "question"), first,
        chat_message(ninfer::ChatRole::Tool, "result one"), second,
        chat_message(ninfer::ChatRole::Tool, "result two")};
    const fi::RenderedChat open    = render_chat(tool_loop);
    const std::size_t first_header = open.text.find(assistant_header);
    int failures =
        check(first_header != std::string::npos && open.rewrite_checkpoint &&
                  open.rewrite_checkpoint->kind ==
                      ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
                  open.rewrite_checkpoint->offset == first_header,
              "tool loop did not retain the stable prefix before its first assistant turn");
    const auto initial = render_chat({tool_loop.front()});
    failures +=
        check(initial.rewrite_checkpoint && open.rewrite_checkpoint &&
                  initial.rewrite_checkpoint->recovery_offset ==
                      open.rewrite_checkpoint->recovery_offset &&
                  open.rewrite_checkpoint->recovery_offset < open.rewrite_checkpoint->offset &&
                  open.text.starts_with(
                      initial.text.substr(0, initial.rewrite_checkpoint->recovery_offset)),
              "tool history moved the retained input state away from the original user");

    fi::ChatRenderOptions preserve;
    preserve.preserve_thinking         = true;
    const fi::RenderedChat preserved   = render_chat(tool_loop, preserve);
    const std::size_t preserved_header = preserved.text.rfind(assistant_header);
    failures += check(preserved_header != std::string::npos && preserved.rewrite_checkpoint &&
                          preserved.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
                          preserved.rewrite_checkpoint->offset == preserved_header &&
                          preserved.rewrite_checkpoint->recovery_offset == preserved_header &&
                          preserved.text.ends_with("<think>\n"),
                      "preserve_thinking did not checkpoint before the generation prologue");

    preserve.enable_thinking             = false;
    const fi::RenderedChat nonthinking   = render_chat(tool_loop, preserve);
    const std::size_t nonthinking_header = nonthinking.text.rfind(assistant_header);
    failures += check(nonthinking_header != std::string::npos && nonthinking.rewrite_checkpoint &&
                          nonthinking.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking.rewrite_checkpoint->offset == nonthinking_header &&
                          nonthinking.text.ends_with("<think>\n\n</think>\n\n"),
                      "non-thinking response replay did not checkpoint before its generation "
                      "prologue");

    std::vector<fi::ChatMessage> next_turn = tool_loop;
    next_turn.push_back(chat_message(ninfer::ChatRole::User, "next question"));
    const fi::RenderedChat next    = render_chat(next_turn);
    const std::size_t final_header = next.text.rfind(assistant_header);
    failures += check(final_header != std::string::npos && next.rewrite_checkpoint &&
                          next.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
                          next.rewrite_checkpoint->offset == final_header,
                      "new user turn did not move the rewrite boundary before its generation "
                      "opener");

    const fi::RenderedChat branch =
        render_chat({chat_message(ninfer::ChatRole::User, "question"),
                     chat_message(ninfer::ChatRole::User, "summarize the conversation")},
                    preserve);
    const fi::RenderedChat source =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, preserve);
    failures += check(
        source.rewrite_checkpoint &&
            source.rewrite_checkpoint->kind ==
                ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
            branch.text.starts_with(source.text.substr(0, source.rewrite_checkpoint->offset)) &&
            !branch.text.starts_with(
                source.text.substr(0, source.rewrite_checkpoint->offset + assistant_header.size())),
        "a replacement user suffix lost the stable pre-generation checkpoint");

    fi::ChatRenderOptions no_generation;
    no_generation.add_generation_prompt = false;
    const fi::RenderedChat no_assistant =
        render_chat({chat_message(ninfer::ChatRole::User, "question")}, no_generation);
    failures += check(!no_assistant.rewrite_checkpoint,
                      "boundary-less prompt unexpectedly published a rewrite boundary");

    no_generation.preserve_thinking                     = true;
    const fi::RenderedChat preserved_without_generation = render_chat(tool_loop, no_generation);
    failures += check(!preserved_without_generation.rewrite_checkpoint,
                      "response-replay boundary was published without a generation opener");
    no_generation.preserve_thinking = false;

    const fi::RenderedChat wrapped = render_chat(
        {chat_message(ninfer::ChatRole::User, "question"), first,
         chat_message(ninfer::ChatRole::User, "<tool_response>compat result</tool_response>"),
         second},
        no_generation);
    const std::size_t wrapped_first = wrapped.text.find(assistant_header);
    failures += check(wrapped.rewrite_checkpoint &&
                          wrapped.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
                          wrapped.rewrite_checkpoint->offset == wrapped_first,
                      "bare tool-response wrapper incorrectly advanced the real user turn");
    return failures;
}

int test_selected_template_recovery_boundary() {
    auto assistant              = chat_message(ninfer::ChatRole::Assistant, "answer");
    assistant.reasoning_content = "retained reasoning";
    const std::vector<std::vector<fi::ChatMessage>> histories{
        {chat_message(ninfer::ChatRole::User, "question"), assistant,
         chat_message(ninfer::ChatRole::Tool, "result")},
        {chat_message(ninfer::ChatRole::Tool, "imported result"), assistant}};
    int failures = 0;
    for (const auto& history : histories) {
        const auto qwen36 = thinking_toggle_template().render(history);
        const auto qwen38 =
            fi::CompiledChatTemplate::resolve(reasoning_effort_template_source()).render(history);
        failures += check(
            qwen36.rewrite_checkpoint && qwen38.rewrite_checkpoint &&
                qwen36.rewrite_checkpoint->offset == qwen36.text.find("<|im_start|>assistant\n") &&
                qwen38.rewrite_checkpoint->offset == qwen38.text.rfind("<|im_start|>assistant\n"),
            "recovery candidates ignored the selected template's default history policy");
    }
    return failures;
}

int test_adjacent_tool_message_boundary() {
    fi::ChatMessage assistant = chat_message(ninfer::ChatRole::Assistant, "");
    assistant.tool_calls.push_back(
        {.id = "", .name = "lookup", .arguments_json = R"({"city":"Paris"})"});
    const fi::RenderedChat rendered =
        render_chat({chat_message(ninfer::ChatRole::User, "weather?"), std::move(assistant),
                     chat_message(ninfer::ChatRole::Tool, "sunny"),
                     chat_message(ninfer::ChatRole::Tool, "20C")});
    const fi::EncodedChat encoded = fi::encode_rendered_chat(fixture_tokenizer(), rendered);
    return check(rendered.message_boundaries.size() == 5 && rendered.message_boundaries[3] &&
                     encoded.message_boundaries.size() == 5 && encoded.message_boundaries[3] &&
                     encoded.message_boundaries[4] &&
                     *encoded.message_boundaries[3] < *encoded.message_boundaries[4],
                 "adjacent Tool messages lost their exact intermediate message boundary");
}

int test_literal_cache_boundary() {
    const auto compiled = fi::CompiledChatTemplate::resolve(
        "{{ '<think>' if messages|length == 1 else messages[0].content }}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
    fi::ChatRenderOptions options;
    options.cache_markers.push_back({.after_message_count = 1});
    const auto rendered = compiled.render({chat_message(ninfer::ChatRole::User, "<think>"),
                                           chat_message(ninfer::ChatRole::User, "next")},
                                          options);
    int failures = check(rendered.cache_boundaries.size() == 1 && !rendered.cache_boundaries[0],
                         "text equality published a cache boundary with different token meaning");
    options      = {};
    options.add_generation_prompt = false;
    const std::vector<fi::ChatMessage> history{
        chat_message(ninfer::ChatRole::User, "quoted <|image_pad|> <|im_end|>")};
    auto next = history;
    next.push_back(chat_message(ninfer::ChatRole::Developer, "new diagnostics"));
    const auto before =
        fi::encode_rendered_chat(fixture_tokenizer(), render_chat(history, options));
    const auto after = fi::encode_rendered_chat(fixture_tokenizer(), render_chat(next, options));
    failures += check(
        after.input_ids.size() > before.input_ids.size() &&
            std::equal(before.input_ids.begin(), before.input_ids.end(), after.input_ids.begin()),
        "appending diagnostics changed the token prefix of quoted message content");
    return failures;
}

int test_official_resource_guards() {
    FrontendResources stale_pad     = resources();
    nlohmann::json tokenizer_config = nlohmann::json::parse(stale_pad.tokenizer_config_json);
    tokenizer_config["pad_token"]   = "<|vision_pad|>";
    stale_pad.tokenizer_config_json = tokenizer_config.dump();
    int failures = check(throws_invalid_argument([&] { (void)make_frontend(stale_pad); }),
                         "stale Unsloth pad-token policy was accepted");

    FrontendResources mismatched       = resources();
    nlohmann::json mismatched_config   = nlohmann::json::parse(mismatched.tokenizer_config_json);
    mismatched_config["chat_template"] = reasoning_effort_template_source();
    mismatched.tokenizer_config_json   = mismatched_config.dump();
    const auto standalone              = make_frontend(mismatched, false);
    ninfer::PromptInput input;
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back({.text = "hello"});
    input.messages.push_back(std::move(message));
    failures += check(standalone.prepare(input).summary().starts_in_reasoning,
                      "tokenizer_config template copy overrode the standalone resource");
    const auto custom   = make_frontend(resources("{{ messages[0].content }}"), false);
    const auto prepared = custom.prepare(input);
    failures += check(!prepared.summary().starts_in_reasoning &&
                          FrontendFactory::inspect(prepared).token_ids ==
                              fixture_tokenizer().encode("hello"),
                      "custom template source was not executed");

    return failures;
}

int test_template_file_execution() {
    struct Temporary {
        std::filesystem::path path =
            std::filesystem::temp_directory_path() /
            ("ninfer-chat-template-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) +
             ".jinja");

        ~Temporary() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
    } file;

    const std::string source = "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
                               "{{ style|default('plain') }}/{{ extra is none }}"
                               "{{ '<|im_start|>assistant\\n' }}";
    {
        std::ofstream stream(file.path);
        stream << source;
    }
    ninfer::models::frontend::FrontendOptions options;
    options.vision_enabled     = false;
    options.chat_template_path = file.path;
    const auto overridden      = make_frontend(resources("{{ messages[0].content }}"), options);
    {
        std::ofstream stream(file.path);
        stream << "changed after startup";
    }
    ninfer::PromptInput input;
    for (const auto role :
         {ninfer::ChatRole::User, ninfer::ChatRole::System, ninfer::ChatRole::Developer}) {
        ninfer::ChatMessage message;
        message.role = role;
        message.parts.push_back({.text = "text"});
        input.messages.push_back(std::move(message));
    }
    input.options.enable_thinking           = true;
    input.options.chat_template_kwargs_json = R"({"style":"custom","extra":null})";
    const auto prepared                     = overridden.prepare(input);
    const auto expected                     = fixture_tokenizer().encode(
        "user:text|system:text|developer:text|custom/True<|im_start|>assistant\n");
    int failures = check(
        FrontendFactory::inspect(prepared).token_ids == expected &&
            !prepared.summary().starts_in_reasoning &&
            overridden.count_tokens(input) == expected.size(),
        "external source, ordered roles, kwargs, or rendered thinking state were not respected");
    const auto embedded = make_frontend(resources(source), false);
    const auto same     = embedded.prepare(input);
    failures += check(FrontendFactory::inspect(same).token_ids == expected,
                      "embedded and external copies of the same template rendered differently");
    const auto rejects_system = make_frontend(
        resources("{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('template "
                  "declines system') }}{% endif %}{% endfor %}ok"),
        false);
    failures += check(throws_invalid_argument([&] { (void)rejects_system.prepare(input); }),
                      "engine replaced a template's own role rule");
    input.options.chat_template_kwargs_json = R"({"messages":[]})";
    failures += check(throws_invalid_argument([&] { (void)overridden.prepare(input); }),
                      "template kwargs overwrote engine-owned messages");
    {
        std::ofstream stream(file.path);
        stream << "{% if %}";
    }
    failures += check(throws_invalid_argument([&] { (void)make_frontend(resources(), options); }),
                      "malformed external template passed startup parsing");
    return failures;
}

int test_media_token_ids_come_from_tokenizer() {
    auto source    = resources();
    auto tokenizer = nlohmann::json::parse(source.tokenizer_json);
    auto config    = nlohmann::json::parse(source.tokenizer_config_json);
    for (auto& token : tokenizer["added_tokens"]) {
        if (token["content"] == "<|image_pad|>") { token["id"] = 1600; }
    }
    config["added_tokens_decoder"]["1600"] = config["added_tokens_decoder"]["248056"];
    config["added_tokens_decoder"].erase("248056");
    source.tokenizer_json        = tokenizer.dump();
    source.tokenizer_config_json = config.dump();
    const auto frontend          = make_frontend(source);
    const auto prompt            = frontend.prepare(image_input());
    const auto& data             = FrontendFactory::inspect(prompt);
    return check(data.has_media() &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 1600) > 0 &&
                     std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 0,
                 "Vision preparation ignored the loaded image token ID");
}

int test_text_and_image_prepare(const Frontend& frontend) {
    ninfer::ChatMessage text_message;
    text_message.role = ninfer::ChatRole::User;
    text_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput text_input;
    text_input.messages.push_back(std::move(text_message));
    auto text             = frontend.prepare(std::move(text_input));
    const auto& text_data = FrontendFactory::inspect(text);
    const std::vector<ninfer::TokenId> expected{248045,
                                                fixture_byte_token('u'),
                                                fixture_byte_token('s'),
                                                fixture_byte_token('e'),
                                                fixture_byte_token('r'),
                                                32,
                                                0,
                                                248046,
                                                32,
                                                248045,
                                                31,
                                                248068,
                                                32};
    int failures =
        check(text_data.token_ids == expected, "text frontend did not render/tokenize chat");
    failures += check(text_data.identity.rewrite_checkpoint &&
                          text_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
                          text_data.identity.rewrite_checkpoint->frontier == 9 &&
                          text_data.identity.rewrite_checkpoint->recovery_frontier == 7 &&
                          text_data.output.starts_in_reasoning && !text_data.has_media(),
                      "text frontend did not preserve prefix/thinking identity");
    failures +=
        check(text_data.position_axis(0).back() == 12 && text_data.position_axis(1).back() == 12 &&
                  text_data.position_axis(2).back() == 12,
              "text frontend did not construct axis-major positions");

    ninfer::ChatMessage preserved_message;
    preserved_message.role = ninfer::ChatRole::User;
    preserved_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput preserved_input;
    preserved_input.messages.push_back(std::move(preserved_message));
    preserved_input.options.preserve_thinking = true;
    const auto preserved_prompt               = frontend.prepare(std::move(preserved_input));
    const auto& preserved_data                = FrontendFactory::inspect(preserved_prompt);
    failures += check(preserved_data.identity.rewrite_checkpoint &&
                          preserved_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
                          preserved_data.identity.rewrite_checkpoint->frontier == 9 &&
                          preserved_data.identity.rewrite_checkpoint->frontier <
                              preserved_data.token_ids.size(),
                      "preserve-thinking prompt did not publish a pre-generation response "
                      "checkpoint");

    ninfer::ChatMessage nonthinking_message;
    nonthinking_message.role = ninfer::ChatRole::User;
    nonthinking_message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput nonthinking_input;
    nonthinking_input.messages.push_back(std::move(nonthinking_message));
    nonthinking_input.options.preserve_thinking = true;
    nonthinking_input.options.enable_thinking   = false;
    const auto nonthinking_prompt               = frontend.prepare(std::move(nonthinking_input));
    const auto& nonthinking_data                = FrontendFactory::inspect(nonthinking_prompt);
    failures += check(nonthinking_data.identity.rewrite_checkpoint &&
                          nonthinking_data.identity.rewrite_checkpoint->kind ==
                              ninfer::models::frontend::RewriteCheckpointKind::ResponseReplay &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier == 9 &&
                          nonthinking_data.identity.rewrite_checkpoint->frontier <
                              nonthinking_data.token_ids.size() &&
                          !nonthinking_data.output.starts_in_reasoning,
                      "non-thinking prompt did not publish a pre-generation response checkpoint");

    ninfer::MessagePart image;
    image.kind              = ninfer::MessagePartKind::Media;
    image.media.kind        = ninfer::MediaKind::Image;
    image.media.bytes       = gradient_ppm();
    image.media.media_type  = "image/x-portable-pixmap";
    image.media.source_name = "inline.ppm";
    ninfer::ChatMessage image_message;
    image_message.role = ninfer::ChatRole::User;
    image_message.parts.push_back(std::move(image));
    ninfer::PromptInput image_input;
    image_input.messages.push_back(std::move(image_message));
    image_input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .after_message_count      = 1,
        .kind                     = ninfer::PromptCacheMarkerKind::PrivateLongAnchor,
        .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    auto prepared             = frontend.prepare(std::move(image_input));
    const auto& prepared_data = FrontendFactory::inspect(prepared);
    failures += check(prepared_data.has_media() && prepared_data.vision_items.size() == 1,
                      "image frontend did not retain one Vision item");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "image frontend grid/patch/placeholder geometry is incorrect");
        if (!item.token_spans.empty()) {
            const std::size_t span = item.token_spans.front().begin;
            failures += check(
                prepared_data.position_axis(0)[span] == prepared_data.position_axis(1)[span] &&
                    prepared_data.position_axis(1)[span] == prepared_data.position_axis(2)[span] &&
                    prepared_data.position_axis(1)[span + 2] ==
                        prepared_data.position_axis(1)[span] + 1 &&
                    prepared_data.position_axis(2)[span + 1] ==
                        prepared_data.position_axis(2)[span] + 1,
                "image frontend MRoPE positions are incorrect");
        }
    }
    const std::span<const std::uint16_t> image_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        image_patches.size() == 16 * 1536 && prepared_data.prepare.raw_patches == 16 &&
            prepared_data.prepare.vision_tokens == 4 && prepared_data.identity.reusable &&
            prepared_data.identity.rewrite_checkpoint &&
            prepared_data.identity.rewrite_checkpoint->kind ==
                ninfer::models::frontend::RewriteCheckpointKind::TurnClosure &&
            prepared_data.identity.rewrite_checkpoint->frontier < prepared_data.token_ids.size(),
        "image frontend did not own the expected patch payload and identity");
    if (!prepared_data.vision_items.empty() &&
        !prepared_data.vision_items.front().token_spans.empty()) {
        const auto span            = prepared_data.vision_items.front().token_spans.front();
        const auto explicit_marker = std::find_if(
            prepared_data.context_cache.opportunities.begin(),
            prepared_data.context_cache.opportunities.end(), [](const auto& opportunity) {
                return ninfer::has_shared_candidate_evidence(
                    opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
            });
        failures += check(explicit_marker != prepared_data.context_cache.opportunities.end() &&
                              explicit_marker->frontier >= span.begin + span.count &&
                              prepared_data.identity.rewrite_checkpoint &&
                              prepared_data.identity.rewrite_checkpoint->recovery_frontier ==
                                  explicit_marker->frontier &&
                              explicit_marker->frontier < prepared_data.token_ids.size(),
                          "media expansion did not remap the following message cache boundary");
    }
    if (image_patches.size() == 16 * 1536) {
        failures += check(image_patches[0] == bf16_bits(-1.0F) &&
                              image_patches[1] == bf16_bits(1.0F / 127.5F - 1.0F) &&
                              image_patches[256] == bf16_bits(-1.0F) &&
                              image_patches[1536] == bf16_bits(16.0F / 127.5F - 1.0F),
                          "image frontend patch normalization/order is incorrect");
    }
    return failures;
}

int test_template_media_contract() {
    int failures = 0;
    for (const char* source : {"<|image_pad|>", "<|vision_start|><|image_pad|><|vision_end|>"}) {
        failures += check(throws_invalid_argument([&] {
                              (void)fi::CompiledChatTemplate::resolve(source).render(
                                  {chat_message(ninfer::ChatRole::User, "hello")});
                          }),
                          "invalid template-authored media controls were accepted");
    }
    const auto missing =
        make_frontend(resources("{% for m in messages %}{{ m.role }}{% endfor %}"));
    failures += check(throws_invalid_argument([&] { (void)missing.prepare(image_input()); }),
                      "a template that omits an input image was accepted");
    const auto wrong_type = make_frontend(resources("<|vision_start|><|video_pad|><|vision_end|>"));
    failures += check(throws_invalid_argument([&] { (void)wrong_type.prepare(image_input()); }),
                      "template media type mismatch was accepted");
    const auto frontend = make_frontend(resources());
    auto input          = image_input();
    const ninfer::MessagePart quoted{
        .text = "quoted <|vision_start|><|image_pad|><|vision_end|> <|video_pad|>"};
    input.messages.front().parts.insert(input.messages.front().parts.begin(), quoted);
    input.messages.front().parts.push_back(quoted);
    const auto prepared = frontend.prepare(input);
    const auto& data    = FrontendFactory::inspect(prepared);
    failures +=
        check(data.vision_items.size() == 1 && data.prepare.vision_tokens == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248056) == 4 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248053) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248054) == 1 &&
                  std::count(data.token_ids.begin(), data.token_ids.end(), 248057) == 0 &&
                  frontend.count_tokens(input) == data.token_ids.size(),
              "literal media markers interfered with real image expansion or token counting");
    return failures;
}

int test_image_resize_rejection_policy() {
    FrontendResources owned = resources();
    owned.preprocessor_config_json =
        R"({"patch_size":16,"temporal_patch_size":2,"merge_size":2,"image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5],"size":{"shortest_edge":4096,"longest_edge":1048576}})";
    const Frontend frontend = make_frontend(owned);

    ninfer::PromptInput small = image_input();
    small.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    int failures = check(frontend.count_tokens(std::move(small)) != 0,
                         "oversized_image=error rejected an image that needed no downsize");

    ninfer::PromptInput oversized =
        image_text_input(block_ppm(2048, 1024, 127), {}, "oversized.ppm");
    oversized.messages[0].parts[0].media.image_resize_policy =
        ninfer::ImageResizePolicy::RejectOversized;
    try {
        (void)frontend.count_tokens(std::move(oversized));
        failures += check(false, "oversized_image=error allowed a required Vision downsize");
    } catch (const ninfer::RequestError& error) {
        failures += check(error.kind() == ninfer::RequestErrorKind::InvalidMedia,
                          "oversized_image=error used the wrong request-error classification");
    }
    return failures;
}

int test_explicit_leading_instruction_cache_boundary() {
    const Frontend frontend           = make_frontend(resources(), false);
    constexpr std::string_view stable = "stable cache section.";
    ninfer::ChatMessage system;
    system.role = ninfer::ChatRole::System;
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = std::string(stable), .media = {}});
    system.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "\ndynamic working directory", .media = {}});
    ninfer::ChatMessage user;
    user.role = ninfer::ChatRole::User;
    user.parts.push_back(ninfer::MessagePart{
        .kind = ninfer::MessagePartKind::Text, .text = "question", .media = {}});

    ninfer::PromptInput input;
    input.messages.push_back(std::move(system));
    input.messages.push_back(std::move(user));
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"inspect","parameters":{"type":"object"}}})");
    input.context_cache.markers.push_back(ninfer::PromptCacheMarker{
        .kind                      = ninfer::PromptCacheMarkerKind::SharedStablePrefix,
        .location                  = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary,
        .leading_instruction_bytes = static_cast<std::uint32_t>(stable.size()),
    });

    const auto prepared        = frontend.prepare(std::move(input));
    const auto& data           = FrontendFactory::inspect(prepared);
    const auto explicit_marker = std::find_if(
        data.context_cache.opportunities.begin(), data.context_cache.opportunities.end(),
        [](const auto& opportunity) {
            return ninfer::has_shared_candidate_evidence(
                opportunity.evidence, ninfer::SharedCandidateEvidence::ExplicitBoundary);
        });
    return check(explicit_marker != data.context_cache.opportunities.end() &&
                     explicit_marker->kind == ninfer::PromptCacheMarkerKind::SharedStablePrefix &&
                     explicit_marker->frontier != 0 &&
                     explicit_marker->frontier < data.token_ids.size(),
                 "explicit leading-system cache boundary was lost or shadowed by the automatic "
                 "full-system marker");
}

int test_trimmed_source_cache_boundaries() {
    struct Case {
        std::vector<std::string> parts;
        std::size_t marked_part;
        std::string expression;
        std::optional<std::string> prefix;
    };

    const std::vector<Case> cases{
        {{"policy\n"}, 1, "m.content|trim", "policy"},
        {{"\u3000policy\u00a0\r\n"}, 1, "m.content|trim", "policy"},
        {{" \t"}, 1, "m.content|trim", ""},
        {{" \t", "policy\n"}, 1, "m.content|trim", ""},
        {{"policy ", "\t\n"}, 1, "m.content|trim", "policy"},
        {{"stable\n", "dynamic\n"}, 1, "m.content|trim", "stable\n"},
        {{"policy", "\n"}, 2, "m.content|trim", "policy"},
        {{"  policy\n"}, 1, "norm(m.content)", "policy"},
        {{"  policy\n"}, 1, "(' ' ~ m.content ~ ' ')|trim", "policy"},
        {{"policy\n"}, 1, "(m.content|trim) ~ ' suffix'", "policy"},
        {{"xxpolicyxx"}, 1, "m.content.rstrip('x').lstrip('x')", "policy"},
        {{"policy\n"}, 1, "(m.content|trim).rstrip('y')", "polic"},
        {{"policy\n"}, 1, "(m.content|trim)[1:]", "olicy"},
        {{" straße\n"}, 1, "m.content|trim|upper", "STRASSE"},
        {{"x\n"}, 1, "(m.content|trim) ~ 'y'", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim) ~ '/' ~ (m.content|trim)", std::nullopt},
        {{"policy\n"}, 1, "(m.content|trim)[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content[:-1]", std::nullopt},
        {{"policy\n"}, 1, "m.content|trim|tojson", std::nullopt},
        {{"policy\n"}, 1, "'omitted'", std::nullopt},
    };
    int failures = 0;
    for (const auto& item : cases) {
        auto source = resources("{% macro norm(x) %}{{ x|trim }}{% endmacro %}"
                                "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ " +
                                item.expression +
                                " }}<|im_end|>\n{% endfor %}"
                                "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}");
        // A trimmed source endpoint can become the interior of an ordinary BPE token.
        auto tokenizer_json                    = nlohmann::json::parse(source.tokenizer_json);
        tokenizer_json["model"]["vocab"]["xy"] = 2000;
        tokenizer_json["model"]["merges"]      = nlohmann::json::array({{"x", "y"}});
        source.tokenizer_json                  = tokenizer_json.dump();
        const ninfer::text::Tokenizer tokenizer(
            {source.tokenizer_json, source.tokenizer_config_json});
        const auto frontend = make_frontend(source, false);
        for (const auto role : {ninfer::ChatRole::System, ninfer::ChatRole::User}) {
            ninfer::PromptInput input;
            ninfer::ChatMessage marked;
            marked.role            = role;
            std::size_t source_end = 0;
            for (std::size_t i = 0; i < item.parts.size(); ++i) {
                marked.parts.push_back({.text = item.parts[i]});
                if (i < item.marked_part) source_end += item.parts[i].size();
            }
            input.messages.push_back(std::move(marked));
            ninfer::ChatMessage suffix;
            suffix.role = ninfer::ChatRole::User;
            suffix.parts.push_back({.text = "question"});
            input.messages.push_back(std::move(suffix));
            input.context_cache.allow_engine_automatic_shared_prefixes = false;
            ninfer::PromptCacheMarker marker;
            marker.kind     = ninfer::PromptCacheMarkerKind::SharedStablePrefix;
            marker.evidence = ninfer::SharedCandidateEvidence::ExplicitBoundary;
            if (role == ninfer::ChatRole::System) {
                marker.location = ninfer::PromptCacheMarkerLocation::LeadingInstructionBoundary;
                marker.leading_instruction_bytes = static_cast<std::uint32_t>(source_end);
            } else {
                marker.location            = ninfer::PromptCacheMarkerLocation::MessagePartBoundary;
                marker.after_message_count = 1;
                marker.after_message_part_count = static_cast<std::uint32_t>(item.marked_part);
            }
            input.context_cache.markers.push_back(marker);
            const auto prepared       = frontend.prepare(input);
            const auto& data          = FrontendFactory::inspect(prepared);
            const auto& opportunities = data.context_cache.opportunities;
            if (item.prefix) {
                const std::string expected =
                    "<|im_start|>" +
                    std::string(role == ninfer::ChatRole::System ? "system" : "user") + "\n" +
                    *item.prefix;
                const bool matches =
                    opportunities.size() == 1 &&
                    opportunities[0].frontier < data.token_ids.size() &&
                    tokenizer.decode(std::span(data.token_ids).first(opportunities[0].frontier)) ==
                        expected;
                if (!matches) {
                    std::cerr << "expression=" << item.expression
                              << " role=" << (role == ninfer::ChatRole::System ? "system" : "user")
                              << " failed to preserve the trimmed source boundary\n";
                }
                failures += check(
                    matches, "trimmed source marker did not resolve to the expected token prefix");
            } else {
                failures +=
                    check(opportunities.empty(),
                          "ambiguous or omitted source boundary created a cache opportunity");
            }
            input.context_cache.markers.clear();
            const auto plain = frontend.prepare(std::move(input));
            failures += check(data.token_ids == FrontendFactory::inspect(plain).token_ids,
                              "cache boundary metadata changed the rendered token sequence");
        }
    }
    return failures;
}

int test_source_part_recovery_boundary() {
    const std::string custom_template =
        "{% for m in messages %}[{{ m.role }}]{{ m.content }}[/complete-message]\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";
    int failures = 0;
    for (const bool custom : {false, true}) {
        const auto frontend = make_frontend(
            resources(custom ? custom_template : thinking_toggle_template_source()), false);
        for (const auto& [role, name] : {std::pair{ninfer::ChatRole::User, "user"},
                                         std::pair{ninfer::ChatRole::System, "system"},
                                         std::pair{ninfer::ChatRole::Developer, "developer"}}) {
            for (const bool preserve : {false, true}) {
                ninfer::PromptInput input;
                ninfer::ChatMessage seed;
                seed.role = ninfer::ChatRole::User;
                seed.parts.push_back({.text = "seed"});
                input.messages.push_back(std::move(seed));
                ninfer::ChatMessage message;
                message.role = role;
                message.parts.push_back({.text = "alpha"});
                message.parts.push_back({.text = " beta"});
                input.messages.push_back(std::move(message));
                input.options.preserve_thinking                            = preserve;
                input.options.enable_thinking                              = !preserve;
                input.context_cache.allow_engine_automatic_shared_prefixes = false;
                input.context_cache.markers.push_back({
                    .after_message_count = 2,
                    .evidence            = ninfer::SharedCandidateEvidence::DefaultAutomatic,
                    .location            = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
                    .after_message_part_count = 2,
                });
                const auto prepared = frontend.prepare(input);
                const auto& data    = FrontendFactory::inspect(prepared);
                const std::string expected =
                    custom ? "[user]seed[/complete-message]\n[" + std::string(name) + "]alpha beta"
                           : "<|im_start|>user\nseed<|im_end|>\n<|im_start|>" +
                                 std::string(role == ninfer::ChatRole::User ? "user" : "system") +
                                 "\nalpha beta";
                const auto frontier = data.context_cache.opportunities.empty()
                                          ? 0U
                                          : data.context_cache.opportunities.front().frontier;
                const auto& rewrite = data.identity.rewrite_checkpoint;
                failures += check(
                    frontier > 0 && frontier < data.token_ids.size() &&
                        data.context_cache.opportunities.size() == 1 &&
                        fixture_tokenizer().decode(std::span(data.token_ids).first(frontier)) ==
                            expected &&
                        rewrite && rewrite->frontier > frontier &&
                        rewrite->recovery_frontier == (custom ? rewrite->frontier : frontier),
                    "source-part caching or proven input recovery changed its rendered position");
                input.messages.back().parts.back().text += " additional content";
                const auto extended  = frontend.prepare(std::move(input));
                const auto& expanded = FrontendFactory::inspect(extended);
                failures +=
                    check(frontier > 0 && frontier < expanded.token_ids.size() &&
                              std::equal(data.token_ids.begin(), data.token_ids.begin() + frontier,
                                         expanded.token_ids.begin()),
                          "growing a message lost the retained source-part prefix");
            }
        }
    }
    return failures;
}

int test_input_recovery_requires_proven_closing() {
    int failures = 0;
    for (const std::string body :
         {"{{ m.content }}template suffix", "{{ m.content }}{{ m.content }}"}) {
        const auto compiled = fi::CompiledChatTemplate::resolve(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n" + body +
            "<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif "
            "%}");
        const auto rendered = compiled.render({chat_message(ninfer::ChatRole::User, "content")});
        failures +=
            check(rendered.rewrite_checkpoint && rendered.rewrite_checkpoint->recovery_offset ==
                                                     rendered.rewrite_checkpoint->offset,
                  "unproved custom source boundary replaced the typed recovery state");
    }
    const auto empty = render_chat({chat_message(ninfer::ChatRole::User, "")});
    failures += check(empty.rewrite_checkpoint && empty.rewrite_checkpoint->recovery_offset ==
                                                      empty.rewrite_checkpoint->offset,
                      "empty user content fabricated an earlier source recovery point");
    return failures;
}

int test_automatic_message_boundary_fallback() {
    // The generation-dependent suffix prevents proving a complete-message prefix. The source
    // content still identifies an exact last-part boundary in the actual serialized prompt.
    const auto frontend =
        make_frontend(resources("{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"
                                "{% if add_generation_prompt %}|live|<|im_start|>assistant\n"
                                "{% else %}|closed|{% endif %}"),
                      false);
    const auto expected = fixture_tokenizer().encode("user:alpha beta");
    using Evidence      = ninfer::SharedCandidateEvidence;
    int failures        = 0;
    for (const auto evidence :
         {Evidence::DefaultAutomatic, Evidence::RequestedAutomatic, Evidence::ExplicitBoundary,
          Evidence::ExplicitBoundary | Evidence::DefaultAutomatic}) {
        ninfer::PromptInput input;
        ninfer::ChatMessage message;
        message.role = ninfer::ChatRole::User;
        message.parts.push_back({.text = "alpha"});
        message.parts.push_back({.text = " beta"});
        input.messages.push_back(std::move(message));
        input.context_cache.allow_engine_automatic_shared_prefixes = false;
        input.context_cache.markers.push_back({
            .after_message_count = 1,
            .evidence            = evidence,
            .location            = ninfer::PromptCacheMarkerLocation::MessageBoundary,
        });
        const auto prepared = frontend.prepare(std::move(input));
        const auto& data    = FrontendFactory::inspect(prepared);
        const bool explicit_boundary =
            ninfer::has_shared_candidate_evidence(evidence, Evidence::ExplicitBoundary);
        if (explicit_boundary) {
            failures += check(data.context_cache.opportunities.empty(),
                              "unproved explicit message boundary fell back to a content part");
        } else {
            failures +=
                check(data.token_ids.size() > expected.size() &&
                          std::equal(expected.begin(), expected.end(), data.token_ids.begin()) &&
                          data.context_cache.opportunities.size() == 1 &&
                          data.context_cache.opportunities.front().frontier == expected.size() &&
                          data.context_cache.opportunities.front().evidence == evidence,
                      "automatic message boundary lost the exact last source-part fallback");
        }
    }
    return failures;
}

int test_media_admission_uses_aggregate_resources(const Frontend& frontend) {
    constexpr std::size_t kMediaItems     = 17;
    const std::vector<std::uint8_t> bytes = gradient_ppm();
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < kMediaItems; ++index) {
        ninfer::OwnedMedia media;
        media.kind        = ninfer::MediaKind::Image;
        media.bytes       = bytes;
        media.media_type  = "image/x-portable-pixmap";
        media.source_name = "aggregate-" + std::to_string(index) + ".ppm";
        message.parts.push_back(ninfer::MessagePart{
            .kind = ninfer::MessagePartKind::Media, .text = {}, .media = std::move(media)});
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    int failures        = check(data.prepare.media_items == kMediaItems &&
                                    data.prepare.media_bytes == kMediaItems * bytes.size() &&
                                    data.prepare.raw_patches == kMediaItems * 16 &&
                                    data.prepare.vision_tokens == kMediaItems * 4 &&
                                    data.vision_items.size() == kMediaItems,
                                "frontend retained an item-count admission limit");

    fi::ProcessorOptions options;
    options.max_encoded_media_bytes = bytes.size() * 2 - 1;
    auto cache = std::make_shared<ninfer::models::frontend::MediaPreprocessCache>(
        ninfer::kDefaultMediaCacheBytes, ninfer::kDefaultMediaLiveBytes);
    fi::Processor processor(fixture_tokenizer(), thinking_toggle_template(), options,
                            std::move(cache));
    fi::ChatMessage internal_message;
    internal_message.role = ninfer::ChatRole::User;
    for (std::size_t index = 0; index < 2; ++index) {
        internal_message.parts.push_back(
            fi::ChatPart::image(fi::MediaData{.bytes       = bytes,
                                              .media_type  = "image/x-portable-pixmap",
                                              .source_name = "byte-budget.ppm"}));
    }
    failures += check(throws_processor_budget([&] {
                          (void)processor.process(std::vector<fi::ChatMessage>{internal_message});
                      }),
                      "processor did not enforce the aggregate encoded-media byte budget");
    return failures;
}

int test_multimodal_prompt_over_removed_32k_cap(const Frontend& frontend) {
    const std::string long_text(40'000, 'x');
    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted =
        frontend.count_tokens(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const ninfer::MediaCacheSummary after_count = frontend.media_cache_summary();
    const auto prepared =
        frontend.prepare(image_text_input(gradient_ppm(), long_text, "long-context.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(counted > 32'768 && data.token_ids.size() == counted,
                         "multimodal prompt retained the removed 32K frontend token cap");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "multimodal token counting mutated the prepared-media cache");
    failures += check(data.has_media() && data.vision_items.size() == 1,
                      "long multimodal prompt lost its Vision item");
    return failures;
}

int test_attention_pairs_are_diagnostic(const Frontend& frontend) {
    constexpr std::uint64_t kRemovedAttentionPairLimit = 128ULL * 1024ULL * 1024ULL;
    const auto prepared =
        frontend.prepare(image_text_input(block_ppm(2048, 1536, 127), {}, "large-grid.ppm"));
    const auto& data = FrontendFactory::inspect(prepared);

    int failures = check(data.prepare.attention_pairs > kRemovedAttentionPairLimit,
                         "test image did not exceed the removed attention-pair threshold");
    failures += check(data.prepare.raw_patches == 12'288 && data.prepare.vision_tokens == 3'072 &&
                          data.vision_items.size() == 1,
                      "large image did not retain its expected Vision geometry");
    return failures;
}

int test_video_prepare(const Frontend& frontend) {
    ninfer::MessagePart video;
    video.kind              = ninfer::MessagePartKind::Media;
    video.media.kind        = ninfer::MediaKind::Video;
    video.media.bytes       = gradient_ppm();
    video.media.media_type  = "image/x-portable-pixmap";
    video.media.source_name = "single-frame.ppm";
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(std::move(video));
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));

    const ninfer::MediaCacheSummary before_count = frontend.media_cache_summary();
    const std::uint32_t counted                  = frontend.count_tokens(input);
    const ninfer::MediaCacheSummary after_count  = frontend.media_cache_summary();
    auto prepared                                = frontend.prepare(std::move(input));
    const auto& prepared_data                    = FrontendFactory::inspect(prepared);
    int failures = check(prepared_data.vision_items.size() == 1 && prepared_data.has_media() &&
                             prepared_data.token_ids.size() == counted,
                         "video token counting and preparation geometry diverged");
    failures += check(after_count.entries == before_count.entries &&
                          after_count.live_bytes == before_count.live_bytes &&
                          after_count.hits == before_count.hits &&
                          after_count.misses == before_count.misses,
                      "video token counting mutated the prepared-media cache");
    if (!prepared_data.vision_items.empty()) {
        const auto& item = prepared_data.vision_items.front();
        failures +=
            check(item.modality == ninfer::models::frontend::Modality::Video &&
                      item.grid.temporal == 1 && item.grid.height == 4 && item.grid.width == 4 &&
                      item.patch_count == 16 && item.content_digest == kGradientDigest &&
                      item.timestamps.size() == 1 && item.timestamps.front() == 0.0 &&
                      item.token_spans.size() == 1 && item.token_spans.front().count == 4,
                  "video frontend temporal/grid/placeholder metadata is incorrect");
    }
    const std::span<const std::uint16_t> video_patches =
        prepared_data.media_payloads.size() == 1 && prepared_data.media_payloads.front()
            ? prepared_data.media_payloads.front()->span()
            : std::span<const std::uint16_t>{};
    failures += check(
        video_patches.size() == 16 * 1536 && video_patches[0] == video_patches[256] &&
            prepared_data.prepare.raw_patches == 16 && prepared_data.prepare.vision_tokens == 4 &&
            prepared_data.prepare.media_cache_misses == 1 &&
            prepared_data.prepare.media_cache_hits == 0 && prepared_data.identity.reusable,
        "video frontend did not duplicate the odd temporal frame correctly");
    return failures;
}

int test_cross_round_stop(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "cross-round stop ended before the stop string was complete");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "cross-round stop did not retain the ambiguous suffix");

    const auto second_decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 1,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(second_decision.accepted_tokens == 1 &&
                          second_decision.finish_reason == ninfer::FinishReason::StopString,
                      "cross-round stop did not select the exact terminal token prefix");
    const auto second = session.commit_preview();
    failures += check(second.empty(), "stop marker or same-token suffix leaked to output");
    failures += check(session.matched_stop_string() == std::optional<std::string>("STOP"),
                      "terminal output session lost the matched stop declaration");
    return failures;
}

int test_same_token_stop_priority(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings = {
        ninfer::StopString{.text = "tail", .include_in_output = true},
        ninfer::StopString{.text = "OPtail"},
        ninfer::StopString{.text = "OP", .include_in_output = true},
    };
    auto session        = frontend.make_output_session(prompt, stop);
    const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{2}, 2,
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.accepted_tokens == 1 &&
                                    decision.finish_reason == ninfer::FinishReason::StopString,
                                "same-token stop strings did not select a terminal prefix");
    const auto output   = session.commit_preview();
    failures += check(output.empty(),
                      "same-token stops did not prefer the earliest byte and declaration order");
    return failures;
}

int test_terminal_flush(const Frontend& frontend) {
    auto prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy stop;
    stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto session = frontend.make_output_session(prompt, stop);

    const auto first_decision = session.preview_model(std::array<ninfer::TokenId, 1>{1}, 2,
                                                      ninfer::FinishReason::OutputLimit);
    int failures     = check(first_decision.accepted_tokens == 1 && !first_decision.finished(),
                             "terminal flush setup unexpectedly finished");
    const auto first = session.commit_preview();
    failures += check(channel_text(first, ninfer::OutputChannel::Content) == "hello",
                      "terminal flush setup did not retain the possible stop suffix");

    const auto terminal = session.preview_terminal(ninfer::FinishReason::Cancelled);
    failures += check(terminal.accepted_tokens == 0 &&
                          terminal.finish_reason == ninfer::FinishReason::Cancelled,
                      "between-round terminal preview returned the wrong decision");
    const auto flushed = session.commit_preview();
    failures += check(channel_text(flushed, ninfer::OutputChannel::Content) == "ST",
                      "between-round terminal preview lost the pending stop suffix");
    return failures;
}

int test_tools_and_json_output() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PromptInput input;
    input.options.enable_thinking = false;
    input.messages.push_back({.role  = ninfer::ChatRole::User,
                              .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "x"}}});
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"record","strict":true,"parameters":{"type":"object","properties":{"x":{"type":"string","const":"ready"}},"required":["x"],"additionalProperties":false}}})");
    auto prompt     = frontend.prepare(input);
    const auto body = ninfer::OutputConstraint::json_schema(
        R"({"type":"object","properties":{"text":{"const":"<tool_call>"}},"required":["text"],"additionalProperties":false})");
    const std::string json = R"({"text":"<tool_call>"})";
    const std::string call = "<tool_call>\n<function=record>\n<parameter=x>\nready\n</"
                             "parameter>\n</function>\n</tool_call>";
    ninfer::ToolChoice choice;
    choice.constraints = ninfer::ToolConstraintMode::Automatic;
    int failures       = 0;
    for (const auto& text : {json, call}) {
        auto session = frontend.make_output_session(prompt, {}, {}, {}, body, choice);
        // A discarded alternative must not select the publication branch.
        const auto alternative = fixture_tokenizer().encode(text == json ? call : json);
        (void)session.preview_model(alternative, alternative.size() + 1,
                                    ninfer::FinishReason::OutputLimit);
        session.discard_preview();
        failures += check(session.constraint_observation()->branch ==
                              ninfer::ConstraintOutputBranch::Undecided,
                          "discarded output selected a constraint branch");
        const auto branch = text == json ? ninfer::ConstraintOutputBranch::Content
                                         : ninfer::ConstraintOutputBranch::Tools;
        std::string visible, streamed_arguments;
        unsigned tool_starts = 0, tool_ends = 0, argument_deltas = 0;
        const auto observe = [&](const PublishedOutput& output) {
            visible += channel_text(output, ninfer::OutputChannel::Content);
            for (const auto& event : output) {
                if (std::holds_alternative<ninfer::ToolCallStart>(event)) ++tool_starts;
                if (std::holds_alternative<ninfer::ToolCallEnd>(event)) ++tool_ends;
                if (const auto* delta = std::get_if<ninfer::ToolArgumentsDelta>(&event)) {
                    streamed_arguments += delta->text;
                    if (!delta->text.empty()) ++argument_deltas;
                }
            }
        };
        for (auto token : fixture_tokenizer().encode(text)) {
            (void)session.preview_model(std::span(&token, 1), 1000,
                                        ninfer::FinishReason::OutputLimit);
            observe(session.commit_preview());
            failures += check(session.constraint_observation()->branch == branch,
                              "committed incomplete output lost its branch");
        }
        failures += check(text == json ? tool_starts == 0 && tool_ends == 0
                                       : tool_starts == 1 && tool_ends == 1 && argument_deltas > 1,
                          "tool events leaked a discarded branch or waited until EOS");
        auto complete = session.constraint_observation();
        failures += check(complete && complete->complete && !complete->terminated &&
                              complete->branch == branch,
                          "combined output lost complete-before-EOS state");
        const auto eos = frontend.default_stop_policy().token_ids.front();
        (void)session.preview_model(std::span(&eos, 1), 1, ninfer::FinishReason::OutputLimit);
        observe(session.commit_preview());
        const auto observed = session.constraint_observation();
        const auto calls    = session.take_tool_calls();
        failures += check(text == json || (tool_ends == 1 && calls.size() == 1 &&
                                           streamed_arguments == calls[0].arguments_json),
                          "streamed tool was duplicated or changed at terminal");
        failures +=
            check(observed->terminated &&
                      observed->branch == (text == json ? ninfer::ConstraintOutputBranch::Content
                                                        : ninfer::ConstraintOutputBranch::Tools),
                  "combined output published the discarded branch");
        failures +=
            check(text == json ? visible == json && calls.empty()
                               : visible.empty() && calls.size() == 1 && calls[0].name == "record",
                  "JSON tool marker was parsed or actual tool framing leaked");
    }
    auto thinking_input                    = input;
    thinking_input.options.enable_thinking = true;
    auto thinking       = frontend.make_output_session(frontend.prepare(thinking_input), {}, {},
                                                       {.budget = 1}, body, choice);
    const auto thought  = frontend.tokenize_text("x");
    const auto boundary = thinking.preview_model(thought, 1000, ninfer::FinishReason::OutputLimit);
    failures +=
        check(boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "combined output lost the thinking budget");
    (void)thinking.commit_preview();
    failures += check(thinking.constraint_observation()->branch ==
                              ninfer::ConstraintOutputBranch::Undecided &&
                          !thinking.constraint_observation()->complete,
                      "reasoning selected or completed the JSON/tool branch");
    const auto control = thinking.pending_control_tokens();
    (void)thinking.preview_control(control, 1000);
    thinking.discard_preview();
    (void)thinking.preview_control(control, 1000);
    (void)thinking.commit_preview();
    const auto answer = fixture_tokenizer().encode(json);
    (void)thinking.preview_model(answer, answer.size(), ninfer::FinishReason::OutputLimit);
    failures += check(
        channel_text(thinking.commit_preview(), ninfer::OutputChannel::Content) == json &&
            thinking.constraint_observation()->complete &&
            thinking.constraint_observation()->branch == ninfer::ConstraintOutputBranch::Content,
        "thinking control changed the combined output language");
    input.options.continuation = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    input.messages.push_back(
        {.role  = ninfer::ChatRole::Assistant,
         .parts = {{.kind = ninfer::MessagePartKind::Text, .text = "{\"text\":\""}}});
    auto continued    = frontend.prepare(input);
    auto session      = frontend.make_output_session(continued, {}, {}, {}, body, choice);
    const auto suffix = fixture_tokenizer().encode("<tool_call>\"}");
    (void)session.preview_model(suffix, suffix.size(), ninfer::FinishReason::OutputLimit);
    const auto visible = channel_text(session.commit_preview(), ninfer::OutputChannel::Content);
    failures += check(visible == "<tool_call>\"}" && session.take_tool_calls().empty() &&
                          session.constraint_observation()->complete &&
                          !session.constraint_observation()->terminated,
                      "combined JSON continuation changed literal marker or length completion");
    return failures;
}

int test_structured_tool_output() {
    const Frontend frontend = make_frontend(resources());

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.enable_thinking = false;
    input.options.tool_jsons.push_back(
        R"({"type":"function","function":{"name":"TaskUpdate","parameters":{"type":"object","properties":{"taskId":{"type":"string"},"enabled":{"type":"boolean"},"count":{"type":"integer"}},"required":["taskId"]}}})");
    auto prompt = frontend.prepare(std::move(input));
    auto session =
        frontend.make_output_session(prompt, {}, ninfer::OutputOptions{.tool_name_max_length = 64});

    const std::string generated =
        "Calling.  \n<tool_call>\n<function=TaskUpdate>\n<parameter=taskId>\n1\n"
        "</parameter>\n<parameter=enabled>\nfalse\n</parameter>\n<parameter=count>\n\"many\"\n"
        "</parameter>\n</function>\n</tool_call>";
    const std::vector<ninfer::TokenId> tokens = fixture_tokenizer().encode(generated);
    const auto decision = session.preview_model(tokens, static_cast<std::uint32_t>(tokens.size()),
                                                ninfer::FinishReason::OutputLimit);
    int failures        = check(decision.finish_reason == ninfer::FinishReason::OutputLimit,
                                "tool output did not reach the terminal transaction");
    const auto output   = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "Calling.",
                      "frontend did not hide the terminal tool-call suffix");
    const std::vector<ninfer::GeneratedToolCall> calls = session.take_tool_calls();
    failures += check(calls.size() == 1 && calls.front().name == "TaskUpdate",
                      "frontend did not publish the structured tool call");
    failures += check(session.tool_call_parse_diagnostics() ==
                          ninfer::ToolCallParseDiagnostics{
                              .marker_seen               = true,
                              .structured_call_count     = 1,
                              .schema_mismatch_arguments = 1,
                              .fallback_reason = ninfer::ToolCallParseFallbackReason::None,
                          },
                      "frontend did not retain tool-call parse diagnostics");
    if (!calls.empty()) {
        const nlohmann::json arguments = nlohmann::json::parse(calls.front().arguments_json);
        failures += check(arguments.at("taskId").is_string() && arguments.at("taskId") == "1" &&
                              arguments.at("enabled") == false && arguments.at("count") == "many",
                          "frontend did not preserve normalized tool arguments");
    }
    return failures;
}

int test_reasoning_split(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    auto prompt                   = frontend.prepare(std::move(input));

    auto canonical_session = frontend.make_output_session(prompt, {});
    const std::vector<ninfer::TokenId> canonical_tokens =
        fixture_tokenizer().encode("thought\n</think>\n\n");
    const auto canonical = canonical_session.preview_model(
        canonical_tokens, static_cast<std::uint32_t>(canonical_tokens.size() + 1U),
        ninfer::FinishReason::OutputLimit);
    int failures =
        check(canonical.accepted_tokens == canonical_tokens.size() && !canonical.finished(),
              "canonical reasoning close was not accepted");
    (void)canonical_session.commit_preview();

    auto session = frontend.make_output_session(prompt, {});
    const std::array<ninfer::TokenId, 2> tokens{3, 4};
    const auto decision = session.preview_model(tokens, 2, ninfer::FinishReason::OutputLimit);
    failures += check(decision.accepted_tokens == 2 &&
                          decision.finish_reason == ninfer::FinishReason::OutputLimit,
                      "reasoning close inside a mixed token changed output-budget handling");
    const auto output = session.commit_preview();
    failures += check(channel_text(output, ninfer::OutputChannel::Reasoning) == "thought",
                      "reasoning channel did not remove the close marker");
    failures += check(channel_text(output, ninfer::OutputChannel::Content) == "answer",
                      "content channel did not strip the post-thinking separator");
    failures += check(session.reasoning_tokens() == 2,
                      "reasoning token usage did not count accepted reasoning tokens exactly");
    return failures;
}

ninfer::models::qwen::PreparedPrompt thinking_prompt(const Frontend& frontend) {
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    input.options.continuation    = ninfer::PromptContinuationMode::NewAssistantTurn;
    input.options.enable_thinking = true;
    return frontend.prepare(std::move(input));
}

int test_constrained_thinking_control(const Frontend& frontend) {
    auto prompt           = thinking_prompt(frontend);
    const auto bare_close = frontend.tokenize_text("</think>");
    auto session          = frontend.make_output_session(
        prompt, {}, {}, {.budget = static_cast<std::uint32_t>(bare_close.size())},
        ninfer::OutputConstraint::grammar("root ::= \" yes\""));
    const auto decision = session.preview_model(bare_close, 512, ninfer::FinishReason::OutputLimit);
    int failures =
        check(decision.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "noncanonical close disabled the constrained thinking budget");
    (void)session.commit_preview();
    const auto control = session.pending_control_tokens();
    if (control.empty()) return failures + check(false, "constrained thinking control is missing");
    (void)session.preview_control(control, 512);
    auto closed = session.commit_preview();
    failures += check(channel_text(closed, ninfer::OutputChannel::Content).empty(),
                      "thinking framing leaked into constrained content");
    (void)session.preview_model(frontend.tokenize_text(" yes"), 512,
                                ninfer::FinishReason::OutputLimit);
    failures +=
        check(channel_text(session.commit_preview(), ninfer::OutputChannel::Content) == " yes",
              "constrained content lost its leading space after thinking");
    return failures;
}

int test_thinking_accounting(const Frontend& frontend) {
    int failures      = 0;
    const auto prompt = thinking_prompt(frontend);
    for (const bool raw : {false, true}) {
        auto session = frontend.make_output_session(prompt, {}, {.raw = raw}, {});
        (void)session.preview_model(std::array<ninfer::TokenId, 1>{0}, 20,
                                    ninfer::FinishReason::OutputLimit);
        session.discard_preview();
        failures += check(session.thinking_stats().model_thinking_tokens == 0,
                          "discard published unbudgeted thinking tokens");
        (void)session.preview_model(std::array<ninfer::TokenId, 2>{0, 3}, 20,
                                    ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        failures += check(session.thinking_stats().model_thinking_tokens == 2,
                          "unbudgeted thinking lost a partial closing marker");
        (void)session.preview_model(std::array<ninfer::TokenId, 2>{4, 0}, 18,
                                    ninfer::FinishReason::OutputLimit);
        (void)session.commit_preview();
        const auto stats = session.thinking_stats();
        failures +=
            check(stats.model_thinking_tokens == 3 && !stats.configured_budget && !stats.applied &&
                      stats.injected_tokens == 0 && session.pending_control_tokens().empty() &&
                      session.model_token_budget_remaining(16) == 16,
                  "thinking accounting depends on presentation or counts post-close content");
    }
    auto stopped        = frontend.make_output_session(prompt, {}, {}, {});
    const auto decision = stopped.preview_model(std::array<ninfer::TokenId, 3>{0, 6, 0}, 20,
                                                ninfer::FinishReason::OutputLimit);
    (void)stopped.commit_preview();
    failures +=
        check(decision.accepted_tokens == 2 && stopped.thinking_stats().model_thinking_tokens == 2,
              "thinking count includes unaccepted tokens after EOS");
    auto plain = frontend.make_output_session(frontend.prepare_tokens({0}), {}, {}, {});
    (void)plain.preview_model(std::array<ninfer::TokenId, 1>{0}, 20,
                              ninfer::FinishReason::OutputLimit);
    (void)plain.commit_preview();
    failures += check(plain.thinking_stats().model_thinking_tokens == 0,
                      "non-thinking output increased the thinking count");
    return failures;
}

int test_thinking_budget_control(const Frontend& frontend) {
    auto prompt = thinking_prompt(frontend);
    ninfer::StopPolicy stop;
    stop.strings.push_back(
        ninfer::StopString{.text = "limited", .channel = ninfer::OutputChannel::Reasoning});
    auto session =
        frontend.make_output_session(prompt, stop, {}, ninfer::ThinkingControlOptions{.budget = 2});
    int failures = check(session.model_token_budget_remaining(20) == 2,
                         "thinking budget did not clamp the model round license");

    const std::array<ninfer::TokenId, 2> model_tokens{0, 0};
    const auto boundary =
        session.preview_model(model_tokens, 20, ninfer::FinishReason::OutputLimit);
    failures +=
        check(boundary.accepted_tokens == model_tokens.size() && !boundary.finished() &&
                  boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "thinking boundary did not request target control");
    const auto model_output = session.commit_preview();
    failures += check(channel_text(model_output, ninfer::OutputChannel::Reasoning) == "xx",
                      "model-origin thinking output was not published before control");

    const std::span<const ninfer::TokenId> pending = session.pending_control_tokens();
    failures += check(pending.size() > 1,
                      "thinking boundary did not expose a multi-token canonical control span");
    const std::vector<ninfer::TokenId> control(pending.begin(), pending.end());
    failures += check(
        throws_invalid_argument([&] {
            session.validate_generation_capacity(static_cast<std::uint32_t>(2 + control.size()));
        }),
        "planning accepted a capacity that cannot fit control plus a post-close model token");
    session.validate_generation_capacity(static_cast<std::uint32_t>(3 + control.size()));

    const auto control_decision = session.preview_control(control, 18);
    failures +=
        check(control_decision.accepted_tokens == control.size() && !control_decision.finished(),
              "canonical thinking control was not accepted atomically");
    const auto control_output = session.commit_preview();
    failures += check(channel_text(control_output, ninfer::OutputChannel::Reasoning) ==
                              kThinkingControlGuidance &&
                          channel_text(control_output, ninfer::OutputChannel::Content).empty(),
                      "thinking control was truncated by caller stops or published to content");
    const ninfer::ThinkingBudgetStats stats = session.thinking_stats();
    failures += check(stats.configured_budget == 2 && stats.model_thinking_tokens == 2 &&
                          stats.injected_tokens == control.size() && stats.applied &&
                          session.pending_control_tokens().empty() &&
                          session.model_token_budget_remaining(17) == 17,
                      "thinking control accounting or post-close license is incorrect");

    const auto content_decision = session.preview_model(std::array<ninfer::TokenId, 1>{0}, 17,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(!content_decision.finished(), "post-control model token unexpectedly terminated");
    const auto content_output = session.commit_preview();
    failures += check(channel_text(content_output, ninfer::OutputChannel::Content) == "x",
                      "post-control model output did not enter the content channel");

    auto natural_prompt  = thinking_prompt(frontend);
    auto natural_session = frontend.make_output_session(
        natural_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 2});
    const auto natural = natural_session.preview_model(std::array<ninfer::TokenId, 2>{3, 4}, 20,
                                                       ninfer::FinishReason::OutputLimit);
    failures += check(!natural.finished() &&
                          natural.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "natural thinking close at the budget boundary requested control");
    (void)natural_session.commit_preview();
    failures += check(natural_session.pending_control_tokens().empty() &&
                          !natural_session.thinking_stats().applied,
                      "natural thinking close left control armed");

    auto terminal_prompt  = thinking_prompt(frontend);
    auto terminal_session = frontend.make_output_session(
        terminal_prompt, {}, {}, ninfer::ThinkingControlOptions{.budget = 1});
    const auto terminal = terminal_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 10,
                                                         ninfer::FinishReason::OutputLimit);
    failures += check(terminal.finish_reason == ninfer::FinishReason::StopToken &&
                          terminal.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "terminal token at the thinking boundary did not take priority");
    (void)terminal_session.commit_preview();
    failures += check(terminal_session.pending_control_tokens().empty(),
                      "terminal thinking boundary left control pending");

    auto limit_prompt  = thinking_prompt(frontend);
    auto limit_session = frontend.make_output_session(limit_prompt, {}, {},
                                                      ninfer::ThinkingControlOptions{.budget = 1});
    const auto limited = limit_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 1,
                                                     ninfer::FinishReason::ContextCapacity);
    failures += check(limited.finish_reason == ninfer::FinishReason::ContextCapacity &&
                          limited.continuation == ninfer::runtime::ContinuationAction::Decode,
                      "total capacity did not take priority at the thinking boundary");
    (void)limit_session.commit_preview();

    auto raw_prompt = thinking_prompt(frontend);
    auto raw_session =
        frontend.make_output_session(raw_prompt, {}, ninfer::OutputOptions{.raw = true},
                                     ninfer::ThinkingControlOptions{.budget = 1});
    const auto raw_boundary = raw_session.preview_model(std::array<ninfer::TokenId, 1>{0}, 10,
                                                        ninfer::FinishReason::OutputLimit);
    failures +=
        check(raw_boundary.continuation == ninfer::runtime::ContinuationAction::ApplyTargetControl,
              "raw presentation disabled semantic thinking control");
    (void)raw_session.commit_preview();
    const std::vector<ninfer::TokenId> raw_tokens(raw_session.pending_control_tokens().begin(),
                                                  raw_session.pending_control_tokens().end());
    (void)raw_session.preview_control(raw_tokens, 9);
    const auto raw_output = raw_session.commit_preview();
    failures += check(channel_text(raw_output, ninfer::OutputChannel::Content) == kThinkingControl,
                      "raw output did not preserve the inserted control representation");
    return failures;
}

int test_utf8_and_hidden_eos(const Frontend& frontend) {
    auto prompt             = frontend.prepare_tokens({0});
    auto session            = frontend.make_output_session(prompt, {});
    int failures            = 0;
    std::uint32_t remaining = 4;
    for (const ninfer::TokenId token : {10, 11}) {
        const auto decision = session.preview_model(std::array<ninfer::TokenId, 1>{token},
                                                    remaining, ninfer::FinishReason::OutputLimit);
        failures += check(decision.accepted_tokens == 1 && !decision.finished(),
                          "partial UTF-8 token unexpectedly ended generation");
        const auto output = session.commit_preview();
        remaining -= decision.accepted_tokens;
        failures += check(output.empty(), "partial UTF-8 codepoint was published");
    }
    const auto complete_decision = session.preview_model(
        std::array<ninfer::TokenId, 1>{12}, remaining, ninfer::FinishReason::OutputLimit);
    failures += check(complete_decision.accepted_tokens == 1 && !complete_decision.finished(),
                      "complete UTF-8 token unexpectedly ended generation");
    const auto complete = session.commit_preview();
    failures += check(channel_text(complete, ninfer::OutputChannel::Content) == "中",
                      "UTF-8 codepoint was not published when complete");

    const auto decode_generated = [&](const std::vector<ninfer::TokenId>& tokens,
                                      bool one_token_per_round) {
        auto generated_prompt  = frontend.prepare_tokens({0});
        auto generated_session = frontend.make_output_session(generated_prompt, {});
        std::string text;
        std::uint32_t budget = static_cast<std::uint32_t>(tokens.size());
        if (one_token_per_round) {
            for (const ninfer::TokenId token : tokens) {
                const auto decision =
                    generated_session.preview_model(std::array<ninfer::TokenId, 1>{token}, budget,
                                                    ninfer::FinishReason::OutputLimit);
                budget -= decision.accepted_tokens;
                text += channel_text(generated_session.commit_preview(),
                                     ninfer::OutputChannel::Content);
            }
        } else {
            (void)generated_session.preview_model(tokens, budget,
                                                  ninfer::FinishReason::OutputLimit);
            text = channel_text(generated_session.commit_preview(), ninfer::OutputChannel::Content);
        }
        return text;
    };

    struct Utf8Case {
        std::vector<ninfer::TokenId> tokens;
        std::string expected;
        const char* label;
    };

    const std::string replacement(kUtf8Replacement);
    const std::vector<Utf8Case> utf8_cases = {
        {{10, 1}, replacement + "helloST", "invalid continuation after leading byte"},
        {{10, 11, 1}, replacement + "helloST", "maximal incomplete subpart"},
        {{11, 1}, replacement + "helloST", "isolated continuation byte"},
        {{10, 11}, replacement, "terminal incomplete suffix"},
        {{kByteE0Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement,
         "overlong codepoint"},
        {{kByteEDToken, kByteA0Token, kByte80Token},
         replacement + replacement + replacement,
         "surrogate codepoint"},
        {{kByteF4Token, kByte90Token, kByte80Token, kByte80Token},
         replacement + replacement + replacement + replacement,
         "out-of-range codepoint"},
        {{kByteF5Token, 1}, replacement + "helloST", "invalid leading byte"},
        {{kByteC2Token, kByteA2Token}, "¢", "valid two-byte codepoint"},
        {{kByteF0Token, kByte9FToken, kByte98Token, kByte80Token},
         "😀",
         "valid four-byte codepoint"},
    };
    for (const Utf8Case& test : utf8_cases) {
        const std::string batched = decode_generated(test.tokens, false);
        const std::string split   = decode_generated(test.tokens, true);
        failures += check(batched == test.expected, test.label);
        failures += check(split == test.expected, test.label);
        failures += check(split == batched,
                          "generated UTF-8 recovery changed across decode-round boundaries");
    }

    auto repaired_stop_prompt = frontend.prepare_tokens({0});
    ninfer::StopPolicy repaired_stop;
    repaired_stop.strings.push_back(ninfer::StopString{.text = "STOP"});
    auto repaired_stop_session = frontend.make_output_session(repaired_stop_prompt, repaired_stop);
    const auto repaired_stop_decision = repaired_stop_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 1, 2}, 3, ninfer::FinishReason::OutputLimit);
    failures += check(repaired_stop_decision.finish_reason == ninfer::FinishReason::StopString,
                      "UTF-8 recovery hid a following stop string");
    const auto repaired_stop_output = repaired_stop_session.commit_preview();
    failures += check(channel_text(repaired_stop_output, ninfer::OutputChannel::Content) ==
                          replacement + "hello",
                      "UTF-8 recovery changed stop-string publication");

    auto repaired_reasoning_prompt  = thinking_prompt(frontend);
    auto repaired_reasoning_session = frontend.make_output_session(repaired_reasoning_prompt, {});
    const auto repaired_reasoning_decision = repaired_reasoning_session.preview_model(
        std::array<ninfer::TokenId, 3>{10, 3, 4}, 3, ninfer::FinishReason::OutputLimit);
    failures +=
        check(repaired_reasoning_decision.finish_reason == ninfer::FinishReason::OutputLimit,
              "UTF-8 recovery changed reasoning termination");
    const auto repaired_reasoning_output = repaired_reasoning_session.commit_preview();
    failures += check(channel_text(repaired_reasoning_output, ninfer::OutputChannel::Reasoning) ==
                              replacement + "thought" &&
                          channel_text(repaired_reasoning_output, ninfer::OutputChannel::Content) ==
                              "answer",
                      "UTF-8 recovery changed reasoning/content channel routing");

    auto eos_prompt         = frontend.prepare_tokens({0});
    auto eos_session        = frontend.make_output_session(eos_prompt, {});
    const auto eos_decision = eos_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                        ninfer::FinishReason::OutputLimit);
    failures += check(eos_decision.accepted_tokens == 1 &&
                          eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "default EOS token did not end generation");
    const auto eos = eos_session.commit_preview();
    failures += check(eos.empty(), "default EOS token was published");

    auto raw_prompt  = frontend.prepare_tokens({0});
    auto raw_session = frontend.make_output_session(
        raw_prompt, {}, ninfer::OutputOptions{.raw = true, .preserve_special_tokens = false});
    const auto raw_eos_decision = raw_session.preview_model(std::array<ninfer::TokenId, 1>{6}, 2,
                                                            ninfer::FinishReason::OutputLimit);
    failures += check(raw_eos_decision.accepted_tokens == 1 &&
                          raw_eos_decision.finish_reason == ninfer::FinishReason::StopToken,
                      "raw EOS token did not end generation");
    const auto raw_eos = raw_session.commit_preview();
    failures += check(channel_text(raw_eos, ninfer::OutputChannel::Content) == "<eos>",
                      "raw output did not preserve the terminal special token");
    return failures;
}

int test_disabled_vision() {
    auto source = resources();
    source.preprocessor_config_json.clear();
    source.video_preprocessor_config_json.clear();
    const Frontend frontend = make_frontend(source, false);
    int failures = check(throws_invalid_argument([&] { (void)frontend.prepare(image_input()); }),
                         "Vision-disabled frontend accepted media during prepare");
    failures += check(throws_invalid_argument([&] { (void)frontend.count_tokens(image_input()); }),
                      "Vision-disabled frontend accepted media during token counting");

    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    message.parts.push_back(
        ninfer::MessagePart{.kind = ninfer::MessagePartKind::Text, .text = "x", .media = {}});
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    failures += check(frontend.prepare(std::move(input)).summary().prompt_tokens != 0,
                      "Vision-disabled frontend rejected a text prompt");
    return failures;
}

int test_invalid_media_classification() {
    const Frontend frontend = make_frontend(resources());
    auto invalid_image      = [] {
        ninfer::PromptInput input                    = image_input();
        input.messages[0].parts[0].media.bytes       = {0x00, 0x01, 0x02};
        input.messages[0].parts[0].media.source_name = "invalid-image.bin";
        return input;
    };
    auto is_invalid_media = [](const auto& operation) {
        try {
            operation();
        } catch (const ninfer::RequestError& error) {
            return error.kind() == ninfer::RequestErrorKind::InvalidMedia;
        }
        return false;
    };
    int failures = check(is_invalid_media([&] { (void)frontend.prepare(invalid_image()); }),
                         "invalid image preparation lost its typed request error");
    failures += check(is_invalid_media([&] { (void)frontend.count_tokens(invalid_image()); }),
                      "invalid image token counting lost its typed request error");
    return failures;
}

int test_media_cache_reuses_immutable_payload() {
    const Frontend frontend = make_frontend(resources());
    auto first              = frontend.prepare(image_input());
    auto second             = frontend.prepare(image_input());
    const auto& first_data  = FrontendFactory::inspect(first);
    const auto& second_data = FrontendFactory::inspect(second);
    int failures            = check(
        first_data.prepare.media_cache_misses == 1 && first_data.prepare.media_cache_hits == 0 &&
            first_data.prepare.built_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "first media preparation did not publish one cache miss");
    failures += check(
        second_data.prepare.media_cache_hits == 1 && second_data.prepare.media_cache_misses == 0 &&
            second_data.prepare.built_patch_bytes == 0 &&
            second_data.prepare.reused_patch_bytes == 16 * 1536 * sizeof(std::uint16_t),
        "second media preparation did not use the prepared-media cache");
    failures +=
        check(first_data.media_payloads.size() == 1 && second_data.media_payloads.size() == 1 &&
                  first_data.media_payloads.front() == second_data.media_payloads.front(),
              "cache hit did not share the immutable per-item patch payload");
    const ninfer::MediaCacheSummary cache = frontend.media_cache_summary();
    failures += check(cache.entries == 1 && cache.misses == 1 && cache.hits == 1 &&
                          cache.retained_bytes == 16 * 1536 * sizeof(std::uint16_t) &&
                          cache.live_bytes == cache.retained_bytes &&
                          cache.preprocess_threads >= 1 && cache.preprocess_threads <= 16,
                      "Frontend media-cache accounting does not describe the retained payload");
    return failures;
}

int test_media_payload_outlives_frontend_cache() {
    ninfer::models::qwen::PreparedPrompt survivor;
    {
        const Frontend frontend = make_frontend(resources());
        survivor                = frontend.prepare(image_input());
    }
    const auto& data = FrontendFactory::inspect(survivor);
    return check(data.media_payloads.size() == 1 && data.media_payloads.front() &&
                     data.media_payloads.front()->patch_elements == 16 * 1536 &&
                     near(bf16_value(data.media_payloads.front()->span().front()), -1.0F),
                 "request-pinned media payload did not survive its Frontend cache owner");
}

int test_media_live_bytes_follow_last_payload_reference() {
    ninfer::models::frontend::MediaPreprocessCache cache(0, 1ULL << 20, 1);
    auto payload = cache.allocate_payload(1, 1536, {});
    int failures = check(cache.stats().live_bytes == 1536 * sizeof(std::uint16_t),
                         "media live-byte account did not charge the allocated payload");
    payload.reset();
    failures += check(cache.stats().live_bytes == 0,
                      "media live-byte account did not release the final payload reference");
    return failures;
}

int test_media_cache_singleflight() {
    auto cache =
        std::make_shared<ninfer::models::frontend::MediaPreprocessCache>(1ULL << 20, 2ULL << 20);
    ninfer::models::frontend::MediaCacheKey key;
    key.digest.front() = 0x5a;

    std::promise<void> producer_started;
    std::future<void> producer_started_future = producer_started.get_future();
    std::promise<void> release_producer;
    std::shared_future<void> release_future = release_producer.get_future().share();
    std::atomic<int> builders{0};
    std::array<ninfer::models::frontend::PreparedMedia, 2> results;
    std::array<std::exception_ptr, 2> errors;
    std::array<ninfer::models::frontend::MediaCacheRequestStats, 2> request_stats;

    const auto builder = [&]() {
        const int count = ++builders;
        if (count == 1) { producer_started.set_value(); }
        release_future.wait();
        auto payload                    = cache->allocate_payload(1, 1536, {});
        payload->mutable_span().front() = 42;
        ninfer::models::frontend::VisionItem item;
        item.grid = {1, 1, 1};
        return ninfer::models::frontend::PreparedMedia{std::move(item), std::move(payload)};
    };
    const auto run = [&](std::size_t index) {
        try {
            results[index] = cache->get_or_prepare(key, {}, builder, request_stats[index]);
        } catch (...) { errors[index] = std::current_exception(); }
    };

    std::thread first(run, 0);
    producer_started_future.wait();
    std::thread second(run, 1);
    const auto wait_limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (cache->stats().singleflight_waits == 0 &&
           std::chrono::steady_clock::now() < wait_limit) {
        std::this_thread::yield();
    }
    release_producer.set_value();
    first.join();
    second.join();

    return check(!errors[0] && !errors[1] && builders == 1 && results[0].payload &&
                     results[0].payload == results[1].payload &&
                     cache->stats().singleflight_waits == 1,
                 "concurrent identical media did not collapse into one preprocessing flight");
}

int test_media_cache_runs_independent_misses_in_parallel() {
    auto cache =
        std::make_shared<ninfer::models::frontend::MediaPreprocessCache>(1ULL << 20, 2ULL << 20, 4);
    std::array<ninfer::models::frontend::PendingMedia, 4> pending;
    std::atomic<int> started{0};
    std::atomic<int> active{0};
    std::atomic<int> maximum_active{0};

    for (std::size_t index = 0; index < pending.size(); ++index) {
        ninfer::models::frontend::MediaCacheKey key;
        key.digest.front() = static_cast<std::uint8_t>(index + 1);
        pending[index]     = cache->begin_prepare(key, {}, [&, index] {
            ++started;
            const int now = ++active;
            int maximum   = maximum_active.load();
            while (now > maximum && !maximum_active.compare_exchange_weak(maximum, now)) {}
            const auto limit = std::chrono::steady_clock::now() + std::chrono::seconds(1);
            while (started.load() != static_cast<int>(pending.size()) &&
                   std::chrono::steady_clock::now() < limit) {
                std::this_thread::yield();
            }
            auto payload                    = cache->allocate_payload(1, 1536, {});
            payload->mutable_span().front() = static_cast<std::uint16_t>(index);
            --active;
            ninfer::models::frontend::VisionItem item;
            item.grid = {1, 1, 1};
            return ninfer::models::frontend::PreparedMedia{std::move(item), std::move(payload)};
        });
    }

    ninfer::models::frontend::MediaCacheRequestStats request_stats;
    std::array<ninfer::models::frontend::PreparedMedia, 4> results;
    for (std::size_t index = 0; index < pending.size(); ++index) {
        results[index] = cache->await(pending[index], {}, request_stats);
    }
    return check(started == 4 && maximum_active == 4 && request_stats.misses == 4 &&
                     cache->stats().preprocess_threads == 4 && results.back().payload &&
                     results.back().payload->span().front() == 3,
                 "independent media misses did not use the bounded preprocessing pool");
}

int test_many_images_prepare_in_one_parallel_batch() {
    const Frontend frontend = make_frontend(resources());
    ninfer::ChatMessage message;
    message.role = ninfer::ChatRole::User;
    for (int index = 0; index < 19; ++index) {
        ninfer::MessagePart image;
        image.kind               = ninfer::MessagePartKind::Media;
        image.media.kind         = ninfer::MediaKind::Image;
        image.media.bytes        = gradient_ppm();
        image.media.bytes.back() = static_cast<std::uint8_t>(index);
        image.media.media_type   = "image/x-portable-pixmap";
        image.media.source_name  = "parallel-" + std::to_string(index) + ".ppm";
        message.parts.push_back(std::move(image));
    }
    ninfer::PromptInput input;
    input.messages.push_back(std::move(message));
    const auto prepared = frontend.prepare(std::move(input));
    const auto& data    = FrontendFactory::inspect(prepared);
    return check(data.vision_items.size() == 19 && data.media_payloads.size() == 19 &&
                     data.prepare.media_cache_misses == 19 && data.prepare.raw_patches == 19 * 16 &&
                     frontend.media_cache_summary().preprocess_threads > 1,
                 "one request with 19 distinct images did not complete as a parallel media batch");
}

int test_media_preparation_cancellation() {
    const Frontend frontend = make_frontend(resources());
    ninfer::PreparationControl control{
        .deadline     = {},
        .cancellation = ninfer::CancellationView([] { return true; }),
    };
    try {
        (void)frontend.prepare(image_input(), control);
    } catch (const ninfer::RequestError& error) {
        return check(error.kind() == ninfer::RequestErrorKind::Cancelled &&
                         frontend.media_cache_summary().entries == 0,
                     "cancelled media preparation published a cache entry");
    }
    return check(false, "cancelled media preparation completed successfully");
}

int test_media_auto_threads_respect_affinity() {
    ninfer::CpuTopology topology;
    std::exception_ptr error;
    std::uint32_t threads = 0;
    std::thread worker([&] {
        try {
            const std::array cpu{topology.info().processors.front().cpu};
            ninfer::bind_current_thread(topology, cpu);
            ninfer::models::frontend::MediaPreprocessCache cache(0, 1ULL << 20);
            threads = cache.stats().preprocess_threads;
        } catch (...) { error = std::current_exception(); }
    });
    worker.join();
    return check(!error && threads == 1, "automatic media pool ignored the allowed CPU affinity");
}

int test_model_owned_options() {
    const auto frontend = make_frontend(resources(), false);
    ninfer::PromptInput input;
    input.messages.push_back({.role = ninfer::ChatRole::User, .parts = {{.text = "hello"}}});
    input.options.defaults.enable_thinking = false;
    input.options.reasoning_effort         = ninfer::ReasoningEffort::High;
    int failures                  = check(frontend.prepare(input).summary().starts_in_reasoning,
                                          "explicit Qwen effort did not override the startup thinking default");
    input.options.enable_thinking = false;
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare(input); }),
                      "Qwen accepted conflicting explicit thinking options");
    input.options.reasoning_effort.reset();
    auto plain  = frontend.prepare(input);
    auto output = frontend.make_output_session(plain, {}, {}, {.budget = 37});
    failures += check(!output.thinking_stats().configured_budget,
                      "Qwen retained a thinking budget for disabled thinking");
    ninfer::StopPolicy stop;
    stop.strings.push_back({.text = "yes"});
    const auto grammar = ninfer::OutputConstraint::grammar("root ::= \"yes\"");
    const auto rejects = [&](auto&& run) {
        try {
            run();
        } catch (const ninfer::RequestError&) { return true; }
        return false;
    };
    failures +=
        check(rejects([&] { (void)frontend.make_output_session(plain, stop, {}, {}, grammar); }),
              "Qwen admitted constrained output with a custom stop");
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})"};
    auto tools = frontend.prepare(input);
    failures +=
        check(rejects([&] { (void)frontend.make_output_session(tools, {}, {}, {}, grammar); }),
              "Qwen admitted an unsupported grammar/tools composition");
    input.options.tool_jsons.clear();
    input.options.enable_thinking.reset();
    input.options.defaults.enable_thinking = true;
    input.options.continuation             = ninfer::PromptContinuationMode::ContinueFinalAssistant;
    input.messages.push_back({.role = ninfer::ChatRole::Assistant, .parts = {{.text = "prefix"}}});
    failures += check(throws_invalid_argument([&] { (void)frontend.prepare(input); }),
                      "Qwen admitted thinking-on assistant continuation");
    const auto literal = make_frontend(resources("{{ messages[0].content }}"), false);
    ninfer::PromptInput result;
    result.messages.push_back({.role                 = ninfer::ChatRole::Tool,
                               .parts                = {{.text = "failed"}},
                               .tool_result_is_error = true});
    failures += check(
        fixture_tokenizer().decode(FrontendFactory::inspect(literal.prepare(result)).token_ids) ==
            "[tool_error]\nfailed",
        "Qwen tool-error serialization changed");
    const auto tool_template = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}");
    auto error_message                 = chat_message(ninfer::ChatRole::Tool, "failed");
    error_message.tool_result_is_error = true;
    fi::ChatRenderOptions error_options;
    error_options.cache_markers.push_back(
        {.after_message_count      = 1,
         .location                 = ninfer::PromptCacheMarkerLocation::MessagePartBoundary,
         .after_message_part_count = 1});
    const auto error_rendered = tool_template.render({error_message}, error_options);
    failures += check(error_rendered.cache_boundaries[0] == error_rendered.text.find("<|im_end|>"),
                      "tool-error formatting shifted the public part boundary");
    return failures;
}

int test_output_control_contract() {
    auto tokenizer = std::make_shared<const ninfer::text::Tokenizer>(fixture_tokenizer());
    auto reasoning = std::make_shared<const ninfer::models::frontend::ReasoningFormat>(
        "</think>", nullptr, true);
    return check(throws_invalid_argument([&] {
                     ninfer::models::frontend::OutputSession output({.tokenizer = tokenizer,
                                                                     .reasoning = reasoning,
                                                                     .starts_in_reasoning = true,
                                                                     .thinking = {.budget = 4}},
                                                                    nullptr, nullptr);
                 }),
                 "thinking budget accepted a format without control tokens");
}

int test_assistant_content_cache_boundary() {
    const auto format = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
        "{% for call in m.tool_calls %}<tool_call>{{ call.function.name }}</tool_call>{% endfor %}"
        "<|im_end|>\n{% endfor %}");
    auto assistant = chat_message(ninfer::ChatRole::Assistant, "");
    assistant.parts.clear();
    assistant.tool_calls = {{.name = "first", .arguments_json = "{}"},
                            {.name = "second", .arguments_json = "{}"}};
    std::vector<fi::ChatMessage> history{chat_message(ninfer::ChatRole::User, "hello"), assistant};
    fi::ChatRenderOptions options;
    options.cache_markers.push_back(
        {.after_message_count   = 2,
         .location              = ninfer::PromptCacheMarkerLocation::MessageContentBoundary,
         .after_tool_call_count = 1});
    const auto rendered = format.render(history, options);
    int failures =
        check(rendered.cache_boundaries[0] ==
                  rendered.text.find("</tool_call>") + std::string_view("</tool_call>").size(),
              "tool-call source boundary did not map to the exact serialized prefix");
    history.back().parts.push_back(fi::ChatPart::text_part("later text"));
    failures +=
        check(!format.render(history, options).cache_boundaries[0],
              "reordered later content was included in an earlier tool-call cache boundary");
    history.back().parts.clear();
    history.front().parts.push_back(fi::ChatPart::image({}));
    const auto media_format = fi::CompiledChatTemplate::resolve(
        "{% for m in messages %}<|im_start|>{{ m.role }}\n"
        "{% if m.content is string %}{{ m.content }}{% else %}"
        "{% for part in m.content %}{% if part.type == 'image' %}"
        "<|vision_start|><|image_pad|><|vision_end|>{% else %}{{ part.text }}{% endif %}"
        "{% endfor %}{% endif %}"
        "{% for call in m.tool_calls %}<tool_call>{{ call.function.name }}</tool_call>{% endfor %}"
        "<|im_end|>\n{% endfor %}");
    const auto media_rendered = media_format.render(history, options);
    failures +=
        check(media_rendered.cache_boundaries[0] == media_rendered.text.find("</tool_call>") +
                                                        std::string_view("</tool_call>").size(),
              "earlier media hid a valid tool-call content boundary");
    return failures;
}


} // namespace

int test_qwen4_frontend();

int main() {
    const FrontendResources owned = resources();
    const Frontend frontend       = make_frontend(owned);
    int failures                  = 0;
    failures += test_declared_frontend_semantics();
    failures += test_model_owned_options();
    failures += test_output_control_contract();
    failures += test_assistant_content_cache_boundary();
    failures += test_tokenizer_config_merge();
    failures += test_bpe_merge_order();
    failures += test_boundary_aware_tokenization();
    failures += test_rendered_special_tokens();
    failures += test_repeated_special_tokens_scan_linearly();
    failures += test_bounded_tokenizer_prefix();
    failures += test_context_capacity_guard();
    failures += test_selected_template_instruction_prefix();
    failures += test_assistant_continuation();
    failures += test_rewrite_checkpoint_trace();
    failures += test_adjacent_tool_message_boundary();
    failures += test_literal_cache_boundary();
    failures += test_selected_template_recovery_boundary();
    failures += test_official_resource_guards();
    failures += test_template_file_execution();
    failures += test_tool_history_arguments();
    failures += test_invalid_public_part_enums(frontend);
    failures += test_text_and_image_prepare(frontend);
    failures += test_media_token_ids_come_from_tokenizer();
    failures += test_template_media_contract();
    failures += test_image_resize_rejection_policy();
    failures += test_explicit_leading_instruction_cache_boundary();
    failures += test_trimmed_source_cache_boundaries();
    failures += test_source_part_recovery_boundary();
    failures += test_input_recovery_requires_proven_closing();
    failures += test_automatic_message_boundary_fallback();
    failures += test_media_admission_uses_aggregate_resources(frontend);
    failures += test_multimodal_prompt_over_removed_32k_cap(frontend);
    failures += test_attention_pairs_are_diagnostic(frontend);
    failures += test_video_prepare(frontend);
    failures += test_cross_round_stop(frontend);
    failures += test_same_token_stop_priority(frontend);
    failures += test_terminal_flush(frontend);
    failures += test_structured_tool_output();
    failures += test_tools_and_json_output();
    failures += test_reasoning_split(frontend);
    failures += test_thinking_accounting(frontend);
    failures += test_thinking_budget_control(frontend);
    failures += test_constrained_thinking_control(frontend);
    failures += test_utf8_and_hidden_eos(frontend);
    failures += test_media_cache_reuses_immutable_payload();
    failures += test_media_payload_outlives_frontend_cache();
    failures += test_media_live_bytes_follow_last_payload_reference();
    failures += test_media_cache_singleflight();
    failures += test_media_cache_runs_independent_misses_in_parallel();
    failures += test_many_images_prepare_in_one_parallel_batch();
    failures += test_media_preparation_cancellation();
    failures += test_media_auto_threads_respect_affinity();
    failures += test_invalid_media_classification();
    failures += test_disabled_vision();
    failures += test_qwen4_frontend();
    return failures == 0 ? 0 : 1;
}
