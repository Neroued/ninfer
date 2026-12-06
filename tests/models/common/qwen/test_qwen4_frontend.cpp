#include "models/common/qwen/frontend/frontend.h"

#include "models/common/qwen/frontend/chat_template.h"
#include "models/common/qwen/frontend/processor.h"
#include "models/common/qwen/frontend/resources.h"
#include "models/common/qwen/frontend/test_access.h"
#include "text/unicode.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {

using namespace ninfer;
namespace qwen        = models::qwen;
namespace fi          = qwen::frontend;
using Json            = nlohmann::ordered_json;
using PublishedOutput = models::frontend::PublishedOutput;

const auto kQwen4Template  = NINFER_SOURCE_DIR "/tools/chat_templates/qwen4.jinja";
const auto kLegacyTemplate = NINFER_SOURCE_DIR "/tools/chat_templates/qwen3_6.jinja";

int check(bool condition, std::string_view message) {
    if (condition) return 0;
    std::cerr << message << '\n';
    return 1;
}

template <typename Error = std::invalid_argument, typename Callback>
bool rejects(Callback run, std::string_view message = {}) {
    try {
        run();
    } catch (const Error& error) {
        return std::string_view(error.what()).find(message) != std::string_view::npos;
    }
    return false;
}

template <typename Callback>
bool conflicts(Callback run, RequestErrorKind kind = RequestErrorKind::ConflictingPromptOptions) {
    try {
        run();
    } catch (const RequestError& error) { return error.kind() == kind; }
    return false;
}

std::string read_file(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("failed to open test resource: " + path.string());
    return {std::istreambuf_iterator<char>(stream), {}};
}

std::vector<std::uint8_t> fixture_ppm() {
    const std::string header = "P6\n64 64\n255\n";
    std::vector<std::uint8_t> bytes(header.begin(), header.end());
    bytes.resize(bytes.size() + 64 * 64 * 3, 128);
    return bytes;
}

MessagePart text_part(std::string value) {
    return {.kind = MessagePartKind::Text, .text = std::move(value)};
}

ChatMessage text_message(ChatRole role, std::string value) {
    return {.role = role, .parts = {text_part(std::move(value))}};
}

std::string channel_text(const PublishedOutput& events, OutputChannel channel) {
    std::string result;
    for (const auto& event : events) {
        if (const auto* text = std::get_if<OutputDelta>(&event); text && text->channel == channel)
            result += text->text;
    }
    return result;
}

bool same_sampling(const SamplingPreset& a, const SamplingPreset& b) {
    return a.temperature == b.temperature && a.top_k == b.top_k && a.top_p == b.top_p &&
           a.min_p == b.min_p && a.presence_penalty == b.presence_penalty &&
           a.frequency_penalty == b.frequency_penalty;
}

struct SyntheticTokenizer {
    Json tokenizer;
    Json config;
    std::string generation;
    std::uint32_t rows;
};

SyntheticTokenizer synthetic_tokenizer() {
    Json vocabulary       = Json::object();
    std::int32_t extended = 256;
    for (int c = 0; c < 256; ++c) {
        const bool visible =
            (c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255);
        vocabulary[text::unicode_internal::codepoint_to_utf8(visible ? c : extended++)] = c;
    }
    Json decoder          = Json::object();
    Json added            = Json::array();
    std::uint32_t next_id = 256;
    for (const auto* marker :
         {"<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>",
          "</tool_call>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>"}) {
        Json definition{{"content", marker}, {"special", true}, {"single_word", false},
                        {"lstrip", false},   {"rstrip", false}, {"normalized", false}};
        decoder[std::to_string(next_id)] = definition;
        definition["id"]                 = next_id++;
        added.push_back(std::move(definition));
    }
    auto tokenizer = Json::parse(R"json({
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[
            {"type":"Split","pattern":{},"behavior":"Isolated","invert":false},
            {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        "decoder":{"type":"ByteLevel"}
    })json");
    tokenizer["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] =
        R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";
    tokenizer["model"] = {
        {"type", "BPE"}, {"vocab", std::move(vocabulary)}, {"merges", Json::array()}};
    tokenizer["added_tokens"] = std::move(added);
    Json config{{"tokenizer_class", "Qwen4Tokenizer"},
                {"add_bos_token", false},
                {"add_prefix_space", false},
                {"pad_token", "<|endoftext|>"},
                {"added_tokens_decoder", std::move(decoder)}};
    const auto eos = tokenizer["added_tokens"][2]["id"];
    return {std::move(tokenizer), std::move(config),
            Json{{"eos_token_id", eos},
                 {"do_sample", true},
                 {"temperature", 1.0},
                 {"top_p", 0.95},
                 {"top_k", 20}}
                .dump(),
            next_id};
}

ninfer::PromptInput qwen4_case_input(const nlohmann::ordered_json& test) {
    const auto role = [](std::string_view name) {
        if (name == "user") return ninfer::ChatRole::User;
        if (name == "assistant") return ninfer::ChatRole::Assistant;
        if (name == "tool") return ninfer::ChatRole::Tool;
        if (name == "developer") return ninfer::ChatRole::Developer;
        if (name == "system") return ninfer::ChatRole::System;
        throw std::invalid_argument("invalid role in Qwen4 golden fixture");
    };
    ninfer::PromptInput input;
    if (!test.at("effort").is_null())
        input.options.chat_template_kwargs_json =
            nlohmann::ordered_json{{"reasoning_effort", test.at("effort")}}.dump();
    input.options.preserve_thinking = test.at("preserve").get<bool>();
    if (test.contains("tools"))
        for (const auto& tool : test.at("tools")) input.options.tool_jsons.push_back(tool.dump());
    for (const auto& value : test.at("messages")) {
        ninfer::ChatMessage message{.role              = role(value.at("role").get<std::string>()),
                                    .reasoning_content = value.value("reasoning_content", ""),
                                    .tool_call_id      = value.value("tool_call_id", "")};
        if (value.contains("tool_calls")) {
            for (const auto& call : value.at("tool_calls")) {
                const auto& function = call.at("function");
                message.tool_calls.push_back({.id   = call.at("id").get<std::string>(),
                                              .name = function.at("name").get<std::string>(),
                                              .arguments_json = function.at("arguments").dump()});
            }
        }
        if (value.contains("content")) {
            const auto& content = value.at("content");
            if (content.is_string()) {
                message.parts.push_back(
                    {.kind = ninfer::MessagePartKind::Text, .text = content.get<std::string>()});
            } else {
                for (const auto& part : content) {
                    const auto type = part.at("type").get<std::string>();
                    if (type == "text") {
                        message.parts.push_back({.kind = ninfer::MessagePartKind::Text,
                                                 .text = part.at("text").get<std::string>()});
                    } else {
                        message.parts.push_back(
                            {.kind  = ninfer::MessagePartKind::Media,
                             .media = {.kind       = type == "image" ? ninfer::MediaKind::Image
                                                                     : ninfer::MediaKind::Video,
                                       .bytes      = fixture_ppm(),
                                       .media_type = "image/x-portable-pixmap"}});
                    }
                }
            }
        }
        input.messages.push_back(std::move(message));
    }
    return input;
}

int check_qwen4_golden(std::string_view name, std::span<const ninfer::TokenId> actual,
                       const nlohmann::ordered_json& expected_value) {
    const auto expected = expected_value.get<std::vector<ninfer::TokenId>>();
    const auto [found, wanted] =
        std::mismatch(actual.begin(), actual.end(), expected.begin(), expected.end());
    if (found == actual.end() && wanted == expected.end()) {
        std::cout << "Qwen4 golden PASS " << name << " (" << actual.size() << " IDs)\n";
        return 0;
    }
    std::cerr << "Qwen4 golden FAIL " << name << " at ID " << (wanted - expected.begin())
              << ", expected " << (wanted == expected.end() ? -1 : *wanted) << ", got "
              << (found == actual.end() ? -1 : *found) << " (expected size " << expected.size()
              << ", got " << actual.size() << ")\n";
    return 1;
}

int test_qwen4_golden_ids() {
    const auto* directory = std::getenv("NINFER_QWEN4_TOKENIZER_DIR");
    if (!directory) {
        std::cout << "Qwen4 golden SKIP (NINFER_QWEN4_TOKENIZER_DIR is unset)\n";
        return 0;
    }
    const std::filesystem::path root(directory);
    const auto tokenizer        = read_file(root / "tokenizer-compat/tokenizer.json");
    const auto tokenizer_config = read_file(root / "tokenizer-compat/tokenizer_config.json");
    const auto generation       = read_file(root / "generation_config.json");
    const auto image            = read_file(root / "preprocessor_config.json");
    const auto video            = read_file(root / "video_preprocessor_config.json");
    const auto model            = Json::parse(read_file(root / "config.json"));
    const auto source           = read_file(kQwen4Template);
    qwen::FrontendResources resources{.text = {tokenizer, tokenizer_config, source, generation},
                                      .preprocessor_config_json       = image,
                                      .video_preprocessor_config_json = video};
    qwen::parse_resources(resources, model.at("text_config").at("vocab_size").get<std::uint32_t>(),
                          qwen::MediaGeometry{16, 2, 2});
    const auto frontend =
        qwen::make_frontend(resources, {.vision_enabled = true, .max_context = 4096},
                            qwen::default_sampling_defaults(resources));
    const auto cases =
        Json::parse(read_file(NINFER_SOURCE_DIR "/tests/models/common/qwen/qwen4_goldens.json"));
    int failures = check(resources.protocol == fi::ChatProtocol::Qwen4,
                         "Qwen4 compatibility resources did not select Qwen4");
    for (const auto& test : cases) {
        const auto name = test.at("name").get<std::string>();
        try {
            auto input         = qwen4_case_input(test);
            const auto prompt  = frontend.prepare(input);
            const auto& actual = qwen::FrontendTestAccess::inspect(prompt);
            if (test.contains("expanded_ids")) {
                failures += check_qwen4_golden(name + "_expanded", actual.token_ids,
                                               test.at("expanded_ids"));
                failures += check(frontend.count_tokens(input) == actual.token_ids.size(),
                                  "Qwen4 media count_tokens diverged from prepare");
                // Reconstitute the protocol-level placeholder sequence from the exact expanded
                // check by using the renderer before media processing.
                std::vector<fi::ChatMessage> messages;
                for (const auto& m : input.messages) {
                    fi::ChatMessage message{.role              = m.role,
                                            .reasoning_content = m.reasoning_content,
                                            .tool_call_id      = m.tool_call_id};
                    for (const auto& call : m.tool_calls)
                        message.tool_calls.push_back({call.id, call.name, call.arguments_json});
                    for (const auto& part : m.parts) {
                        if (part.kind == ninfer::MessagePartKind::Text)
                            message.parts.push_back(fi::ChatPart::text_part(part.text));
                        else
                            message.parts.push_back(part.media.kind == ninfer::MediaKind::Image
                                                        ? fi::ChatPart::image({})
                                                        : fi::ChatPart::video({}));
                    }
                    messages.push_back(std::move(message));
                }
                const auto compiled = fi::CompiledChatTemplate::resolve(
                    source, "qwen4.jinja", Json::object(), resources.protocol);
                auto rendered = compiled.render(
                    messages, {.preserve_thinking = true, .tool_jsons = input.options.tool_jsons});
                rendered.media_placeholders.clear();
                const auto encoded = fi::encode_rendered_chat(*resources.text.tokenizer, rendered);
                failures +=
                    check_qwen4_golden(name + "_placeholders", encoded.input_ids, test.at("ids"));
            } else {
                failures += check_qwen4_golden(name, actual.token_ids, test.at("ids"));
            }
            const bool thinking = test.at("effort") != "off";
            const auto sampling = frontend.sampling_for(prompt);
            failures += check(prompt.summary().starts_in_reasoning == thinking &&
                                  sampling.temperature == (thinking ? 1.0F : 0.7F) &&
                                  sampling.top_p == (thinking ? 0.95F : 0.8F) &&
                                  sampling.top_k == 20 && sampling.min_p == 0.0F &&
                                  sampling.presence_penalty == (thinking ? 0.0F : 1.5F),
                              "Qwen4 selected the wrong thinking/sampling mode");
        } catch (const std::exception& error) {
            std::cerr << "Qwen4 golden FAIL " << name << ": " << error.what() << '\n';
            ++failures;
        }
    }
    return failures;
}

int test_protocol_resources(const SyntheticTokenizer& synthetic, const std::string& source,
                            const qwen::FrontendResources& resources) {
    const models::frontend::FrontendOptions text_only{.vision_enabled = false};
    int failures                            = check(resources.protocol == fi::ChatProtocol::Qwen4,
                                                    "native tokenizer class did not select Qwen4");
    const auto legacy_template              = read_file(kLegacyTemplate);
    auto wrong_template                     = resources;
    wrong_template.text.chat_template_jinja = legacy_template;
    failures +=
        check(rejects([&] { (void)qwen::make_frontend(wrong_template, text_only, {}); }, "Qwen4"),
              "Qwen4 accepted an embedded legacy chat template");
    auto override               = text_only;
    override.chat_template_path = kLegacyTemplate;
    failures += check(rejects([&] { (void)qwen::make_frontend(resources, override, {}); }, "Qwen4"),
                      "Qwen4 accepted a legacy template override");

    auto tokenizer                                                      = synthetic.tokenizer;
    auto config                                                         = synthetic.config;
    config["tokenizer_class"]                                           = "TokenizersBackend";
    config["response_template"]["fields"]["reasoning_content"]["close"] = "</think>";
    auto tokenizer_json                                                 = tokenizer.dump();
    auto config_json                                                    = config.dump();
    qwen::FrontendResources compat{
        .text = {tokenizer_json, config_json, source, synthetic.generation}};
    qwen::parse_resources(compat, synthetic.rows, {});
    failures += check(compat.protocol == fi::ChatProtocol::Qwen4,
                      "Qwen4 compatibility marker metadata did not select Qwen4");

    for (auto& token : tokenizer["added_tokens"]) {
        if (token["content"] != "</think>") continue;
        token["special"]                               = false;
        const auto key                                 = std::to_string(token["id"].get<TokenId>());
        config["added_tokens_decoder"][key]["special"] = false;
    }
    auto& decoder = config["added_tokens_decoder"];
    for (auto it = decoder.begin(); it != decoder.end(); ++it) {
        if (it.value()["content"] != "<tool_call>") continue;
        decoder.erase(it);
        break;
    }
    tokenizer_json = tokenizer.dump();
    config_json    = config.dump();
    qwen::FrontendResources legacy{
        .text = {tokenizer_json, config_json, legacy_template, synthetic.generation}};
    qwen::parse_resources(legacy, synthetic.rows, {});
    failures += check(legacy.protocol == fi::ChatProtocol::Legacy,
                      "generic tight reasoning metadata selected Qwen4 for a legacy tokenizer");
    override.chat_template_path = kQwen4Template;
    failures += check(rejects([&] { (void)qwen::make_frontend(legacy, override, {}); }, "Qwen4"),
                      "legacy resources accepted a Qwen4 template override");
    legacy.text.chat_template_jinja = source;
    failures += check(rejects([&] { (void)qwen::make_frontend(legacy, text_only, {}); }, "Qwen4"),
                      "legacy resources accepted an embedded Qwen4 template");

    auto disagree = synthetic.config;
    for (auto& definition : disagree["added_tokens_decoder"])
        if (definition["content"] == "</think>") definition["special"] = false;
    const auto bad_config              = disagree.dump();
    auto invalid                       = resources;
    invalid.text.tokenizer_config_json = bad_config;
    failures += check(rejects([&] { qwen::parse_resources(invalid, synthetic.rows, {}); },
                              "conflicting added-token"),
                      "output visibility hid disagreeing tokenizer metadata");
    const auto bad_prefix              = Json{{"add_bos_token", "false"}}.dump();
    invalid.text.tokenizer_config_json = bad_prefix;
    failures +=
        check(rejects([&] { (void)qwen::make_frontend(invalid, text_only, {}); }, "add_bos_token"),
              "malformed tokenizer prefix metadata did not yield a frontend error");
    tokenizer                                                  = synthetic.tokenizer;
    tokenizer["pre_tokenizer"]["pretokenizers"][0]["behavior"] = 42;
    tokenizer_json                                             = tokenizer.dump();
    invalid                                                    = resources;
    invalid.text.tokenizer_json                                = tokenizer_json;
    failures += check(rejects([&] { qwen::parse_resources(invalid, synthetic.rows, {}); },
                              "invalid tokenizer resource"),
                      "malformed tokenizer JSON escaped as a raw JSON exception");
    return failures;
}

int test_sampling_defaults(const qwen::FrontendResources& resources, const PromptInput& input) {
    const auto defaults = qwen::default_sampling_defaults(resources);
    int failures        = check(
        same_sampling(defaults.thinking, {.temperature = 1.0F, .top_k = 20, .top_p = 0.95F}) &&
            same_sampling(
                defaults.non_thinking,
                {.temperature = 0.7F, .top_k = 20, .top_p = 0.80F, .presence_penalty = 1.5F}),
        "Qwen4 resource presets did not match the recommended settings");
    auto legacy               = resources;
    legacy.protocol           = fi::ChatProtocol::Legacy;
    const auto legacy_presets = qwen::default_sampling_defaults(legacy);
    failures += check(same_sampling(legacy_presets.thinking, defaults.thinking) &&
                          same_sampling(legacy_presets.thinking, legacy_presets.non_thinking),
                      "legacy defaults did not use the generation preset for both modes");

    auto modified = resources;
    modified.text.generation_config_json =
        R"({"do_sample":false,"temperature":1.2,"top_k":0,"top_p":0.6,"min_p":0.1,"presence_penalty":-0.2,"frequency_penalty":0.4})";
    const auto greedy = qwen::default_sampling_defaults(modified);
    failures +=
        check(greedy.thinking.temperature == 0.0F && greedy.non_thinking.temperature == 0.0F &&
                  greedy.thinking.top_k == 0 && greedy.thinking.top_p == 0.6F &&
                  greedy.thinking.min_p == 0.1F && greedy.thinking.presence_penalty == -0.2F &&
                  greedy.thinking.frequency_penalty == 0.4F,
              "do_sample=false or embedded sampler fields were ignored");
    for (const auto* generation :
         {R"({"do_sample":"false"})", R"({"top_k":1.5})", R"({"top_k":21})", R"({"top_k":-1})",
          R"({"top_k":18446744073709551615})", R"({"temperature":1e50})", R"({"min_p":-0.1})",
          R"({"frequency_penalty":null})", R"([])"}) {
        modified.text.generation_config_json = generation;
        failures += check(rejects([&] { (void)qwen::default_sampling_defaults(modified); },
                                  "generation_config.json"),
                          "invalid generation metadata was accepted or lost resource context");
    }

    const ModelSamplingDefaults requested{
        .thinking     = {.temperature = 0.3F, .top_k = 7, .top_p = 0.9F, .frequency_penalty = 0.1F},
        .non_thinking = {
            .temperature = 0.4F, .top_k = 11, .top_p = 0.5F, .presence_penalty = 1.1F}};
    const auto frontend = qwen::make_frontend(resources, {.vision_enabled = false}, requested);
    auto non_thinking   = input;
    non_thinking.options.enable_thinking = false;
    failures += check(
        same_sampling(frontend.sampling_defaults().thinking, requested.thinking) &&
            same_sampling(frontend.sampling_defaults().non_thinking, requested.non_thinking) &&
            same_sampling(frontend.sampling_for(frontend.prepare(input)), requested.thinking) &&
            same_sampling(frontend.sampling_for(frontend.prepare(non_thinking)),
                          requested.non_thinking),
        "make_frontend replaced caller-owned sampling defaults");
    return failures;
}

PromptInput tool_history() {
    PromptInput input;
    input.messages           = {text_message(ChatRole::User, "Look up both."),
                                {.role              = ChatRole::Assistant,
                                 .reasoning_content = "Plan",
                                 .tool_calls = {{"first", "lookup", "{}"}, {"second", "lookup", "{}"}}},
                                {.role         = ChatRole::Tool,
                                 .parts        = {text_part("second "), text_part("result")},
                                 .tool_call_id = "second"},
                                {.role         = ChatRole::Tool,
                                 .parts        = {text_part("first "), text_part("result")},
                                 .tool_call_id = "first"}};
    input.options.tool_jsons = {
        R"({"type":"function","function":{"name":"lookup","parameters":{"type":"object"}}})"};
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    return input;
}

int test_cache_boundaries(const qwen::Frontend& frontend, const text::Tokenizer& tokenizer) {
    const auto inspect = qwen::FrontendTestAccess::inspect;
    PromptInput instruction;
    instruction.messages = {
        {.role = ChatRole::System, .parts = {text_part("alpha "), text_part("beta")}},
        text_message(ChatRole::User, "Question")};
    instruction.context_cache.allow_engine_automatic_shared_prefixes = false;
    instruction.context_cache.markers                                = {
        {.location                  = PromptCacheMarkerLocation::LeadingInstructionBoundary,
                                        .leading_instruction_bytes = 8}};
    const auto system_prompt = frontend.prepare(instruction);
    const auto& system_data  = inspect(system_prompt);
    const auto& lead         = system_data.context_cache.opportunities;
    int failures =
        check(lead.size() == 1 &&
                  tokenizer.decode(std::span(system_data.token_ids).first(lead[0].frontier))
                      .ends_with("<|im_start|>system\nalpha be"),
              "multi-part system cache boundary lost its source byte offset");
    instruction.messages.front().role = ChatRole::Developer;
    const auto developer              = frontend.prepare(instruction);
    failures += check(inspect(developer).context_cache.opportunities == lead,
                      "developer role lowering changed the leading instruction boundary");

    auto tools                  = tool_history();
    tools.context_cache.markers = {
        {.after_message_count      = 3,
         .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
         .after_message_part_count = 1},
        {.after_message_count      = 4,
         .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
         .after_message_part_count = 1},
        {.after_message_count = 3},
        {.after_message_count = 4},
    };
    const auto reordered = frontend.prepare(tools);
    const auto& complete = inspect(reordered).context_cache.opportunities;
    failures += check(complete.size() == 1 && complete.front().input_order == 3,
                      "reordered tool turns exposed a partial caller prefix");
    std::swap(tools.messages[2], tools.messages[3]);
    const auto ordered = frontend.prepare(tools);
    failures += check(inspect(ordered).context_cache.opportunities.size() == 4,
                      "already ordered tool turns lost valid message or part cache boundaries");

    auto media = tool_history();
    for (std::size_t i : {2, 3}) {
        auto bytes              = fixture_ppm();
        bytes.back()            = static_cast<std::uint8_t>(i);
        media.messages[i].parts = {{.kind  = MessagePartKind::Media,
                                    .media = {.kind       = MediaKind::Image,
                                              .bytes      = std::move(bytes),
                                              .media_type = "image/x-portable-pixmap"}}};
    }
    media.context_cache.markers  = {{.after_message_count = 3}, {.after_message_count = 4}};
    const auto same_placeholder  = frontend.prepare(std::move(media));
    const auto& media_boundaries = inspect(same_placeholder).context_cache.opportunities;
    failures += check(media_boundaries.size() == 1 && media_boundaries.front().input_order == 1,
                      "cache probe confused reordered media with identical placeholder IDs");

    auto tool_only = tool_history();
    tool_only.messages.erase(tool_only.messages.begin());
    tool_only.options.preserve_thinking = false;
    const auto history                  = frontend.prepare(tool_only);
    const auto& history_data            = inspect(history);
    const auto checkpoint               = history_data.identity.rewrite_checkpoint;
    const auto serialized               = tokenizer.decode(history_data.token_ids);
    failures += check(
        checkpoint && checkpoint->kind == models::frontend::RewriteCheckpointKind::TurnClosure &&
            tokenizer.decode(std::span(history_data.token_ids).first(checkpoint->frontier)) ==
                serialized.substr(0, serialized.find("<|im_start|>assistant\n")),
        "tool-only history missed the first assistant that the next user turn rewrites");

    PromptInput partial;
    partial.messages = {text_message(ChatRole::User, "Question"),
                        {.role = ChatRole::Assistant, .parts = {text_part("a "), text_part("b")}}};
    partial.context_cache.allow_engine_automatic_shared_prefixes = false;
    partial.context_cache.markers                                = {{.after_message_count = 2,
                                                                     .location = PromptCacheMarkerLocation::MessageContentBoundary,
                                                                     .after_message_part_count = 1}};
    const auto divided_segment                                   = frontend.prepare(partial);
    failures += check(inspect(divided_segment).context_cache.opportunities.empty(),
                      "truncated cache probe matched inside a Qwen4 tokenization segment");
    partial.messages.back().parts.front().text = "a";
    const auto segment_end                     = frontend.prepare(partial);
    failures += check(inspect(segment_end).context_cache.opportunities.size() == 1,
                      "cache probe rejected the exact end of a Qwen4 segment");

    fi::RenderedChat beyond{.text = "ab", .segment_boundaries = {1}, .cache_boundaries = {3}};
    failures +=
        check(rejects<std::out_of_range>([&] { (void)fi::encode_rendered_chat(tokenizer, beyond); },
                                         "byte boundary"),
              "segmented tokenization silently dropped an out-of-range boundary");
    return failures;
}

int test_chat_options(const qwen::Frontend& frontend, const text::Tokenizer& tokenizer,
                      const PromptInput& text_input) {
    const auto inspect = qwen::FrontendTestAccess::inspect;
    int failures       = 0;
    for (const auto [alias, native] :
         {std::pair{ReasoningEffort::None, "off"}, std::pair{ReasoningEffort::Minimal, "low"},
          std::pair{ReasoningEffort::Medium, "high"}, std::pair{ReasoningEffort::Max, "xhigh"}}) {
        auto public_input                              = text_input;
        auto native_input                              = text_input;
        public_input.options.reasoning_effort          = alias;
        native_input.options.chat_template_kwargs_json = Json{{"reasoning_effort", native}}.dump();
        failures += check(inspect(frontend.prepare(public_input)).token_ids ==
                              inspect(frontend.prepare(native_input)).token_ids,
                          "public reasoning effort did not map to the expected Qwen4 level");
    }
    auto conflict                              = text_input;
    conflict.options.reasoning_effort          = ReasoningEffort::High;
    conflict.options.chat_template_kwargs_json = R"({"reasoning_effort":"medium"})";
    failures += check(conflicts([&] { (void)frontend.prepare(conflict); }),
                      "alias folding erased a raw reasoning-effort conflict");
    conflict.options.reasoning_effort.reset();
    conflict.options.enable_thinking           = true;
    conflict.options.chat_template_kwargs_json = R"({"reasoning_effort":"off"})";
    failures += check(conflicts([&] { (void)frontend.prepare(conflict); }),
                      "enable_thinking=true was compatible with reasoning_effort=off");
    for (const auto* variable : {"ninfer_control_segment", "ninfer_data_segment"}) {
        auto input                              = text_input;
        input.options.chat_template_kwargs_json = Json{{variable, nullptr}}.dump();
        failures += check(rejects([&] { (void)frontend.prepare(input); }, variable),
                          "a request overrode a reserved Qwen4 segment marker");
    }

    auto prefilling                 = text_input;
    prefilling.options.continuation = PromptContinuationMode::ContinueFinalAssistant;
    prefilling.messages.push_back(
        {.role = ChatRole::Assistant, .parts = {text_part(" pre"), text_part("fill <think>  ")}});
    const auto continued = frontend.prepare(prefilling);
    const auto& data     = inspect(continued);
    failures +=
        check(data.output.continuation_content == " prefill <think>  " &&
                  !continued.summary().starts_in_reasoning &&
                  tokenizer.decode(data.token_ids)
                      .ends_with("<|im_start|>assistant\n<think></think> prefill <think>  "),
              "Qwen4 continuation changed or closed the final assistant prefill");
    prefilling.options.enable_thinking = true;
    failures += check(conflicts([&] { (void)frontend.prepare(prefilling); },
                                RequestErrorKind::UnsupportedPromptContinuation),
                      "Qwen4 continuation accepted explicitly enabled thinking");

    auto malformed = tool_history();
    auto& args     = malformed.messages[1].tool_calls.front().arguments_json;
    args           = "{invalid}";
    failures += check(
        rejects([&] { (void)frontend.prepare(malformed); },
                "messages[1].tool_calls[0] ('lookup'): arguments contain invalid JSON at byte"),
        "tool-history parse errors lost the call location or JSON diagnostics");
    args = "null";
    failures +=
        check(rejects([&] { (void)frontend.prepare(malformed); }, "object or an array of objects"),
              "Qwen4 accepted a JSON null tool-argument string");
    return failures;
}

int test_streaming(const qwen::Frontend& frontend, const text::Tokenizer& tokenizer,
                   const PromptInput& text_input) {
    int failures         = 0;
    const auto prompt    = frontend.prepare(text_input);
    const auto eos       = frontend.default_stop_policy().token_ids.front();
    const auto feed_text = [&](auto& session, std::string_view bytes) {
        PublishedOutput output;
        std::vector<std::uint32_t> mask((tokenizer.vocab_size() + 31) / 32);
        for (auto id : frontend.tokenize_text(bytes)) {
            if (session.constrained())
                failures += check(session.grammar_masks({}, mask) == 0 &&
                                      (mask[id / 32] & (1u << (id % 32))),
                                  "Qwen4 grammar masked a protocol token");
            (void)session.preview_model(std::span(&id, 1), 512, FinishReason::OutputLimit);
            auto events = session.commit_preview();
            output.insert(output.end(), events.begin(), events.end());
        }
        return output;
    };
    auto empty       = frontend.make_output_session(prompt, {}, {});
    const auto tight = feed_text(empty, "</think> leading");
    failures += check(channel_text(tight, OutputChannel::Reasoning).empty() &&
                          channel_text(tight, OutputChannel::Content) == " leading",
                      "Qwen4 empty think block lost leading content bytes");

    auto budget = frontend.make_output_session(prompt, {}, {}, {.budget = 1});
    (void)feed_text(budget, "x");
    const auto pending = budget.pending_control_tokens();
    const std::vector<TokenId> control(pending.begin(), pending.end());
    const std::string guidance =
        "\n\nConsidering the limited time by the user, I have to give the solution based on the "
        "thinking directly now.";
    const auto close_ids = tokenizer.encode("</think>");
    failures +=
        check(close_ids.size() == 1 && !control.empty() && control.back() == close_ids.front() &&
                  tokenizer.decode(control) == guidance + "</think>",
              "Qwen4 scheduled the wrong forced-close token sequence");
    (void)budget.preview_control(control, 512);
    failures +=
        check(channel_text(budget.commit_preview(), OutputChannel::Reasoning) == guidance &&
                  budget.thinking_stats().applied &&
                  channel_text(feed_text(budget, "answer"), OutputChannel::Content) == "answer",
              "Qwen4 forced close did not finish the reasoning channel");

    const auto tool_prompt = frontend.prepare(tool_history());
    const std::string call = "<tool_call>\n<function=lookup>\n</function>\n</tool_call>";
    for (bool constrained : {false, true}) {
        ToolChoice choice;
        choice.constraints =
            constrained ? ToolConstraintMode::Basic : ToolConstraintMode::Automatic;
        for (const std::string content : {"", "content"}) {
            auto session      = frontend.make_output_session(tool_prompt, {}, {}, {}, {}, choice);
            const auto output = feed_text(session, "</think>" + content + call + call);
            (void)session.preview_model(std::span(&eos, 1), 1, FinishReason::OutputLimit);
            (void)session.commit_preview();
            const auto calls = session.take_tool_calls();
            failures += check(session.constrained() == constrained && !session.output_error() &&
                                  calls.size() == 2 && calls[0].name == "lookup" &&
                                  calls[1].name == "lookup" &&
                                  channel_text(output, OutputChannel::Content) == content,
                              "Qwen4 OutputSession failed tight adjacent tool calls");
        }
    }
    return failures;
}

int test_synthetic_qwen4() {
    const auto synthetic = synthetic_tokenizer();
    const auto tokenizer = synthetic.tokenizer.dump();
    const auto config    = synthetic.config.dump();
    const auto source    = read_file(kQwen4Template);
    qwen::FrontendResources resources{.text = {tokenizer, config, source, synthetic.generation}};
    qwen::parse_resources(resources, synthetic.rows, {});
    resources.processor = fi::ProcessorOptions{};
    const auto frontend = qwen::make_frontend(resources, {.vision_enabled = true},
                                              qwen::default_sampling_defaults(resources));
    PromptInput input;
    input.messages.push_back(text_message(ChatRole::User, "Question"));
    int failures = test_protocol_resources(synthetic, source, resources);
    failures += test_sampling_defaults(resources, input);
    failures += test_cache_boundaries(frontend, *resources.text.tokenizer);
    failures += test_chat_options(frontend, *resources.text.tokenizer, input);
    failures += test_streaming(frontend, *resources.text.tokenizer, input);
    if (!failures) std::cout << "Qwen4 synthetic PASS\n";
    return failures;
}

} // namespace

int test_qwen4_frontend() {
    const int synthetic = test_synthetic_qwen4();
    return synthetic + test_qwen4_golden_ids();
}
