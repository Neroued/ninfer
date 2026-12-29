#include "ninfer/text/tokenizer.h"

#include "text_unicode.h"

#include "ninfer/json/json.h"
#include "json_tree.h"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ninfer::text {
namespace {

using json::Val;
namespace uni = ninfer::text::unicode_internal;

constexpr std::int64_t kMaxTokenId = 1'000'000;

constexpr std::string_view kQwenSplitPattern =
    R"qwen((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen";

constexpr std::string_view kLetterDigit1Pattern =
    R"qwen2((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)qwen2";

constexpr std::string_view kLetterDigit3Pattern =
    R"glm((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)glm";

constexpr std::string_view kO200kSplitPattern =
    R"o200k([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)o200k";

BpePipeline parse_pipeline(Val root, Val model) {
    const auto require = [](bool valid, const char* field) {
        if (!valid) {
            throw std::invalid_argument(std::string("tokenizer.json ") + field +
                                        " is not supported by the tokenizer");
        }
    };
    const auto type = [](Val value, const char* name) {
        return value.is_object() && value.contains("type") &&
               value.find("type").try_string() == name;
    };
    const auto is_false_or_missing = [](Val object, std::string_view key, bool fallback) {
        const auto value = object.find(key);
        return value ? value.try_bool() == false : !fallback;
    };
    BpePipeline pipeline;
    if (root.contains("normalizer") && !root.at("normalizer").is_null()) {
        const auto normalizer  = root.at("normalizer");
        const auto stages      = normalizer.find("normalizers");
        pipeline.normalize_nfc = type(normalizer, "NFC");
        require(pipeline.normalize_nfc ||
                    (type(normalizer, "Sequence") && stages.is_array() && stages.empty()),
                "normalizer");
    }
    require(root.contains("pre_tokenizer"), "pre_tokenizer");
    {
        const auto& pre = root.at("pre_tokenizer");
        require(type(pre, "Sequence") && pre.contains("pretokenizers") &&
                    pre.at("pretokenizers").is_array() && pre.at("pretokenizers").size() >= 2,
                "pre_tokenizer");
        const auto& stages = pre.at("pretokenizers");
        const auto& bytes  = stages.at(stages.size() - 1);
        require(type(bytes, "ByteLevel") && is_false_or_missing(bytes, "add_prefix_space", true) &&
                    is_false_or_missing(bytes, "use_regex", true),
                "pre_tokenizer.ByteLevel");
        if (stages.size() == 2) {
            const auto& split = stages.at(0);
            require(type(split, "Split") && split.contains("pattern") &&
                        split.at("pattern").is_object() &&
                        split.find("behavior").try_string().value_or("") == "Isolated" &&
                        is_false_or_missing(split, "invert", false),
                    "pre_tokenizer.Split");
            const auto pattern = split.at("pattern").find("Regex").try_string().value_or("");
            require(pattern == kQwenSplitPattern || pattern == kLetterDigit1Pattern ||
                        pattern == kLetterDigit3Pattern || pattern == kO200kSplitPattern,
                    "pre_tokenizer.Split.pattern");
            if (pattern == kQwenSplitPattern) {
                pipeline.split = BpeSplit::LetterMarkDigit1;
            } else if (pattern == kLetterDigit1Pattern) {
                pipeline.split = BpeSplit::LetterDigit1;
            } else if (pattern == kLetterDigit3Pattern) {
                pipeline.split = BpeSplit::LetterDigit3;
            } else {
                pipeline.split = BpeSplit::O200k;
            }
        } else {
            for (std::size_t si = 0; si + 1 < stages.size(); ++si) {
                const auto& st = stages.at(si);
                require(type(st, "Split") && st.contains("pattern") &&
                            st.at("pattern").is_object() &&
                            st.find("behavior").try_string().value_or("") == "Isolated" &&
                            is_false_or_missing(st, "invert", false),
                        "pre_tokenizer.Split");
                require(st.at("pattern").find("Regex").try_string().has_value(),
                        "pre_tokenizer.Split.pattern");
            }
            pipeline.split = BpeSplit::DeepSeek;
        }
    }
    require(root.contains("decoder") && type(root.at("decoder"), "ByteLevel"), "decoder");
    if (root.contains("post_processor") && !root.at("post_processor").is_null()) {
        require(type(root.at("post_processor"), "ByteLevel"), "post_processor");
    }
    if (model.contains("dropout") && !model.at("dropout").is_null()) {
        require(model.at("dropout").try_f64() == 0.0, "model.dropout");
    }
    for (const char* field : {"continuing_subword_prefix", "end_of_word_suffix"}) {
        require(!model.contains(field) || model.at(field).is_null() ||
                    model.find(field).try_string() == "",
                field);
    }
    require(!model.contains("ignore_merges") || model.at("ignore_merges").is_bool(),
            "model.ignore_merges");
    pipeline.ignore_merges = model.find("ignore_merges").try_bool().value_or(false);
    require(!model.contains("unk_token") || model.at("unk_token").is_null(), "model.unk_token");
    require(is_false_or_missing(model, "byte_fallback", false), "model.byte_fallback");
    return pipeline;
}

struct VocabMetadata {
    std::vector<std::string> id_to_token;
    std::unordered_map<std::string, int> token_to_id;
    std::unordered_set<int> occupied_ids;
};

json::Doc read_json_asset(std::string_view contents, std::string_view label) {
    try {
        auto doc = json::Doc::parse(detail::without_utf8_bom(contents));
        if (detail::has_duplicate_members(doc.root()))
            return json::Doc::parse(detail::unique_members(doc.root()));
        return doc;
    } catch (const json::JsonError& ex) {
        throw std::invalid_argument("malformed " + std::string(label) + ": " + ex.what());
    }
}

Val require_object_field(Val object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    Val value = object.at(field);
    if (!value.is_object()) {
        throw std::invalid_argument("field " + std::string(field) + " must be object in " +
                                    std::string(label));
    }
    return value;
}

Val require_array_field(Val object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field)) {
        throw std::invalid_argument("missing field " + std::string(field) + " in " +
                                    std::string(label));
    }
    Val value = object.at(field);
    if (!value.is_array()) {
        throw std::invalid_argument("field " + std::string(field) + " must be array in " +
                                    std::string(label));
    }
    return value;
}

int parse_token_id(Val value, const char* field, std::string_view label) {
    if (!value.is_int()) {
        throw std::invalid_argument("field " + std::string(field) + " must be integer in " +
                                    std::string(label));
    }
    if (value.is_uint()) {
        const std::uint64_t id = value.as_u64();
        if (id > static_cast<std::uint64_t>(kMaxTokenId)) {
            throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                        std::string(label));
        }
        return static_cast<int>(id);
    }

    const std::int64_t id = value.as_i64();
    if (id < 0) {
        throw std::invalid_argument("field " + std::string(field) + " has negative id in " +
                                    std::string(label));
    }
    if (id > kMaxTokenId) {
        throw std::invalid_argument("field " + std::string(field) + " id is out of range in " +
                                    std::string(label));
    }
    return static_cast<int>(id);
}

std::string require_string_field(Val object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_string()) {
        throw std::invalid_argument("field " + std::string(field) + " must be string in " +
                                    std::string(label));
    }
    return std::string(object.at(field).as_string());
}

bool require_bool_field(Val object, const char* field, std::string_view label) {
    if (!object.is_object() || !object.contains(field) || !object.at(field).is_bool()) {
        throw std::invalid_argument("field " + std::string(field) + " must be boolean in " +
                                    std::string(label));
    }
    return object.at(field).as_bool();
}

VocabMetadata load_vocab(Val model, std::string_view label) {
    if (!model.contains("type") || !model.at("type").is_string() ||
        model.at("type").as_string() != "BPE") {
        throw std::invalid_argument("field model.type must be BPE in " + std::string(label));
    }
    Val vocab = require_object_field(model, "vocab", label);
    if (vocab.empty()) {
        throw std::invalid_argument("field model.vocab must not be empty in " + std::string(label));
    }

    int max_id = -1;
    VocabMetadata metadata;
    for (const auto& [piece, value] : vocab.object()) {
        const int id = parse_token_id(value, "model.vocab", label);
        if (!metadata.occupied_ids.insert(id).second) {
            throw std::invalid_argument("field model.vocab has duplicate id in " +
                                        std::string(label));
        }
        max_id = std::max(max_id, id);
    }

    metadata.id_to_token.resize(static_cast<std::size_t>(max_id + 1));
    for (const auto& [piece, value] : vocab.object()) {
        const int id = parse_token_id(value, "model.vocab", label);
        metadata.id_to_token.at(static_cast<std::size_t>(id)) = piece;
        metadata.token_to_id.emplace(piece, id);
    }
    return metadata;
}

AddedToken parse_added_token(Val item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    if (!item.contains("id")) {
        throw std::invalid_argument("missing field added_tokens.id in " + std::string(label));
    }
    token.id          = parse_token_id(item.at("id"), "added_tokens.id", label);
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

AddedToken parse_added_token_decoder_entry(int id, Val item, std::string_view label) {
    if (!item.is_object()) {
        throw std::invalid_argument("field added_tokens_decoder item must be object in " +
                                    std::string(label));
    }
    AddedToken token;
    token.id          = id;
    token.content     = require_string_field(item, "content", label);
    token.single_word = require_bool_field(item, "single_word", label);
    token.lstrip      = require_bool_field(item, "lstrip", label);
    token.rstrip      = require_bool_field(item, "rstrip", label);
    token.normalized  = require_bool_field(item, "normalized", label);
    token.special     = require_bool_field(item, "special", label);
    return token;
}

void validate_supported_added_token(const AddedToken& token, std::string_view label, bool nfc) {
    if (token.content.empty()) {
        throw std::invalid_argument("added token content must not be empty in " +
                                    std::string(label));
    }
    if (token.single_word || token.lstrip || token.rstrip || (token.normalized && nfc)) {
        throw std::invalid_argument(
            "added tokens require single_word=false, lstrip=false, rstrip=false, and "
            "normalized=false when NFC is enabled in " +
            std::string(label));
    }
}

bool same_added_token(const AddedToken& lhs, const AddedToken& rhs) noexcept {
    return lhs.id == rhs.id && lhs.content == rhs.content && lhs.single_word == rhs.single_word &&
           lhs.lstrip == rhs.lstrip && lhs.rstrip == rhs.rstrip &&
           lhs.normalized == rhs.normalized && lhs.special == rhs.special;
}

int parse_added_token_decoder_id(std::string_view key, std::string_view label) {
    std::int64_t parsed     = -1;
    const auto [end, error] = std::from_chars(key.data(), key.data() + key.size(), parsed);
    if (error != std::errc{} || end != key.data() + key.size() || parsed < 0 ||
        parsed > kMaxTokenId || std::to_string(parsed) != key) {
        throw std::invalid_argument("added_tokens_decoder key must be a nonnegative token id in " +
                                    std::string(label));
    }
    return static_cast<int>(parsed);
}

// A token can be registered as a control in either resource while retaining its
// original vocabulary entry. Both directions of the mapping must agree.
void bind_added_token(const AddedToken& token, const VocabMetadata& vocab,
                      std::vector<std::string>& id_to_token, std::string_view label) {
    const auto base = vocab.token_to_id.find(token.content);
    if (base != vocab.token_to_id.end()) {
        if (base->second == token.id) return;
        throw std::invalid_argument("conflicting added-token content in " + std::string(label));
    }
    if (vocab.occupied_ids.contains(token.id))
        throw std::invalid_argument("conflicting added-token id in " + std::string(label));
    const auto index = static_cast<std::size_t>(token.id);
    if (index >= id_to_token.size()) id_to_token.resize(index + 1);
    id_to_token[index] = token.content;
}

std::vector<AddedToken> load_added_tokens(Val root, std::string_view label,
                                          std::vector<std::string>& id_to_token,
                                          const VocabMetadata& vocab, bool nfc) {
    Val added = require_array_field(root, "added_tokens", label);
    std::vector<AddedToken> tokens;
    tokens.reserve(added.size());
    std::unordered_set<int> seen_added_ids;
    std::unordered_map<std::string, int> seen_added_contents;
    for (auto item : added.array()) {
        AddedToken token = parse_added_token(item, label);
        validate_supported_added_token(token, label, nfc);
        if (!seen_added_ids.insert(token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate id in " +
                                        std::string(label));
        }
        if (!seen_added_contents.emplace(token.content, token.id).second) {
            throw std::invalid_argument("field added_tokens has duplicate content mapping in " +
                                        std::string(label));
        }
        bind_added_token(token, vocab, id_to_token, label);
        tokens.push_back(std::move(token));
    }
    return tokens;
}

void merge_added_tokens_decoder(Val root, std::string_view label,
                                std::vector<std::string>& id_to_token, const VocabMetadata& vocab,
                                std::vector<AddedToken>& tokens, bool nfc) {
    if (!root.contains("added_tokens_decoder")) return;
    Val decoder = require_object_field(root, "added_tokens_decoder", label);
    std::unordered_map<int, std::size_t> token_by_id;
    std::unordered_map<std::string, int> token_by_content;
    std::unordered_set<int> decoder_ids;
    token_by_id.reserve(tokens.size() + decoder.size());
    token_by_content.reserve(tokens.size() + decoder.size());
    for (std::size_t index = 0; index < tokens.size(); ++index) {
        token_by_id.emplace(tokens[index].id, index);
        token_by_content.emplace(tokens[index].content, tokens[index].id);
    }

    for (const auto& [key, value] : decoder.object()) {
        const int id = parse_added_token_decoder_id(key, label);
        if (!decoder_ids.insert(id).second) {
            throw std::invalid_argument("added_tokens_decoder has duplicate id mapping in " +
                                        std::string(label));
        }
        AddedToken token = parse_added_token_decoder_entry(id, value, label);
        validate_supported_added_token(token, label, nfc);

        const auto existing_id = token_by_id.find(id);
        if (existing_id != token_by_id.end()) {
            if (!same_added_token(tokens.at(existing_id->second), token)) {
                throw std::invalid_argument("conflicting added-token definition for id " +
                                            std::to_string(id) +
                                            " between tokenizer.json and tokenizer_config.json");
            }
            continue;
        }
        if (token_by_content.contains(token.content)) {
            throw std::invalid_argument("conflicting added-token content mapping for " +
                                        token.content);
        }

        bind_added_token(token, vocab, id_to_token, label);
        token_by_id.emplace(id, tokens.size());
        token_by_content.emplace(token.content, id);
        tokens.push_back(std::move(token));
    }
    std::sort(tokens.begin(), tokens.end(),
              [](const AddedToken& lhs, const AddedToken& rhs) { return lhs.id < rhs.id; });
}

std::uint64_t merge_pair_key(int left, int right) noexcept {
    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(left)) << 32U) |
           static_cast<std::uint32_t>(right);
}

BpeMergeTable load_bpe_merge_rules(Val model, std::string_view label,
                                   const std::unordered_map<std::string, int>& token_to_id) {
    Val merges = require_array_field(model, "merges", label);
    BpeMergeTable rules;
    rules.reset(merges.size());
    // Rank order matters here and is not incidental: linear probing lets the first claimant keep
    // a slot, and a low rank is a merge the encoder performs often, so walking model.merges in
    // order hands the frequent rules their home slot. Filling the table out of an unordered
    // container instead is measurably slower.
    int rank = 0;
    for (auto item : merges.array()) {
        std::string left;
        std::string right;
        if (item.is_array() && item.size() == 2 && item.at(0).is_string() &&
            item.at(1).is_string()) {
            left  = item.at(0).as_string();
            right = item.at(1).as_string();
        } else if (item.is_string()) {
            const auto pair         = item.as_string();
            const std::size_t space = pair.find(' ');
            if (space == std::string::npos || space == 0 || space + 1 >= pair.size() ||
                pair.find(' ', space + 1) != std::string::npos) {
                throw std::invalid_argument("malformed model.merges entry in " +
                                            std::string(label));
            }
            left  = pair.substr(0, space);
            right = pair.substr(space + 1);
        } else {
            throw std::invalid_argument("field model.merges must contain symbol pairs in " +
                                        std::string(label));
        }
        const auto left_id   = token_to_id.find(left);
        const auto right_id  = token_to_id.find(right);
        const auto result_id = token_to_id.find(left + right);
        if (left_id == token_to_id.end() || right_id == token_to_id.end() ||
            result_id == token_to_id.end()) {
            throw std::invalid_argument("model.merges references a symbol outside model.vocab in " +
                                        std::string(label));
        }
        const bool inserted =
            rules.insert(merge_pair_key(left_id->second, right_id->second),
                         BpeMergeRule{.rank = rank++, .result = result_id->second});
        if (!inserted) { throw std::invalid_argument("duplicate merge pair in model.merges"); }
    }
    return rules;
}

std::unordered_map<std::uint32_t, char> build_byte_level_decoder() {
    std::unordered_map<std::uint32_t, char> decoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        decoder.emplace(codepoint, static_cast<char>(static_cast<unsigned char>(byte)));
    }
    return decoder;
}

std::string decode_byte_level_token(std::string_view token, int id) {
    static const std::unordered_map<std::uint32_t, char> byte_decoder = build_byte_level_decoder();
    std::string bytes;
    const std::vector<uni::CodepointSpan> codepoints =
        uni::utf8_codepoints(token, "Tokenizer::decode token id " + std::to_string(id));
    bytes.reserve(codepoints.size());
    for (const uni::CodepointSpan& codepoint : codepoints) {
        const auto byte = byte_decoder.find(static_cast<std::uint32_t>(codepoint.value));
        if (byte == byte_decoder.end()) {
            throw std::invalid_argument("Tokenizer::decode token id " + std::to_string(id) +
                                        " contains a character outside the byte-level alphabet");
        }
        bytes.push_back(byte->second);
    }
    return bytes;
}

std::array<std::string, 256> build_byte_level_encoder() {
    std::array<std::string, 256> encoder;
    std::uint32_t next = 256;
    for (int byte = 0; byte <= std::numeric_limits<unsigned char>::max(); ++byte) {
        const bool visible = (byte >= 33 && byte <= 126) || (byte >= 161 && byte <= 172) ||
                             (byte >= 174 && byte <= 255);
        const std::uint32_t codepoint = visible ? static_cast<std::uint32_t>(byte) : next++;
        encoder[static_cast<unsigned char>(byte)] =
            uni::codepoint_to_utf8(static_cast<std::int32_t>(codepoint));
    }
    return encoder;
}

bool is_newline(std::int32_t codepoint) noexcept { return codepoint == '\r' || codepoint == '\n'; }

template <BpeSplit Split>
bool is_word_letter(std::int32_t codepoint) noexcept {
    return uni::is_letter(codepoint) ||
           (Split == BpeSplit::LetterMarkDigit1 && uni::is_mark(codepoint));
}

bool is_non_newline_non_letter_non_number(std::int32_t codepoint) noexcept {
    return !is_newline(codepoint) && !uni::is_letter(codepoint) && !uni::is_number(codepoint);
}

template <BpeSplit Split>
bool is_symbol(std::int32_t codepoint) noexcept {
    return !uni::is_whitespace(codepoint) && !is_word_letter<Split>(codepoint) &&
           !uni::is_number(codepoint);
}

bool ascii_ci_matches(std::string_view text, std::size_t offset, std::string_view suffix) {
    if (offset + suffix.size() > text.size()) { return false; }
    for (std::size_t i = 0; i < suffix.size(); ++i) {
        const unsigned char lhs = static_cast<unsigned char>(text[offset + i]);
        const unsigned char rhs = static_cast<unsigned char>(suffix[i]);
        if (std::tolower(lhs) != std::tolower(rhs)) { return false; }
    }
    return true;
}

uni::CodepointSpan input_codepoint_at(std::string_view text, std::size_t offset) {
    return uni::utf8_codepoint_at(text, offset, "Tokenizer::encode input");
}

template <BpeSplit Split>
std::size_t word_end(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = input_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;

    if (cp == '\'') {
        // The regex's Unicode case-insensitive 's also matches LONG S (U+017F).
        if (text.substr(after_first).starts_with("\xC5\xBF")) return after_first + 2;
        constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
        for (std::string_view suffix : suffixes) {
            if (ascii_ci_matches(text, after_first, suffix)) { return after_first + suffix.size(); }
        }
    }

    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? input_codepoint_at(text, after_first).value : 0;
    if (is_word_letter<Split>(cp) ||
        (is_non_newline_non_letter_non_number(cp) && has_next && is_word_letter<Split>(next))) {
        std::size_t end = is_word_letter<Split>(cp) ? begin : after_first;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_word_letter<Split>(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        if constexpr (Split == BpeSplit::LetterDigit3) {
            for (int count = 1; count < 3 && end < text.size(); ++count) {
                const auto value = input_codepoint_at(text, end);
                if (!uni::is_number(value.value)) break;
                end += value.length;
            }
        }
        return end;
    }

    if ((cp == ' ' && has_next && is_symbol<Split>(next)) || is_symbol<Split>(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_symbol<Split>(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!is_newline(value.value)) { break; }
            end += value.length;
        }
        return end;
    }

    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const uni::CodepointSpan value = input_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

bool is_o200k_upper_like(std::int32_t codepoint) noexcept {
    // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
    return (uni::is_letter(codepoint) && !uni::is_lowercase_letter(codepoint)) ||
           uni::is_mark(codepoint);
}

bool is_o200k_lower_like(std::int32_t codepoint) noexcept {
    // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
    return (uni::is_letter(codepoint) && !uni::is_uppercase_or_titlecase_letter(codepoint)) ||
           uni::is_mark(codepoint);
}

bool is_o200k_both(std::int32_t codepoint) noexcept {
    // [\p{Lm}\p{Lo}\p{M}]
    return is_o200k_upper_like(codepoint) && is_o200k_lower_like(codepoint);
}

std::size_t match_contraction_end(std::string_view text, std::size_t offset) {
    if (offset >= text.size() || text[offset] != '\'') { return offset; }
    const std::size_t after = offset + 1;
    // The regex's Unicode case-insensitive 's also matches LONG S (U+017F).
    if (text.substr(after).starts_with("\xC5\xBF")) return after + 2;
    constexpr std::string_view suffixes[] = {"s", "t", "re", "ve", "m", "ll", "d"};
    for (std::string_view suffix : suffixes) {
        if (ascii_ci_matches(text, after, suffix)) { return after + suffix.size(); }
    }
    return offset;
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ starting at `start`.
// Returns 0 on failure; otherwise the byte offset after the greedy match.
std::size_t match_o200k_lower_word_body(std::string_view text, std::size_t start) {
    std::size_t end        = start;
    std::size_t last_b_end = 0;
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_upper_like(cp.value)) { break; }
        end += cp.length;
        if (is_o200k_both(cp.value)) { last_b_end = end; }
    }
    if (end < text.size()) {
        const auto next = input_codepoint_at(text, end);
        if (uni::is_lowercase_letter(next.value)) {
            end += next.length;
            while (end < text.size()) {
                const auto cp = input_codepoint_at(text, end);
                if (!is_o200k_lower_like(cp.value)) { break; }
                end += cp.length;
            }
            return end;
        }
    }
    return last_b_end;
}

// Match [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* starting at `start`.
// Returns 0 on failure; otherwise the byte offset after the greedy match.
std::size_t match_o200k_upper_word_body(std::string_view text, std::size_t start) {
    if (start >= text.size()) { return 0; }
    const auto first = input_codepoint_at(text, start);
    if (!is_o200k_upper_like(first.value)) { return 0; }
    std::size_t end = start + first.length;
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_upper_like(cp.value)) { break; }
        end += cp.length;
    }
    while (end < text.size()) {
        const auto cp = input_codepoint_at(text, end);
        if (!is_o200k_lower_like(cp.value)) { break; }
        end += cp.length;
    }
    return end;
}

std::size_t word_end_o200k(std::string_view text, std::size_t begin) {
    const uni::CodepointSpan first = input_codepoint_at(text, begin);
    const std::size_t after_first  = begin + first.length;
    const std::int32_t cp          = first.value;
    const bool is_prefix           = is_non_newline_non_letter_non_number(cp);

    // Branch 1:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
    if (is_prefix) {
        if (const std::size_t body = match_o200k_lower_word_body(text, after_first)) {
            return match_contraction_end(text, body);
        }
    }
    if (const std::size_t body = match_o200k_lower_word_body(text, begin)) {
        return match_contraction_end(text, body);
    }

    // Branch 2:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
    if (is_prefix) {
        if (const std::size_t body = match_o200k_upper_word_body(text, after_first)) {
            return match_contraction_end(text, body);
        }
    }
    if (const std::size_t body = match_o200k_upper_word_body(text, begin)) {
        return match_contraction_end(text, body);
    }

    // Branch 3: \p{N}{1,3}
    if (uni::is_number(cp)) {
        std::size_t end = after_first;
        for (int count = 1; count < 3 && end < text.size(); ++count) {
            const auto value = input_codepoint_at(text, end);
            if (!uni::is_number(value.value)) break;
            end += value.length;
        }
        return end;
    }

    // Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]*
    const auto is_sym = [](std::int32_t c) noexcept {
        return !uni::is_whitespace(c) && !uni::is_letter(c) && !uni::is_number(c);
    };
    const bool has_next     = after_first < text.size();
    const std::int32_t next = has_next ? input_codepoint_at(text, after_first).value : 0;
    if ((cp == ' ' && has_next && is_sym(next)) || is_sym(cp)) {
        std::size_t end = cp == ' ' ? after_first : begin;
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!is_sym(value.value)) { break; }
            end += value.length;
        }
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!is_newline(value.value) && value.value != '/') { break; }
            end += value.length;
        }
        return end;
    }

    // Branches 5, 6, 7: \s*[\r\n]+|\s+(?!\S)|\s+
    if (uni::is_whitespace(cp)) {
        std::size_t end              = begin;
        std::size_t last_begin       = begin;
        std::size_t last_newline_end = std::string_view::npos;
        std::size_t count            = 0;
        while (end < text.size()) {
            const auto value = input_codepoint_at(text, end);
            if (!uni::is_whitespace(value.value)) { break; }
            last_begin = end;
            end += value.length;
            ++count;
            if (is_newline(value.value)) { last_newline_end = end; }
        }
        if (last_newline_end != std::string_view::npos) { return last_newline_end; }
        if (end == text.size()) { return end; }
        return count >= 2 ? last_begin : end;
    }

    return after_first;
}

bool is_cjk_or_kana(std::int32_t cp) noexcept {
    return (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3040 && cp <= 0x30FF) ||
           (cp >= 0x3400 && cp <= 0x4DBF);
}

std::size_t word_end_deepseek(std::string_view text, std::size_t begin) {
    const auto first = uni::utf8_codepoint_at(text, begin, "DeepSeek pre-tokenizer");
    if (uni::is_number(first.value)) {
        std::size_t end   = begin + first.length;
        std::size_t count = 1;
        while (end < text.size() && count < 3) {
            const auto next = uni::utf8_codepoint_at(text, end, "DeepSeek pre-tokenizer");
            if (!uni::is_number(next.value)) break;
            end += next.length;
            ++count;
        }
        return end;
    }
    if (is_cjk_or_kana(first.value)) {
        std::size_t end = begin + first.length;
        while (end < text.size()) {
            const auto next = uni::utf8_codepoint_at(text, end, "DeepSeek pre-tokenizer");
            if (!is_cjk_or_kana(next.value)) break;
            end += next.length;
        }
        return end;
    }
    const std::size_t end = word_end<BpeSplit::LetterDigit3>(text, begin);
    std::size_t pos       = begin + first.length;
    while (pos < end) {
        const auto cp = uni::utf8_codepoint_at(text, pos, "DeepSeek pre-tokenizer");
        if (uni::is_number(cp.value) || is_cjk_or_kana(cp.value)) return pos;
        pos += cp.length;
    }
    return end;
}

std::size_t next_word_end(BpeSplit split, std::string_view text, std::size_t begin) {
    switch (split) {
    case BpeSplit::LetterMarkDigit1:
        return word_end<BpeSplit::LetterMarkDigit1>(text, begin);
    case BpeSplit::LetterDigit1:
        return word_end<BpeSplit::LetterDigit1>(text, begin);
    case BpeSplit::LetterDigit3:
        return word_end<BpeSplit::LetterDigit3>(text, begin);
    case BpeSplit::O200k:
        return word_end_o200k(text, begin);
    case BpeSplit::DeepSeek:
        return word_end_deepseek(text, begin);
    }
    return begin + 1;
}

bool is_stop_token_id(std::span<const int> stop_token_ids, int id) {
    return std::find(stop_token_ids.begin(), stop_token_ids.end(), id) != stop_token_ids.end();
}

struct BpeNode {
    int symbol               = -1;
    int previous             = -1;
    int next                 = -1;
    std::size_t end          = 0;
    std::uint32_t generation = 0;
    bool live                = true;
};

struct BpeCandidate {
    int rank                       = 0;
    int left                       = -1;
    int right                      = -1;
    int result                     = -1;
    std::uint32_t left_generation  = 0;
    std::uint32_t right_generation = 0;
};

struct BpeWordEnd {
    std::size_t normalized_offset = 0;
    std::size_t token_frontier    = 0;
};

struct LaterBpeCandidate {
    bool operator()(const BpeCandidate& lhs, const BpeCandidate& rhs) const noexcept {
        if (lhs.rank != rhs.rank) { return lhs.rank > rhs.rank; }
        return lhs.left > rhs.left;
    }
};

// One encode call owns this scratch; words and ordinary-text segments reuse its capacity.
struct BpeScratch {
    std::vector<BpeNode> nodes;
    std::vector<BpeCandidate> candidates;
};

std::array<int, 256> load_byte_token_ids(const std::unordered_map<std::string, int>& token_to_id) {
    static const std::array<std::string, 256> byte_encoder = build_byte_level_encoder();
    std::array<int, 256> ids;
    ids.fill(-1);
    for (std::size_t byte = 0; byte < ids.size(); ++byte) {
        const auto token = token_to_id.find(byte_encoder[byte]);
        if (token != token_to_id.end()) { ids[byte] = token->second; }
    }
    return ids;
}

bool append_normalized_bpe_ids(std::vector<int>& ids, std::string_view normalized,
                               const BpePipeline& pipeline, const TokenBytesMap& whole_tokens,
                               const BpeMergeTable& merge_rules,
                               const std::array<int, 256>& byte_token_ids, std::size_t max_tokens,
                               BpeScratch& scratch, std::vector<std::size_t>* token_ends = nullptr,
                               std::vector<BpeWordEnd>* word_ends = nullptr) {
    if (normalized.empty()) { return true; }
    if (ids.size() == max_tokens) { return false; }

    for (std::size_t begin = 0; begin < normalized.size();) {
        const std::size_t end = next_word_end(pipeline.split, normalized, begin);
        const std::string_view word(normalized.data() + begin, end - begin);
        if (pipeline.ignore_merges) {
            if (const auto found = whole_tokens.find(word); found != whole_tokens.end()) {
                ids.push_back(found->second);
                if (token_ends) token_ends->push_back(end);
                if (ids.size() == max_tokens) return false;
                if (word_ends) word_ends->push_back({end, ids.size()});
                begin = end;
                continue;
            }
        }
        auto& nodes = scratch.nodes;
        nodes.clear();
        nodes.reserve(word.size());
        for (std::size_t index = 0; index < word.size(); ++index) {
            const unsigned char byte = static_cast<unsigned char>(word[index]);
            const int symbol         = byte_token_ids[byte];
            if (symbol < 0) {
                throw std::invalid_argument(
                    "Tokenizer::encode produced byte symbol outside vocabulary");
            }
            nodes.push_back(
                BpeNode{.symbol   = symbol,
                        .previous = index == 0 ? -1 : static_cast<int>(index - 1),
                        .next     = index + 1 == word.size() ? -1 : static_cast<int>(index + 1),
                        .end      = index + 1});
        }

        auto& queue = scratch.candidates;
        queue.clear();
        const auto push_candidate = [&](int left, bool heap_ready) {
            if (left < 0 || !nodes[static_cast<std::size_t>(left)].live) { return; }
            const int right = nodes[static_cast<std::size_t>(left)].next;
            if (right < 0) { return; }
            const BpeMergeEntry* rule =
                merge_rules.find(merge_pair_key(nodes[static_cast<std::size_t>(left)].symbol,
                                                nodes[static_cast<std::size_t>(right)].symbol));
            if (rule == nullptr) { return; }
            queue.push_back(BpeCandidate{
                .rank             = rule->rank,
                .left             = left,
                .right            = right,
                .result           = rule->result,
                .left_generation  = nodes[static_cast<std::size_t>(left)].generation,
                .right_generation = nodes[static_cast<std::size_t>(right)].generation,
            });
            if (heap_ready) { std::push_heap(queue.begin(), queue.end(), LaterBpeCandidate{}); }
        };
        for (std::size_t index = 0; index + 1 < nodes.size(); ++index) {
            push_candidate(static_cast<int>(index), false);
        }
        std::make_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
        while (!queue.empty()) {
            std::pop_heap(queue.begin(), queue.end(), LaterBpeCandidate{});
            const BpeCandidate candidate = queue.back();
            queue.pop_back();
            BpeNode& left  = nodes[static_cast<std::size_t>(candidate.left)];
            BpeNode& right = nodes[static_cast<std::size_t>(candidate.right)];
            if (!left.live || !right.live || left.next != candidate.right ||
                left.generation != candidate.left_generation ||
                right.generation != candidate.right_generation) {
                continue;
            }
            left.symbol = candidate.result;
            left.end    = right.end;
            ++left.generation;
            left.next  = right.next;
            right.live = false;
            ++right.generation;
            if (left.next >= 0) {
                nodes[static_cast<std::size_t>(left.next)].previous = candidate.left;
            }
            push_candidate(left.previous, true);
            push_candidate(candidate.left, true);
        }
        for (int node = nodes.empty() ? -1 : 0; node >= 0;
             node     = nodes[static_cast<std::size_t>(node)].next) {
            ids.push_back(nodes[static_cast<std::size_t>(node)].symbol);
            if (token_ends != nullptr) {
                token_ends->push_back(begin + nodes[static_cast<std::size_t>(node)].end);
            }
            if (ids.size() == max_tokens) { return false; }
        }
        if (word_ends != nullptr) {
            word_ends->push_back(
                BpeWordEnd{.normalized_offset = end, .token_frontier = ids.size()});
        }
        begin = end;
    }
    return true;
}

struct IndexedByteBoundary {
    std::size_t offset = 0;
    std::size_t index  = 0;
};

std::vector<IndexedByteBoundary> index_boundaries(std::string_view text,
                                                  std::span<const std::size_t> byte_boundaries,
                                                  std::span<const ByteSpan> literal_spans) {
    std::size_t previous_end = 0;
    for (const auto span : literal_spans) {
        if (span.begin < previous_end || span.begin >= span.end || span.end > text.size())
            throw std::invalid_argument(
                "Tokenizer literal spans must be ordered disjoint input ranges");
        previous_end = span.end;
    }
    std::vector<IndexedByteBoundary> boundaries;
    boundaries.reserve(byte_boundaries.size());
    for (std::size_t index = 0; index < byte_boundaries.size(); ++index) {
        if (byte_boundaries[index] > text.size()) {
            throw std::out_of_range("Tokenizer byte boundary exceeds input text");
        }
        boundaries.push_back(IndexedByteBoundary{.offset = byte_boundaries[index], .index = index});
    }
    std::stable_sort(
        boundaries.begin(), boundaries.end(),
        [](IndexedByteBoundary lhs, IndexedByteBoundary rhs) { return lhs.offset < rhs.offset; });
    return boundaries;
}

bool append_ordinary_text(BoundaryEncodedText& encoded, std::string_view text,
                          std::size_t text_offset, std::span<const IndexedByteBoundary> boundaries,
                          const BpePipeline& pipeline, const TokenBytesMap& whole_tokens,
                          const BpeMergeTable& merge_rules,
                          const std::array<int, 256>& byte_token_ids, std::size_t max_tokens,
                          BpeScratch& scratch) {
    const std::size_t token_base = encoded.input_ids.size();
    if (text.empty()) {
        for (const IndexedByteBoundary boundary : boundaries) {
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = token_base, .stable_frontier = token_base};
        }
        return true;
    }

    const std::string nfc = pipeline.normalize_nfc ? uni::normalize_nfc(text) : std::string{};
    const std::string_view normalized = pipeline.normalize_nfc ? std::string_view(nfc) : text;
    const bool has_internal_boundary =
        std::any_of(boundaries.begin(), boundaries.end(), [&](IndexedByteBoundary boundary) {
            const std::size_t local = boundary.offset - text_offset;
            return local != 0 && local != text.size();
        });
    std::vector<std::size_t> token_ends;
    std::vector<BpeWordEnd> word_ends;
    if (has_internal_boundary) { token_ends.reserve(normalized.size()); }
    if (!append_normalized_bpe_ids(encoded.input_ids, normalized, pipeline, whole_tokens,
                                   merge_rules, byte_token_ids, max_tokens, scratch,
                                   has_internal_boundary ? &token_ends : nullptr,
                                   has_internal_boundary ? &word_ends : nullptr)) {
        return false;
    }
    const std::size_t token_end = encoded.input_ids.size();
    if (!has_internal_boundary) {
        for (const IndexedByteBoundary boundary : boundaries) {
            const std::size_t frontier = boundary.offset == text_offset ? token_base : token_end;
            encoded.boundaries[boundary.index] =
                TokenBoundaryResult{.exact_frontier = frontier, .stable_frontier = frontier};
        }
        return true;
    }

    std::vector<std::size_t> normalized_boundaries(boundaries.size());
    if (!pipeline.normalize_nfc) {
        for (std::size_t i = 0; i < boundaries.size(); ++i)
            normalized_boundaries[i] = boundaries[i].offset - text_offset;
    } else {
        std::string independently_normalized;
        independently_normalized.reserve(normalized.size());
        std::size_t raw_begin = 0;
        for (std::size_t request = 0; request < boundaries.size(); ++request) {
            const std::size_t raw_end = boundaries[request].offset - text_offset;
            if (raw_end != raw_begin) {
                independently_normalized +=
                    uni::normalize_nfc(text.substr(raw_begin, raw_end - raw_begin));
                raw_begin = raw_end;
            }
            normalized_boundaries[request] = independently_normalized.size();
        }
        if (raw_begin != text.size()) {
            independently_normalized += uni::normalize_nfc(text.substr(raw_begin));
        }

        if (independently_normalized != normalized) {
            // A requested marker splits a canonical-composition sequence. The full token stream
            // stays authoritative; conservatively retain only the preceding added-token/ordinary
            // boundary.
            for (const IndexedByteBoundary boundary : boundaries) {
                const std::size_t local = boundary.offset - text_offset;
                if (local == 0 || local == text.size()) {
                    const std::size_t frontier         = local == 0 ? token_base : token_end;
                    encoded.boundaries[boundary.index] = TokenBoundaryResult{
                        .exact_frontier = frontier, .stable_frontier = frontier};
                } else {
                    encoded.boundaries[boundary.index] = TokenBoundaryResult{
                        .exact_frontier = std::nullopt, .stable_frontier = token_base};
                }
            }
            return true;
        }
    }

    std::size_t token_cursor    = 0;
    std::size_t word_cursor     = 0;
    std::size_t stable_frontier = token_base;
    for (std::size_t request = 0; request < boundaries.size(); ++request) {
        const std::size_t normalized_boundary = normalized_boundaries[request];
        while (token_cursor < token_ends.size() &&
               token_ends[token_cursor] <= normalized_boundary) {
            ++token_cursor;
        }
        while (word_cursor < word_ends.size() &&
               word_ends[word_cursor].normalized_offset <= normalized_boundary) {
            stable_frontier = word_ends[word_cursor].token_frontier;
            ++word_cursor;
        }
        const bool exact =
            normalized_boundary == 0 ||
            (token_cursor != 0 && token_ends[token_cursor - 1] == normalized_boundary);
        const std::size_t frontier                    = token_base + token_cursor;
        encoded.boundaries[boundaries[request].index] = TokenBoundaryResult{
            .exact_frontier  = exact ? std::optional<std::size_t>(frontier) : std::nullopt,
            .stable_frontier = stable_frontier};
    }
    return true;
}

} // namespace

Tokenizer::Tokenizer(TokenizerResources resources) try {
    if (resources.tokenizer_json.empty() || resources.tokenizer_config_json.empty()) {
        throw std::invalid_argument("embedded tokenizer resources are empty");
    }
    constexpr std::string_view tokenizer_label        = "tokenizer.json";
    constexpr std::string_view tokenizer_config_label = "tokenizer_config.json";
    const auto tokenizer = read_json_asset(resources.tokenizer_json, tokenizer_label);
    const auto config    = read_json_asset(resources.tokenizer_config_json, tokenizer_config_label);
    const auto root      = tokenizer.root();
    const auto tokenizer_config = config.root();
    if (!tokenizer_config.is_object())
        throw std::invalid_argument("tokenizer_config.json must contain a JSON object");
    Val model = require_object_field(root, "model", tokenizer_label);
    pipeline_ = parse_pipeline(root, model);

    VocabMetadata vocab_metadata = load_vocab(model, tokenizer_label);
    decoded_token_bytes_         = std::move(vocab_metadata.id_to_token);
    valid_token_ids_.resize(decoded_token_bytes_.size());
    for (const int id : vocab_metadata.occupied_ids) {
        valid_token_ids_.set(static_cast<std::size_t>(id));
    }
    added_tokens_ = load_added_tokens(root, tokenizer_label, decoded_token_bytes_, vocab_metadata,
                                      pipeline_.normalize_nfc);
    merge_added_tokens_decoder(tokenizer_config, tokenizer_config_label, decoded_token_bytes_,
                               vocab_metadata, added_tokens_, pipeline_.normalize_nfc);
    if (!resources.visible_added_tokens.empty()) {
        for (auto& token : added_tokens_) {
            if (std::ranges::find(resources.visible_added_tokens, token.content) !=
                resources.visible_added_tokens.end())
                token.special = false;
        }
    }
    for (std::size_t index = 0; index < added_tokens_.size(); ++index) {
        const std::string& content = added_tokens_[index].content;
        if (!content.empty()) {
            added_token_candidates_[static_cast<unsigned char>(content.front())].push_back(index);
        }
    }
    for (auto& candidates : added_token_candidates_)
        std::sort(candidates.begin(), candidates.end(), [&](std::size_t left, std::size_t right) {
            return added_tokens_[left].content.size() > added_tokens_[right].content.size();
        });
    if (valid_token_ids_.size() < decoded_token_bytes_.size()) {
        valid_token_ids_.resize(decoded_token_bytes_.size());
    }
    SmallBitSet<> added_token_ids(decoded_token_bytes_.size());
    special_token_ids_.resize(decoded_token_bytes_.size());
    for (const AddedToken& token : added_tokens_) {
        const auto index             = static_cast<std::size_t>(token.id);
        valid_token_ids_.set(index);
        added_token_ids.set(index);
        special_token_ids_.set(index, token.special);
    }
    for (std::size_t index = 0; index < decoded_token_bytes_.size(); ++index) {
        if (valid_token_ids_[index] && !added_token_ids[index]) {
            decoded_token_bytes_[index] =
                decode_byte_level_token(decoded_token_bytes_[index], static_cast<int>(index));
        }
    }
    bpe_merge_rules_ = load_bpe_merge_rules(model, tokenizer_label, vocab_metadata.token_to_id);
    byte_token_ids_  = load_byte_token_ids(vocab_metadata.token_to_id);
    if (pipeline_.ignore_merges) {
        whole_token_ids_.reserve(vocab_metadata.occupied_ids.size());
        for (const int id : vocab_metadata.occupied_ids)
            whole_token_ids_.emplace(decoded_token_bytes_[static_cast<std::size_t>(id)], id);
    }
} catch (const json::JsonError& error) {

    throw std::invalid_argument(std::string("invalid tokenizer resource: ") + error.what());
}

std::vector<int> Tokenizer::encode(std::string_view text, EncodeOptions options) const {
    BoundaryEncodedText encoded = encode_with_boundaries(text, {}, options);
    return std::move(encoded.input_ids);
}

BoundaryEncodedText Tokenizer::encode_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries, EncodeOptions options,
    std::span<const text::ByteSpan> literal_spans) const {
    const auto boundaries = index_boundaries(text, byte_boundaries, literal_spans);
    BoundaryEncodedText encoded;
    encoded.boundaries.resize(byte_boundaries.size());
    if (options.max_tokens == 0) { return encoded; }

    BpeScratch scratch;
    std::size_t boundary_cursor     = 0;
    const auto boundary_end_through = [&](std::size_t offset) {
        std::size_t end = boundary_cursor;
        while (end < boundaries.size() && boundaries[end].offset <= offset) { ++end; }
        return end;
    };
    const auto append_ordinary = [&](std::size_t begin, std::size_t end) {
        const std::size_t request_end = boundary_end_through(end);
        const bool complete =
            append_ordinary_text(encoded, text.substr(begin, end - begin), begin,
                                 std::span<const IndexedByteBoundary>(boundaries)
                                     .subspan(boundary_cursor, request_end - boundary_cursor),
                                 pipeline_, whole_token_ids_, bpe_merge_rules_, byte_token_ids_,
                                 options.max_tokens, scratch);
        boundary_cursor = request_end;
        return complete;
    };

    if (!options.parse_added_tokens) {
        (void)append_ordinary(0, text.size());
        return encoded;
    }

    std::size_t ordinary_begin = 0;
    std::size_t pos            = 0;
    while (pos < text.size()) {
        const AddedToken* match_token = nullptr;
        const auto& candidates = added_token_candidates_[static_cast<unsigned char>(text[pos])];
        for (const std::size_t index : candidates) {
            const AddedToken& token = added_tokens_[index];
            if (token.content.size() <= text.size() - pos &&
                text.compare(pos, token.content.size(), token.content) == 0 &&
                !text::overlaps(literal_spans, pos, pos + token.content.size())) {
                match_token = &token;
                break;
            }
        }

        if (match_token == nullptr) {
            ++pos;
            continue;
        }

        if (!append_ordinary(ordinary_begin, pos)) { return encoded; }

        const std::size_t token_end       = pos + match_token->content.size();
        const std::size_t stable_frontier = encoded.input_ids.size();
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset < token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] = TokenBoundaryResult{
                .exact_frontier = std::nullopt, .stable_frontier = stable_frontier};
            ++boundary_cursor;
        }
        encoded.input_ids.push_back(match_token->id);
        if (encoded.input_ids.size() == options.max_tokens) { return encoded; }
        while (boundary_cursor < boundaries.size() &&
               boundaries[boundary_cursor].offset == token_end) {
            encoded.boundaries[boundaries[boundary_cursor].index] =
                TokenBoundaryResult{.exact_frontier  = encoded.input_ids.size(),
                                    .stable_frontier = encoded.input_ids.size()};
            ++boundary_cursor;
        }
        pos            = token_end;
        ordinary_begin = pos;
    }
    (void)append_ordinary(ordinary_begin, text.size());
    return encoded;
}

BoundaryEncodedText Tokenizer::encode_segmented_with_boundaries(
    std::string_view text, std::span<const std::size_t> byte_boundaries,
    std::span<const std::size_t> segment_boundaries, EncodeOptions options,
    std::span<const ByteSpan> literal_spans) const {
    if (segment_boundaries.empty())
        return encode_with_boundaries(text, byte_boundaries, options, literal_spans);

    const auto markers = index_boundaries(text, byte_boundaries, literal_spans);
    std::vector<std::size_t> sorted;
    if (!std::ranges::is_sorted(segment_boundaries)) {
        sorted.assign(segment_boundaries.begin(), segment_boundaries.end());
        std::ranges::sort(sorted);
        segment_boundaries = sorted;
    }
    if (segment_boundaries.back() > text.size())
        throw std::out_of_range("Tokenizer segment boundary exceeds input text");

    BoundaryEncodedText result;
    result.boundaries.resize(markers.size());
    std::size_t begin = 0, request = 0, literal = 0;
    std::vector<std::size_t> local_markers;
    std::vector<ByteSpan> local_literals;
    const auto append_segment = [&](std::size_t end) {
        local_markers.clear();
        local_literals.clear();
        const auto first = request;
        while (request < markers.size() && markers[request].offset <= end)
            local_markers.push_back(markers[request++].offset - begin);
        while (literal < literal_spans.size() && literal_spans[literal].end <= begin) ++literal;
        for (auto i = literal; i < literal_spans.size() && literal_spans[i].begin < end; ++i) {
            const auto span = literal_spans[i];
            local_literals.push_back(
                {std::max(begin, span.begin) - begin, std::min(end, span.end) - begin});
        }

        const auto base     = result.input_ids.size();
        const bool ordinary = local_literals.size() == 1 && local_literals.front().begin == 0 &&
                              local_literals.front().end == end - begin;
        const auto segment = encode_with_boundaries(
            text.substr(begin, end - begin), local_markers,
            {.parse_added_tokens = options.parse_added_tokens && !ordinary,
             .max_tokens         = options.max_tokens - base},
            ordinary ? std::span<const ByteSpan>{} : std::span(local_literals));
        result.input_ids.insert(result.input_ids.end(), segment.input_ids.begin(),
                                segment.input_ids.end());
        // A segment that exhausted the budget has no proven complete frontiers.
        if (result.input_ids.size() == options.max_tokens) return false;
        for (std::size_t i = 0; i < local_markers.size(); ++i) {
            auto frontier = segment.boundaries[i];
            if (frontier.exact_frontier) *frontier.exact_frontier += base;
            frontier.stable_frontier += base;
            result.boundaries[markers[first + i].index] = frontier;
        }
        begin = end;
        return true;
    };
    for (const auto end : segment_boundaries) {
        if (end != begin && end != text.size() && !append_segment(end)) return result;
    }
    (void)append_segment(text.size());
    return result;
}

std::string Tokenizer::decode(std::span<const int> ids, DecodeOptions options) const {
    std::string text;
    const std::size_t terminal_stop_index =
        (!ids.empty() && is_stop_token_id(options.stop_token_ids, ids.back())) ? ids.size() - 1
                                                                               : ids.size();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        const int id = ids[i];
        if (i == terminal_stop_index) { continue; }
        text += decode_token_bytes(id, options.skip_special_tokens);
    }
    uni::validate_utf8(text, "Tokenizer::decode reconstructed output");
    return text;
}

DecodedTokenView Tokenizer::decoded_token(int id) const {
    if (id < 0) {
        throw std::invalid_argument("Tokenizer::decode received negative token id " +
                                    std::to_string(id));
    }
    const auto index = static_cast<std::size_t>(id);
    if (index >= decoded_token_bytes_.size() || index >= valid_token_ids_.size() ||
        !valid_token_ids_.test(index)) {
        throw std::out_of_range("Tokenizer::decode token id " + std::to_string(id) +
                                " is outside loaded vocabulary");
    }
    return DecodedTokenView{.bytes   = decoded_token_bytes_[index],
                            .special = special_token_ids_[index]};
}

std::string_view Tokenizer::decode_token_bytes(int id, bool skip_special_tokens) const {
    const DecodedTokenView token = decoded_token(id);
    return skip_special_tokens && token.special ? std::string_view{} : token.bytes;
}

bool Tokenizer::is_special_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < special_token_ids_.size() &&
           special_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::is_valid_token(int id) const noexcept {
    return id >= 0 && static_cast<std::size_t>(id) < valid_token_ids_.size() &&
           valid_token_ids_[static_cast<std::size_t>(id)];
}

bool Tokenizer::has_exact_token_domain(std::size_t size) const noexcept {
    return valid_token_ids_.size() == size && valid_token_ids_.count() == size;
}


std::string Utf8IncrementalDecoder::feed_bytes(std::string_view raw) {
    if (raw.empty()) return {};
    pending_.append(raw);
    std::string out;
    out.reserve(pending_.size());

    std::size_t i       = 0;
    const std::size_t n = pending_.size();
    while (i < n) {
        const unsigned char b0 = static_cast<unsigned char>(pending_[i]);
        if (b0 < 0x80U) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }
        std::size_t expected = 0;
        if ((b0 & 0xE0U) == 0xC0U) {
            if (b0 < 0xC2U) {
                out.append("\xEF\xBF\xBD");
                ++i;
                continue;
            }
            expected = 2;
        } else if ((b0 & 0xF0U) == 0xE0U) {
            expected = 3;
        } else if ((b0 & 0xF8U) == 0xF0U) {
            if (b0 > 0xF4U) {
                out.append("\xEF\xBF\xBD");
                ++i;
                continue;
            }
            expected = 4;
        } else {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }

        const std::size_t avail = std::min(expected, n - i);
        bool valid_prefix       = true;
        for (std::size_t k = 1; k < avail; ++k) {
            const unsigned char bk = static_cast<unsigned char>(pending_[i + k]);
            if ((bk & 0xC0U) != 0x80U) {
                valid_prefix = false;
                break;
            }
            if (k == 1) {
                if (expected == 3 && ((b0 == 0xE0U && bk < 0xA0U) || (b0 == 0xEDU && bk >= 0xA0U)))
                    valid_prefix = false;
                if (expected == 4 && ((b0 == 0xF0U && bk < 0x90U) || (b0 == 0xF4U && bk >= 0x90U)))
                    valid_prefix = false;
                if (!valid_prefix) break;
            }
        }
        if (!valid_prefix) {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (avail < expected) break;
        out.append(pending_, i, expected);
        i += expected;
    }

    pending_.erase(0, i);
    return out;
}

std::string Utf8IncrementalDecoder::feed_token(const Tokenizer& tokenizer, TokenId id,
                                               bool skip_special_tokens) {
    if (!tokenizer.is_valid_token(id)) return {};
    return feed_bytes(tokenizer.decode_token_bytes(id, skip_special_tokens));
}

std::string Utf8IncrementalDecoder::feed_tokens(const Tokenizer& tokenizer,
                                                std::span<const TokenId> ids,
                                                bool skip_special_tokens) {
    std::string out;
    for (TokenId id : ids) {
        if (!tokenizer.is_valid_token(id)) continue;
        out.append(feed_bytes(tokenizer.decode_token_bytes(id, skip_special_tokens)));
    }
    return out;
}

std::string Utf8IncrementalDecoder::finish() {
    if (pending_.empty()) return {};
    pending_.clear();
    return "\xEF\xBF\xBD";
}

} // namespace ninfer::text
