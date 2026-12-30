#pragma once

#include "ninfer/text/byte_span.h"
#include "ninfer/core/bitset.h"
#include "ninfer/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninfer::text {

struct EncodeOptions {
    bool parse_added_tokens = true;
    std::size_t max_tokens  = std::numeric_limits<std::size_t>::max();
};

struct DecodeOptions {
    bool skip_special_tokens = false;
    std::vector<TokenId> stop_token_ids;
};

struct AddedToken {
    TokenId id = -1;
    std::string content;
    bool single_word = false;
    bool lstrip      = false;
    bool rstrip      = false;
    bool normalized  = false;
    bool special     = false;
};

struct DecodedTokenView {
    std::string_view bytes;
    bool special = false;
};

struct TokenizerResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    // Preserve added-token encoding while exposing model framing to byte decoders.
    std::span<const std::string_view> visible_added_tokens = {};
};

struct BpeMergeRule {
    int rank   = 0;
    int result = -1;
};

struct BpeMergeEntry {
    std::uint64_t key = 0;
    int rank          = 0;
    int result        = -1;
};

enum class BpeSplit : std::uint8_t { LetterMarkDigit1, LetterDigit1, LetterDigit3, O200k, DeepSeek };

struct BpePipeline {
    bool normalize_nfc = false;
    BpeSplit split     = BpeSplit::LetterMarkDigit1;
    bool ignore_merges = false;
};

struct TokenBytesHash {
    using is_transparent = void;

    std::size_t operator()(std::string_view bytes) const noexcept {
        return std::hash<std::string_view>{}(bytes);
    }
};

using TokenBytesMap = std::unordered_map<std::string, int, TokenBytesHash, std::equal_to<>>;

// Merge table of the BPE encoder, open addressed with linear probing.
//
// Every adjacent symbol pair of every word is looked up here, and the lookup dominates
// Tokenizer::encode, so the table is stored flat: one power-of-two array of 16-byte entries
// instead of a bucket array plus one heap node per rule. A hit reads a single cache line
// rather than following a pointer chase, and the whole structure is smaller than the
// equivalent std::unordered_map even at a load factor below one half.
//
// The invariant that makes an empty slot recognisable is result < 0. Token ids come from
// parse_token_id, which rejects anything negative, so a stored rule always has result >= 0.
class BpeMergeTable {
public:
    // Sizes the table for rule_count rules. Capacity is the smallest power of two above
    // twice that count, so at least half of the slots stay empty and every probe chain ends.
    void reset(std::size_t rule_count) {
        std::size_t capacity = 1;
        while (capacity < rule_count * 2U) { capacity <<= 1U; }
        slots_.assign(capacity, BpeMergeEntry{});
        mask_ = capacity - 1U;
    }

    // Returns false when the key is already present, which is how the loader detects a
    // duplicate pair in model.merges.
    bool insert(std::uint64_t key, BpeMergeRule rule) {
        std::uint64_t index = mix(key) & mask_;
        while (slots_[index].result >= 0) {
            if (slots_[index].key == key) { return false; }
            index = (index + 1U) & mask_;
        }
        slots_[index] = BpeMergeEntry{.key = key, .rank = rule.rank, .result = rule.result};
        return true;
    }

    [[nodiscard]] const BpeMergeEntry* find(std::uint64_t key) const noexcept {
        std::uint64_t index = mix(key) & mask_;
        while (true) {
            const BpeMergeEntry& entry = slots_[index];
            if (entry.result < 0) { return nullptr; }
            if (entry.key == key) { return &entry; }
            index = (index + 1U) & mask_;
        }
    }

private:
    // splitmix64 finalizer. A key is two token ids packed into one word, so its low bits
    // alone would cluster badly across a power-of-two slot count.
    static std::uint64_t mix(std::uint64_t key) noexcept {
        key += 0x9e3779b97f4a7c15ULL;
        key = (key ^ (key >> 30U)) * 0xbf58476d1ce4e5b9ULL;
        key = (key ^ (key >> 27U)) * 0x94d049bb133111ebULL;
        return key ^ (key >> 31U);
    }

    // One empty slot by default, so find() on a default-constructed table terminates.
    std::vector<BpeMergeEntry> slots_ = std::vector<BpeMergeEntry>(1);
    std::uint64_t mask_               = 0;
};

struct TokenBoundaryResult {
    // exact_frontier is present when the byte marker is also a boundary in the complete token
    // stream. stable_frontier retains only a normalization- and pre-tokenization-complete prefix.
    std::optional<std::size_t> exact_frontier;
    std::size_t stable_frontier = 0;
};

struct BoundaryEncodedText {
    std::vector<TokenId> input_ids;
    std::vector<TokenBoundaryResult> boundaries;
};

class Tokenizer {
public:
    explicit Tokenizer(TokenizerResources resources);

    std::vector<TokenId> encode(std::string_view text, EncodeOptions options = {}) const;
    // Literal spans suppress added-token recognition without splitting normalization/BPE runs.
    BoundaryEncodedText
    encode_with_boundaries(std::string_view text, std::span<const std::size_t> byte_boundaries,
                           EncodeOptions options                         = {},
                           std::span<const text::ByteSpan> literal_spans = {}) const;
    // Segment cuts restart normalization, BPE and added-token matching. Byte markers still
    // refer to the full input, and their frontiers retain the caller's order.
    BoundaryEncodedText encode_segmented_with_boundaries(
        std::string_view text, std::span<const std::size_t> byte_boundaries,
        std::span<const std::size_t> segment_boundaries, EncodeOptions options = {},
        std::span<const text::ByteSpan> literal_spans = {}) const;
    std::string decode(std::span<const TokenId> ids, DecodeOptions options = {}) const;
    [[nodiscard]] DecodedTokenView decoded_token(TokenId id) const;
    [[nodiscard]] std::string_view decode_token_bytes(TokenId id,
                                                      bool skip_special_tokens = false) const;

    [[nodiscard]] std::size_t vocab_size() const noexcept { return decoded_token_bytes_.size(); }

    [[nodiscard]] bool is_special_token(TokenId id) const noexcept;
    [[nodiscard]] bool is_valid_token(TokenId id) const noexcept;
    [[nodiscard]] bool has_exact_token_domain(std::size_t size) const noexcept;

private:
    std::vector<std::string> decoded_token_bytes_;
    SmallBitSet<> valid_token_ids_;
    SmallBitSet<> special_token_ids_;
    BpePipeline pipeline_;
    TokenBytesMap whole_token_ids_;
    BpeMergeTable bpe_merge_rules_;
    std::array<int, 256> byte_token_ids_{};
    std::vector<AddedToken> added_tokens_;
    std::array<std::vector<std::size_t>, 256> added_token_candidates_;
};


// Never-throwing incremental UTF-8 stream decoder for byte-level BPE token streams.
// Buffers incomplete 1..3-byte multi-byte UTF-8 tails across token boundaries and emits U+FFFD
// only for genuinely ill-formed byte sequences or truncated tails on finish().
// Zero-allocation UTF-8 validation.
[[nodiscard]] bool is_valid_utf8(std::string_view text) noexcept;

class Utf8IncrementalDecoder {
public:
    [[nodiscard]] std::string feed_bytes(std::string_view raw);
    [[nodiscard]] std::string feed_token(const Tokenizer& tokenizer, TokenId id,
                                         bool skip_special_tokens = true);
    [[nodiscard]] std::string feed_tokens(const Tokenizer& tokenizer,
                                          std::span<const TokenId> ids,
                                          bool skip_special_tokens = true);
    [[nodiscard]] std::string finish();
    void reset() noexcept { pending_.clear(); }
    [[nodiscard]] bool has_pending_bytes() const noexcept { return !pending_.empty(); }

private:
    std::string pending_;
};

} // namespace ninfer::text
