#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>

namespace ninfer {

// Compact word-addressed dynamic bitset with stack-inline small-buffer optimization.
// Replaces std::vector<bool> everywhere: exposes uint64_t words for single-instruction 64-bit
// scanning (std::countr_zero / std::popcount), bitwise intersection, and contiguous run search.
template <std::size_t InlineWords = 4>
class SmallBitSet {
    static_assert(InlineWords >= 1, "SmallBitSet requires at least 1 inline 64-bit word");

public:
    SmallBitSet() noexcept = default;

    explicit SmallBitSet(std::size_t num_bits, bool initial = false) {
        resize(num_bits, initial);
    }

    SmallBitSet(const SmallBitSet& other) { copy_from(other); }

    SmallBitSet& operator=(const SmallBitSet& other) {
        if (this != &other) copy_from(other);
        return *this;
    }

    SmallBitSet(SmallBitSet&& other) noexcept
        : num_bits_(other.num_bits_),
          word_count_(other.word_count_),
          inline_(other.inline_),
          heap_(std::move(other.heap_)) {
        other.num_bits_   = 0;
        other.word_count_ = 0;
    }

    SmallBitSet& operator=(SmallBitSet&& other) noexcept {
        if (this != &other) {
            num_bits_         = other.num_bits_;
            word_count_       = other.word_count_;
            inline_           = other.inline_;
            heap_             = std::move(other.heap_);
            other.num_bits_   = 0;
            other.word_count_ = 0;
        }
        return *this;
    }

    ~SmallBitSet() = default;

    [[nodiscard]] std::size_t size() const noexcept { return num_bits_; }
    [[nodiscard]] bool empty() const noexcept { return num_bits_ == 0; }
    [[nodiscard]] std::size_t word_count() const noexcept { return word_count_; }
    [[nodiscard]] bool is_inline() const noexcept { return heap_ == nullptr; }

    [[nodiscard]] std::span<std::uint64_t> words() noexcept {
        return {word_data(), word_count_};
    }

    [[nodiscard]] std::span<const std::uint64_t> words() const noexcept {
        return {word_data(), word_count_};
    }

    void clear() noexcept {
        num_bits_   = 0;
        word_count_ = 0;
        heap_.reset();
    }

    void assign(std::size_t num_bits, bool value) {
        resize(num_bits, false);
        fill(value);
    }

    void fill(bool value) noexcept {
        if (word_count_ == 0) return;
        std::uint64_t* w         = word_data();
        const std::uint64_t word = value ? ~std::uint64_t{0} : std::uint64_t{0};
        std::fill(w, w + word_count_, word);
        mask_tail();
    }

    void resize(std::size_t new_bits, bool fill_value = false) {
        const std::size_t old_bits  = num_bits_;
        const std::size_t new_words = words_for_bits(new_bits);
        if (new_words > InlineWords) {
            if (!heap_ || new_words > word_count_) {
                auto nh                = std::make_unique<std::uint64_t[]>(new_words);
                const std::size_t copy = std::min(word_count_, new_words);
                if (copy > 0) std::copy_n(word_data(), copy, nh.get());
                if (new_words > copy) {
                    std::fill(nh.get() + copy, nh.get() + new_words,
                              fill_value ? ~std::uint64_t{0} : std::uint64_t{0});
                }
                heap_ = std::move(nh);
            }
        } else {
            if (heap_) {
                if (new_words > 0) std::copy_n(heap_.get(), std::min(word_count_, new_words), inline_.data());
                heap_.reset();
            }
            if (new_words > word_count_) {
                std::fill(inline_.data() + word_count_, inline_.data() + new_words,
                          fill_value ? ~std::uint64_t{0} : std::uint64_t{0});
            }
        }

        // Fill newly exposed bits inside the previous partial tail word if growing with true.
        if (new_bits > old_bits && fill_value && (old_bits % 64U) != 0) {
            const std::size_t old_last_word = old_bits / 64U;
            const std::uint64_t keep_mask   = (std::uint64_t{1} << (old_bits % 64U)) - 1U;
            word_data()[old_last_word] |= ~keep_mask;
        }

        num_bits_   = new_bits;
        word_count_ = new_words;
        mask_tail();
    }

    void set(std::size_t idx) noexcept {
        word_data()[idx / 64U] |= (std::uint64_t{1} << (idx % 64U));
    }

    void reset(std::size_t idx) noexcept {
        word_data()[idx / 64U] &= ~(std::uint64_t{1} << (idx % 64U));
    }

    void set(std::size_t idx, bool value) noexcept {
        if (value) set(idx);
        else reset(idx);
    }

    [[nodiscard]] bool test(std::size_t idx) const noexcept {
        return (word_data()[idx / 64U] & (std::uint64_t{1} << (idx % 64U))) != 0;
    }

    [[nodiscard]] bool operator[](std::size_t idx) const noexcept { return test(idx); }

    [[nodiscard]] bool any() const noexcept {
        const std::uint64_t* w = word_data();
        for (std::size_t i = 0; i < word_count_; ++i) {
            if (w[i] != 0) return true;
        }
        return false;
    }

    [[nodiscard]] bool none() const noexcept { return !any(); }

    [[nodiscard]] std::size_t count() const noexcept {
        const std::uint64_t* w = word_data();
        std::size_t total      = 0;
        for (std::size_t i = 0; i < word_count_; ++i) {
            total += static_cast<std::size_t>(std::popcount(w[i]));
        }
        return total;
    }

    void and_with(const SmallBitSet& other) noexcept {
        std::uint64_t* dst       = word_data();
        const std::uint64_t* src = other.word_data();
        const std::size_t n      = std::min(word_count_, other.word_count_);
        for (std::size_t i = 0; i < n; ++i) dst[i] &= src[i];
        for (std::size_t i = n; i < word_count_; ++i) dst[i] = 0;
    }

    void or_with(const SmallBitSet& other) noexcept {
        std::uint64_t* dst       = word_data();
        const std::uint64_t* src = other.word_data();
        const std::size_t n      = std::min(word_count_, other.word_count_);
        for (std::size_t i = 0; i < n; ++i) dst[i] |= src[i];
        mask_tail();
    }

    [[nodiscard]] std::optional<std::size_t> find_first_set() const noexcept {
        const std::uint64_t* w = word_data();
        for (std::size_t i = 0; i < word_count_; ++i) {
            if (w[i] != 0) {
                const std::size_t idx = i * 64U + static_cast<std::size_t>(std::countr_zero(w[i]));
                if (idx < num_bits_) return idx;
            }
        }
        return std::nullopt;
    }

    // Invokes fn(std::size_t bit_index) for every set bit in ascending order.
    template <typename Fn>
    void for_each_set(Fn&& fn) const {
        const std::uint64_t* w = word_data();
        for (std::size_t i = 0; i < word_count_; ++i) {
            std::uint64_t bits = w[i];
            while (bits != 0) {
                const std::size_t bit = static_cast<std::size_t>(std::countr_zero(bits));
                const std::size_t idx = i * 64U + bit;
                if (idx < num_bits_) fn(idx);
                bits &= (bits - 1U);
            }
        }
    }

    // Finds the lowest starting index of `run_len` contiguous set (1) bits.
    [[nodiscard]] std::optional<std::size_t> find_first_set_run(std::size_t run_len) const noexcept {
        if (run_len == 0 || run_len > num_bits_) return std::nullopt;
        if (run_len == 1) return find_first_set();
        const std::uint64_t* w = word_data();
        std::size_t cur_start  = 0;
        std::size_t cur_len    = 0;
        for (std::size_t wi = 0; wi < word_count_; ++wi) {
            const std::uint64_t bits = w[wi];
            if (bits == 0) {
                cur_len = 0;
                continue;
            }
            if (bits == ~std::uint64_t{0}) {
                if (cur_len == 0) cur_start = wi * 64U;
                cur_len += 64U;
                if (cur_len >= run_len && cur_start + run_len <= num_bits_) return cur_start;
                continue;
            }
            const std::size_t base  = wi * 64U;
            const std::size_t limit = std::min<std::size_t>(64U, num_bits_ - base);
            for (std::size_t b = 0; b < limit; ++b) {
                if ((bits & (std::uint64_t{1} << b)) != 0) {
                    if (cur_len == 0) cur_start = base + b;
                    if (++cur_len >= run_len) return cur_start;
                } else {
                    cur_len = 0;
                }
            }
        }
        return std::nullopt;
    }

private:
    static constexpr std::size_t words_for_bits(std::size_t bits) noexcept {
        return (bits + 63U) / 64U;
    }

    std::uint64_t* word_data() noexcept { return heap_ ? heap_.get() : inline_.data(); }
    const std::uint64_t* word_data() const noexcept { return heap_ ? heap_.get() : inline_.data(); }

    void mask_tail() noexcept {
        if (word_count_ == 0) return;
        const std::size_t rem = num_bits_ % 64U;
        if (rem != 0) {
            word_data()[word_count_ - 1U] &= (std::uint64_t{1} << rem) - 1U;
        }
    }

    void copy_from(const SmallBitSet& other) {
        num_bits_   = other.num_bits_;
        word_count_ = other.word_count_;
        if (other.heap_) {
            heap_ = std::make_unique<std::uint64_t[]>(word_count_);
            std::copy_n(other.heap_.get(), word_count_, heap_.get());
        } else {
            heap_.reset();
            inline_ = other.inline_;
        }
    }

    std::size_t num_bits_   = 0;
    std::size_t word_count_ = 0;
    std::array<std::uint64_t, InlineWords> inline_{};
    std::unique_ptr<std::uint64_t[]> heap_{};
};

} // namespace ninfer
