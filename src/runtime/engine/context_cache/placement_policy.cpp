#include "runtime/engine/context_cache/placement_policy.h"

#include "core/math_util.h"

#include <algorithm>
#include <stdexcept>

namespace ninfer::runtime {
namespace {

// Portable 128-bit token accumulator. The sum of two uint64 peaks needs 65 bits;
// MSVC has no __int128, so the pair travels as explicit (high, low) limbs with the
// same ordering and arithmetic the __int128 code performed.
struct WideTokens {
    std::uint64_t low  = 0;
    std::uint64_t high = 0; // at most a few units here: sums of token counts

    WideTokens(std::uint64_t value = 0) : low(value) {}

    friend WideTokens operator+(WideTokens left, std::uint64_t right) {
        const std::uint64_t sum = left.low + right;
        left.high += sum < left.low ? 1U : 0U;
        left.low = sum;
        return left;
    }

    friend WideTokens operator*(const WideTokens& value, std::uint64_t scale) {
        WideTokens result;
        std::uint64_t carry = 0;
        result.low  = core::u128_mul(value.low, scale, &carry);
        result.high = value.high * scale + carry;
        return result;
    }

    friend bool operator<(const WideTokens& a, const WideTokens& b) {
        return a.high != b.high ? a.high < b.high : a.low < b.low;
    }
    friend bool operator==(const WideTokens& a, const WideTokens& b) {
        return a.high == b.high && a.low == b.low;
    }
};

struct Choice {
    std::size_t candidate;
    const PlacementLoad* load;
    WideTokens peak;
    bool balanced = false;
};

} // namespace

std::vector<std::size_t> order_placements(std::span<const PlacementLoad> loads,
                                          std::span<const PlacementCandidate> candidates,
                                          std::uint64_t request_tokens, PlacementId first_tie) {
    WideTokens current_peak;
    for (auto it = loads.begin(); it != loads.end(); ++it) {
        if (std::any_of(loads.begin(), it, [&](const auto& previous) {
                return previous.placement == it->placement;
            })) {
            throw std::invalid_argument("placement loads contain a duplicate placement");
        }
        if (current_peak < WideTokens(it->tokens)) current_peak = WideTokens(it->tokens);
    }

    std::vector<Choice> choices;
    choices.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        const auto load       = std::find_if(loads.begin(), loads.end(), [&](const auto& value) {
            return value.placement == candidate.placement;
        });
        if (load == loads.end()) {
            throw std::invalid_argument("placement candidate has no load entry");
        }
        if (!candidate.feasible) continue;
        const WideTokens peak = WideTokens(load->tokens) + request_tokens;
        if (current_peak < peak) choices.push_back({i, &*load, peak});
        else choices.push_back({i, &*load, current_peak});
    }
    if (choices.empty()) return {};

    const auto minimum =
        std::min_element(choices.begin(), choices.end(), [](const auto& a, const auto& b) {
            return a.peak < b.peak;
        })->peak;
    for (auto& choice : choices) choice.balanced = !(minimum * 3U < choice.peak * 2U);
    std::stable_sort(choices.begin(), choices.end(), [&](const Choice& a, const Choice& b) {
        if (a.balanced != b.balanced) return a.balanced;
        if (!a.balanced && !(a.peak == b.peak)) return a.peak < b.peak;
        const auto a_prefix = candidates[a.candidate].local_prefix_tokens;
        const auto b_prefix = candidates[b.candidate].local_prefix_tokens;
        if (a_prefix != b_prefix) return a_prefix > b_prefix;
        if (a.load->tokens != b.load->tokens) return a.load->tokens < b.load->tokens;
        if (a.load->requests != b.load->requests) return a.load->requests < b.load->requests;
        const auto a_rotation = std::uint32_t(a.load->placement.value - first_tie.value);
        const auto b_rotation = std::uint32_t(b.load->placement.value - first_tie.value);
        return a_rotation < b_rotation;
    });

    std::vector<std::size_t> result;
    result.reserve(choices.size());
    for (const auto& choice : choices) result.push_back(choice.candidate);
    return result;
}

} // namespace ninfer::runtime