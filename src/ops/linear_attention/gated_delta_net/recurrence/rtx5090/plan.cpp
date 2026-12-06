#include "ops/linear_attention/gated_delta_net/recurrence/plan.h"

#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <limits>

namespace ninfer::ops::detail::gated_delta_net {
bool uses_register_direct(int, int) { return true; }

int first_chunked_tokens(int qk_heads, int value_heads) {
    return qk_heads == 16 && value_heads == 32 ? 4 : 16;
}

int first_solo_chunk_tokens(int qk_heads, int value_heads, int batch) {
    if (qk_heads == 16 && value_heads == 32 && batch >= 8) return 6;
    return first_chunked_tokens(qk_heads, value_heads);
}

int max_packed_window_chunks(int /*qk_heads*/, int /*value_heads*/) { return INT_MAX; }

int select_ragged_value_tile(int /*qk_heads*/, int value_heads, int tokens, int segments,
                             int total_chunks, int multiprocessor_count) {
    struct Stripe {
        int width, resident, one_ns, full_ns;
    };

    // 5090, four-stage packets. Nsight's limiting residency is shared memory for
    // every width. Service times include competition between CTAs on the same SM.
    // They are measured per 16-token chunk at T=1024, with one and two CTAs per SM.
    constexpr std::array stripes{Stripe{8, 2, 463, 621}, Stripe{16, 2, 486, 812},
                                 Stripe{32, 2, 530, 912}, Stripe{64, 1, 884, 884}};
    const auto time = [multiprocessor_count](double blocks, Stripe stripe) {
        const auto capacity  = std::int64_t(multiprocessor_count) * stripe.resident;
        const auto remainder = std::fmod(blocks, double(capacity));
        double ns            = std::floor(blocks / capacity) * stripe.full_ns;
        if (remainder) {
            ns += stripe.one_ns;
            if (remainder > multiprocessor_count)
                ns += double(remainder - multiprocessor_count) / multiprocessor_count *
                      (stripe.full_ns - stripe.one_ns);
        }
        return ns;
    };
    int best      = 32;
    double lowest = std::numeric_limits<double>::infinity();
    for (const Stripe stripe : stripes) {
        const auto rows = std::int64_t(value_heads) * (kStateDim / stripe.width);
        const double work =
            std::max(time(double(rows) * segments, stripe) * total_chunks / segments,
                     time(rows, stripe) * chunked::chunk_count(tokens));
        if (work < lowest) {
            best   = stripe.width;
            lowest = work;
        }
    }
    return best;
}
} // namespace ninfer::ops::detail::gated_delta_net
