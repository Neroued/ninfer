#pragma once

#include "ops/common/host/operands.h"
#include "ops/gated_residual/mix/fp8/kernel/input.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/dispatch.h"
#include "ops/gated_residual/mix/fp8/rtx5090/plan.h"
#include "ops/gated_residual/mix/fp8/rtx5090/small.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/vector.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninfer::ops::detail::hc::mix::fp8 {

template <class F>
decltype(auto) with_injection(bool injection, F&& f) {
    if (injection) return f.template operator()<true>();
    return f.template operator()<false>();
}

inline int encoded_columns(int m, int tile) {
    const auto rounded = common::round_up(std::int64_t(m), std::int64_t(tile));
    // Use the generic MMA tail if the rounded int32 extent is unrepresentable.
    return rounded <= std::numeric_limits<int>::max() ? int(rounded) : m;
}

template <class G>
int up_columns(Plan p, int m) {
    if (!p.up_a8() || p.grouped_up() || p.fused_row()) return m;
    return encoded_columns(m, G::with_up(p.up, [&]<class S>() { return int(S::kBlockTokens); }));
}

struct SegmentedStorage {
    int controls;
    std::size_t partial_bytes;
};

template <class G>
SegmentedStorage segmented_storage(Plan p, int m, bool injection) {
    if (p.down != DownSchedule::A8Segmented) return {};
    return G::with_segments(p, m, injection, [m]<class S, int Columns, UpEncoding, bool Inject>() {
        return SegmentedStorage{down_control_elements<S>(m, Inject),
                                SmallDownSchedule<S, Columns>::kPartialBytes *
                                    common::div_up(m, Columns)};
    });
}

template <class G>
Layout layout_for(Plan p, int m, SegmentedStorage segmented) {
    LayoutBuilder b;
    LayoutRegion u, codes, scales, partials;
    if (!p.grouped_up() && !p.fused_row())
        u = b.add(common::operand::bytes(std::uint64_t(G::kRank) * m, 2, "hc_mix"), 256, "HC u");
    if (p.down_a8() || p.up_a8()) {
        const int columns = up_columns<G>(p, m);
        const auto code_bytes =
            std::max(p.down_a8() ? fp8_a8_checked_bytes(m, G::kTotal) : std::size_t(0),
                     p.up_a8() ? fp8_a8_checked_bytes(columns, G::kRank) : std::size_t(0));
        codes                = b.add(code_bytes, 256, "HC A8 codes");
        constexpr int groups = G::kRank / G::kUpGroup;
        const auto scale_bytes =
            p.down == DownSchedule::A8Segmented
                ? (std::size_t(segmented.controls) + (p.up_a8() ? std::size_t(m) * groups : 0)) *
                      sizeof(float)
            : p.grouped_up() ? std::size_t(m) * groups * sizeof(float)
                             : fp8_a8_checked_bytes(std::max(m, columns), sizeof(float));
        scales = b.add(scale_bytes, 256, "HC A8 scales");
    }
    int parts = 0;
    if (p.down == DownSchedule::SplitVector)
        parts = G::with_vector(m, p.grouped_up(),
                               [&]<int, class, int Parts, UpEncoding>() { return Parts; });
    if (p.down == DownSchedule::A16Split) {
        if constexpr (G::kA16Parts == 0) throw std::logic_error("invalid HC A16 split schedule");
        parts = G::kA16Parts;
    }
    std::size_t partial_bytes = segmented.partial_bytes;
    if (parts) {
        partial_bytes = common::operand::bytes(std::uint64_t(parts) * m * (G::kRank + G::kStreams),
                                               sizeof(float), "hc_mix");
    } else if (p.down_a8() && p.down != DownSchedule::A8Segmented) {
        partial_bytes = G::with_down(p.down, [&]<class S>() -> std::size_t {
            if constexpr (requires { S::kPartialBytes; }) return S::kPartialBytes;
            return 0;
        });
    }
    if (partial_bytes) partials = b.add(partial_bytes, 256, "HC down partials");
    return {u, codes, scales, partials, b.finish(1)};
}

template <class G>
std::size_t capacity_for(LinearPolicy down, LinearPolicy up, bool injection, int first, int last) {
    const auto bytes_at = [&](int m) {
        const auto p = G::select(down, up, m);
        return layout_for<G>(p, m, segmented_storage<G>(p, m, injection)).bytes;
    };
    auto bytes = bytes_at(last);
    // A change in route or partition count can lower the next workspace requirement.
    for (const int boundary : G::kCapacityBoundaries)
        if (first <= boundary && boundary < last) bytes = std::max(bytes, bytes_at(boundary));
    return bytes;
}

inline const __nv_bfloat16* injection_weight(Weights w) {
    return w.injection ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr;
}

template <class G, int Columns, bool Encode, bool Injection>
void launch_encoded_segments(const Weight& weight, int m, float* j, Fp8A8Workspace down,
                             __nv_bfloat16* u, Fp8A8Workspace up, cudaStream_t stream) {
    using D = SmallDownSchedule<G, Columns>;
    const Fp8TmaDescriptors maps{fp8_tma_map(down.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
                                 fp8_tma_map(static_cast<const std::uint8_t*>(weight.qdata),
                                             G::kRank, G::kTotal, D::kBlockRows, D::kBlockK)};
    constexpr auto kernel = down_small<G, Columns>;
    const int bytes       = common::prepare_shared<D::kSharedBytes, kernel, true>();
    const dim3 grid(G::kRank / D::kBlockRows * G::kSegmentPartitions,
                    G::kTokenMajorPartials ? common::div_up(m, Columns) : 1);
    kernel<<<grid, D::kThreads, bytes, stream>>>(maps, down.partials);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(
        pdl::launch_dependent({dim3(G::kRank / G::kUpGroup, m), dim3(G::kUpGroup), 0, stream},
                              finish_small_down<G, true, Encode, Injection, Columns>, down.partials,
                              static_cast<const __nv_bfloat16*>(weight.scales), down.scales, u,
                              up.codes, up.scales, j, m));
    CUDA_CHECK(cudaGetLastError());
}

template <class G, int Columns, UpEncoding Encoding, bool Injection>
void launch_segmented(Weights w, const __nv_bfloat16* z, int m, float* j, Scratch s,
                      cudaStream_t stream) {
    static_assert(Encoding != UpEncoding::Row);
    if constexpr (Encoding == UpEncoding::FusedRow)
        static_assert(G::kRank == G::kUpGroup, "row MMA requires one activation scale per token");
    encode_segments<G, Injection>
        <<<dim3(m, G::kSegmentPartitions), G::kSegmentThreads, 0, stream>>>(
            z, injection_weight(w), s.encoded.codes, s.encoded.scales, m);
    CUDA_CHECK(cudaGetLastError());

    Fp8A8Workspace up{s.encoded.codes, s.encoded.scales + down_control_elements<G>(m, Injection)};
    launch_encoded_segments<G, Columns, Encoding != UpEncoding::None, Injection>(
        w.down.weight, m, j, s.encoded, s.u, up, stream);
}

template <class G, int Parts, bool Encoded>
void launch_finish_down(const Weight& down, float* j, Scratch s, int m, cudaStream_t stream) {
    with_injection(j != nullptr, [&]<bool Injection>() {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(G::kRank / G::kUpGroup, m), dim3(G::kUpGroup), 0, stream},
            finish_small_down<G, false, Encoded, Injection, 32, Parts>, s.encoded.partials,
            static_cast<const __nv_bfloat16*>(down.scales), static_cast<const float*>(nullptr), s.u,
            s.encoded.codes, s.encoded.scales, j, m));
    });
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void launch_split_vector(Weights w, const __nv_bfloat16* z, int m, float* j, Scratch s, Plan p,
                         cudaStream_t stream) {
    G::with_vector(m, p.grouped_up(), [&]<int Columns, class V, int Parts, UpEncoding Encoding>() {
        down_vector<G, Columns, V, Parts>
            <<<dim3(G::kRank / (4 * V::kRows) + (j ? 1 : 0), 1, Parts), 128, 0, stream>>>(
                z, static_cast<const std::uint8_t*>(w.down.weight.qdata), injection_weight(w),
                s.encoded.partials, m);
        CUDA_CHECK(cudaGetLastError());
        launch_finish_down<G, Parts, Encoding == UpEncoding::Group>(w.down.weight, j, s, m, stream);
    });
}

template <class G, bool Normalize = false>
void launch_grouped_up(const Weight& up, UpOutput output, Scratch s, int controls,
                       cudaStream_t stream) {
    const auto submit = [&]<int Tokens>() {
        using S               = GroupedUpSchedule<G, Tokens>;
        constexpr auto kernel = grouped_up_kernel<G, Tokens, Normalize>;
        const int bytes       = common::prepare_shared<S::kSharedBytes, kernel>();
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(G::kTotal / S::kBlockRows), dim3(S::kThreads), std::size_t(bytes), stream},
            kernel, s.encoded.codes, s.encoded.scales + controls,
            static_cast<const std::uint8_t*>(up.qdata),
            static_cast<const __nv_bfloat16*>(up.scales), output));
    };
    if (output.columns <= 16)
        submit.template operator()<16>();
    else
        submit.template operator()<32>();
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void launch_down_a8(const Weight& w, int m, Scratch s, DownSchedule down, cudaStream_t stream) {
    const auto a = fp8_a8_operands(w, s.encoded, m);
    G::with_down(down, [&]<class S>() {
        launch_fp8_a8_tma_mma<S>(a, LinearBf16Output{s.u, G::kRank}, DownEpilogue{}, stream,
                                 s.encoded.partials);
    });
}

template <class G>
Fp8A8Operands row_up_operands(const Weight& up, int m, Scratch s, Plan p, int controls,
                              cudaStream_t stream) {
    const int columns = up_columns<G>(p, m);
    if (p.fused_row()) {
        s.encoded.scales += controls;
    } else {
        encode_up<G, G::kUpQuantThreads>
            <<<columns, G::kUpQuantThreads, 0, stream>>>(s.u, s.encoded.codes, s.encoded.scales, m);
        CUDA_CHECK(cudaGetLastError());
    }
    return fp8_a8_operands(up, s.encoded, columns);
}

template <class G>
void launch_up_vector(Fp8A16Operands a, UpOutput output, cudaStream_t stream) {
    const auto submit = [&]<int Columns>() {
        CUDA_CHECK(pdl::launch_dependent({dim3(G::kWidth / 4), dim3(128), 0, stream},
                                         up_vector<G, Columns>, a, output));
    };
    if (output.columns == 1)
        submit.template operator()<1>();
    else if (output.columns == 2)
        submit.template operator()<2>();
    else
        submit.template operator()<4>();
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninfer::ops::detail::hc::mix::fp8
