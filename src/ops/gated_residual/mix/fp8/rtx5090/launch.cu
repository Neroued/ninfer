#include "ops/gated_residual/mix/fp8/kernel/output.cuh"
#include "ops/gated_residual/mix/fp8/kernel/input.cuh"
#include "vector.cuh"
#include "ops/linear/kernels/fp8/fp8_template_launch.cuh"
#include "ops/common/host/operands.h"
#include "small.cuh"
#include "a16_down.cuh"
#include "tma_up.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
template <class G>
struct Schedule;

template <>
struct Schedule<Hc5120> : Hc5120 {
    static constexpr int kDownVectorColumns = 4, kSmallColumns = 32;
    static constexpr int kSegmentPartitions = 16, kUpGroup = 128;
    static constexpr int kSegmentThreads = 64, kSegmentK = kTotal / kSegmentPartitions;
    static constexpr bool kTokenMajorPartials = false;
    static constexpr int kSmallRows = 32, kUpQuantThreads = 256;

    template <int Columns, bool>
    static constexpr int vector_parts() {
        return 16;
    }

    template <int Columns, bool>
    using Vector = VectorDownSchedule<Columns, (Columns == 2 ? 4 : 2), (Columns == 2 ? 4 : 8),
                                      (Columns == 2 ? 1 : 2)>;

    using DownThin =
        Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 2>, 340, 16, 1>;
    using DownMedium =
        Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 1>, 340, 8, 2>;
    using DownWide =
        Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 2, 1>, 170, 8, 2>;
    using UpThin   = Fp8A8MmaSchedule<32, 64, 128, 1, 4, 2, 4, Cache::cg, Cache::cg,
                                      Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>;
    using UpMedium = Fp8ScheduleInstance<
        Fp8A8MmaSchedule<64, 64, 64, 2, 2, 2, 4, Cache::cg, Cache::cg,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        kRank>;
    using UpWide = Fp8ScheduleInstance<
        Fp8A8MmaSchedule<128, 64, 64, 2, 2, 2, 3, Cache::cg, Cache::cg,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        kRank>;
    using UpWideRows = Fp8ScheduleInstance<
        Fp8A8MmaSchedule<64, 128, 64, 2, 4, 2, 2, Cache::cg, Cache::cg,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        kRank>;

    static Plan select(LinearPolicy down, LinearPolicy up, int m) {
        const auto down_schedule = m <= kDownVectorColumns ? DownSchedule::SplitVector
                                   : !allows_a8(down)      ? DownSchedule::Vector
                                   : m <= kSmallColumns    ? DownSchedule::A8Segmented
                                   : m <= 64               ? DownSchedule::A8Thin
                                   : m <= 320              ? DownSchedule::A8Medium
                                                           : DownSchedule::A8Wide;
        const bool grouped =
            allows_a8(up) && m >= 3 && m <= kSmallColumns && down_schedule != DownSchedule::Vector;
        const auto encoding = grouped                    ? UpEncoding::Group
                              : allows_a8(up) && m >= 33 ? UpEncoding::Row
                                                         : UpEncoding::None;
        return {down_schedule, encoding,
                m <= 64     ? UpSchedule::Thin
                : m <= 128  ? UpSchedule::Medium
                : m <= 1024 ? UpSchedule::WideRows
                            : UpSchedule::WideTokens,
                down_schedule == DownSchedule::A8Segmented ? (m <= 16 ? 16 : 32) : 0};
    }

    static constexpr int kCapacityBoundaries[] = {kDownVectorColumns, kSmallColumns};
};

template <>
struct Schedule<Hc2048> : Hc2048 {
    static constexpr int kDownVectorColumns = 8, kSmallColumns = 32, kA16SplitColumns = 64;
    static constexpr int kFusedRowColumns = 128, kDownUnsplitColumns = 512;
    static constexpr int kDownPrefillColumns = 2816;
    static constexpr int kSegmentPartitions = 32, kUpGroup = 256, kA16Parts = 16;
    static constexpr int kSegmentThreads = 32, kSegmentK = kTotal / kSegmentPartitions;
    static constexpr bool kTokenMajorPartials = true;
    static constexpr int kSmallRows = 16, kUpQuantThreads = 32;

    template <int Columns, bool Grouped>
    static constexpr int vector_parts() {
        return (Grouped ? Columns == 2 : Columns == 8) ? 8 : 16;
    }

    template <int Columns, bool Grouped>
    using Vector = VectorDownSchedule<
        Columns, Grouped ? (Columns == 4 ? 1 : 2) : (Columns == 2 || Columns == 8 ? 4 : 2),
        Grouped ? 8
                : (Columns == 8   ? 16
                   : Columns == 1 ? 8
                                  : 4),
        2>;

    using DownThin =
        Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 16, 128, 1, 1, 3, 2>, 340, 32, 1>;
    using DownMedium =
        Fp8A8TmaSplitKSchedule<Fp8A8TmaMmaSchedule<32, 32, 128, 1, 2, 3, 2>, 340, 16, 1>;
    using DownWide    = Fp8A8TmaMmaSchedule<64, 32, 128, 2, 2, 3, 2>;
    using DownBulk    = Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2, Fp8MmaRaster::RowFast>;
    using DownPrefill = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 3, 1, Fp8MmaRaster::RowFast>;
    using UpThin      = Fp8ScheduleInstance<
             Fp8A8MmaSchedule<32, 64, 128, 1, 4, 2, 4, Cache::cg, Cache::ca,
                              Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
             kRank>;
    using UpMedium = Fp8ScheduleInstance<
        Fp8A8MmaSchedule<32, 64, 64, 1, 4, 2, 4, Cache::cg, Cache::ca,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        kRank>;
    using UpWide     = TmaUpSchedule<Fp8ScheduleInstance<
            Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::ca,
                             Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
            kRank>>;
    using UpWideRows = UpWide;

    static Plan select(LinearPolicy down, LinearPolicy up, int m) {
        const bool fused_row = allows_a8(up) && m > kSmallColumns && m <= kFusedRowColumns;
        const auto down_schedule =
            m <= kDownVectorColumns ? DownSchedule::SplitVector
            : !allows_a8(down)
                ? (m <= kA16SplitColumns ? DownSchedule::A16Split : DownSchedule::A16Mma)
            : m <= kSmallColumns || fused_row ? DownSchedule::A8Segmented
            : m <= 96                         ? DownSchedule::A8Thin
            : m < kDownUnsplitColumns         ? DownSchedule::A8Medium
            : m <= 1024                       ? DownSchedule::A8Wide
            : m < kDownPrefillColumns         ? DownSchedule::A8Bulk
                                              : DownSchedule::A8Prefill;
        const auto encoding = !allows_a8(up) || m == 1 ? UpEncoding::None
                              : m <= kSmallColumns     ? UpEncoding::Group
                                                       : UpEncoding::Row;
        return {down_schedule, encoding,
                m <= 128   ? UpSchedule::Thin
                : m <= 320 ? UpSchedule::Medium
                           : UpSchedule::WideTokens,
                down_schedule == DownSchedule::A8Segmented ? (m <= 16 || fused_row ? 16 : 32) : 0};
    }

    static constexpr int kCapacityBoundaries[] = {4,
                                                  kDownVectorColumns,
                                                  kSmallColumns,
                                                  kA16SplitColumns,
                                                  kFusedRowColumns,
                                                  kDownUnsplitColumns - 1};
};

template <class G, int Parts, int Threads>
struct SegmentedGeometry : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = G::kTotal / Parts;
    static constexpr int kSegmentThreads = Threads;
};

template <class G, class F>
decltype(auto) with_segments(Plan plan, bool injection, F&& f) {
    if constexpr (G::kTokenMajorPartials) {
        // Mid-size calls with injection use wider K segments and more threads
        // per segment to amortize the four original BF16 dots.
        if (plan.up_encoding == UpEncoding::Row && injection)
            return f.template operator()<SegmentedGeometry<G, 8, 128>>();
        // The grouped up route is fastest end to end with narrower K segments.
        if (plan.down_columns == 16 && !plan.grouped_up())
            return f.template operator()<SegmentedGeometry<G, 16, 32>>();
    }
    return f.template operator()<G>();
}

template <class G, class F>
decltype(auto) with_up(UpSchedule up, F&& f) {
    switch (up) {
    case UpSchedule::Thin:
        return f.template operator()<typename G::UpThin>();
    case UpSchedule::Medium:
        return f.template operator()<typename G::UpMedium>();
    case UpSchedule::WideRows:
        return f.template operator()<typename G::UpWideRows>();
    case UpSchedule::WideTokens:
        return f.template operator()<typename G::UpWide>();
    }
    throw std::logic_error("invalid HC up schedule");
}

template <class G, class F>
decltype(auto) with_down(DownSchedule down, F&& f) {
    if (down == DownSchedule::A8Thin) return f.template operator()<typename G::DownThin>();
    if (down == DownSchedule::A8Medium) return f.template operator()<typename G::DownMedium>();
    if constexpr (requires { typename G::DownBulk; }) {
        if (down == DownSchedule::A8Bulk) return f.template operator()<typename G::DownBulk>();
        if (down == DownSchedule::A8Prefill)
            return f.template operator()<typename G::DownPrefill>();
    }
    return f.template operator()<typename G::DownWide>();
}

// The same token tile and partition choices drive layout and submission.
template <class G, class F>
decltype(auto) with_vector(int m, bool grouped, F&& f) {
    const auto select = [&]<int Columns>() -> decltype(auto) {
        if (grouped)
            return f.template operator()<Columns, typename G::template Vector<Columns, true>,
                                         G::template vector_parts<Columns, true>()>();
        return f.template operator()<Columns, typename G::template Vector<Columns, false>,
                                     G::template vector_parts<Columns, false>()>();
    };
    if (m == 1) return select.template operator()<1>();
    if (m == 2) return select.template operator()<2>();
    if constexpr (G::kDownVectorColumns > 4)
        if (m > 4) return select.template operator()<8>();
    return select.template operator()<4>();
}

template <class G>
int up_token_tile(UpSchedule up) {
    return with_up<G>(up, [&]<class S>() { return int(S::kBlockTokens); });
}

int encoded_columns(int m, int tile) {
    const auto rounded = common::round_up(std::int64_t(m), std::int64_t(tile));
    // The generic MMA tail remains available when a rounded int32 extent is
    // unrepresentable. Ordinary allocations use complete private tiles.
    return rounded <= std::numeric_limits<int>::max() ? int(rounded) : m;
}

template <class G>
Layout layout_for(int m, Plan p, bool injection) {
    LayoutBuilder b;
    LayoutRegion u;
    const bool fused_row = p.down == DownSchedule::A8Segmented && p.up_encoding == UpEncoding::Row;
    if (!p.grouped_up() && !fused_row)
        u = b.add(common::operand::bytes(std::uint64_t(G::kRank) * m, 2, "hc_mix"), 256, "HC u");
    LayoutRegion codes, scales, partials;
    if (p.down_a8() || p.up_a8()) {
        const int up_columns = p.up_a8() && !p.grouped_up() && !fused_row
                                   ? encoded_columns(m, up_token_tile<G>(p.up))
                                   : m;
        const auto code_bytes =
            std::max(p.down_a8() ? fp8_a8_checked_bytes(m, G::kTotal) : std::size_t(0),
                     p.up_a8() ? fp8_a8_checked_bytes(up_columns, G::kRank) : std::size_t(0));
        codes            = b.add(code_bytes, 256, "HC A8 codes");
        const int groups = G::kRank / G::kUpGroup;
        const auto scale_bytes =
            p.down == DownSchedule::A8Segmented
                ? with_segments<G>(p, injection,
                                   [&]<class S>() {
                                       return std::size_t(down_control_elements<S>(m, injection) +
                                                          (p.up_a8() ? m * groups : 0)) *
                                              sizeof(float);
                                   })
            : p.grouped_up() ? std::size_t(m * groups) * sizeof(float)
                             : fp8_a8_checked_bytes(std::max(m, up_columns), 4);
        scales = b.add(scale_bytes, 256, "HC A8 scales");
    }
    int parts = 0;
    if (p.down == DownSchedule::SplitVector)
        parts = with_vector<G>(m, p.grouped_up(), [&]<int, class, int Parts>() { return Parts; });
    if constexpr (G::kWidth == Hc2048::kWidth)
        if (p.down == DownSchedule::A16Split) parts = G::kA16Parts;
    if (parts) {
        partials = b.add(common::operand::bytes(std::uint64_t(parts) * m * (G::kRank + G::kStreams),
                                                sizeof(float), "hc_mix"),
                         256, "HC down partials");
    } else if (p.down_a8()) {
        const auto bytes =
            p.down == DownSchedule::A8Segmented
                ? with_segments<G>(p, injection,
                                   [&]<class S>() {
                                       const auto tile =
                                           p.down_columns == 16
                                               ? SmallDownSchedule<S, 16>::kPartialBytes
                                               : SmallDownSchedule<S, 32>::kPartialBytes;
                                       return tile * common::div_up(m, p.down_columns);
                                   })
                : with_down<G>(p.down, [&]<class S>() -> std::size_t {
                      if constexpr (requires { S::kPartialBytes; }) return S::kPartialBytes;
                      return 0;
                  });
        if (bytes) partials = b.add(bytes, 256, "HC down partials");
    }
    return {u, codes, scales, partials, b.finish(1)};
}

template <class G>
void launch_segmented(Weights w, const Tensor& z, Tensor* j, Scratch s, Plan p,
                      cudaStream_t stream) {
    const int m = z.ne[2];

    const auto encode = [&]<bool Injection>() {
        encode_segments<G, Injection>
            <<<dim3(m, G::kSegmentPartitions), G::kSegmentThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(z.data),
                j ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr,
                s.encoded.codes, s.encoded.scales, m);
    };
    if (j)
        encode.template operator()<true>();
    else
        encode.template operator()<false>();
    CUDA_CHECK(cudaGetLastError());
    const auto submit = [&]<int Columns>() {
        using D = SmallDownSchedule<G, Columns>;
        const Fp8TmaDescriptors maps{
            fp8_tma_map(s.encoded.codes, m, G::kTotal, D::kBlockTokens, D::kBlockK),
            fp8_tma_map(static_cast<const std::uint8_t*>(w.down.weight.qdata), G::kRank, G::kTotal,
                        D::kBlockRows, D::kBlockK)};
        constexpr auto kernel = down_small<G, Columns>;
        const int bytes       = common::prepare_shared<D::kSharedBytes, kernel, true>();
        const dim3 grid(G::kRank / D::kBlockRows * G::kSegmentPartitions,
                        G::kTokenMajorPartials ? common::div_up(m, Columns) : 1);
        kernel<<<grid, D::kThreads, bytes, stream>>>(maps, s.encoded.partials);
        CUDA_CHECK(cudaGetLastError());
        const auto finish = [&]<bool Encoded, bool Injection>() {
            CUDA_CHECK(pdl::launch_dependent(
                {dim3(G::kRank / G::kUpGroup, m), dim3(G::kUpGroup), 0, stream},
                finish_small_down<G, true, Encoded, Injection, Columns>, s.encoded.partials,
                static_cast<const __nv_bfloat16*>(w.down.weight.scales), s.encoded.scales, s.u,
                s.encoded.codes, s.encoded.scales + down_control_elements<G>(m, Injection),
                j ? static_cast<float*>(j->data) : nullptr, m));
        };
        if (p.up_a8()) {
            if (j)
                finish.template operator()<true, true>();
            else
                finish.template operator()<true, false>();
        } else {
            if (j)
                finish.template operator()<false, true>();
            else
                finish.template operator()<false, false>();
        }
        CUDA_CHECK(cudaGetLastError());
    };
    if (p.down_columns == 16)
        submit.template operator()<16>();
    else
        submit.template operator()<32>();
}

template <class G>
void launch_grouped_up(Weights w, const Tensor& z, Tensor& out, Tensor* j, Scratch s, Plan p,
                       cudaStream_t stream) {
    const int m = z.ne[2];

    const int control =
        p.down == DownSchedule::A8Segmented ? down_control_elements<G>(m, j != nullptr) : 0;
    const UpOutput output{static_cast<const __nv_bfloat16*>(z.data),
                          static_cast<__nv_bfloat16*>(out.data), m};
    const auto submit = [&]<int Tokens>() {
        using S               = GroupedUpSchedule<G, Tokens>;
        constexpr auto kernel = grouped_up_kernel<G, Tokens>;
        const int bytes       = common::prepare_shared<S::kSharedBytes, kernel>();
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(G::kTotal / S::kBlockRows), dim3(S::kThreads), std::size_t(bytes), stream},
            kernel, s.encoded.codes, s.encoded.scales + control,
            static_cast<const std::uint8_t*>(w.up.weight.qdata),
            static_cast<const __nv_bfloat16*>(w.up.weight.scales), output));
    };
    if (m <= 16)
        submit.template operator()<16>();
    else
        submit.template operator()<32>();
    CUDA_CHECK(cudaGetLastError());
}

template <class G, int Parts>
void launch_finish_down(const Weight& down, Tensor* j, Scratch s, Plan p, int m,
                        cudaStream_t stream) {
    const auto finish = [&]<bool Encoded, bool Injection>() {
        CUDA_CHECK(pdl::launch_dependent(
            {dim3(G::kRank / G::kUpGroup, m), dim3(G::kUpGroup), 0, stream},
            finish_small_down<G, false, Encoded, Injection, 32, Parts>, s.encoded.partials,
            static_cast<const __nv_bfloat16*>(down.scales), static_cast<const float*>(nullptr), s.u,
            s.encoded.codes, s.encoded.scales, j ? static_cast<float*>(j->data) : nullptr, m));
    };
    if (p.grouped_up()) {
        if (j)
            finish.template operator()<true, true>();
        else
            finish.template operator()<true, false>();
    } else {
        if (j)
            finish.template operator()<false, true>();
        else
            finish.template operator()<false, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

template <class G>
void launch_for(Weights w, const Tensor& z, Tensor& out, Tensor* j, Scratch s, Plan p,
                CudaExecutionView e) {
    const auto stream = e.stream();
    const int m       = z.ne[2];
    const Tensor input(z.data, z.device, DType::BF16, {G::kTotal, m});
    const LinearBf16Output down{s.u, G::kRank};
    if (j && (p.down == DownSchedule::Vector || p.down == DownSchedule::A16Mma)) {
        if constexpr (G::kWidth == Hc2048::kWidth) {
            encode_injection_vector<G, 512, false>
                <<<m, 512, 0, stream>>>(static_cast<const __nv_bfloat16*>(z.data),
                                        static_cast<const __nv_bfloat16*>(w.injection->qdata),
                                        nullptr, nullptr, static_cast<float*>(j->data));
        } else {
            injection<G><<<dim3(m, G::kStreams), 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(z.data),
                static_cast<const __nv_bfloat16*>(w.injection->qdata), static_cast<float*>(j->data),
                m);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    if (p.down == DownSchedule::SplitVector) {
        with_vector<G>(m, p.grouped_up(), [&]<int Columns, class V, int Parts>() {
            down_vector<G, Columns, V, Parts>
                <<<dim3(G::kRank / (4 * V::kRows) + (j ? 1 : 0), 1, Parts), 128, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(z.data),
                    static_cast<const std::uint8_t*>(w.down.weight.qdata),
                    j ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr,
                    s.encoded.partials, m);
            CUDA_CHECK(cudaGetLastError());
            launch_finish_down<G, Parts>(w.down.weight, j, s, p, m, stream);
        });
    } else if (p.down == DownSchedule::A8Segmented) {
        with_segments<G>(p, j != nullptr,
                         [&]<class S>() { launch_segmented<S>(w, z, j, s, p, stream); });
    } else if (p.down_a8()) {
        if (j) {
            const auto encode = [&]<int Threads>() {
                encode_injection<G, Threads><<<m, Threads, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(z.data),
                    static_cast<const __nv_bfloat16*>(w.injection->qdata), s.encoded.codes,
                    s.encoded.scales, static_cast<float*>(j->data));
            };
            if constexpr (G::kWidth == Hc2048::kWidth) {
                const auto vector = [&]<int Threads>() {
                    encode_injection_vector<G, Threads, true><<<m, Threads, 0, stream>>>(
                        static_cast<const __nv_bfloat16*>(z.data),
                        static_cast<const __nv_bfloat16*>(w.injection->qdata), s.encoded.codes,
                        s.encoded.scales, static_cast<float*>(j->data));
                };
                if (m <= 256)
                    vector.template operator()<256>();
                else if (m <= 2048)
                    vector.template operator()<512>();
                else
                    vector.template operator()<128>();
            } else if (m <= 128)
                encode.template operator()<1024>();
            else
                encode.template operator()<256>();
            CUDA_CHECK(cudaGetLastError());
        } else
            launch_fp8_a8_quantize(input, w.down.weight, s.encoded, stream);
        const auto a      = fp8_a8_operands(w.down.weight, s.encoded, m);
        const auto submit = [&]<class Schedule>() {
            launch_fp8_a8_tma_mma<Schedule>(a, down, DownEpilogue{}, stream, s.encoded.partials);
        };
        with_down<G>(p.down, submit);
    } else if (p.down == DownSchedule::A16Split) {
        if constexpr (G::kWidth == Hc2048::kWidth) {
            const auto a         = fp8_a16_operands(input, w.down.weight);
            constexpr int Tokens = 16;
            down_a16_partition<G, G::kA16Parts, Tokens>
                <<<dim3(G::kRank / 16 + (j ? 1 : 0), common::div_up(m, Tokens), G::kA16Parts), 128,
                   0, stream>>>(a,
                                j ? static_cast<const __nv_bfloat16*>(w.injection->qdata) : nullptr,
                                s.encoded.partials);
            CUDA_CHECK(cudaGetLastError());
            launch_finish_down<G, G::kA16Parts>(w.down.weight, j, s, p, m, stream);
        }
    } else if (p.down == DownSchedule::A16Mma) {
        if constexpr (G::kWidth == Hc2048::kWidth) {
            const auto a = fp8_a16_operands(input, w.down.weight);
            using Thin =
                Fp8ScheduleInstance<Fp8A16SlicedKMmaSchedule<8, 16, 2, Cache::ca, Cache::cg,
                                                             Fp8ActivationStage::ActiveOnly, 2>,
                                    G::kTotal>;
            using Medium =
                Fp8ScheduleInstance<Fp8A16SlicedKMmaSchedule<4, 32, 2, Cache::ca, Cache::cg,
                                                             Fp8ActivationStage::ActiveOnly, 2>,
                                    G::kTotal>;
            using WideK128 =
                Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 2, 2>, G::kTotal>;
            using WideK64 =
                Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 64, 64, 16, 16, 2, 2>, G::kTotal>;
            if (m <= 128)
                launch_fp8_a16_sliced_k_mma<Thin>(a, down, DownEpilogue{}, stream);
            else if (m <= 512)
                launch_fp8_a16_sliced_k_mma<Medium>(a, down, DownEpilogue{}, stream);
            else if (m <= 1024)
                launch_fp8_a16_mma<WideK128>(a, down, DownEpilogue{}, stream);
            else
                launch_fp8_a16_mma<WideK64>(a, down, DownEpilogue{}, stream);
        }
    } else {
        const auto a = fp8_a16_operands(input, w.down.weight);
        launch_fp8_a16_simt<
            Fp8A16SimtSchedule<4, 1, 8, 4, 4, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>>(
            a, down, DownEpilogue{}, stream);
    }
    if (p.grouped_up()) {
        if (p.down == DownSchedule::A8Segmented)
            with_segments<G>(p, j != nullptr,
                             [&]<class S>() { launch_grouped_up<S>(w, z, out, j, s, p, stream); });
        else
            launch_grouped_up<G>(w, z, out, j, s, p, stream);
        return;
    }
    const UpOutput output{static_cast<const __nv_bfloat16*>(z.data),
                          static_cast<__nv_bfloat16*>(out.data), m};
    if (p.up_a8()) {
        const bool fused_row = p.down == DownSchedule::A8Segmented;
        const int columns    = fused_row ? m : encoded_columns(m, up_token_tile<G>(p.up));
        auto encoded         = s.encoded;
        if (fused_row) {
            encoded.scales += with_segments<G>(p, j != nullptr, [&]<class S>() {
                return down_control_elements<S>(m, j != nullptr);
            });
        } else {
            encode_up<G, G::kUpQuantThreads>
                <<<columns, G::kUpQuantThreads, 0, stream>>>(s.u, encoded.codes, encoded.scales, m);
            CUDA_CHECK(cudaGetLastError());
        }
        const auto a      = fp8_a8_operands(w.up.weight, encoded, columns);
        const auto submit = [&]<class Schedule>() {
            using Epilogue = A8UpEpilogue<G, G::kWidth == Hc2048::kWidth>;
            if constexpr (Schedule::kTmaSwizzle)
                launch_tma_up<G, Schedule, Epilogue>(a, output, stream);
            else
                launch_fp8_a8_mma<Schedule>(a, output, Epilogue{}, stream,
                                            StreamRows<G, Schedule::kBlockRows / 4>{});
        };
        with_up<G>(p.up, submit);
    } else {
        const Tensor u(s.u, z.device, DType::BF16, {G::kRank, m});
        const auto a = fp8_a16_operands(u, w.up.weight);
        if (m <= 4) {
            const auto submit = [&]<int Columns>() {
                CUDA_CHECK(pdl::launch_dependent({dim3(G::kWidth / 4), dim3(128), 0, stream},
                                                 up_vector<G, Columns>, a, output));
            };
            if (m == 1)
                submit.template operator()<1>();
            else if (m == 2)
                submit.template operator()<2>();
            else
                submit.template operator()<4>();
            CUDA_CHECK(cudaGetLastError());
        } else if constexpr (G::kWidth == Hc2048::kWidth) {
            using Thin = Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 8, 64, 16, 8, 2, 4>, G::kRank>;
            using Medium =
                Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 16, 64, 16, 8, 2, 2>, G::kRank>;
            using Wide = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 32, 64, 16, 16, 2, 2>, G::kRank>;
            using Prefill =
                Fp8ScheduleInstance<Fp8A16MmaSchedule<128, 64, 64, 32, 16, 2, 2>, G::kRank>;
            if (m <= 8)
                launch_fp8_a16_mma<Thin>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 8>{});
            else if (m <= 16)
                launch_fp8_a16_mma<Medium>(a, output, A16UpEpilogue<G>{}, stream,
                                           StreamRows<G, 16>{});
            else if (m <= 512)
                launch_fp8_a16_mma<Wide>(a, output, A16UpEpilogue<G, true>{}, stream,
                                         StreamRows<G, 16>{});
            else
                launch_fp8_a16_mma<Prefill>(a, output, A16UpEpilogue<G, true>{}, stream,
                                            StreamRows<G, 32>{});
        } else if (m >= 17 && m <= 32) {
            using Up = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 32, 64, 16, 16, 2, 2>, G::kRank>;
            launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 16>{});
        } else {
            using Up = Fp8A16MmaSchedule<64, 16, 64, 16, 8, 2, 2>;
            launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 16>{});
        }
    }
}

template <class G>
std::size_t capacity_for(LinearPolicy down, LinearPolicy up, bool injection, int first, int last) {
    const auto bytes_at = [&](int columns) {
        return layout_for<G>(columns, G::select(down, up, columns), injection).bytes;
    };
    auto bytes = bytes_at(last);
    // A change in down route or partition count can lower the next workspace requirement.
    for (const int boundary : G::kCapacityBoundaries)
        if (first <= boundary && boundary < last) bytes = std::max(bytes, bytes_at(boundary));
    return bytes;
}

} // namespace

Plan plan(Shape shape, LinearPolicy down, LinearPolicy up, int columns) {
    return shape == Shape::H2048 ? Schedule<Hc2048>::select(down, up, columns)
                                 : Schedule<Hc5120>::select(down, up, columns);
}

Layout layout(Shape shape, int columns, Plan p, bool injection) {
    return shape == Shape::H2048 ? layout_for<Schedule<Hc2048>>(columns, p, injection)
                                 : layout_for<Schedule<Hc5120>>(columns, p, injection);
}

std::size_t capacity(Shape shape, LinearPolicy down, LinearPolicy up, bool injection, int first,
                     int last) {
    return shape == Shape::H2048 ? capacity_for<Schedule<Hc2048>>(down, up, injection, first, last)
                                 : capacity_for<Schedule<Hc5120>>(down, up, injection, first, last);
}

void launch(Shape shape, Weights w, const Tensor& z, Tensor& out, Tensor* j, Scratch s, Plan p,
            CudaExecutionView e) {
    if (shape == Shape::H2048)
        launch_for<Schedule<Hc2048>>(w, z, out, j, s, p, e);
    else
        launch_for<Schedule<Hc5120>>(w, z, out, j, s, p, e);
}
} // namespace ninfer::ops::detail::hc::mix::fp8
