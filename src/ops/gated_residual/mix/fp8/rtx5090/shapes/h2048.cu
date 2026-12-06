#include "ops/gated_residual/mix/fp8/rtx5090/launch.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/a16_down.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/tma_up.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
struct Schedule : Hc2048 {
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
    using UpWide = TmaUpSchedule<Fp8ScheduleInstance<
        Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 2, Cache::cg, Cache::ca,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
        kRank>>;

    static Plan select(LinearPolicy down, LinearPolicy up, int m) {
        const bool down_a8 = allows_a8(down), up_a8 = allows_a8(up);
        const bool fused_row = down_a8 && up_a8 && m > kSmallColumns && m <= kFusedRowColumns;
        const auto down_schedule =
            m <= kDownVectorColumns ? DownSchedule::SplitVector
            : !down_a8 ? (m <= kA16SplitColumns ? DownSchedule::A16Split : DownSchedule::A16Mma)
            : m <= kSmallColumns || fused_row ? DownSchedule::A8Segmented
            : m <= 96                         ? DownSchedule::A8Thin
            : m < kDownUnsplitColumns         ? DownSchedule::A8Medium
            : m <= 1024                       ? DownSchedule::A8Wide
            : m < kDownPrefillColumns         ? DownSchedule::A8Bulk
                                              : DownSchedule::A8Prefill;
        const auto encoding = !up_a8 || m == 1     ? UpEncoding::None
                              : m <= kSmallColumns ? UpEncoding::Group
                              : fused_row          ? UpEncoding::FusedRow
                                                   : UpEncoding::Row;
        return {down_schedule, encoding,
                m <= 128   ? UpSchedule::Thin
                : m <= 320 ? UpSchedule::Medium
                           : UpSchedule::WideTokens};
    }

    template <class F>
    static decltype(auto) with_up(UpSchedule up, F&& f) {
        switch (up) {
        case UpSchedule::Thin:
            return f.template operator()<UpThin>();
        case UpSchedule::Medium:
            return f.template operator()<UpMedium>();
        case UpSchedule::WideRows:
            break;
        case UpSchedule::WideTokens:
            return f.template operator()<UpWide>();
        }
        throw std::logic_error("invalid HC up schedule");
    }

    template <class F>
    static decltype(auto) with_down(DownSchedule down, F&& f) {
        switch (down) {
        case DownSchedule::A8Thin:
            return f.template operator()<DownThin>();
        case DownSchedule::A8Medium:
            return f.template operator()<DownMedium>();
        case DownSchedule::A8Wide:
            return f.template operator()<DownWide>();
        case DownSchedule::A8Bulk:
            return f.template operator()<DownBulk>();
        case DownSchedule::A8Prefill:
            return f.template operator()<DownPrefill>();
        default:
            throw std::logic_error("invalid HC A8 down schedule");
        }
    }

    template <class F>
    static decltype(auto) with_vector(int m, bool grouped, F&& f) {
        const auto submit = [&]<int Columns, bool Grouped>() -> decltype(auto) {
            return f.template operator() < Columns, Vector<Columns, Grouped>,
                   vector_parts<Columns, Grouped>(),
                   Grouped ? UpEncoding::Group : UpEncoding::None > ();
        };
        if (grouped) {
            if (m < 2 || m > kDownVectorColumns)
                throw std::logic_error("invalid HC grouped vector schedule");
            if (m == 2) return submit.template operator()<2, true>();
            if (m <= 4) return submit.template operator()<4, true>();
            return submit.template operator()<8, true>();
        }
        if (m == 1) return submit.template operator()<1, false>();
        if (m == 2) return submit.template operator()<2, false>();
        if (m <= 4) return submit.template operator()<4, false>();
        return submit.template operator()<8, false>();
    }

    template <class F>
    static decltype(auto) with_segments(Plan p, int m, bool injection, F&& f);

    static constexpr int kCapacityBoundaries[] = {4,
                                                  kDownVectorColumns,
                                                  kSmallColumns,
                                                  kA16SplitColumns,
                                                  kFusedRowColumns,
                                                  kDownUnsplitColumns - 1};
};

// The fused row route uses wider K segments for the four BF16 injection dots.
template <int Parts, int Threads>
struct SegmentedGeometry : Schedule {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSegmentThreads = Threads;
};

template <class F>
decltype(auto) Schedule::with_segments(Plan p, int m, bool injection, F&& f) {
    using Medium = SegmentedGeometry<16, 32>;
    if (p.fused_row()) {
        if (injection)
            return f
                .template operator()<SegmentedGeometry<8, 128>, 16, UpEncoding::FusedRow, true>();
        return f.template operator()<Medium, 16, UpEncoding::FusedRow, false>();
    }
    return with_injection(injection, [&]<bool Injection>() -> decltype(auto) {
        if (p.grouped_up()) {
            if (m <= 16) return f.template operator()<Schedule, 16, UpEncoding::Group, Injection>();
            return f.template operator()<Schedule, 32, UpEncoding::Group, Injection>();
        }
        if (p.up_encoding == UpEncoding::None) {
            if (m <= 16) return f.template operator()<Medium, 16, UpEncoding::None, Injection>();
            return f.template operator()<Schedule, 32, UpEncoding::None, Injection>();
        }
        throw std::logic_error("invalid HC segmented up encoding");
    });
}

using G = Schedule;

bool use_stream_mix(LinearPolicy up, bool injection, int m) {
    if (m == 1) return injection;
    return m <= G::kDownVectorColumns && (!allows_a8(up) || (!injection && m <= 3));
}

void launch_down_a16(Fp8A16Operands a, LinearBf16Output down, int m, cudaStream_t stream) {
    using Thin = Fp8ScheduleInstance<
        Fp8A16SlicedKMmaSchedule<8, 16, 2, Cache::ca, Cache::cg, Fp8ActivationStage::ActiveOnly, 2>,
        G::kTotal>;
    using Medium = Fp8ScheduleInstance<
        Fp8A16SlicedKMmaSchedule<4, 32, 2, Cache::ca, Cache::cg, Fp8ActivationStage::ActiveOnly, 2>,
        G::kTotal>;
    using WideK128 = Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 64, 128, 16, 16, 2, 2>, G::kTotal>;
    using WideK64  = Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 64, 64, 16, 16, 2, 2>, G::kTotal>;
    if (m <= 128)
        launch_fp8_a16_sliced_k_mma<Thin>(a, down, DownEpilogue{}, stream);
    else if (m <= 512)
        launch_fp8_a16_sliced_k_mma<Medium>(a, down, DownEpilogue{}, stream);
    else if (m <= 1024)
        launch_fp8_a16_mma<WideK128>(a, down, DownEpilogue{}, stream);
    else
        launch_fp8_a16_mma<WideK64>(a, down, DownEpilogue{}, stream);
}

void launch_down(Weights w, const Tensor& input, float* j, Scratch s, Plan p, cudaStream_t stream) {
    const auto* z = static_cast<const __nv_bfloat16*>(input.data);
    const int m   = input.ne[1];
    switch (p.down) {
    case DownSchedule::SplitVector:
        return launch_split_vector<G>(w, z, m, j, s, p, stream);
    case DownSchedule::A16Split: {
        const auto a         = fp8_a16_operands(input, w.down.weight);
        constexpr int Tokens = 16;
        down_a16_partition<G, G::kA16Parts, Tokens>
            <<<dim3(G::kRank / 16 + (j ? 1 : 0), common::div_up(m, Tokens), G::kA16Parts), 128, 0,
               stream>>>(a, injection_weight(w), s.encoded.partials);
        CUDA_CHECK(cudaGetLastError());
        if (p.grouped_up())
            launch_finish_down<G, G::kA16Parts, true>(w.down.weight, j, s, m, stream);
        else
            launch_finish_down<G, G::kA16Parts, false>(w.down.weight, j, s, m, stream);
        return;
    }
    case DownSchedule::A16Mma:
        if (j) {
            encode_injection_vector<G, 512, false>
                <<<m, 512, 0, stream>>>(z, injection_weight(w), nullptr, nullptr, j);
            CUDA_CHECK(cudaGetLastError());
        }
        return launch_down_a16(fp8_a16_operands(input, w.down.weight),
                               LinearBf16Output{s.u, G::kRank}, m, stream);
    case DownSchedule::A8Segmented:
        return G::with_segments(
            p, m, j != nullptr, [&]<class S, int Columns, UpEncoding Encoding, bool Injection>() {
                launch_segmented<S, Columns, Encoding, Injection>(w, z, m, j, s, stream);
            });
    case DownSchedule::A8Thin:
    case DownSchedule::A8Medium:
    case DownSchedule::A8Wide:
    case DownSchedule::A8Bulk:
    case DownSchedule::A8Prefill:
        if (j) {
            const auto encode = [&]<int Threads>() {
                encode_injection_vector<G, Threads, true><<<m, Threads, 0, stream>>>(
                    z, injection_weight(w), s.encoded.codes, s.encoded.scales, j);
            };
            if (m <= 256)
                encode.template operator()<256>();
            else if (m <= 2048)
                encode.template operator()<512>();
            else
                encode.template operator()<128>();
            CUDA_CHECK(cudaGetLastError());
        } else {
            launch_fp8_a8_quantize(input, w.down.weight, s.encoded, stream);
        }
        return launch_down_a8<G>(w.down.weight, m, s, p.down, stream);
    default:
        throw std::logic_error("invalid HC h2048 down schedule");
    }
}

void launch_up_a16(Fp8A16Operands a, UpOutput output, cudaStream_t stream) {
    using Thin    = Fp8ScheduleInstance<Fp8A16MmaSchedule<32, 8, 64, 16, 8, 2, 4>, G::kRank>;
    using Medium  = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 16, 64, 16, 8, 2, 2>, G::kRank>;
    using Wide    = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 32, 64, 16, 16, 2, 2>, G::kRank>;
    using Prefill = Fp8ScheduleInstance<Fp8A16MmaSchedule<128, 64, 64, 32, 16, 2, 2>, G::kRank>;
    const int m   = output.columns;
    if (m <= 4) return launch_up_vector<G>(a, output, stream);
    if (m <= 8)
        launch_fp8_a16_mma<Thin>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 8>{});
    else if (m <= 16)
        launch_fp8_a16_mma<Medium>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 16>{});
    else if (m <= 512)
        launch_fp8_a16_mma<Wide>(a, output, A16UpEpilogue<G, true>{}, stream, StreamRows<G, 16>{});
    else
        launch_fp8_a16_mma<Prefill>(a, output, A16UpEpilogue<G, true>{}, stream,
                                    StreamRows<G, 32>{});
}
} // namespace

std::size_t capacity_h2048(LinearPolicy down, LinearPolicy up, bool injection, int first,
                           int last) {
    if (first > G::kDownVectorColumns) return capacity_for<G>(down, up, injection, first, last);
    std::size_t peak = 0;
    for (int m = first; m <= std::min(last, G::kDownVectorColumns); ++m)
        peak = std::max(peak, use_stream_mix(up, injection, m)
                                  ? h2048_stream_partial_bytes(m)
                                  : capacity_for<G>(down, up, injection, m, m));
    if (last > G::kDownVectorColumns)
        peak =
            std::max(peak, capacity_for<G>(down, up, injection, G::kDownVectorColumns + 1, last));
    return peak;
}

void launch_h2048(Weights w, const Tensor& z, Tensor& out, Tensor* j, Workspace workspace,
                  CudaExecutionView e) {
    const auto stream = e.stream();
    const int m       = z.ne[2];
    if (use_stream_mix(w.up.policy, j != nullptr, m))
        return launch_h2048_stream_mix(w, z, out, j, workspace, e);
    const auto p         = G::select(w.down.policy, w.up.policy, m);
    const auto segmented = segmented_storage<G>(p, m, j != nullptr);
    const auto s         = workspace.allocate(layout_for<G>(p, m, segmented));
    const Tensor input(z.data, z.device, DType::BF16, {G::kTotal, m});
    launch_down(w, input, j ? static_cast<float*>(j->data) : nullptr, s, p, stream);

    const UpOutput output{static_cast<const __nv_bfloat16*>(z.data),
                          static_cast<__nv_bfloat16*>(out.data), m};
    switch (p.up_encoding) {
    case UpEncoding::Group:
        return launch_grouped_up<G>(w.up.weight, output, s, segmented.controls, stream);
    case UpEncoding::Row:
    case UpEncoding::FusedRow: {
        const auto a = row_up_operands<G>(w.up.weight, m, s, p, segmented.controls, stream);
        return G::with_up(p.up, [&]<class S>() {
            using Epilogue = A8UpEpilogue<G, true>;
            if constexpr (S::kTmaSwizzle)
                launch_tma_up<G, S, Epilogue>(a, output, stream);
            else
                launch_fp8_a8_mma<S>(a, output, Epilogue{}, stream,
                                     StreamRows<G, S::kBlockRows / G::kStreams>{});
        });
    }
    case UpEncoding::None: {
        const Tensor u(s.u, z.device, DType::BF16, {G::kRank, m});
        return launch_up_a16(fp8_a16_operands(u, w.up.weight), output, stream);
    }
    }
    throw std::logic_error("invalid HC h2048 up encoding");
}
} // namespace ninfer::ops::detail::hc::mix::fp8
