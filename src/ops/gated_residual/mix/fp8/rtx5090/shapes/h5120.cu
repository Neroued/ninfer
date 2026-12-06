#include "ops/gated_residual/mix/fp8/rtx5090/launch.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
struct Schedule : Hc5120 {
    static constexpr int kDownVectorColumns = 4, kSmallColumns = 32, kA16Parts = 0;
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
            return f.template operator()<UpWideRows>();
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
            if (m < 3 || m > kDownVectorColumns)
                throw std::logic_error("invalid HC grouped vector schedule");
            return submit.template operator()<4, true>();
        }
        if (m == 1) return submit.template operator()<1, false>();
        if (m == 2) return submit.template operator()<2, false>();
        return submit.template operator()<4, false>();
    }

    template <class F>
    static decltype(auto) with_segments(Plan p, int m, bool injection, F&& f) {
        return with_injection(injection, [&]<bool Injection>() -> decltype(auto) {
            const auto submit = [&]<int Columns>() -> decltype(auto) {
                if (p.grouped_up())
                    return f.template operator()<Schedule, Columns, UpEncoding::Group, Injection>();
                if (p.up_encoding == UpEncoding::None)
                    return f.template operator()<Schedule, Columns, UpEncoding::None, Injection>();
                throw std::logic_error("invalid HC segmented up encoding");
            };
            return m <= 16 ? submit.template operator()<16>() : submit.template operator()<32>();
        });
    }

    static constexpr int kCapacityBoundaries[] = {kDownVectorColumns, kSmallColumns};
};

using G = Schedule;

void launch_down(Weights w, const Tensor& input, float* j, Scratch s, Plan p, cudaStream_t stream) {
    const auto* z = static_cast<const __nv_bfloat16*>(input.data);
    const int m   = input.ne[1];
    switch (p.down) {
    case DownSchedule::SplitVector:
        return launch_split_vector<G>(w, z, m, j, s, p, stream);
    case DownSchedule::Vector: {
        if (j) {
            inject_bf16<G><<<dim3(m, G::kStreams), 256, 0, stream>>>(z, injection_weight(w), j);
            CUDA_CHECK(cudaGetLastError());
        }
        const auto a = fp8_a16_operands(input, w.down.weight);
        using S =
            Fp8A16SimtSchedule<4, 1, 8, 4, 4, Fp8SimtActivationAccess::TokenPacked,
                               Fp8CodeCache::Default, 2, Fp8SimtBlockOrder::RowsContiguous, 2>;
        return launch_fp8_a16_simt<S>(a, LinearBf16Output{s.u, G::kRank}, DownEpilogue{}, stream);
    }
    case DownSchedule::A8Segmented:
        return G::with_segments(
            p, m, j != nullptr, [&]<class S, int Columns, UpEncoding Encoding, bool Injection>() {
                launch_segmented<S, Columns, Encoding, Injection>(w, z, m, j, s, stream);
            });
    case DownSchedule::A8Thin:
    case DownSchedule::A8Medium:
    case DownSchedule::A8Wide:
        if (j) {
            const auto encode = [&]<int Threads>() {
                encode_injection_pairs<G, Threads><<<m, Threads, 0, stream>>>(
                    z, injection_weight(w), s.encoded.codes, s.encoded.scales, j);
            };
            if (m <= 128)
                encode.template operator()<1024>();
            else
                encode.template operator()<256>();
            CUDA_CHECK(cudaGetLastError());
        } else {
            launch_fp8_a8_quantize(input, w.down.weight, s.encoded, stream);
        }
        return launch_down_a8<G>(w.down.weight, m, s, p.down, stream);
    default:
        throw std::logic_error("invalid HC h5120 down schedule");
    }
}

void launch_up_a16(Fp8A16Operands a, UpOutput output, cudaStream_t stream) {
    const int m = output.columns;
    if (m <= 4) return launch_up_vector<G>(a, output, stream);
    if (m >= 17 && m <= 32) {
        using Up = Fp8ScheduleInstance<Fp8A16MmaSchedule<64, 32, 64, 16, 16, 2, 2>, G::kRank>;
        return launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 16>{});
    }
    using Up = Fp8A16MmaSchedule<64, 16, 64, 16, 8, 2, 2>;
    launch_fp8_a16_mma<Up>(a, output, A16UpEpilogue<G>{}, stream, StreamRows<G, 16>{});
}
} // namespace

std::size_t capacity_h5120(LinearPolicy down, LinearPolicy up, bool injection, int first,
                           int last) {
    return capacity_for<G>(down, up, injection, first, last);
}

void launch_h5120(Weights w, const Tensor& z, Tensor& out, Tensor* j, Workspace workspace,
                  CudaExecutionView e) {
    const auto stream    = e.stream();
    const int m          = z.ne[2];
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
    case UpEncoding::Row: {
        const auto a = row_up_operands<G>(w.up.weight, m, s, p, segmented.controls, stream);
        return G::with_up(p.up, [&]<class S>() {
            launch_fp8_a8_mma<S>(a, output, A8UpEpilogue<G>{}, stream,
                                 StreamRows<G, S::kBlockRows / G::kStreams>{});
        });
    }
    case UpEncoding::None: {
        const Tensor u(s.u, z.device, DType::BF16, {G::kRank, m});
        return launch_up_a16(fp8_a16_operands(u, w.up.weight), output, stream);
    }
    case UpEncoding::FusedRow:
        throw std::logic_error("invalid HC h5120 up encoding");
    }
    throw std::logic_error("invalid HC h5120 up encoding");
}
} // namespace ninfer::ops::detail::hc::mix::fp8
