#include "ops/gated_residual/mix/fp8/kernel/encoded_down.cuh"
#include "ops/gated_residual/mix/fp8/kernel/fused_input.cuh"
#include "ops/gated_residual/mix/fp8/rtx5090/launch.cuh"
#include "ops/gated_residual/mix/fp8/kernel/small_mix.cuh"
#include "ops/gated_residual/mix/fp8/kernel/tma_up.cuh"

namespace ninfer::ops::detail::hc::mix::fp8 {
namespace {
using G               = Hc2048;
constexpr int kVector = 4, kMedium = 512;

template <int Parts, int Rows>
struct Segment : G {
    static constexpr int kSegmentPartitions = Parts, kSegmentK = kTotal / Parts;
    static constexpr int kSmallRows = Rows, kUpGroup = kRank;
    static constexpr bool kTokenMajorPartials = true;
};

template <class F>
decltype(auto) with_segments(int m, F f) {
    if (m <= 64) return f.template operator()<Segment<16, 16>, 16>();
    if (m <= 128) return f.template operator()<Segment<8, 32>, 32>();
    return f.template operator()<Segment<4, 32>, 32>();
}

struct EncodedStorage {
    Fp8A8Workspace down, up;
    float* inverses;
};

template <class Arena>
EncodedStorage allocate_encoded(Arena& arena, int m, bool inject) {
    EncodedStorage s{};
    s.inverses =
        static_cast<float*>(arena.alloc_bytes(std::size_t(m) * G::kStreams * sizeof(float)).data);
    if (m <= kMedium) {
        with_segments(m, [&]<class S, int T>() {
            const int controls = down_control_elements<S>(m, inject);
            s.down.codes =
                static_cast<std::uint8_t*>(arena.alloc_bytes(std::size_t(m) * G::kTotal).data);
            s.down.scales = static_cast<float*>(
                arena.alloc_bytes((std::size_t(controls) + m) * sizeof(float)).data);
            s.down.partials = static_cast<float*>(
                arena.alloc_bytes(common::div_up(m, T) * SmallDownSchedule<S, T>::kPartialBytes)
                    .data);
            // The reduction consumes only partials and controls. Its output can replace down's
            // codes.
            s.up = {s.down.codes, s.down.scales ? s.down.scales + controls : nullptr};
        });
    } else {
        // Down CTAs read z while other down CTAs publish encoded u.
        s.down = allocate_fp8_a8_workspace(arena, m, G::kTotal);
        s.up   = allocate_fp8_a8_workspace(arena, m, G::kRank);
    }
    return s;
}

bool encoded(LinearPolicy down, LinearPolicy up, int m) {
    return m > kVector && allows_a8(down) && allows_a8(up);
}

std::size_t capacity(LinearPolicy down, LinearPolicy up, bool inject, int first, int last) {
    std::size_t cap = 0;
    if (first <= kVector) {
        // Alias and disjoint calls share one planning query.
        const int m = std::min(last, kVector);
        cap         = 2 * std::size_t(m) * G::kTotal * sizeof(Bf) + h2048_stream_partial_bytes(m);
    }
    if ((!allows_a8(down) || !allows_a8(up)) && last > kVector)
        cap =
            std::max(cap, std::size_t(last) * G::kTotal * sizeof(Bf) +
                              capacity_h2048(down, up, inject, std::max(first, kVector + 1), last));
    if (encoded(down, up, last)) {
        auto bytes = [&](int m) {
            WorkspaceLayoutBuilder layout;
            allocate_encoded(layout, m, inject);
            return layout.peak_bytes(1);
        };
        cap = std::max(cap, bytes(last));
        for (int end : {64, 128, kMedium})
            if (first <= end && end < last) cap = std::max(cap, bytes(end));
    }
    return cap;
}

void launch(Weights w, hc::Operands o, Tensor& x, Tensor* j, MemorySpan storage,
            CudaExecutionView e) {
    MemoryArena arena(storage);
    const int m       = o.columns;
    const auto stream = e.stream();
    if (m <= kVector) {
        const auto bytes = std::size_t(m) * G::kTotal * sizeof(Bf);
        auto* normalized = static_cast<Bf*>(arena.alloc_bytes(bytes).data);
        Bf* staged =
            o.input == o.residual ? static_cast<Bf*>(arena.alloc_bytes(bytes).data) : nullptr;
        auto* partials = static_cast<float*>(arena.alloc_bytes(h2048_stream_partial_bytes(m)).data);
        o.normalized   = normalized;
        return launch_stream<true>(w, o, partials, staged,
                                   {normalized, static_cast<Bf*>(x.data), m},
                                   j ? static_cast<float*>(j->data) : nullptr, stream);
    }
    if (!encoded(w.down.policy, w.up.policy, m)) {
        auto z       = arena.alloc(DType::BF16, {G::kWidth, G::kStreams, m});
        o.normalized = z.data;
        hc::launch_norm_combine(o.injection ? Form::CombineNorm : Form::AddNorm, o, e);
        launch_h2048(w, z, x, j, {arena, {}}, e);
        return;
    }

    const auto s      = allocate_encoded(arena, m, j != nullptr);
    float* next       = j ? static_cast<float*>(j->data) : nullptr;
    const auto* iw    = injection_weight(w);
    const auto submit = [&]<bool Unit, bool Inject>() {
        if (m <= kMedium) {
            with_segments(m, [&]<class S, int T>() {
                combine_stream_encode<S, Unit, Inject><<<m * G::kStreams, 256, 0, stream>>>(
                    o, iw, s.down.codes, s.down.scales, s.inverses);
                CUDA_CHECK(cudaGetLastError());
                launch_encoded_segments<S, T, true, Inject>(w.down.weight, m, next, s.down, nullptr,
                                                            s.up, stream);
            });
        } else {
            const auto encode = [&]<int Threads, bool InPlace>() {
                combine_norm_encode<Unit, Inject, Threads, InPlace><<<m, Threads, 0, stream>>>(
                    o, iw, s.down.codes, s.down.scales, s.inverses, next);
            };
            const auto submit_encode = [&]<int Threads>() {
                if (o.input == o.residual)
                    encode.template operator()<Threads, true>();
                else
                    encode.template operator()<Threads, false>();
            };
            if (m <= 2048)
                submit_encode.template operator()<256>();
            else
                submit_encode.template operator()<512>();
            CUDA_CHECK(cudaGetLastError());
        }
    };
    with_injection(next != nullptr, [&]<bool Inject>() {
        if (o.injection)
            submit.template operator()<false, Inject>();
        else
            submit.template operator()<true, Inject>();
    });

    if (m > kMedium) {
        const auto down = fp8_a8_operands(w.down.weight, s.down, m);
        const EncodeDownOutput output{s.up.codes, s.up.scales};
        using Short = Fp8A8TmaMmaSchedule<32, 64, 128, 2, 2, 4, 2, Fp8MmaRaster::RowFast>;
        using Mid   = Fp8A8TmaMmaSchedule<64, 64, 128, 4, 4, 3, 1, Fp8MmaRaster::RowFast>;
        using Bulk  = Fp8A8TmaMmaSchedule<64, 128, 128, 2, 4, 4, 1, Fp8MmaRaster::RowFast>;
        if (m <= 1024)
            launch_cluster_down<Short>(down, output, stream);
        else if (m <= 2048)
            launch_cluster_down<Mid>(down, output, stream);
        else
            launch_cluster_down<Bulk>(down, output, stream);
    }

    const UpOutput output{static_cast<const Bf*>(o.residual), static_cast<Bf*>(x.data), m,
                          static_cast<const Bf*>(o.weight), s.inverses};
    if (m <= 32)
        return launch_grouped_up<Segment<16, 16>, true>(w.up.weight, output, {nullptr, s.up}, 0,
                                                        stream);
    const auto up  = fp8_a8_operands(w.up.weight, s.up, m);
    using Epilogue = A8UpEpilogue<G, true, true>;
    if (m <= 128) {
        using Thin = Fp8ScheduleInstance<
            Fp8A8MmaSchedule<16, 32, 128, 1, 2, 2, 4, Cache::cg, Cache::ca,
                             Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::TokenFast>,
            G::kRank>;
        return launch_fp8_a8_mma<Thin>(up, output, Epilogue{}, stream, StreamRows<G, 8>{});
    }
    if (m <= 1024) {
        using Fold = TmaUpSchedule<Fp8ScheduleInstance<
            Fp8A8MmaSchedule<64, 128, 128, 4, 4, 2, 1, Cache::cg, Cache::ca,
                             Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::RowFast>,
            G::kRank>>;
        return launch_tma_up<G, Fold, Epilogue, true>(up, output, stream);
    }
    using Up = TmaUpSchedule<Fp8ScheduleInstance<
        Fp8A8MmaSchedule<64, 128, 128, 2, 4, 2, 1, Cache::cg, Cache::ca,
                         Fp8MmaFragmentPipeline::PingPong, Fp8MmaRaster::Grouped, 4>,
        G::kRank>>;
    launch_tma_up<G, Up, Epilogue>(up, output, stream);
}
} // namespace

void launch_h2048_stream_mix(Weights w, const Tensor& z, Tensor& out, Tensor* j,
                             Workspace workspace, CudaExecutionView execution) {
    hc::Operands o{};
    o.columns = z.ne[2];
    o.input   = z.data;
    auto* partials =
        static_cast<float*>(workspace.reserve(h2048_stream_partial_bytes(o.columns)).data);
    const UpOutput output{static_cast<const Bf*>(z.data), static_cast<Bf*>(out.data), o.columns};
    launch_stream<false>(w, o, partials, nullptr, output,
                         j ? static_cast<float*>(j->data) : nullptr, execution.stream());
}

const FusedImplementation fused_h2048{capacity, launch};
} // namespace ninfer::ops::detail::hc::mix::fp8
