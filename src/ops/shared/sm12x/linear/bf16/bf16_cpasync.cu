#include "shared/sm12x/linear/bf16/bf16_cpasync_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"

namespace ninfer::ops::sm12x::bf16 {

namespace {

struct Projection {
    const __nv_bfloat16* x;
    const __nv_bfloat16* w;
    ContiguousBf16Output out;
};

// The second grid axis adds independent CTAs without increasing the K
// reduction depth or allocating a temporary concatenated matrix.
template <GemmKernelSpec Spec, bool FullTokens>
__global__ __launch_bounds__(Spec.threads(), Spec.pipe.min_blocks)
void bf16_pair_kernel(Projection first, Projection second, int tokens) {
    const auto& lane = blockIdx.y == 0 ? first : second;
    // Token tiles of the same row strip run together to reuse weights.
    const TileWork tile{.tile_m = static_cast<int>(blockIdx.z),
                        .tile_n = static_cast<int>(blockIdx.x),
                        .k_tile_end = 1, .valid = true};
    bf16_cpasync_mma_body<Spec, true, FullTokens, true, ContiguousBf16Output, IdentityEpilogue,
                          false, (Spec.tile.m == 128)>(
        lane.x, lane.w, lane.out, IdentityEpilogue{}, nullptr, {}, tile, lane.out.ld,
        Spec.static_k, tokens);
}

template <int Rows, int Columns>
constexpr auto pair_schedule() {
    auto spec = kSpecCpAsync_64x16_K128;
    spec.tile.m = Rows;
    spec.tile.n = Columns;
    spec.warp.m = Columns == 64 ? 32 : 16;
    spec.warp.n = Rows == 128 ? 32 : Columns == 16 ? 8 : 16;
    return spec;
}

} // namespace

bool try_launch_pair(const Tensor& x0, const Tensor& x1, const Weight& w0, const Weight& w1,
                     Tensor& y0, Tensor& y1, cudaStream_t stream) {
    constexpr auto base = kSpecCpAsync_64x16_K128;
    const int tokens = x0.ne[1];
    if (w0.k != base.static_k || w0.n % base.tile.m || tokens > 512 ||
        w0.n / base.tile.m > 65535) { return false; }
    auto lane = [](const Tensor& x, const Weight& w, Tensor& y) {
        return Projection{static_cast<const __nv_bfloat16*>(x.data),
                          static_cast<const __nv_bfloat16*>(w.qdata),
                          {static_cast<__nv_bfloat16*>(y.data), w.n}};
    };
    const auto run = [&]<int Rows, int Columns>() {
        constexpr auto spec = pair_schedule<Rows, Columns>();
        constexpr auto bytes = bf16_cpasync_smem_bytes<spec>();
        const dim3 grid(common::div_up(tokens, Columns), 2, w0.n / Rows);
        if (tokens % Columns == 0) {
            bf16_pair_kernel<spec, true><<<grid, spec.threads(), bytes, stream>>>(
                lane(x0, w0, y0), lane(x1, w1, y1), tokens);
        } else {
            bf16_pair_kernel<spec, false><<<grid, spec.threads(), bytes, stream>>>(
                lane(x0, w0, y0), lane(x1, w1, y1), tokens);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    // Keep at most four consecutive token tiles on a strip until there
    // is enough output traffic for a larger streaming store tile.
    if (tokens <= 16) {
        run.template operator()<64, 16>();
    } else if (tokens <= 128) {
        run.template operator()<64, 32>();
    } else if (tokens <= 192 || w0.n % 128) {
        run.template operator()<64, 64>();
    } else {
        run.template operator()<128, 64>();
    }
    return true;
}

bool dispatch_bf16_cpasync(std::uint32_t id, const Bf16LaunchArgs& a) {
    auto go = [&]<GemmKernelSpec Spec>() {
        with_bf16_output_epilogue(a, [&](auto out, auto ep) {
            launch_bf16_cpasync_mma<Spec>(a.x, a.w, out, ep, a.split_partials, a.sched, a.m, a.k,
                                          a.n, a.device_id, a.stream);
        });
        return true;
    };
    switch (id) {
    case kBf16CpAsync_32x16_K64: return go.template operator()<kSpecCpAsync_32x16_K64>();
    case kBf16CpAsync_32x32_K128: return go.template operator()<kSpecCpAsync_32x32_K128>();
    case kBf16CpAsync_32x32_K192: return go.template operator()<kSpecCpAsync_32x32_K192>();
    case kBf16CpAsync_32x64_K256: return go.template operator()<kSpecCpAsync_32x64_K256>();
    case kBf16CpAsync_64x32_K64: return go.template operator()<kSpecCpAsync_64x32_K64>();
    case kBf16CpAsync_64x64_K64: return go.template operator()<kSpecCpAsync_64x64_K64>();
    default: return false;
    }
}

} // namespace ninfer::ops::sm12x::bf16
