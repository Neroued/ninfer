#include "shared/sm12x/linear/bf16/bf16_cpasync_mma.cuh"
#include "shared/sm12x/linear/bf16/bf16_dispatch_helper.cuh"
#include "shared/sm12x/linear/bf16/bf16_tma_mma.cuh"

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
    const TileWork tile{.tile_m     = static_cast<int>(blockIdx.z),
                        .tile_n     = static_cast<int>(blockIdx.x),
                        .k_tile_end = 1,
                        .valid      = true};
    bf16_cpasync_mma_body<Spec, true, FullTokens, true, ContiguousBf16Output, IdentityEpilogue>(
        lane.x, lane.w, lane.out, IdentityEpilogue{}, nullptr, {}, tile, lane.out.ld, Spec.static_k,
        tokens);
}

template <int Columns>
constexpr auto pair_schedule() {
    auto spec = kSpecCpAsync_64x16_K128;
    spec.tile.n = Columns;
    spec.warp.m = Columns == 64 ? 32 : 16;
    spec.warp.n = Columns == 16 ? 8 : 16;
    return spec;
}

template <int Rows, int Columns>
SM12X_HD constexpr auto pair_tma_schedule() {
    auto spec = kSpecTma_64x128_K64;
    spec.tile.m      = Rows;
    spec.tile.n      = Columns;
    spec.tile.k      = kSpecCpAsync_64x16_K128.static_k;
    spec.pipe.stages = 1;
    return spec;
}

// A single whole-K TMA transaction per operand leaves all eight warps
// available to compute, with two independent tiles resident on each SM.
template <int Rows, int Columns>
__global__ __launch_bounds__(256, 2) void bf16_pair_tma_kernel(
    const __grid_constant__ Bf16TmaDescriptors a, const __grid_constant__ Bf16TmaDescriptors b,
    ContiguousBf16Output y0, ContiguousBf16Output y1, int tokens) {
    constexpr auto spec = pair_tma_schedule<Rows, Columns>();
    constexpr int bytes = bf16_tma_tensor_bytes<spec>();
    static_assert(spec.consumer_warps() == 8);
    const auto& desc = blockIdx.y == 0 ? a : b;
    const auto out   = blockIdx.y == 0 ? y0 : y1;
    const int row    = static_cast<int>(blockIdx.z) * Rows;
    const int token  = static_cast<int>(blockIdx.x) * Columns;
    extern __shared__ __align__(128) unsigned char raw[];
    auto* weights = reinterpret_cast<__nv_bfloat16*>(raw);
    auto* inputs  = weights + Rows * spec.tile.k;
    auto* ready   = reinterpret_cast<std::uint64_t*>(raw + bytes);
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        common::cta_mbarrier_init(ready, 1);
        common::cta_mbarrier_fence_init();
        common::cta_mbarrier_arrive_expect_tx(ready, bytes);
        issue_bf16_tma<false>(weights, &desc.weight, 0, row, ready);
        issue_bf16_tma<false>(inputs, &desc.activation, 0, token, ready);
    }
    __syncthreads();
    common::cta_mbarrier_wait(ready, 0);
    float acc[spec.mma_m()][spec.mma_n()][4]{};
    bf16_tma_compute_stage<spec>(weights, inputs, acc, tid >> 5, tid & 31);
    __syncthreads();
    finish_mma_tile_vectorized<Rows, Columns, 32, 32, 0, 256, false, false, false>(
        out, IdentityEpilogue{}, raw, acc, row, token, out.ld, tokens);
}

} // namespace

bool try_launch_pair(const Tensor& x0, const Tensor& x1, const Weight& w0, const Weight& w1,
                     Tensor& y0, Tensor& y1, cudaStream_t stream) {
    constexpr auto base = kSpecCpAsync_64x16_K128;
    const int tokens    = x0.ne[1];
    if (w0.k != base.static_k || w0.n % base.tile.m || w0.n / base.tile.m > 65535) { return false; }
    auto lane = [](const Tensor& x, const Weight& w, Tensor& y) {
        return Projection{static_cast<const __nv_bfloat16*>(x.data),
                          static_cast<const __nv_bfloat16*>(w.qdata),
                          {static_cast<__nv_bfloat16*>(y.data), w.n}};
    };
    const auto run = [&]<int Columns>() {
        constexpr auto spec  = pair_schedule<Columns>();
        constexpr auto bytes = bf16_cpasync_smem_bytes<spec>();
        const dim3 grid(common::div_up(tokens, Columns), 2, w0.n / spec.tile.m);
        if (tokens % Columns == 0) {
            bf16_pair_kernel<spec, true><<<grid, spec.threads(), bytes, stream>>>(
                lane(x0, w0, y0), lane(x1, w1, y1), tokens);
        } else {
            bf16_pair_kernel<spec, false><<<grid, spec.threads(), bytes, stream>>>(
                lane(x0, w0, y0), lane(x1, w1, y1), tokens);
        }
        CUDA_CHECK(cudaGetLastError());
    };
    const auto tma = [&]<int Rows, int Columns>() {
        constexpr auto spec = pair_tma_schedule<Rows, Columns>();
        const auto maps     = [&](const Tensor& x, const Weight& w) {
            return Bf16TmaDescriptors{
                make_bf16_tma_map<spec.tile.k, false>(static_cast<const __nv_bfloat16*>(w.qdata),
                                                          w.n, w.k, Rows),
                make_bf16_tma_map<spec.tile.k, false>(static_cast<const __nv_bfloat16*>(x.data),
                                                          tokens, w.k, Columns)};
        };
        constexpr int bytes   = bf16_tma_tensor_bytes<spec>() + sizeof(std::uint64_t);
        constexpr auto kernel = bf16_pair_tma_kernel<Rows, Columns>;
        const int m           = w0.n / Rows;
        const int n           = common::div_up(tokens, Columns);
        const dim3 grid(n, 2, m);
        common::prepare_shared<bytes, kernel, true>(x0.device_id);
        kernel<<<grid, 256, bytes, stream>>>(maps(x0, w0), maps(x1, w1), lane(x0, w0, y0).out,
                                             lane(x1, w1, y1).out, tokens);
        CUDA_CHECK(cudaGetLastError());
    };
    // Small grids benefit from the shorter cp.async launch. Once several
    // token tiles share each row strip, issue two whole-K TMA loads. The
    // taller tile reuses activation lines across more rows on medium strips.
    // Wider tiles halve the number of weight reads on long strips.
    if (tokens <= 16) {
        run.template operator()<16>();
    } else if (tokens <= 128) {
        run.template operator()<32>();
    } else if (tokens <= 192) {
        run.template operator()<64>();
    } else if (w0.n % 128 == 0 && tokens > 256 && tokens <= 1536) {
        tma.template operator()<128, 64>();
    } else {
        tma.template operator()<64, 128>();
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
