#include "ninfer/core/execution_arena.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/moe/moe.h"
#include "ops/common/moe/bucket_hash.h"
#include "ops/common/moe/operands.h"
#include "ops/common/moe/planner.h"
#include "ops/cpu/moe/kernels.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <stdexcept>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace ninfer::ops {
namespace {

using namespace cpu_moe;

inline void spin_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("yield" ::: "memory");
#endif
}

CpuSimdTier detect_cpu_simd_tier() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("f16c")) {
        return CpuSimdTier::Avx512Bf16;
    }
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
        __builtin_cpu_supports("avx512dq") && __builtin_cpu_supports("avx512vl") &&
        __builtin_cpu_supports("f16c")) {
        return CpuSimdTier::Avx512;
    }
    if (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") &&
        __builtin_cpu_supports("f16c")) {
        return CpuSimdTier::Avx2;
    }
#endif
#endif
    return CpuSimdTier::Scalar;
}

CpuMoeKernelTable active_kernel_table() noexcept {
    static const CpuMoeKernelTable kTable = [] {
        const auto tier = detect_cpu_simd_tier();
#if defined(__x86_64__) || defined(_M_X64)
        if (tier == CpuSimdTier::Avx512Bf16) { return avx512_bf16_kernel_table(); }
        if (tier == CpuSimdTier::Avx512) { return avx512_kernel_table(); }
        if (tier == CpuSimdTier::Avx2) { return avx2_kernel_table(); }
#else
        (void)tier;
#endif
        return scalar_kernel_table();
    }();
    return kTable;
}

bool is_supported_cpu_qtype(QType q) noexcept {
    return q == QType::BF16 || q == QType::NVFP4 || q == QType::NVFP4_MUL ||
           q == QType::Q4_G64_FP16 || q == QType::Q5_G64_FP16 || q == QType::Q6_G64_FP16 ||
           q == QType::Q8_G32_FP16;
}

bool host_subset_selects(const ExpertSubset& subset, std::int32_t e, std::int32_t t) noexcept {
    if (e < 0) { return false; }
    switch (subset.kind) {
    case ExpertSubsetKind::All: return true;
    case ExpertSubsetKind::None: return false;
    case ExpertSubsetKind::MaskOnes:
        return static_cast<const std::uint32_t*>(subset.mask.data)[e] != 0U;
    case ExpertSubsetKind::MaskZeros:
        return static_cast<const std::uint32_t*>(subset.mask.data)[e] == 0U;
    case ExpertSubsetKind::BucketMask32: {
        const auto m = static_cast<const std::uint32_t*>(subset.mask.data)[e];
        const auto b =
            common::moe_bucket32(static_cast<std::uint32_t>(t), static_cast<std::uint32_t>(e));
        return (m & (1U << b)) != 0U;
    }
    }
    return false;
}

bool resolve_host_matrix(const WeightBankView& bank, std::int32_t logical_e,
                         CpuMoeMatrixView& out) noexcept {
    if (!bank.parent || !bank.parent->data) { return false; }
    if (logical_e < 0 || static_cast<std::uint32_t>(logical_e) >= bank.layout.region.count) {
        return false;
    }
    const auto phys = static_cast<std::uint64_t>(logical_e);
    const auto& g   = bank.parent->geometry;
    out             = CpuMoeMatrixView{};
    out.qtype       = bank.layout.format;
    out.layout      = bank.layout.layout;
    out.rows        = static_cast<std::int32_t>(bank.layout.region.rows);
    out.cols        = static_cast<std::int32_t>(bank.layout.columns);
    out.padded_cols = static_cast<std::int32_t>(g.padded_columns);
    out.codes       = reinterpret_cast<const std::uint8_t*>(
        bank.parent->data + bank.layout.codes.offset + phys * bank.layout.codes.expert_stride);
    if (bank.layout.high.expert_bytes > 0) {
        out.high = reinterpret_cast<const std::uint8_t*>(
            bank.parent->data + bank.layout.high.offset + phys * bank.layout.high.expert_stride);
    }
    if (bank.layout.layout == QuantLayout::Csf32) {
        out.csf = csf32_scale_view(*bank.parent, phys);
    } else if (bank.layout.scales.expert_bytes > 0) {
        out.scales = reinterpret_cast<const std::uint8_t*>(
            bank.parent->data + bank.layout.scales.offset + phys * bank.layout.scales.expert_stride);
    }
    if (bank.layout.has_matrix_scales) {
        const auto ms_idx = bank.layout.matrix_scale_begin + phys * bank.layout.matrix_scale_stride;
        if (ms_idx < bank.parent->matrix_scales.size()) {
            out.matrix_scale = bank.parent->matrix_scales[ms_idx];
        }
    }
    return true;
}

struct alignas(64) SpinBarrier {
    explicit SpinBarrier(std::uint32_t n) noexcept : total(n), arrived(0U) {}

    void wait() noexcept {
        if (total <= 1U) { return; }
        arrived.fetch_add(1U, std::memory_order_acq_rel);
        while (arrived.load(std::memory_order_acquire) < total) { spin_pause(); }
    }

    const std::uint32_t total;
    std::atomic<std::uint32_t> arrived;
};

struct CpuMoeTeamState {
    const CpuMoeKernelTable* kernels = nullptr;
    const CpuMoeExpertsView* experts = nullptr;
    const std::uint16_t* x_bf16      = nullptr;
    float* x_f32                     = nullptr;
    const bool* tok_bf16_safe        = nullptr;
    bool need_x_f32                  = false;
    float* mid_f32                   = nullptr;
    float* out_acc                   = nullptr;
    const std::int32_t* active_exp   = nullptr;
    const std::int32_t* offsets      = nullptr;
    const std::int32_t* counts       = nullptr;
    const std::int32_t* sorted_tok   = nullptr;
    const float* sorted_wt           = nullptr;
    const CpuMoeMatrixView* gu_mats  = nullptr;
    const CpuMoeMatrixView* dn_mats  = nullptr;
    const std::uint8_t* gu_valid     = nullptr;
    const std::uint8_t* dn_valid     = nullptr;
    MoeActivationSpec act{};
    std::int32_t T          = 0;
    std::int32_t H          = 0;
    std::int32_t I          = 0;
    std::int32_t num_active = 0;
    std::int32_t gu_tasks   = 0;
    std::int32_t i_blocks   = 0;
    std::int32_t h_blocks   = 0;
    const std::int32_t* task_ae   = nullptr;
    const std::int32_t* task_c0   = nullptr;
    const std::int32_t* task_cn   = nullptr;
    SpinBarrier* prep_bar         = nullptr;
    SpinBarrier* gate_bar         = nullptr;
};

constexpr std::int32_t kRowBlock = 16; // 1 cache line (64B) of FP32 outputs -> zero false sharing!

void cpu_moe_team_entry(void* raw_arg, std::uint32_t rank, std::uint32_t team_size) noexcept {
    auto& st = *static_cast<CpuMoeTeamState*>(raw_arg);
    const std::uint32_t r = rank;
    const std::uint32_t w = team_size;

    auto static_range = [&](std::int32_t total, std::int32_t& beg, std::int32_t& end) {
        const std::int32_t base = total / static_cast<std::int32_t>(w);
        const std::int32_t rem  = total % static_cast<std::int32_t>(w);
        beg = static_cast<std::int32_t>(r) * base + std::min<std::int32_t>(static_cast<std::int32_t>(r), rem);
        end = beg + base + (static_cast<std::int32_t>(r) < rem ? 1 : 0);
    };

    // Phase 0 (only when FP32 x is needed): parallel BF16 -> FP32 input conversion
    if (st.need_x_f32) {
        const std::int32_t total_elems = st.T * st.H;
        const std::int32_t chunks      = (total_elems + 63) / 64;
        std::int32_t cb, ce;
        static_range(chunks, cb, ce);
        for (std::int32_t ch = cb; ch < ce; ++ch) {
            const std::int32_t k0 = ch * 64;
            const std::int32_t k1 = std::min(k0 + 64, total_elems);
            for (std::int32_t k = k0; k < k1; ++k) { st.x_f32[k] = bf16_to_f32(st.x_bf16[k]); }
        }
        st.prep_bar->wait();
    }

    // Phase 1: GateUp partitioned across (col_task x i_blocks) -> scales linearly to 16 cores even at a=1!
    {
        const std::int32_t total_gu = st.gu_tasks * st.i_blocks;
        std::int32_t tb, te;
        static_range(total_gu, tb, te);
        for (std::int32_t idx = tb; idx < te; ++idx) {
            const std::int32_t ti = idx / st.i_blocks;
            const std::int32_t ib = idx - ti * st.i_blocks;
            const std::int32_t ae = st.task_ae[ti];
            if (!st.gu_valid[ae]) { continue; }
            const std::int32_t e     = st.active_exp[ae];
            const std::int32_t start = st.offsets[e] + st.task_c0[ti];
            const std::int32_t cn    = st.task_cn[ti];
            const std::int32_t r0    = ib * kRowBlock;
            const std::int32_t r1    = std::min(r0 + kRowBlock, st.I);

            float* mp[4];
            if (st.kernels->gate_up_bf16 != nullptr) {
                const std::uint16_t* xb[4];
                const float* xf[4];
                bool safe[4];
                for (int c = 0; c < cn; ++c) {
                    const std::int32_t tok = st.sorted_tok[start + c];
                    xb[c]   = st.x_bf16 + static_cast<std::int64_t>(tok) * st.H;
                    xf[c]   = st.x_f32 + static_cast<std::int64_t>(tok) * st.H;
                    safe[c] = st.tok_bf16_safe[tok];
                    mp[c]   = st.mid_f32 + static_cast<std::int64_t>(start + c) * st.I;
                }
                st.kernels->gate_up_bf16(st.gu_mats[ae], xb, xf, safe, cn, r0, r1, st.I, st.act,
                                         mp);
            } else {
                const float* xf[4];
                for (int c = 0; c < cn; ++c) {
                    const std::int32_t tok = st.sorted_tok[start + c];
                    xf[c] = st.x_f32 + static_cast<std::int64_t>(tok) * st.H;
                    mp[c] = st.mid_f32 + static_cast<std::int64_t>(start + c) * st.I;
                }
                st.kernels->gate_up(st.gu_mats[ae], xf, cn, r0, r1, st.I, st.act, mp);
            }
        }
    }

    st.gate_bar->wait();

    // Phase 2: Down partitioned by disjoint 16-row (64B cache-line) output slices -> zero false sharing!
    // When T <= 16, accumulate into a contiguous 1KB L1 stack buffer to avoid power-of-2 H set aliasing.
    {
        std::int32_t hb0, hb1;
        static_range(st.h_blocks, hb0, hb1);
        for (std::int32_t hb = hb0; hb < hb1; ++hb) {
            const std::int32_t h0     = hb * kRowBlock;
            const std::int32_t h1     = std::min(h0 + kRowBlock, st.H);
            const std::size_t n_bytes = static_cast<std::size_t>(h1 - h0) * sizeof(float);
            if (st.T <= 16) {
                alignas(64) float local_acc[16][kRowBlock]{};
                for (std::int32_t ti = 0; ti < st.gu_tasks; ++ti) {
                    const std::int32_t ae = st.task_ae[ti];
                    if (!st.dn_valid[ae]) { continue; }
                    const std::int32_t e     = st.active_exp[ae];
                    const std::int32_t start = st.offsets[e] + st.task_c0[ti];
                    const std::int32_t cn    = st.task_cn[ti];
                    const float* mp[4];
                    float* ap[4];
                    float rw[4];
                    for (int c = 0; c < cn; ++c) {
                        const std::int32_t tok = st.sorted_tok[start + c];
                        mp[c] = st.mid_f32 + static_cast<std::int64_t>(start + c) * st.I;
                        // Offset by -h0 so kernel indexing ap[c][r] hits local_acc[tok][r - h0].
                        ap[c] = local_acc[tok] - h0;
                        rw[c] = st.sorted_wt[start + c];
                    }
                    st.kernels->down(st.dn_mats[ae], mp, cn, h0, h1, rw, ap);
                }
                for (std::int32_t t = 0; t < st.T; ++t) {
                    std::memcpy(st.out_acc + static_cast<std::int64_t>(t) * st.H + h0, local_acc[t],
                                n_bytes);
                }
            } else {
                for (std::int32_t t = 0; t < st.T; ++t) {
                    std::memset(st.out_acc + static_cast<std::int64_t>(t) * st.H + h0, 0, n_bytes);
                }
                for (std::int32_t ti = 0; ti < st.gu_tasks; ++ti) {
                    const std::int32_t ae = st.task_ae[ti];
                    if (!st.dn_valid[ae]) { continue; }
                    const std::int32_t e     = st.active_exp[ae];
                    const std::int32_t start = st.offsets[e] + st.task_c0[ti];
                    const std::int32_t cn    = st.task_cn[ti];
                    const float* mp[4];
                    float* ap[4];
                    float rw[4];
                    for (int c = 0; c < cn; ++c) {
                        mp[c] = st.mid_f32 + static_cast<std::int64_t>(start + c) * st.I;
                        ap[c] = st.out_acc + static_cast<std::int64_t>(st.sorted_tok[start + c]) * st.H;
                        rw[c] = st.sorted_wt[start + c];
                    }
                    st.kernels->down(st.dn_mats[ae], mp, cn, h0, h1, rw, ap);
                }
            }
        }
    }
}

} // namespace

std::size_t cpu_routed_moe_workspace_capacity_bytes(const RoutedMoeSpec& spec,
                                                    ExpertSubsetKind subset,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    return common::plan_cpu_routed_moe_workspace_bytes(spec, subset, min_tokens, max_tokens);
}

void cpu_routed_moe(const Tensor& x_cpu, const RoutedMoeSpec& spec,
                    const CpuMoeExpertsView& experts, const ExpertRoutes& routes,
                    ExpertSubset subset, Tensor& out_fp32_cpu, WorkspaceArena& workspace,
                    const CpuExecutionView& exec) {
    common::validate_routed_moe_spec(spec);
    if (!is_supported_cpu_qtype(spec.ffn.gate_up_qtype) ||
        !is_supported_cpu_qtype(spec.ffn.down_qtype)) {
        throw std::invalid_argument("cpu_routed_moe: unsupported weight QType for CPU offload");
    }
    const std::int32_t T = x_cpu.ne[1];
    const std::int32_t H = spec.ffn.hidden;
    const std::int32_t I = spec.ffn.intermediate;
    const std::int32_t E = spec.experts;
    const std::int32_t K = spec.top_k;

    if (out_fp32_cpu.dtype != DType::FP32) {
        throw std::invalid_argument("cpu_routed_moe: out_fp32_cpu must have DType::FP32");
    }
    common::validate_moe_io_tensors(&x_cpu, H, T, DType::FP32, MoeEpilogue::Write, out_fp32_cpu,
                                    MoeExecOptions{}, false, -1);
    common::validate_moe_subset(subset, E, false, -1);
    if (subset.kind != ExpertSubsetKind::None) {
        common::validate_moe_routes(routes, K, T, false, -1);
        if (!experts.gate_up.parent || !experts.down.parent ||
            experts.gate_up.parent->memory_kind != MemoryKind::Cpu ||
            experts.down.parent->memory_kind != MemoryKind::Cpu) {
            throw std::invalid_argument("cpu_routed_moe: experts must reside in CPU memory");
        }
    }

    auto* out_acc = static_cast<float*>(out_fp32_cpu.data);
    if (subset.kind == ExpertSubsetKind::None) {
        std::memset(out_acc, 0, static_cast<std::size_t>(T) * H * sizeof(float));
        return;
    }

    auto scope   = workspace.scope();
    const auto A = static_cast<std::size_t>(T) * static_cast<std::size_t>(K);
    auto* x_f32 =
        reinterpret_cast<float*>(workspace.alloc_bytes(static_cast<std::size_t>(T) * H * sizeof(float)).data);
    auto* mid_f32 =
        reinterpret_cast<float*>(workspace.alloc_bytes(A * static_cast<std::size_t>(I) * sizeof(float)).data);
    auto* counts = reinterpret_cast<std::int32_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(E + 1) * sizeof(std::int32_t)).data);
    auto* offsets = reinterpret_cast<std::int32_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(E + 1) * sizeof(std::int32_t)).data);
    auto* cursors = reinterpret_cast<std::int32_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(E + 1) * sizeof(std::int32_t)).data);
    auto* active_exp = reinterpret_cast<std::int32_t*>(
        workspace.alloc_bytes(static_cast<std::size_t>(E + 1) * sizeof(std::int32_t)).data);
    auto* sorted_tok =
        reinterpret_cast<std::int32_t*>(workspace.alloc_bytes(A * sizeof(std::int32_t)).data);
    auto* sorted_wt = reinterpret_cast<float*>(workspace.alloc_bytes(A * sizeof(float)).data);

    std::memset(counts, 0, static_cast<std::size_t>(E + 1) * sizeof(std::int32_t));

    const auto* x_bf16    = static_cast<const std::uint16_t*>(x_cpu.data);
    const auto* route_ids = static_cast<const std::int32_t*>(routes.ids.data);
    const auto* route_wts = static_cast<const float*>(routes.coefficients.data);

    for (std::int32_t t = 0; t < T; ++t) {
        for (std::int32_t j = 0; j < K; ++j) {
            const std::int32_t e = route_ids[t * K + j];
            if (e < 0 || e >= E) { continue; }
            if (host_subset_selects(subset, e, t)) { counts[e] += 1; }
        }
    }

    std::int32_t num_active = 0;
    std::int32_t run        = 0;
    for (std::int32_t e = 0; e < E; ++e) {
        offsets[e] = run;
        cursors[e] = run;
        if (counts[e] > 0) { active_exp[num_active++] = e; }
        run += counts[e];
    }
    offsets[E] = run;

    if (num_active == 0) {
        std::memset(out_acc, 0, static_cast<std::size_t>(T) * H * sizeof(float));
        return;
    }

    for (std::int32_t t = 0; t < T; ++t) {
        for (std::int32_t j = 0; j < K; ++j) {
            const std::int32_t e = route_ids[t * K + j];
            if (e < 0 || e >= E) { continue; }
            if (!host_subset_selects(subset, e, t)) { continue; }
            const std::int32_t p = cursors[e]++;
            sorted_tok[p]        = t;
            sorted_wt[p]         = route_wts[t * K + j];
        }
    }

    const auto kernels = active_kernel_table();

    // Stack-resident descriptors for common offload sizes (zero heap allocations on hot path).
    constexpr std::int32_t kStackActive = 128;
    constexpr std::int32_t kStackTasks  = 512;
    constexpr std::int32_t kStackToks   = 256;

    CpuMoeMatrixView gu_mats_stack[kStackActive];
    CpuMoeMatrixView dn_mats_stack[kStackActive];
    std::uint8_t gu_valid_stack[kStackActive];
    std::uint8_t dn_valid_stack[kStackActive];
    std::vector<CpuMoeMatrixView> gu_mats_heap;
    std::vector<CpuMoeMatrixView> dn_mats_heap;
    std::vector<std::uint8_t> gu_valid_heap;
    std::vector<std::uint8_t> dn_valid_heap;

    CpuMoeMatrixView* gu_mats = gu_mats_stack;
    CpuMoeMatrixView* dn_mats = dn_mats_stack;
    std::uint8_t* gu_valid    = gu_valid_stack;
    std::uint8_t* dn_valid    = dn_valid_stack;
    if (num_active > kStackActive) {
        gu_mats_heap.resize(static_cast<std::size_t>(num_active));
        dn_mats_heap.resize(static_cast<std::size_t>(num_active));
        gu_valid_heap.resize(static_cast<std::size_t>(num_active), 0U);
        dn_valid_heap.resize(static_cast<std::size_t>(num_active), 0U);
        gu_mats  = gu_mats_heap.data();
        dn_mats  = dn_mats_heap.data();
        gu_valid = gu_valid_heap.data();
        dn_valid = dn_valid_heap.data();
    }

    const std::int32_t max_tasks = static_cast<std::int32_t>(A);
    std::int32_t task_ae_stack[kStackTasks];
    std::int32_t task_c0_stack[kStackTasks];
    std::int32_t task_cn_stack[kStackTasks];
    std::vector<std::int32_t> task_ae_heap;
    std::vector<std::int32_t> task_c0_heap;
    std::vector<std::int32_t> task_cn_heap;

    std::int32_t* task_ae = task_ae_stack;
    std::int32_t* task_c0 = task_c0_stack;
    std::int32_t* task_cn = task_cn_stack;
    if (max_tasks > kStackTasks) {
        task_ae_heap.resize(static_cast<std::size_t>(max_tasks));
        task_c0_heap.resize(static_cast<std::size_t>(max_tasks));
        task_cn_heap.resize(static_cast<std::size_t>(max_tasks));
        task_ae = task_ae_heap.data();
        task_c0 = task_c0_heap.data();
        task_cn = task_cn_heap.data();
    }

    std::int32_t num_tasks = 0;
    for (std::int32_t ae = 0; ae < num_active; ++ae) {
        const std::int32_t e   = active_exp[ae];
        gu_valid[ae]           = resolve_host_matrix(experts.gate_up, e, gu_mats[ae]) ? 1U : 0U;
        dn_valid[ae]           = resolve_host_matrix(experts.down, e, dn_mats[ae]) ? 1U : 0U;
        const std::int32_t cnt = counts[e];
        for (std::int32_t c0 = 0; c0 < cnt;) {
            const std::int32_t rem = cnt - c0;
            const std::int32_t cn  = (rem >= 4) ? 4 : ((rem >= 2) ? 2 : 1);
            task_ae[num_tasks]     = ae;
            task_c0[num_tasks]     = c0;
            task_cn[num_tasks]     = cn;
            ++num_tasks;
            c0 += cn;
        }
    }

    // Determine if BF16 GateUp path handles ALL tokens without needing x_f32 conversion
    const bool gu_can_bf16 =
        (kernels.gate_up_bf16 != nullptr) && (kernels.bf16_safe != nullptr) &&
        ((spec.ffn.gate_up_qtype == QType::Q4_G64_FP16 && (H % 64) == 0) ||
         ((spec.ffn.gate_up_qtype == QType::NVFP4 || spec.ffn.gate_up_qtype == QType::NVFP4_MUL) &&
          experts.gate_up.layout.layout != QuantLayout::Csf32 && (H % 32) == 0) ||
         (spec.ffn.gate_up_qtype == QType::BF16 && (H % 32) == 0));

    std::uint8_t tok_safe_stack[kStackToks];
    std::vector<std::uint8_t> tok_safe_heap;
    std::uint8_t* tok_safe_u8 = tok_safe_stack;
    if (T > kStackToks) {
        tok_safe_heap.resize(static_cast<std::size_t>(T), 0U);
        tok_safe_u8 = tok_safe_heap.data();
    }

    bool need_x_f32 = !gu_can_bf16;
    if (gu_can_bf16) {
        for (std::int32_t t = 0; t < T; ++t) {
            const bool ok  = kernels.bf16_safe(x_bf16 + static_cast<std::int64_t>(t) * H, H,
                                               spec.ffn.gate_up_qtype);
            tok_safe_u8[t] = ok ? 1U : 0U;
            if (!ok) { need_x_f32 = true; }
        }
    } else {
        std::memset(tok_safe_u8, 0, static_cast<std::size_t>(T));
    }

    const std::int32_t i_blocks = (I + kRowBlock - 1) / kRowBlock;
    const std::int32_t h_blocks = (H + kRowBlock - 1) / kRowBlock;
    const std::uint32_t max_w   = (exec.pool && exec.workers > 1U) ? exec.workers : 1U;
    const std::uint32_t eff_w   = std::min<std::uint32_t>(
        max_w, static_cast<std::uint32_t>(std::max<std::int32_t>(
                   1, std::max<std::int32_t>(num_tasks * i_blocks, h_blocks))));

    SpinBarrier prep_bar(eff_w);
    SpinBarrier gate_bar(eff_w);

    CpuMoeTeamState state{};
    state.kernels       = &kernels;
    state.experts       = &experts;
    state.x_bf16        = x_bf16;
    state.x_f32         = x_f32;
    state.tok_bf16_safe = reinterpret_cast<const bool*>(tok_safe_u8);
    state.need_x_f32    = need_x_f32;
    state.mid_f32       = mid_f32;
    state.out_acc       = out_acc;
    state.active_exp    = active_exp;
    state.offsets       = offsets;
    state.counts        = counts;
    state.sorted_tok    = sorted_tok;
    state.sorted_wt     = sorted_wt;
    state.gu_mats       = gu_mats;
    state.dn_mats       = dn_mats;
    state.gu_valid      = gu_valid;
    state.dn_valid      = dn_valid;
    state.act           = spec.ffn.activation;
    state.T             = T;
    state.H             = H;
    state.I             = I;
    state.num_active    = num_active;
    state.gu_tasks      = num_tasks;
    state.i_blocks      = i_blocks;
    state.h_blocks      = h_blocks;
    state.task_ae       = task_ae;
    state.task_c0       = task_c0;
    state.task_cn       = task_cn;
    state.prep_bar      = &prep_bar;
    state.gate_bar      = &gate_bar;

    if (eff_w > 1U && exec.pool != nullptr) {
        exec.pool->run_team(eff_w, &cpu_moe_team_entry, &state);
    } else {
        cpu_moe_team_entry(&state, 0U, 1U);
    }
}

} // namespace ninfer::ops
