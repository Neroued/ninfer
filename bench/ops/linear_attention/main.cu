#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/tensor.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/linear/linear_split.h"
#include <array>
#include "ninfer/ops/linear_attention/causal_conv.h"
#include "ninfer/ops/linear_attention/gdn.h"
#include "ninfer/ops/linear_attention/kda.h"
#include "ninfer/ops/weight_preparer.h"
#include "common/testing/linear/weight_factory.h"
#include "../common/bench_harness.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

using namespace ninfer;
using namespace ninfer::ops;
using namespace ninfer::ops::bench;

namespace {

struct KdaCase {
    LinearAttentionGeometry geometry;
    DType state_dtype;
};

constexpr KdaCase kKdaCases[] = {
    {{128, 128, 32, 32}, DType::FP32}, {{128, 128, 32, 32}, DType::BF16},
    {{128, 128, 64, 64}, DType::FP32}, {{128, 128, 64, 64}, DType::BF16},
};

struct BenchCfg {
    std::string suite     = "all";
    bool use_graph        = true;
    bool cold_cache       = true;
    bool body_timing      = true;
    bool glm5next         = false;
    int graph_batch       = 1;
    int warmup            = 10;
    int repeat            = 50;
    std::size_t flush_mib = 0;
};

MeasureConfig make_la_measure_cfg(const BenchCfg& cfg) {
    const TimingMode timing =
        !cfg.use_graph ? TimingMode::Eager
                       : (cfg.body_timing ? TimingMode::GraphBody : TimingMode::GraphLaunch);
    return MeasureConfig{
        .cache            = cfg.cold_cache ? CacheProtocol::ColdPerCall
                                           : CacheProtocol::WarmUpperBound,
        .timing           = timing,
        .warmup           = cfg.warmup,
        .repeat           = cfg.repeat,
        .calls_per_sample = cfg.graph_batch,
    };
}

template <class LaunchFn, class RestoreFn = NoopRestore>
TimingStats time_op(const DeviceContext& dev, const BenchCfg& cfg, const L2FlushContext& flush,
                    LaunchFn&& fn, RestoreFn&& restore = {}) {
    // Fixture fills use the default stream. Finish them before restoring the
    // first image on the non-blocking compute stream for the uncaptured prime.
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
    restore();
    return measure_op(dev, make_la_measure_cfg(cfg), flush, std::forward<LaunchFn>(fn),
                      std::forward<RestoreFn>(restore));
}

std::size_t align256(std::size_t x) { return ((x + 255U) / 256U) * 256U; }

void fill_bf16(DeviceBuffer& buf, std::size_t count, std::uint64_t seed, float lo = -0.5F,
               float hi = 0.5F) {
    if (count == 0) { return; }
    fill_bf16_uniform_kernel<<<1024, 256>>>(reinterpret_cast<__nv_bfloat16*>(buf.data()), count,
                                            seed, lo, hi);
    CUDA_CHECK(cudaGetLastError());
}

void fill_f32(DeviceBuffer& buf, std::size_t count, std::uint64_t seed, float lo = -0.35F,
              float hi = -0.02F) {
    if (count == 0) { return; }
    fill_f32_uniform_kernel<<<1024, 256>>>(reinterpret_cast<float*>(buf.data()), count, seed, lo,
                                           hi);
    CUDA_CHECK(cudaGetLastError());
}

void h2d_sync(void* dst, const void* src, std::size_t bytes) {
    if (bytes == 0) { return; }
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaStreamSynchronize(nullptr));
}

struct BenchStateArena {
    DeviceBuffer arena;
    DeviceBuffer init_snapshot;
    DeviceBuffer src_off_buf;
    DeviceBuffer dst_off_buf;
    Tensor src_off;
    Tensor dst_off;
    StateFieldSlice conv_field{};
    StateFieldSlice rec_field{};
    std::size_t image_bytes = 0;

    static BenchStateArena make(const DeviceContext& dev, int num_seqs, std::uint32_t layers,
                                int conv_channels, LinearAttentionGeometry geom, DType rec_dtype,
                                bool alias_slots, bool zero_init = false) {
        const std::size_t conv_layer_bytes =
            conv_channels > 0 ? static_cast<std::size_t>(conv_channels) * 3 * 2ULL : 0ULL;
        const std::size_t conv_stride = conv_channels > 0 ? align256(conv_layer_bytes) : 0ULL;
        const std::size_t rec_layer_bytes =
            static_cast<std::size_t>(geom.key_dim) * geom.value_dim * geom.value_heads *
            dtype_size(rec_dtype);
        const std::size_t rec_stride = align256(rec_layer_bytes);

        std::size_t off = 0;
        StateFieldSlice cf{};
        if (conv_channels > 0) {
            cf = {off, conv_stride, conv_layer_bytes, DType::BF16, layers};
            off += align256(conv_stride * layers);
        }
        StateFieldSlice rf{off, rec_stride, rec_layer_bytes, rec_dtype, layers};
        off += align256(rec_stride * layers);
        const std::size_t img_bytes = std::max<std::size_t>(256, align256(off));
        const int num_slots         = alias_slots ? num_seqs : (num_seqs * 2);

        DeviceBuffer arena(dev.device_id(), static_cast<std::size_t>(num_slots) * img_bytes);
        if (rec_dtype == DType::BF16) {
            fill_bf16(arena, arena.size() / 2, 0x211ULL, -0.02F, 0.02F);
        } else {
            fill_f32(arena, arena.size() / 4, 0x211ULL, -0.02F, 0.02F);
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        DeviceBuffer init_snapshot;
        if (alias_slots) {
            init_snapshot = DeviceBuffer(dev.device_id(), arena.size());
            CUDA_CHECK(cudaMemcpy(init_snapshot.data(), arena.data(), arena.size(),
                                  cudaMemcpyDeviceToDevice));
        }

        std::vector<std::int64_t> hs(num_seqs), hd(num_seqs);
        for (int i = 0; i < num_seqs; ++i) {
            hs[i] = zero_init ? static_cast<std::int64_t>(context::kInvalidByteOffset)
                              : static_cast<std::int64_t>(static_cast<std::size_t>(i) * img_bytes);
            hd[i] = static_cast<std::int64_t>(
                static_cast<std::size_t>(alias_slots ? i : (num_seqs + i)) * img_bytes);
        }
        DeviceBuffer sb(dev.device_id(), hs.size() * sizeof(std::int64_t));
        DeviceBuffer db(dev.device_id(), hd.size() * sizeof(std::int64_t));
        h2d_sync(sb.data(), hs.data(), hs.size() * sizeof(std::int64_t));
        h2d_sync(db.data(), hd.data(), hd.size() * sizeof(std::int64_t));
        Tensor st(sb.span(), DType::I64, {num_seqs});
        Tensor dt(db.span(), DType::I64, {num_seqs});
        return {std::move(arena), std::move(init_snapshot), std::move(sb), std::move(db),
                st,               dt,                       cf,            rf,
                img_bytes};
    }

    void restore_initial(cudaStream_t stream) {
        if (init_snapshot.size() != 0) {
            CUDA_CHECK(cudaMemcpyAsync(arena.data(), init_snapshot.data(), arena.size(),
                                       cudaMemcpyDeviceToDevice, stream));
        }
    }

    StateImageBatchView batch_view(int num_seqs) {
        return {arena.span(), src_off, dst_off, image_bytes, num_seqs};
    }
    LinearStateView rec_view(std::uint32_t layer, int num_seqs) {
        return {batch_view(num_seqs), rec_field, layer};
    }
    LinearStateView conv_view(std::uint32_t layer, int num_seqs) {
        return {batch_view(num_seqs), conv_field, layer};
    }
    static bool fits_vram(std::size_t needed_bytes) {
        std::size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) { return false; }
        return needed_bytes + (1536ULL << 20) < free_b;
    }
    LinearStateAllLayersView all_layers(int num_seqs, bool with_conv) {
        return {batch_view(num_seqs), with_conv ? conv_field : StateFieldSlice{}, rec_field};
    }
};

void print_row(const char* suite, const std::string& label, const TimingStats& st,
               std::uint64_t bytes, double flops, const HardwareRoofline& hw,
               CacheProtocol cache, AuditSummary& audit, bool intra_call_reuse = false) {
    const double us      = st.median_us;
    const auto chk       = evaluate_roofline_check(
        hw, st,
        WorkloadModel::total_io(static_cast<double>(bytes), flops, hw.bf16_f32_tflops,
                                intra_call_reuse),
        cache);
    audit.record(chk);
    const double gbs     = us > 0 ? static_cast<double>(bytes) / (us * 1e3) : 0.0;
    const double bw_pct  = hw.sustained_read_gbs > 0 ? (100.0 * gbs / hw.sustained_read_gbs) : 0.0;
    const double tflops  = us > 0 ? flops / (us * 1e6) : 0.0;
    const double mem_us  = hw.sustained_read_gbs > 0
                               ? static_cast<double>(bytes) / (hw.sustained_read_gbs * 1e3)
                               : 0.0;
    const double cmp_us  = hw.bf16_f32_tflops > 0 ? flops / (hw.bf16_f32_tflops * 1e6) : 0.0;
    const double roof_us = std::max(mem_us, cmp_us);
    const double roof_pct = us > 0 ? (100.0 * roof_us / us) : 0.0;
    std::printf("%-9s %-44s %8.2f us | %7.1f GB/s (%5.1f%% BW) | %6.2f TF | %5.1f%% Roof | %llu B %.0f FLOP%s\n", suite,
                label.c_str(), us, gbs, bw_pct, tflops, roof_pct, static_cast<unsigned long long>(bytes), flops,
                chk.flag_over_live_bw ? " [CHECK:OVER_LIVE_BW]" : "");
}

// Logical HBM bytes for GDN (matching v1 traffic.h running_traffic)
std::uint64_t gdn_logical_bytes(LinearAttentionGeometry g, int tokens, int batch, DType st_dt,
                                bool zero_init = false) {
    const std::uint64_t qk   = 128ULL * g.qk_heads * tokens * batch * 2ULL;
    const std::uint64_t v    = 128ULL * g.value_heads * tokens * batch * 2ULL;
    const std::uint64_t gate = static_cast<std::uint64_t>(g.value_heads) * tokens * batch * 4ULL;
    const std::uint64_t st   = 128ULL * 128ULL * g.value_heads * batch * dtype_size(st_dt);
    return (2ULL * qk + v + 2ULL * gate + (zero_init ? 0ULL : st)) + (v + st);
}

// Logical HBM bytes for KDA (matching v1 kda traffic.h)
std::uint64_t kda_logical_bytes(LinearAttentionGeometry g, int tokens, int batch, DType st_dt,
                                bool zero_init = false) {
    const std::uint64_t qk = 128ULL * g.qk_heads * tokens * batch * 2ULL;
    const std::uint64_t vg = 128ULL * g.value_heads * tokens * batch * 2ULL;
    const std::uint64_t b  = static_cast<std::uint64_t>(g.value_heads) * tokens * batch * 2ULL;
    const std::uint64_t p  = 129ULL * g.value_heads * 4ULL;
    const std::uint64_t st = 128ULL * 128ULL * g.value_heads * batch * dtype_size(st_dt);
    return (2ULL * qk + 2ULL * vg + b + p + (zero_init ? 0ULL : st)) + (vg + st);
}

// Approximate FLOPs for GDN/KDA recurrence (3 matvecs/token: S*k, outer(delta,k), S*q = 6*128*128*Hv*N)
double linear_attn_flops(LinearAttentionGeometry g, std::int64_t total_tokens) {
    return 6.0 * 128.0 * 128.0 * static_cast<double>(g.value_heads) *
           static_cast<double>(total_tokens);
}

void run_suite1_decode(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                       const L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 1: Decode T=1 (Batched L3 StateImage, cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    // GDN Decode
    for (LinearAttentionGeometry g :
         {LinearAttentionGeometry{128, 128, 16, 48}, LinearAttentionGeometry{128, 128, 16, 32}}) {
        if (cfg.glm5next) { continue; }
        for (DType dt : {DType::FP32, DType::BF16}) {
            for (int B : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
                const int W = 1;
                const std::size_t est = static_cast<std::size_t>(B) * g.value_heads * 128ULL * 128ULL * dtype_size(dt) * 2ULL;
                if (!BenchStateArena::fits_vram(est)) { continue; }
                DeviceBuffer q(dev.device_id(), 128ULL * g.qk_heads * W * B * 2ULL);
                DeviceBuffer k(dev.device_id(), 128ULL * g.qk_heads * W * B * 2ULL);
                DeviceBuffer v(dev.device_id(), 128ULL * g.value_heads * W * B * 2ULL);
                DeviceBuffer gg(dev.device_id(), static_cast<std::size_t>(g.value_heads) * W * B * 4ULL);
                DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(g.value_heads) * W * B * 4ULL);
                DeviceBuffer out(dev.device_id(), 128ULL * g.value_heads * W * B * 2ULL);
                fill_bf16(q, 128ULL * g.qk_heads * W * B, 1);
                fill_bf16(k, 128ULL * g.qk_heads * W * B, 2);
                fill_bf16(v, 128ULL * g.value_heads * W * B, 3);
                fill_f32(gg, static_cast<std::size_t>(g.value_heads) * W * B, 4, -0.3F, -0.02F);
                fill_f32(be, static_cast<std::size_t>(g.value_heads) * W * B, 5, 0.05F, 0.5F);
                auto arena = BenchStateArena::make(dev, B, 1, 0, g, dt, true, false);
                Tensor tq(q.span(), DType::BF16, {128, g.qk_heads, W, B});
                Tensor tk(k.span(), DType::BF16, {128, g.qk_heads, W, B});
                Tensor tv(v.span(), DType::BF16, {128, g.value_heads, W, B});
                Tensor tg(gg.span(), DType::FP32, {g.value_heads, W, B});
                Tensor tb(be.span(), DType::FP32, {g.value_heads, W, B});
                Tensor to(out.span(), DType::BF16, {128, g.value_heads, W, B});
                WorkspaceArena ws{};
                auto sv = arena.rec_view(0, B);
                auto st = time_op(
                    dev, cfg, flush,
                    [&] {
                        gated_delta_net(tq, tk, tv, tg, tb, Tensor{}, g, sv, ws, to, exec);
                    },
                    [&] { arena.restore_initial(cuda_stream_of(exec)); });
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "GDN (%d,%d) %s B=%d alias", g.qk_heads,
                              g.value_heads, dt == DType::BF16 ? "BF16" : "FP32", B);
                print_row("decode", lbl, st, gdn_logical_bytes(g, 1, B, dt),
                          linear_attn_flops(g, B), hw, make_la_measure_cfg(cfg).cache, audit);
            }
        }
    }

    // KDA Decode
    for (const auto& [kg, dt] : kKdaCases) {
        for (int B : {1, 2, 4, 8, 16, 32, 64, 128, 256}) {
            const int W = 1;
            const std::size_t est = static_cast<std::size_t>(B) * kg.value_heads * 128ULL * 128ULL * dtype_size(dt) * 2ULL;
            if (!BenchStateArena::fits_vram(est)) {
                std::fprintf(stderr, "SKIP KDA decode H=%d B=%d state_bytes=%zu insufficient VRAM\n",
                             kg.value_heads, B, est);
                continue;
            }
            DeviceBuffer q(dev.device_id(), 128ULL * kg.qk_heads * W * B * 2ULL);
            DeviceBuffer k(dev.device_id(), 128ULL * kg.qk_heads * W * B * 2ULL);
            DeviceBuffer v(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
            DeviceBuffer gg(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
            DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * W * B * 2ULL);
            DeviceBuffer al(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * 4ULL);
            DeviceBuffer dtp(dev.device_id(), 128ULL * kg.value_heads * 4ULL);
            DeviceBuffer out(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
            fill_bf16(q, 128ULL * kg.qk_heads * W * B, 11);
            fill_bf16(k, 128ULL * kg.qk_heads * W * B, 12);
            fill_bf16(v, 128ULL * kg.value_heads * W * B, 13);
            fill_bf16(gg, 128ULL * kg.value_heads * W * B, 14, -1.0F, 1.0F);
            fill_bf16(be, static_cast<std::size_t>(kg.value_heads) * W * B, 15, -1.0F, 1.0F);
            fill_f32(al, kg.value_heads, 16, -0.5F, 0.5F);
            fill_f32(dtp, 128ULL * kg.value_heads, 17, -0.5F, 0.5F);
            auto arena = BenchStateArena::make(dev, B, 1, 0, kg, dt, false);
            Tensor tq(q.span(), DType::BF16, {128, kg.qk_heads, W, B});
            Tensor tk(k.span(), DType::BF16, {128, kg.qk_heads, W, B});
            Tensor tv(v.span(), DType::BF16, {128, kg.value_heads, W, B});
            Tensor tg(gg.span(), DType::BF16, {128, kg.value_heads, W, B});
            Tensor tb(be.span(), DType::BF16, {kg.value_heads, W, B});
            Tensor tal(al.span(), DType::FP32, {kg.value_heads});
            Tensor tdt(dtp.span(), DType::FP32, {128, kg.value_heads});
            Tensor to(out.span(), DType::BF16, {128, kg.value_heads, W, B});
            WorkspaceArena ws{};
            auto sv = arena.rec_view(0, B);
            auto st = time_op(dev, cfg, flush, [&] {
                kimi_delta_attention(tq, tk, tv, tg, tb, tal, tdt, Tensor{},
                                     kg, sv, ws, to, exec);
            });
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "KDA (%d,%d) %s B=%d distinct", kg.qk_heads, kg.value_heads,
                          dt == DType::BF16 ? "BF16" : "FP32", B);
            print_row("decode", lbl, st, kda_logical_bytes(kg, 1, B, dt),
                      linear_attn_flops(kg, B), hw, make_la_measure_cfg(cfg).cache, audit);
        }
    }
}

void run_suite2_record(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                       const L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 2: ReplaySSM Record (Speculative Verification, cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    const LinearAttentionGeometry gg_geom{128, 128, 16, 48};
    for (DType dt : {DType::FP32, DType::BF16}) {
        if (cfg.glm5next) { continue; }
        for (int B : {1, 4, 8}) {
            for (int W : {4, 8, 16}) {
                DeviceBuffer q(dev.device_id(), 128ULL * gg_geom.qk_heads * W * B * 2ULL);
                DeviceBuffer k(dev.device_id(), 128ULL * gg_geom.qk_heads * W * B * 2ULL);
                DeviceBuffer v(dev.device_id(), 128ULL * gg_geom.value_heads * W * B * 2ULL);
                DeviceBuffer g(dev.device_id(), static_cast<std::size_t>(gg_geom.value_heads) * W * B * 4ULL);
                DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(gg_geom.value_heads) * W * B * 4ULL);
                DeviceBuffer out(dev.device_id(), 128ULL * gg_geom.value_heads * W * B * 2ULL);
                fill_bf16(q, 128ULL * gg_geom.qk_heads * W * B, 21);
                fill_bf16(k, 128ULL * gg_geom.qk_heads * W * B, 22);
                fill_bf16(v, 128ULL * gg_geom.value_heads * W * B, 23);
                fill_f32(g, static_cast<std::size_t>(gg_geom.value_heads) * W * B, 24);
                fill_f32(be, static_cast<std::size_t>(gg_geom.value_heads) * W * B, 25, 0.1F, 0.5F);
                auto arena = BenchStateArena::make(dev, B, 1, 0, gg_geom, dt, true);
                auto layout = plan_linear_replay_records({LinearReplayKind::Gdn, 1, B, W, 0, gg_geom, true});
                DeviceBuffer rec_buf(dev.device_id(), layout.total_bytes);
                auto rec_view = bind_linear_replay_records(rec_buf.span(), layout);
                auto layer_v  = rec_view.layer(0, B);
                Tensor tq(q.span(), DType::BF16, {128, gg_geom.qk_heads, W, B});
                Tensor tk(k.span(), DType::BF16, {128, gg_geom.qk_heads, W, B});
                Tensor tv(v.span(), DType::BF16, {128, gg_geom.value_heads, W, B});
                Tensor tg(g.span(), DType::FP32, {gg_geom.value_heads, W, B});
                Tensor tb(be.span(), DType::FP32, {gg_geom.value_heads, W, B});
                Tensor to(out.span(), DType::BF16, {128, gg_geom.value_heads, W, B});
                auto sv = arena.rec_view(0, B);
                auto st = time_op(dev, cfg, flush, [&] {
                    gated_delta_net_replay_record(
                        tq, tk, tv, tg, tb, Tensor{}, gg_geom, sv,
                        layer_v.recurrence, to, exec);
                });
                const std::uint64_t qk_b = 128ULL * gg_geom.qk_heads * W * B * 2ULL;
                const std::uint64_t v_b  = 128ULL * gg_geom.value_heads * W * B * 2ULL;
                const std::uint64_t g_b  = static_cast<std::uint64_t>(gg_geom.value_heads) * W * B * 4ULL;
                const std::uint64_t s_b  = 128ULL * 128ULL * gg_geom.value_heads * B * dtype_size(dt);
                const std::uint64_t tot  = (2 * qk_b + v_b + 2 * g_b + s_b) + (v_b + qk_b + 2 * v_b + g_b);
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "GDN-rec (16,48) %s B=%d W=%d",
                              dt == DType::BF16 ? "BF16" : "FP32", B, W);
                print_row("record", lbl, st, tot, linear_attn_flops(gg_geom, W * B), hw,
                          make_la_measure_cfg(cfg).cache, audit);
            }
        }
    }

    for (const auto& [kg, dt] : kKdaCases) {
        for (int B : {1, 4, 8}) {
            for (int W : {4, 8, 16}) {
                DeviceBuffer q(dev.device_id(), 128ULL * kg.qk_heads * W * B * 2ULL);
                DeviceBuffer k(dev.device_id(), 128ULL * kg.qk_heads * W * B * 2ULL);
                DeviceBuffer v(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
                DeviceBuffer g(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
                DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * W * B * 2ULL);
                DeviceBuffer al(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * 4ULL);
                DeviceBuffer dtp(dev.device_id(), 128ULL * kg.value_heads * 4ULL);
                DeviceBuffer out(dev.device_id(), 128ULL * kg.value_heads * W * B * 2ULL);
                fill_bf16(q, 128ULL * kg.qk_heads * W * B, 31);
                fill_bf16(k, 128ULL * kg.qk_heads * W * B, 32);
                fill_bf16(v, 128ULL * kg.value_heads * W * B, 33);
                fill_bf16(g, 128ULL * kg.value_heads * W * B, 34, -1.0F, 1.0F);
                fill_bf16(be, static_cast<std::size_t>(kg.value_heads) * W * B, 35, -1.0F, 1.0F);
                fill_f32(al, kg.value_heads, 36, -0.5F, 0.5F);
                fill_f32(dtp, 128ULL * kg.value_heads, 37, -0.5F, 0.5F);
                auto arena = BenchStateArena::make(dev, B, 1, 0, kg, dt, true);
                auto layout = plan_linear_replay_records({LinearReplayKind::Kda, 1, B, W, 0, kg, true});
                DeviceBuffer rec_buf(dev.device_id(), layout.total_bytes);
                auto rec_view = bind_linear_replay_records(rec_buf.span(), layout);
                auto layer_v  = rec_view.layer(0, B);
                Tensor tq(q.span(), DType::BF16, {128, kg.qk_heads, W, B});
                Tensor tk(k.span(), DType::BF16, {128, kg.qk_heads, W, B});
                Tensor tv(v.span(), DType::BF16, {128, kg.value_heads, W, B});
                Tensor tg(g.span(), DType::BF16, {128, kg.value_heads, W, B});
                Tensor tb(be.span(), DType::BF16, {kg.value_heads, W, B});
                Tensor tal(al.span(), DType::FP32, {kg.value_heads});
                Tensor tdt(dtp.span(), DType::FP32, {128, kg.value_heads});
                Tensor to(out.span(), DType::BF16, {128, kg.value_heads, W, B});
                auto sv = arena.rec_view(0, B);
                auto st = time_op(dev, cfg, flush, [&] {
                    kimi_delta_attention_replay_record(
                        tq, tk, tv, tg, tb, tal, tdt, Tensor{}, kg, sv,
                        layer_v.recurrence, to, exec);
                });
                const std::uint64_t qk_b  = 128ULL * kg.qk_heads * W * B * 2ULL;
                const std::uint64_t v_b   = 128ULL * kg.value_heads * W * B * 2ULL;
                const std::uint64_t s_b   = 128ULL * 128ULL * kg.value_heads * B * dtype_size(dt);
                const std::uint64_t rec_b = qk_b + 2ULL * v_b + 2ULL * v_b;
                const std::uint64_t params = kg.value_heads * (2ULL * W * B + 129ULL * 4);
                const std::uint64_t tot = 2 * qk_b + 3 * v_b + s_b + rec_b + params;
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "KDA-rec (%d,%d) %s B=%d W=%d", kg.qk_heads, kg.value_heads,
                              dt == DType::BF16 ? "BF16" : "FP32", B, W);
                print_row("record", lbl, st, tot, linear_attn_flops(kg, W * B), hw,
                          make_la_measure_cfg(cfg).cache, audit);
            }
        }
    }
}

// Produce real KDA recurrence records outside the timer. Zeroed alpha/delta planes
// would measure a degenerate replay.
void prepare_kda_fold(const DeviceContext& dev, BenchStateArena& arena, LinearReplayRecordView records) {
    const auto& spec = records.spec;
    const auto g = spec.geometry;
    const int h = g.value_heads, b = spec.record_capacity, w = spec.width;
    const std::size_t n = static_cast<std::size_t>(h) * b * w;
    const auto id = dev.device_id();
    DeviceBuffer q(id, n * 256), k(id, n * 256), v(id, n * 256), gate(id, n * 256),
        beta(id, n * 2), al(id, h * 4), bias(id, h * 128 * 4), out(id, n * 256);
    fill_bf16(q, n * 128, 11);
    fill_bf16(k, n * 128, 12);
    fill_bf16(v, n * 128, 13);
    fill_bf16(gate, n * 128, 14, -1, 1);
    fill_bf16(beta, n, 15, -1, 1);
    fill_f32(al, h, 16, -0.5F, 0.5F);
    fill_f32(bias, h * 128, 17, -1, 1);
    fill_bf16_uniform_kernel<<<1024, 256>>>(static_cast<__nv_bfloat16*>(records.conv.data),
                                             records.conv.numel(), 29, -0.1F, 0.1F);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto tensor = [&](DeviceBuffer& buf) {
        return Tensor(buf.span(), DType::BF16, {128, h, w, b});
    };
    auto y = tensor(out);
    for (int l = 0; l < spec.layers; ++l) {
        kimi_delta_attention_replay_record(tensor(q), tensor(k), tensor(v), tensor(gate),
            Tensor(beta.span(), DType::BF16, {h, w, b}), Tensor(al.span(), DType::FP32, {h}),
            Tensor(bias.span(), DType::FP32, {128, h}), {}, g, arena.rec_view(l, b),
            records.layer(l, b).recurrence, y, dev.compute_view());
    }
    dev.synchronize();
}

void run_suite3_fold(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                     const L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 3: ReplaySSM All-Layers Stateless Fold (cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    struct FoldCase {
        const char* name;
        LinearReplayKind kind;
        int L;
        LinearAttentionGeometry g;
        int conv_c;
    };
    const std::vector<FoldCase> cases = {
        {"GDN-27B", LinearReplayKind::Gdn, 48, {128, 128, 16, 48}, 10240},
        {"GDN-35B", LinearReplayKind::Gdn, 30, {128, 128, 16, 32}, 8192},
        {"KDA-32", LinearReplayKind::Kda, 34, {128, 128, 32, 32}, 12288},
        {"KDA-64", LinearReplayKind::Kda, 34, {128, 128, 64, 64}, 24576},
    };
    for (const auto& fc : cases) {
        if (cfg.glm5next && fc.kind != LinearReplayKind::Kda) { continue; }
        for (DType dt : {DType::FP32, DType::BF16}) {
            for (int B : {1, 4, 8, 32, 64}) {
                for (int commit : {1, 4, 8}) {
                    if (B >= 32 && commit != 4) { continue; }
                    const int W = 8;
                    const std::size_t est = static_cast<std::size_t>(fc.L) * B * fc.g.value_heads * 128ULL * 128ULL * dtype_size(dt) * 2ULL;
                    if (!BenchStateArena::fits_vram(est)) {
                        std::fprintf(stderr, "SKIP %s fold B=%d m=%d state_bytes=%zu insufficient VRAM\n",
                                     fc.name, B, commit, est);
                        continue;
                    }
                    auto arena  = BenchStateArena::make(dev, B, fc.L, fc.conv_c, fc.g, dt,
                                                       fc.kind == LinearReplayKind::Gdn);
                    auto layout = plan_linear_replay_records(
                        {fc.kind, fc.L, B, W, fc.conv_c, fc.g, true});
                    DeviceBuffer rec_buf(dev.device_id(), layout.total_bytes);
                    CUDA_CHECK(cudaMemset(rec_buf.data(), 0, rec_buf.size()));
                    auto rec_view = bind_linear_replay_records(rec_buf.span(), layout);
                    if (fc.kind == LinearReplayKind::Kda) {
                        prepare_kda_fold(dev, arena, rec_view);
                    }
                    std::vector<std::int32_t> hc(B, commit);
                    DeviceBuffer cb(dev.device_id(), hc.size() * sizeof(std::int32_t));
                    h2d_sync(cb.data(), hc.data(), hc.size() * sizeof(std::int32_t));
                    Tensor tc(cb.span(), DType::I32, {B});
                    auto all_v = arena.all_layers(B, true);

                    auto st = time_op(dev, cfg, flush, [&] {
                        if (fc.kind == LinearReplayKind::Gdn) {
                            gated_delta_net_replay_fold(rec_view, all_v, tc, exec);
                        } else {
                            kimi_delta_attention_replay_fold(rec_view, all_v, tc, exec);
                        }
                    }, [&] { arena.restore_initial(cuda_stream_of(exec)); });

                    const std::uint64_t state_b =
                        static_cast<std::uint64_t>(fc.L) * B * fc.g.value_heads * 128ULL * 128ULL *
                        dtype_size(dt);
                    const std::uint64_t conv_b =
                        static_cast<std::uint64_t>(fc.L) * B * fc.conv_c * 6ULL;
                    const std::uint64_t rec_col =
                        fc.kind == LinearReplayKind::Gdn
                            ? (128ULL * fc.g.qk_heads * 2ULL + 128ULL * fc.g.value_heads * 4ULL +
                               fc.g.value_heads * 4ULL)
                            : (128ULL * fc.g.qk_heads * 2ULL + 128ULL * fc.g.value_heads * 8ULL);
                    // The three history columns come from the old state and the
                    // committed record suffix together, then all three are written.
                    const std::uint64_t rec_b =
                        static_cast<std::uint64_t>(fc.L) * B * commit * rec_col;
                    const std::uint64_t tot = 2ULL * state_b + 2ULL * conv_b + rec_b;
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "%s L=%d %s B=%d m=%d", fc.name, fc.L,
                                  dt == DType::BF16 ? "BF16" : "FP32", B, commit);
                    print_row("fold", lbl, st, tot, 0.0, hw, make_la_measure_cfg(cfg).cache, audit);
                }
            }
        }
    }
}

void run_suite4_chunked(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                        const L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 4: Chunked Prefill Monotonicity (T=16..16384, cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    const std::vector<int> t_list = {16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512,
                                     768, 1024, 1536, 2048, 3072, 4096, 8192, 16384};

    // GDN Chunked
    for (LinearAttentionGeometry g : {LinearAttentionGeometry{128, 128, 16, 48}}) {
        if (cfg.glm5next) { continue; }
        for (DType dt : {DType::FP32, DType::BF16}) {
            const int max_t = t_list.back();
            DeviceBuffer q(dev.device_id(), 128ULL * g.qk_heads * max_t * 2ULL);
            DeviceBuffer k(dev.device_id(), 128ULL * g.qk_heads * max_t * 2ULL);
            DeviceBuffer v(dev.device_id(), 128ULL * g.value_heads * max_t * 2ULL);
            DeviceBuffer gg(dev.device_id(), static_cast<std::size_t>(g.value_heads) * max_t * 4ULL);
            DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(g.value_heads) * max_t * 4ULL);
            DeviceBuffer out(dev.device_id(), 128ULL * g.value_heads * max_t * 2ULL);
            DeviceBuffer si(dev.device_id(), 128ULL * 128ULL * g.value_heads * dtype_size(dt));
            DeviceBuffer so(dev.device_id(), 128ULL * 128ULL * g.value_heads * dtype_size(dt));
            fill_bf16(q, 128ULL * g.qk_heads * max_t, 41);
            fill_bf16(k, 128ULL * g.qk_heads * max_t, 42);
            fill_bf16(v, 128ULL * g.value_heads * max_t, 43);
            fill_f32(gg, static_cast<std::size_t>(g.value_heads) * max_t, 44);
            fill_f32(be, static_cast<std::size_t>(g.value_heads) * max_t, 45, 0.05F, 0.5F);
            CUDA_CHECK(cudaMemset(si.data(), 0, si.size()));
            const std::size_t ws_cap = gdn_workspace_capacity_bytes(g, 1, max_t, dt);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
            WorkspaceArena ws(ws_buf.span());

            for (int T : t_list) {
                Tensor tq(q.span().subspan(0, 128ULL * g.qk_heads * T * 2ULL), DType::BF16,
                          {128, g.qk_heads, T});
                Tensor tk(k.span().subspan(0, 128ULL * g.qk_heads * T * 2ULL), DType::BF16,
                          {128, g.qk_heads, T});
                Tensor tv(v.span().subspan(0, 128ULL * g.value_heads * T * 2ULL), DType::BF16,
                          {128, g.value_heads, T});
                Tensor tg(gg.span().subspan(0, static_cast<std::size_t>(g.value_heads) * T * 4ULL),
                          DType::FP32, {g.value_heads, T});
                Tensor tb(be.span().subspan(0, static_cast<std::size_t>(g.value_heads) * T * 4ULL),
                          DType::FP32, {g.value_heads, T});
                Tensor to(out.span().subspan(0, 128ULL * g.value_heads * T * 2ULL), DType::BF16,
                          {128, g.value_heads, T});
                Tensor tsi(si.span(), dt, {128, 128, g.value_heads});
                Tensor tso(so.span(), dt, {128, 128, g.value_heads});

                auto st = time_op(dev, cfg, flush, [&] {
                    ws.reset();
                    gated_delta_net(tq, tk, tv, tg, tb, g, tsi, tso, ws, to, exec);
                });
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "GDN (16,48) %s T=%d",
                              dt == DType::BF16 ? "BF16" : "FP32", T);
                print_row("chunked", lbl, st, gdn_logical_bytes(g, T, 1, dt),
                          linear_attn_flops(g, T), hw, make_la_measure_cfg(cfg).cache, audit);
            }
        }
    }

    // KDA Chunked
    for (const auto& [kg, dt] : kKdaCases) {
        const int max_t = t_list.back();
        DeviceBuffer q(dev.device_id(), 128ULL * kg.qk_heads * max_t * 2ULL);
        DeviceBuffer k(dev.device_id(), 128ULL * kg.qk_heads * max_t * 2ULL);
        DeviceBuffer v(dev.device_id(), 128ULL * kg.value_heads * max_t * 2ULL);
        DeviceBuffer gg(dev.device_id(), 128ULL * kg.value_heads * max_t * 2ULL);
        DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * max_t * 2ULL);
        DeviceBuffer al(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * 4ULL);
        DeviceBuffer dtp(dev.device_id(), 128ULL * kg.value_heads * 4ULL);
        DeviceBuffer out(dev.device_id(), 128ULL * kg.value_heads * max_t * 2ULL);
        DeviceBuffer si(dev.device_id(), 128ULL * 128ULL * kg.value_heads * dtype_size(dt));
        DeviceBuffer so(dev.device_id(), 128ULL * 128ULL * kg.value_heads * dtype_size(dt));
        fill_bf16(q, 128ULL * kg.qk_heads * max_t, 51);
        fill_bf16(k, 128ULL * kg.qk_heads * max_t, 52);
        fill_bf16(v, 128ULL * kg.value_heads * max_t, 53);
        fill_bf16(gg, 128ULL * kg.value_heads * max_t, 54, -1.0F, 1.0F);
        fill_bf16(be, static_cast<std::size_t>(kg.value_heads) * max_t, 55, -1.0F, 1.0F);
        fill_f32(al, kg.value_heads, 56, -0.5F, 0.5F);
        fill_f32(dtp, 128ULL * kg.value_heads, 57, -0.5F, 0.5F);
        CUDA_CHECK(cudaMemset(si.data(), 0, si.size()));
        const std::size_t ws_cap = kda_workspace_capacity_bytes(kg, 1, max_t, dt);
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(ws_buf.span());

        for (int T : t_list) {
            Tensor tq(q.span().subspan(0, 128ULL * kg.qk_heads * T * 2ULL), DType::BF16,
                      {128, kg.qk_heads, T});
            Tensor tk(k.span().subspan(0, 128ULL * kg.qk_heads * T * 2ULL), DType::BF16,
                      {128, kg.qk_heads, T});
            Tensor tv(v.span().subspan(0, 128ULL * kg.value_heads * T * 2ULL), DType::BF16,
                      {128, kg.value_heads, T});
            Tensor tg(gg.span().subspan(0, 128ULL * kg.value_heads * T * 2ULL), DType::BF16,
                      {128, kg.value_heads, T});
            Tensor tb(be.span().subspan(0, static_cast<std::size_t>(kg.value_heads) * T * 2ULL),
                      DType::BF16, {kg.value_heads, T});
            Tensor tal(al.span(), DType::FP32, {kg.value_heads});
            Tensor tdt(dtp.span(), DType::FP32, {128, kg.value_heads});
            Tensor to(out.span().subspan(0, 128ULL * kg.value_heads * T * 2ULL), DType::BF16,
                      {128, kg.value_heads, T});
            Tensor tsi(si.span(), dt, {128, 128, kg.value_heads});
            Tensor tso(so.span(), dt, {128, 128, kg.value_heads});

            auto st = time_op(dev, cfg, flush, [&] {
                ws.reset();
                kimi_delta_attention(tq, tk, tv, tg, tb, tal, tdt, kg, tsi, tso, ws, to, exec);
            });
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "KDA (%d,%d) %s T=%d", kg.qk_heads, kg.value_heads,
                          dt == DType::BF16 ? "BF16" : "FP32", T);
            print_row("chunked", lbl, st, kda_logical_bytes(kg, T, 1, dt),
                      linear_attn_flops(kg, T), hw, make_la_measure_cfg(cfg).cache, audit);
        }
    }
}

void run_suite5_ragged(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                       const L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 5: Pure-Device Ragged Mixed Batching (cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    struct RagMix {
        const char* name;
        std::vector<int> lens;
    };
    std::vector<RagMix> mixes;
    {
        std::vector<int> m1 = {1024}; m1.insert(m1.end(), 15, 1);
        mixes.push_back({"1x1024+15x1", std::move(m1)});
        std::vector<int> m2 = {2048, 2048}; m2.insert(m2.end(), 30, 1);
        mixes.push_back({"2x2048+30x1", std::move(m2)});
        std::vector<int> m3(4, 512); m3.insert(m3.end(), 12, 4);
        mixes.push_back({"4x512+12x4", std::move(m3)});
        mixes.push_back({"64x1", std::vector<int>(64, 1)});
        std::vector<int> m5 = {4096, 1024}; m5.insert(m5.end(), 14, 1);
        mixes.push_back({"1x4096+1x1024+14x1", std::move(m5)});
    }

    const LinearAttentionGeometry gg{128, 128, 16, 48};

    for (const auto& mx : mixes) {
        const int S = static_cast<int>(mx.lens.size());
        std::vector<std::int32_t> cu(S + 1, 0);
        int max_l = 0;
        for (int i = 0; i < S; ++i) {
            cu[i + 1] = cu[i] + mx.lens[i];
            max_l     = std::max(max_l, mx.lens[i]);
        }
        const int N = cu.back();
        DeviceBuffer dcu(dev.device_id(), cu.size() * sizeof(std::int32_t));
        h2d_sync(dcu.data(), cu.data(), cu.size() * sizeof(std::int32_t));
        Tensor tcu(dcu.span(), DType::I32, {S + 1});
        RaggedBatchView rb{.cu_seqlens = tcu, .table_rows = {}, .positions = {}, .num_seqs = S,
                           .total_tokens = N, .max_seqlen = max_l};

        // GDN ragged
        for (DType dt : {DType::FP32, DType::BF16}) {
            if (cfg.glm5next) { continue; }
            DeviceBuffer q(dev.device_id(), 128ULL * gg.qk_heads * N * 2ULL);
            DeviceBuffer k(dev.device_id(), 128ULL * gg.qk_heads * N * 2ULL);
            DeviceBuffer v(dev.device_id(), 128ULL * gg.value_heads * N * 2ULL);
            DeviceBuffer g(dev.device_id(), static_cast<std::size_t>(gg.value_heads) * N * 4ULL);
            DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(gg.value_heads) * N * 4ULL);
            DeviceBuffer out(dev.device_id(), 128ULL * gg.value_heads * N * 2ULL);
            fill_bf16(q, 128ULL * gg.qk_heads * N, 61);
            fill_bf16(k, 128ULL * gg.qk_heads * N, 62);
            fill_bf16(v, 128ULL * gg.value_heads * N, 63);
            fill_f32(g, static_cast<std::size_t>(gg.value_heads) * N, 64);
            fill_f32(be, static_cast<std::size_t>(gg.value_heads) * N, 65, 0.1F, 0.5F);
            auto arena = BenchStateArena::make(dev, S, 1, 0, gg, dt, true);
            const std::size_t ws_cap = gdn_ragged_workspace_capacity_bytes(gg, 1, N, 1, S, dt);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
            WorkspaceArena ws(ws_buf.span());
            Tensor tq(q.span(), DType::BF16, {128, gg.qk_heads, N});
            Tensor tk(k.span(), DType::BF16, {128, gg.qk_heads, N});
            Tensor tv(v.span(), DType::BF16, {128, gg.value_heads, N});
            Tensor tg(g.span(), DType::FP32, {gg.value_heads, N});
            Tensor tb(be.span(), DType::FP32, {gg.value_heads, N});
            Tensor to(out.span(), DType::BF16, {128, gg.value_heads, N});
            auto sv = arena.rec_view(0, S);
            auto st = time_op(dev, cfg, flush, [&] {
                ws.reset();
                gated_delta_net(tq, tk, tv, tg, tb, rb, gg, sv, ws, to, exec);
            }, [&] { arena.restore_initial(cuda_stream_of(exec)); });
            const std::uint64_t bytes =
                (4ULL * 128 * gg.qk_heads + 4ULL * 128 * gg.value_heads + 8ULL * gg.value_heads) *
                    N +
                2ULL * S * gg.value_heads * 128ULL * 128ULL * dtype_size(dt);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "GDN %s %s", dt == DType::BF16 ? "BF16" : "FP32",
                          mx.name);
            print_row("ragged", lbl, st, bytes, linear_attn_flops(gg, N), hw,
                      make_la_measure_cfg(cfg).cache, audit);
        }

        // KDA ragged
        for (const auto& [kg, dt] : kKdaCases) {
            DeviceBuffer q(dev.device_id(), 128ULL * kg.qk_heads * N * 2ULL);
            DeviceBuffer k(dev.device_id(), 128ULL * kg.qk_heads * N * 2ULL);
            DeviceBuffer v(dev.device_id(), 128ULL * kg.value_heads * N * 2ULL);
            DeviceBuffer g(dev.device_id(), 128ULL * kg.value_heads * N * 2ULL);
            DeviceBuffer be(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * N * 2ULL);
            DeviceBuffer al(dev.device_id(), static_cast<std::size_t>(kg.value_heads) * 4ULL);
            DeviceBuffer dtp(dev.device_id(), 128ULL * kg.value_heads * 4ULL);
            DeviceBuffer out(dev.device_id(), 128ULL * kg.value_heads * N * 2ULL);
            fill_bf16(q, 128ULL * kg.qk_heads * N, 71);
            fill_bf16(k, 128ULL * kg.qk_heads * N, 72);
            fill_bf16(v, 128ULL * kg.value_heads * N, 73);
            fill_bf16(g, 128ULL * kg.value_heads * N, 74, -1.0F, 1.0F);
            fill_bf16(be, static_cast<std::size_t>(kg.value_heads) * N, 75, -1.0F, 1.0F);
            fill_f32(al, kg.value_heads, 76, -0.5F, 0.5F);
            fill_f32(dtp, 128ULL * kg.value_heads, 77, -0.5F, 0.5F);
            auto arena = BenchStateArena::make(dev, S, 1, 0, kg, dt, false);
            const std::size_t ws_cap = kda_ragged_workspace_capacity_bytes(kg, 1, N, 1, S, dt);
            DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
            WorkspaceArena ws(ws_buf.span());
            Tensor tq(q.span(), DType::BF16, {128, kg.qk_heads, N});
            Tensor tk(k.span(), DType::BF16, {128, kg.qk_heads, N});
            Tensor tv(v.span(), DType::BF16, {128, kg.value_heads, N});
            Tensor tg(g.span(), DType::BF16, {128, kg.value_heads, N});
            Tensor tb(be.span(), DType::BF16, {kg.value_heads, N});
            Tensor tal(al.span(), DType::FP32, {kg.value_heads});
            Tensor tdt(dtp.span(), DType::FP32, {128, kg.value_heads});
            Tensor to(out.span(), DType::BF16, {128, kg.value_heads, N});
            auto sv = arena.rec_view(0, S);
            auto st = time_op(dev, cfg, flush, [&] {
                ws.reset();
                kimi_delta_attention(tq, tk, tv, tg, tb, tal, tdt, rb, kg, sv, ws, to, exec);
            });
            const std::uint64_t bytes =
                (4ULL * 128 * kg.qk_heads + 6ULL * 128 * kg.value_heads + 2ULL * kg.value_heads) *
                    N +
                2ULL * S * kg.value_heads * 128ULL * 128ULL * dtype_size(dt) +
                129ULL * kg.value_heads * 4;
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "KDA (%d,%d) %s %s", kg.qk_heads, kg.value_heads, dt == DType::BF16 ? "BF16" : "FP32",
                          mx.name);
            print_row("ragged", lbl, st, bytes, linear_attn_flops(kg, N), hw,
                      make_la_measure_cfg(cfg).cache, audit);
        }
    }
}

void run_suite6_aux(const DeviceContext& dev, const BenchCfg& cfg, const HardwareRoofline& hw,
                    L2FlushContext& flush, AuditSummary& audit) {
    std::printf("\n=== Suite 6: CausalConv, GDN Control Proj, and Linear + PDL CausalConv (cold=%d graph=%d) ===\n",
                cfg.cold_cache, cfg.use_graph);
    auto exec = dev.compute_view();

    const auto restore_history = [&](DeviceBuffer& dst, const DeviceBuffer& initial) {
        CUDA_CHECK(cudaMemcpyAsync(dst.data(), initial.data(), dst.size(), cudaMemcpyDeviceToDevice,
                                   cuda_stream_of(exec)));
    };

    // 6A. causal_conv1d_silu (Direct T=1..4096 & Batched Decode B=16/64/256)
    for (int C : {8192, 10240, 12288}) {
        if (cfg.glm5next) { continue; }
        for (int T : {1, 4, 64, 512, 2048, 4096}) {
            DeviceBuffer x(dev.device_id(), static_cast<std::size_t>(C) * T * 2ULL);
            DeviceBuffer w(dev.device_id(), static_cast<std::size_t>(C) * 4 * 2ULL);
            DeviceBuffer s(dev.device_id(), static_cast<std::size_t>(C) * 3 * 2ULL);
            DeviceBuffer o(dev.device_id(), static_cast<std::size_t>(C) * T * 2ULL);
            fill_bf16(x, static_cast<std::size_t>(C) * T, 81);
            fill_bf16(w, static_cast<std::size_t>(C) * 4, 82);
            DeviceBuffer initial(dev.device_id(), s.size());
            fill_bf16(initial, initial.size() / 2, 83);
            Tensor tx(x.span(), DType::BF16, {C, T});
            Tensor tw(w.span(), DType::BF16, {C, 4});
            Tensor ts(s.span(), DType::BF16, {C, 3});
            Tensor to(o.span(), DType::BF16, {C, T});
            auto st = time_op(dev, cfg, flush,
                              [&] { causal_conv1d_silu(tx, tw, ts, ts, to, exec); },
                              [&] { restore_history(s, initial); });
            const std::uint64_t bytes =
                static_cast<std::uint64_t>(C) * (2ULL * T + 4ULL + 6ULL) * 2ULL;
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "conv1d_silu C=%d T=%d", C, T);
            print_row("conv", lbl, st, bytes, 8.0 * C * T, hw, make_la_measure_cfg(cfg).cache,
                      audit);
        }
        for (int B : {16, 64, 256}) {
            const LinearAttentionGeometry dummy_g{128, 128, 1, 1};
            auto arena = BenchStateArena::make(dev, B, 1, C, dummy_g, DType::BF16, true, false);
            DeviceBuffer x(dev.device_id(), static_cast<std::size_t>(C) * B * 2ULL);
            DeviceBuffer w(dev.device_id(), static_cast<std::size_t>(C) * 4 * 2ULL);
            DeviceBuffer o(dev.device_id(), static_cast<std::size_t>(C) * B * 2ULL);
            fill_bf16(x, static_cast<std::size_t>(C) * B, 84);
            fill_bf16(w, static_cast<std::size_t>(C) * 4, 85);
            Tensor tx(x.span(), DType::BF16, {C, 1, B});
            Tensor tw(w.span(), DType::BF16, {C, 4});
            Tensor to(o.span(), DType::BF16, {C, 1, B});
            auto cv = arena.conv_view(0, B);
            auto st = time_op(dev, cfg, flush,
                              [&] { causal_conv1d_silu(tx, tw, cv, Tensor{}, to, exec); },
                              [&] { arena.restore_initial(cuda_stream_of(exec)); });
            const std::uint64_t bytes =
                static_cast<std::uint64_t>(C) * (static_cast<std::uint64_t>(B) * 8ULL + 4ULL) * 2ULL;
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "conv1d_batched C=%d W=1 B=%d", C, B);
            print_row("conv", lbl, st, bytes, 8.0 * C * B, hw, make_la_measure_cfg(cfg).cache,
                      audit);
        }
    }

    // 6B. gdn_control_proj & gdn_norm_control_proj
    struct CtrlShape { int H; int K; };
    for (CtrlShape cs : {CtrlShape{48, 5120}, CtrlShape{32, 2048}, CtrlShape{48, 2560}}) {
        if (cfg.glm5next) { continue; }
        for (int M : {1, 4, 16, 64, 512, 2048, 4096}) {
            DeviceBuffer x(dev.device_id(), static_cast<std::size_t>(cs.K) * M * 2ULL);
            DeviceBuffer nw(dev.device_id(), static_cast<std::size_t>(cs.K) * 2ULL);
            DeviceBuffer aw(dev.device_id(), static_cast<std::size_t>(cs.K) * cs.H * 2ULL);
            DeviceBuffer bw(dev.device_id(), static_cast<std::size_t>(cs.K) * cs.H * 2ULL);
            DeviceBuffer al(dev.device_id(), static_cast<std::size_t>(cs.H) * 4ULL);
            DeviceBuffer dt(dev.device_id(), static_cast<std::size_t>(cs.H) * 4ULL);
            DeviceBuffer no(dev.device_id(), static_cast<std::size_t>(cs.K) * M * 2ULL);
            DeviceBuffer g(dev.device_id(), static_cast<std::size_t>(cs.H) * M * 4ULL);
            DeviceBuffer b(dev.device_id(), static_cast<std::size_t>(cs.H) * M * 4ULL);
            fill_bf16(x, static_cast<std::size_t>(cs.K) * M, 91);
            fill_bf16(nw, cs.K, 92);
            fill_bf16(aw, static_cast<std::size_t>(cs.K) * cs.H, 93);
            fill_bf16(bw, static_cast<std::size_t>(cs.K) * cs.H, 94);
            fill_f32(al, cs.H, 95);
            fill_f32(dt, cs.H, 96);
            Tensor tx(x.span(), DType::BF16, {cs.K, M});
            Tensor tnw(nw.span(), DType::BF16, {cs.K});
            Tensor taw(aw.span(), DType::BF16, {cs.K, cs.H});
            Tensor tbw(bw.span(), DType::BF16, {cs.K, cs.H});
            Tensor tal(al.span(), DType::FP32, {cs.H});
            Tensor tdt(dt.span(), DType::FP32, {cs.H});
            Tensor tno(no.span(), DType::BF16, {cs.K, M});
            Tensor tg(g.span(), DType::FP32, {cs.H, M});
            Tensor tb(b.span(), DType::FP32, {cs.H, M});
            WorkspaceArena ws{};

            auto st = time_op(dev, cfg, flush, [&] {
                gdn_norm_control_proj(tx, tnw, 1e-6F, taw, tbw, tal, tdt, tno, {tg, tb}, ws, exec,
                                      true);
            });
            const std::uint64_t bytes =
                (static_cast<std::uint64_t>(cs.K) * M * 2ULL + cs.K * 2ULL +
                 static_cast<std::uint64_t>(cs.K) * cs.H * 4ULL +
                 static_cast<std::uint64_t>(cs.K) * M * 2ULL +
                 static_cast<std::uint64_t>(cs.H) * M * 8ULL);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "gdn_norm_ctrl H=%d K=%d M=%d", cs.H, cs.K, M);
            print_row("ctrl", lbl, st, bytes, 4.0 * cs.K * cs.H * M, hw,
                      make_la_measure_cfg(cfg).cache, audit);

            if (cs.K == 2560) {
                auto st_p = time_op(dev, cfg, flush, [&] {
                    gdn_control_proj(tx, taw, tbw, tal, tdt, {tg, tb}, ws, exec);
                });
                const std::uint64_t pbytes =
                    (static_cast<std::uint64_t>(cs.K) * M * 2ULL +
                     static_cast<std::uint64_t>(cs.K) * cs.H * 4ULL +
                     static_cast<std::uint64_t>(cs.H) * M * 8ULL);
                std::snprintf(lbl, sizeof(lbl), "gdn_ctrl_proj H=%d K=%d M=%d", cs.H, cs.K, M);
                print_row("ctrl", lbl, st_p, pbytes, 4.0 * cs.K * cs.H * M, hw,
                          make_la_measure_cfg(cfg).cache, audit);
            }
        }
    }

    // 6C. Decoupled ops::linear (Q8 / FP8 / MXFP8 / NVFP4) + PDL ops::causal_conv1d_silu(split)
    //     vs v1 fused gdn_input_proj_conv / kda_input_proj_conv!
    struct ProjConvCase {
        const char* name;
        QType qtype;
        int K;
        int C;
        int c0, c1, c2;
    };
    const std::vector<ProjConvCase> pcases = {
        {"GDN27B-FP8", QType::FP8_E4M3FN_ROW_BF16, 5120, 10240, 2048, 2048, 6144},
        {"GDN27B-NVFP4", QType::NVFP4, 5120, 10240, 2048, 2048, 6144},
        {"GDN27B-FP4_G256", QType::FP4_E2M1_G256_FP32, 5120, 10240, 2048, 2048, 6144},
        {"GDN35B-FP8", QType::FP8_E4M3FN_ROW_BF16, 2048, 8192, 2048, 2048, 4096},
        {"GDN35B-INT4_G128", QType::INT4_G128_FP32, 2048, 8192, 2048, 2048, 4096},
        {"GDN35B-INT4_ROW", QType::INT4_ROW_FP32, 2048, 8192, 2048, 2048, 4096},
        {"KDA64-Q8", QType::Q8_G32_FP16, 4096, 24576, 8192, 8192, 8192},
        {"KDA64-MXFP8", QType::MXFP8, 4096, 24576, 8192, 8192, 8192},
        {"KDA32-Q8", QType::Q8_G32_FP16, 4096, 12288, 4096, 4096, 4096},
        {"KDA32-MXFP8", QType::MXFP8, 4096, 12288, 4096, 4096, 4096},
        {"KDA48B-FP8_BLOCK", QType::FP8_E4M3FN_BLOCK128X128_FP32, 4096, 12288, 4096, 4096, 4096},
    };
    const auto& caps    = common::target_capabilities();
    const auto preparer = make_weight_preparer();
    for (const auto& pc : pcases) {
        if (cfg.glm5next && pc.qtype != QType::Q8_G32_FP16 && pc.qtype != QType::MXFP8) {
            continue;
        }
        if (!cfg.glm5next && !caps.supports_linear_qtype(pc.qtype)) {
            std::fprintf(stderr, "SKIP %s unsupported weight format\n", pc.name);
            continue;
        }
        auto wb = test_util::make_test_weight(dev, pc.qtype, pc.C, pc.K, 0x77ULL, 0.05F, false);
        const std::uint64_t wshape[]{static_cast<std::uint64_t>(pc.C),
                                     static_cast<std::uint64_t>(pc.K)};
        const auto wspan = wb.dev_buf.span();
        const WeightParent wp{weight_geometry(pc.qtype, wb.weight.layout, wshape), wspan.kind,
                              wspan.device_id, wspan.data, {}};
        preparer->prepare_device_weight(wp, wspan, exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        const int max_m = 4096;
        DeviceBuffer x(dev.device_id(), static_cast<std::size_t>(pc.K) * max_m * 2ULL);
        DeviceBuffer tmp(dev.device_id(), static_cast<std::size_t>(pc.C) * max_m * 2ULL);
        const auto tap_type = pc.qtype == QType::Q8_G32_FP16 ? DType::FP32 : DType::BF16;
        const auto tap_bytes = dtype_size(tap_type);
        DeviceBuffer cw(dev.device_id(), static_cast<std::size_t>(pc.C) * 4 * tap_bytes);
        DeviceBuffer cs(dev.device_id(), static_cast<std::size_t>(pc.C) * 3 * 2ULL);
        DeviceBuffer o0(dev.device_id(), static_cast<std::size_t>(pc.c0) * max_m * 2ULL);
        DeviceBuffer o1(dev.device_id(), static_cast<std::size_t>(pc.c1) * max_m * 2ULL);
        DeviceBuffer o2(dev.device_id(), static_cast<std::size_t>(pc.c2) * max_m * 2ULL);
        fill_bf16(x, static_cast<std::size_t>(pc.K) * max_m, 101);
        if (tap_type == DType::FP32) {
            fill_f32(cw, static_cast<std::size_t>(pc.C) * 4, 102, -0.5F, 0.5F);
        } else {
            fill_bf16(cw, static_cast<std::size_t>(pc.C) * 4, 102);
        }
        DeviceBuffer initial(dev.device_id(), cs.size());
        fill_bf16(initial, initial.size() / 2, 103);
        auto restore = [&] { restore_history(cs, initial); };

        const auto policy = pc.qtype == QType::NVFP4 ? ActivationPolicy::AllowA4
                            : pc.qtype == QType::Q8_G32_FP16 ? ActivationPolicy::A16Only
                                                            : ActivationPolicy::AllowA8;
        const std::array segments{pc.c0, pc.c1, pc.c2};
        const bool split = pc.qtype == QType::Q8_G32_FP16 || pc.qtype == QType::MXFP8;
        auto ws_cap = linear_workspace_capacity_bytes(pc.qtype, wb.weight.layout, pc.C, pc.K,
                                                      policy, 1, max_m);
        if (split) {
            ws_cap = std::max(ws_cap, linear_split_workspace_capacity_bytes(
                pc.qtype, wb.weight.layout, segments, pc.K, policy, 1, max_m));
        }
        DeviceBuffer ws_buf(dev.device_id(), std::max<std::size_t>(ws_cap, 256));
        WorkspaceArena ws(ws_buf.span());
        flush.wake_clocks(dev);

        for (int M : {1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384,
                      512, 768, 1024, 1536, 2048, 3072, 4096}) {
            Tensor tx(x.span().subspan(0, static_cast<std::size_t>(pc.K) * M * 2ULL), DType::BF16,
                      {pc.K, M});
            Tensor ttmp(tmp.span().subspan(0, static_cast<std::size_t>(pc.C) * M * 2ULL),
                        DType::BF16, {pc.C, M});
            Tensor tcw(cw.span(), tap_type, {pc.C, 4});
            Tensor tcs(cs.span(), DType::BF16, {pc.C, 3});
            Tensor to0(o0.span().subspan(0, static_cast<std::size_t>(pc.c0) * M * 2ULL),
                       DType::BF16, {pc.c0, M});
            Tensor to1(o1.span().subspan(0, static_cast<std::size_t>(pc.c1) * M * 2ULL),
                       DType::BF16, {pc.c1, M});
            Tensor to2(o2.span().subspan(0, static_cast<std::size_t>(pc.c2) * M * 2ULL),
                       DType::BF16, {pc.c2, M});

            auto st = time_op(dev, cfg, flush, [&] {
                ws.reset();
                linear(tx, wb.weight, ttmp, policy, ws, exec);
                causal_conv1d_silu(
                    ttmp, tcw, tcs, tcs, CausalConvSplitOutputs{to0, to1, to2}, exec,
                    CausalConvOptions{.width = 4, .apply_silu = true, .pdl_dependent = true});
            }, restore);
            const std::uint64_t bytes = wb.model_weight_bytes +
                                        static_cast<std::uint64_t>(pc.K) * M * 2ULL +
                                        static_cast<std::uint64_t>(pc.C) * ((M + 6ULL) * 2ULL + 4 * tap_bytes);
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "%s lin+pdl_conv M=%d", pc.name, M);
            print_row("projconv", lbl, st, bytes, 2.0 * pc.C * pc.K * M, hw,
                      make_la_measure_cfg(cfg).cache, audit, /*intra_call_reuse=*/true);
            if (split) {
                // The convolution takes a single contiguous input. A split QKV projection
                // therefore needs three independent per-partition weights and states.
                const int c = pc.c0;
                std::array<SplitOutputSlice, 3> slices;
                std::array<Tensor, 3> kernels, states, outputs{to0, to1, to2};
                for (int i = 0; i < 3; ++i) {
                    const auto offset = static_cast<std::size_t>(i) * c * 2;
                    slices[i] = {Tensor(tmp.span().subspan(offset * M, c * M * 2ULL),
                                        DType::BF16, {c, M}), 0, c};
                    const auto plane = static_cast<std::size_t>(c) * 4 * tap_bytes;
                    kernels[i] = Tensor(cw.span().subspan(i * plane, plane), tap_type, {c, 4});
                    states[i] = Tensor(cs.span().subspan(offset * 3, c * 6ULL), DType::BF16, {c, 3});
                }
                const auto split_stats = time_op(dev, cfg, flush, [&] {
                    ws.reset();
                    linear_split(tx, wb.weight, slices, policy, ws, exec);
                    for (int i = 0; i < 3; ++i) {
                        causal_conv1d_silu(slices[i].dst, kernels[i], states[i], states[i],
                                           outputs[i], exec, {.pdl_dependent = true});
                    }
                }, restore);
                std::snprintf(lbl, sizeof(lbl), "%s split+3pdl_conv M=%d", pc.name, M);
                print_row("projconv", lbl, split_stats, bytes, 2.0 * pc.C * pc.K * M, hw,
                          make_la_measure_cfg(cfg).cache, audit, /*intra_call_reuse=*/true);
            }
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    BenchCfg cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--suite" && i + 1 < argc) cfg.suite = argv[++i];
        else if (arg == "--glm5next") cfg.glm5next = true;
        else if (arg == "--cold" && i + 1 < argc) cfg.cold_cache = std::stoi(argv[++i]) != 0;
        else if (arg == "--graph" && i + 1 < argc) cfg.use_graph = std::stoi(argv[++i]) != 0;
        else if (arg == "--warmup" && i + 1 < argc) cfg.warmup = std::stoi(argv[++i]);
        else if (arg == "--repeat" && i + 1 < argc) cfg.repeat = std::stoi(argv[++i]);
        else if (arg == "--flush-mib" && i + 1 < argc) cfg.flush_mib = std::stoull(argv[++i]);
        else if (arg == "--body-timing") cfg.body_timing = true;
        else if (arg == "--graph-batch" && i + 1 < argc) cfg.graph_batch = std::stoi(argv[++i]);
        else if (arg == "--body" && i + 1 < argc) cfg.body_timing = std::stoi(argv[++i]) != 0;
    }

    const auto mcfg = make_la_measure_cfg(cfg);
    validate_unindexed_measure_config(mcfg);

    DeviceContext dev(0);
    L2FlushContext flush(dev, cfg.flush_mib << 20);
    flush.wake_clocks(dev);
    const auto hw = detect_roofline(dev, &flush);
    AuditSummary audit{};
    std::printf("Device: %s | Live Read: %.2f GB/s | Profile Read: %.2f GB/s | BF16: %.2f TF | "
                "SMs: %d | Flush: %zu MiB (%.1fx L2) | %s%s%s %s\n",
                hw.name, hw.live_read_gbs, hw.sustained_read_gbs, hw.bf16_f32_tflops,
                dev.multiprocessor_count(), flush.bytes() >> 20, flush.l2_multiplier(),
                protocol_name(mcfg.cache), mcfg.cache == CacheProtocol::WarmUpperBound ? " " : "",
                warm_marker(mcfg.cache), timing_name(mcfg.timing));

    if (cfg.suite == "all" || cfg.suite == "decode")
        run_suite1_decode(dev, cfg, hw, flush, audit);
    if (cfg.suite == "all" || cfg.suite == "record")
        run_suite2_record(dev, cfg, hw, flush, audit);
    if (cfg.suite == "all" || cfg.suite == "fold")
        run_suite3_fold(dev, cfg, hw, flush, audit);
    if (cfg.suite == "all" || cfg.suite == "chunked")
        run_suite4_chunked(dev, cfg, hw, flush, audit);
    if (cfg.suite == "all" || cfg.suite == "ragged")
        run_suite5_ragged(dev, cfg, hw, flush, audit);
    if (cfg.suite == "all" || cfg.suite == "aux")
        run_suite6_aux(dev, cfg, hw, flush, audit);

    print_audit_footer(flush, mcfg, hw, audit);
    return 0;
}
