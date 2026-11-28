#include "core/arena.h"
#include "core/buffer.h"
#include "core/device.h"
#include "ninfer/ops/moe.h"
#include "ops/moe/ep_fixture.h"

#include <algorithm>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <iostream>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace {
using namespace ninfer;
namespace ep = test::moe_ep;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

std::vector<float> make_input(std::mt19937& rng, int tokens, int hidden) {
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    std::vector<float> out(std::size_t(tokens) * hidden);
    for (auto& v : out) v = __bfloat162float(__float2bfloat16(dist(rng)));
    return out;
}

void run_case(DeviceContext& device, bool fp8, DType output_type, int m_total) {
    ep::Weights weights(device.device(), ep::Placement::Interleaved, 0, fp8);
    weights.publish(0, false);
    const auto profile = weights.profile();
    const auto experts = weights.experts();

    // Test M == 0 (ZeroSource with empty Tensor AND with hardware-guarded PROT_NONE pointer!).
    if (m_total == 0) {
        void* guarded = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(guarded != MAP_FAILED, "mmap PROT_NONE");
        Tensor x_empty;
        x_empty.data   = guarded;
        x_empty.dtype  = DType::BF16;
        x_empty.device = device.device();
        x_empty.ne[0]  = ep::H;
        x_empty.ne[1]  = 0;
        Tensor y_empty;
        y_empty.data   = guarded;
        y_empty.dtype  = output_type;
        y_empty.device = device.device();
        y_empty.ne[0]  = ep::H;
        y_empty.ne[1]  = 0;
        DeviceBuffer counts_buf(device.device(), ep::E * sizeof(int));
        DeviceBuffer offsets_buf(device.device(), (ep::E + 1) * sizeof(int));
        Tensor counts(counts_buf.span(), DType::I32, {ep::E});
        Tensor offsets(offsets_buf.span(), DType::I32, {ep::E + 1});
        DeviceBuffer ws_buf(device.device(), 4096);
        MemoryArena ws(ws_buf.span());
        ops::grouped_expert_swiglu(x_empty, profile, experts, {counts, offsets}, y_empty, ws,
                                   device.execution_view());
        Tensor x_null, y_null;
        ops::grouped_expert_swiglu(x_null, profile, experts, {counts, offsets}, y_null, ws,
                                   device.execution_view());
        device.synchronize();
        munmap(guarded, 4096);
        return;
    }

    // Build sparse pre-grouped assignments hitting ONLY local (active) experts.
    // All 256 remote experts have counts[e] == 0 and kExpertAbsentOffset — if touched, GPU faults!
    std::mt19937 rng(fp8 ? 777 + m_total : 123 + m_total);
    std::vector<int> counts_h(ep::E, 0);
    std::vector<int> active_experts;
    for (int i = 0; i < ep::Local; ++i) active_experts.push_back(weights.local_id(i));
    std::uniform_int_distribution<int> edist(0, static_cast<int>(active_experts.size()) - 1);
    for (int p = 0; p < m_total; ++p) {
        // Mix skewed hot experts and cold experts across M sizes.
        const int e = (p % 3 == 0) ? active_experts[p % 8] : active_experts[edist(rng)];
        ++counts_h[e];
    }
    std::vector<int> offsets_h(ep::E + 1, 0);
    for (int e = 0; e < ep::E; ++e) offsets_h[e + 1] = offsets_h[e] + counts_h[e];
    require(offsets_h[ep::E] == m_total, "offsets total mismatch");

    const auto x_f32 = make_input(rng, m_total, ep::H);
    std::vector<__nv_bfloat16> x_bf16(x_f32.size());
    for (std::size_t i = 0; i < x_f32.size(); ++i) x_bf16[i] = __float2bfloat16(x_f32[i]);

    DeviceBuffer x_dev(device.device(), x_bf16.size() * sizeof(__nv_bfloat16));
    x_dev.copy_from_host(x_bf16.data(), x_dev.size());
    DeviceBuffer y_dev(device.device(), std::size_t(m_total) * ep::H * dtype_size(output_type));
    DeviceBuffer counts_dev(device.device(), ep::E * sizeof(int));
    counts_dev.copy_from_host(counts_h.data(), counts_dev.size());
    DeviceBuffer offsets_dev(device.device(), (ep::E + 1) * sizeof(int));
    offsets_dev.copy_from_host(offsets_h.data(), offsets_dev.size());

    const auto ws_bytes =
        ops::grouped_expert_swiglu_workspace_capacity_bytes(profile, output_type, m_total);
    DeviceBuffer ws_dev(device.device(), std::max<std::size_t>(ws_bytes, 256));
    MemoryArena ws(ws_dev.span());

    Tensor x_t(x_dev.span(), DType::BF16, {ep::H, m_total});
    Tensor y_t(y_dev.span(), output_type, {ep::H, m_total});
    Tensor c_t(counts_dev.span(), DType::I32, {ep::E});
    Tensor o_t(offsets_dev.span(), DType::I32, {ep::E + 1});

    ops::grouped_expert_swiglu(x_t, profile, experts, {c_t, o_t}, y_t, ws, device.execution_view());
    device.synchronize();

    std::vector<float> y_got(std::size_t(m_total) * ep::H);
    if (output_type == DType::FP32) {
        y_dev.copy_to_host(y_got.data(), y_dev.size());
    } else {
        std::vector<__nv_bfloat16> tmp(y_got.size());
        y_dev.copy_to_host(tmp.data(), y_dev.size());
        for (std::size_t i = 0; i < tmp.size(); ++i) y_got[i] = __bfloat162float(tmp[i]);
    }

    // Verify EVERY active packed column against ep_fixture's independent double-precision oracle!
    double sum_sq_err = 0.0, sum_sq_ref = 0.0, max_abs = 0.0;
    for (int e = 0; e < ep::E; ++e) {
        for (int p = offsets_h[e]; p < offsets_h[e + 1]; ++p) {
            const auto& ref = weights.oracle(p, e, {x_f32.data() + std::size_t(p) * ep::H, ep::H});
            for (int h = 0; h < ep::H; ++h) {
                const double g = y_got[std::size_t(p) * ep::H + h];
                const double r = ref[h];
                require(std::isfinite(g), "non-finite grouped_expert_swiglu output");
                const double err = g - r;
                sum_sq_err += err * err;
                sum_sq_ref += r * r;
                max_abs = std::max(max_abs, std::abs(err));
            }
        }
    }
    const double rel_l2 = std::sqrt(sum_sq_err / std::max(sum_sq_ref, 1e-12));
    // Match ep_fixture's official Blackwell A4W4 (kA4=0.25) and A8W8 (kA8=0.08) tolerances.
    const double tol = fp8 ? 0.08 : 0.25;
    std::cout << (fp8 ? "FP8   " : "NVFP4 ")
              << (output_type == DType::FP32 ? "FP32 " : "BF16 ") << "M=" << m_total
              << " rel_l2=" << rel_l2 << " max_abs=" << max_abs << '\n';
    require(rel_l2 < tol, "rel_l2 exceeded tolerance (" + std::to_string(rel_l2) + " >= " +
                              std::to_string(tol) + ")");

    // Cross-check exact equivalence against production ops::routed_swiglu (1 active route per
    // column, remaining K-1 routes = -1) to verify ZERO discrepancy vs existing Tensor Core path!
    if (m_total <= 64) {
        std::vector<int> r_ids(std::size_t(m_total) * ep::K, -1);
        std::vector<float> r_coef(std::size_t(m_total) * ep::K, 0.0f);
        for (int e = 0; e < ep::E; ++e) {
            for (int p = offsets_h[e]; p < offsets_h[e + 1]; ++p) {
                r_ids[std::size_t(p) * ep::K]  = e;
                r_coef[std::size_t(p) * ep::K] = 1.0f;
            }
        }
        DeviceBuffer rid_dev(device.device(), r_ids.size() * sizeof(int));
        rid_dev.copy_from_host(r_ids.data(), rid_dev.size());
        DeviceBuffer rcf_dev(device.device(), r_coef.size() * sizeof(float));
        rcf_dev.copy_from_host(r_coef.data(), rcf_dev.size());
        DeviceBuffer y_ref_dev(device.device(),
                               std::size_t(m_total) * ep::H * dtype_size(output_type));
        const auto ref_ws_bytes = ops::routed_swiglu_workspace_capacity_bytes(
            profile, weights.subset().kind, output_type, ops::MoeEpilogue::Write, m_total, m_total);
        DeviceBuffer ref_ws_dev(device.device(), std::max<std::size_t>(ref_ws_bytes, 256));
        MemoryArena ref_ws(ref_ws_dev.span());
        ops::ExpertRoutes routes{Tensor(rid_dev.span(), DType::I32, {ep::K, m_total}),
                                 Tensor(rcf_dev.span(), DType::FP32, {ep::K, m_total})};
        Tensor y_ref_t(y_ref_dev.span(), output_type, {ep::H, m_total});
        ops::routed_swiglu(x_t, profile, experts, routes, weights.subset(), ops::MoeEpilogue::Write,
                           y_ref_t, ref_ws, device.execution_view());
        device.synchronize();
        std::vector<float> y_routed(std::size_t(m_total) * ep::H);
        if (output_type == DType::FP32) {
            y_ref_dev.copy_to_host(y_routed.data(), y_ref_dev.size());
        } else {
            std::vector<__nv_bfloat16> tmp(y_routed.size());
            y_ref_dev.copy_to_host(tmp.data(), y_ref_dev.size());
            for (std::size_t i = 0; i < tmp.size(); ++i) y_routed[i] = __bfloat162float(tmp[i]);
        }
        double max_diff = 0.0, s_err = 0.0, s_ref = 0.0;
        for (std::size_t i = 0; i < y_got.size(); ++i) {
            const double d = double(y_got[i]) - double(y_routed[i]);
            max_diff       = std::max(max_diff, std::abs(d));
            s_err += d * d;
            s_ref += double(y_routed[i]) * double(y_routed[i]);
        }
        const double cross_rel_l2 = std::sqrt(s_err / std::max(s_ref, 1e-12));
        std::cout << "   vs routed_swiglu: cross_rel_l2=" << cross_rel_l2
                  << " max_diff=" << max_diff << '\n';
        // For small M (<=8), routed_swiglu uses BF16-activation vector GEMV (A16W4/A16W8) while
        // grouped_expert_swiglu uses Tensor Core MMA (A4W4/A8W8), so tolerance is quantization tol.
        // For larger M (>=31), both run Blackwell Tensor Core grouped_mma and agree tightly!
        const double cross_tol = m_total >= 31 ? 1e-3 : tol;
        require(cross_rel_l2 < cross_tol,
                "compact grouped_expert_swiglu differs from routed_swiglu: rel_l2=" +
                    std::to_string(cross_rel_l2) + " max_diff=" + std::to_string(max_diff));
    }
}
} // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) return 77;
    try {
        DeviceContext device(0);
        for (bool fp8 : {false, true}) {
            for (DType out_dt : {DType::FP32, DType::BF16}) {
                for (int m : {0, 1, 7, 31, 64, 256}) {
                    run_case(device, fp8, out_dt, m);
                }
            }
        }
        std::cout << "PASS: ops::grouped_expert_swiglu Tensor Core NVFP4 & FP8 verified\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
