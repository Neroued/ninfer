#include <doctest.h>

#include "ninfer/ops/weight_preparer.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/transfer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/task_pool.h"
#include "ninfer/core/weight_bank.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace ninfer;

std::uint16_t f32_to_bf16_bits(float v) {
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    std::uint16_t u       = 0;
    std::memcpy(&u, &b, sizeof(u));
    return u;
}

float bf16_bits_to_f32(std::uint16_t u) {
    __nv_bfloat16 b{};
    b = __ushort_as_bfloat16(u);
    return __bfloat162float(b);
}

void fill_bf16_random(std::vector<std::uint16_t>& dst, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& v : dst) { v = f32_to_bf16_bits(dist(rng)); }
}




} // namespace

TEST_CASE("MoeBackendRegistry lists all 4 GPU MoE backends and selects cleanly") {
    auto& reg = comm::MoeBackendRegistry::instance();
    CHECK(reg.find("local_resident") != nullptr);
    CHECK(reg.find("local_offload") != nullptr);
    CHECK(reg.find("ep_varlen_a2a") != nullptr);
    CHECK(reg.find("ep_dense_agrs") != nullptr);

    comm::MoeTopologySpec spec{};
    spec.num_global_experts  = 16;
    spec.ep_size             = 1;
    spec.host_offload_enabled = false;
    CHECK(reg.select(spec)->name() == "local_resident");

    spec.host_offload_enabled = true;
    CHECK(reg.select(spec)->name() == "local_offload");
}

TEST_CASE("LocalOffloadMoeBackend hybrid GPU+CPU, cold CPU, and pure GPU paging match resident") {
    DeviceContext ctx(0);
    const ExecutionView exec = ctx.compute_view();

    constexpr std::uint32_t E   = 16;
    constexpr std::uint32_t K   = 4;
    constexpr std::uint32_t H   = 256;
    constexpr std::uint32_t I   = 128;
    constexpr std::uint32_t I_s = 128;
    constexpr std::uint32_t T   = 6;

    std::mt19937 rng(42);
    std::vector<std::uint16_t> h_x(H * T);
    std::vector<std::uint16_t> h_res(H * T);
    std::vector<std::uint16_t> h_router((E + 1U) * H);
    std::vector<std::uint16_t> h_gu(E * (2U * I) * H);
    std::vector<std::uint16_t> h_dn(E * H * I);
    std::vector<std::uint16_t> h_sh_gu((2U * I_s) * H);
    std::vector<std::uint16_t> h_sh_dn(H * I_s);

    fill_bf16_random(h_x, rng, 0.5F);
    fill_bf16_random(h_res, rng, 0.3F);
    fill_bf16_random(h_router, rng, 0.4F);
    fill_bf16_random(h_gu, rng, 0.15F);
    fill_bf16_random(h_dn, rng, 0.15F);
    fill_bf16_random(h_sh_gu, rng, 0.15F);
    fill_bf16_random(h_sh_dn, rng, 0.15F);

    // Host WeightParents (for CPU fallback & ExpertCache PCIe upload)
    const auto gu_geom = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                         std::array<std::uint64_t, 3>{E, 2U * I, H});
    const auto dn_geom = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                         std::array<std::uint64_t, 3>{E, H, I});
    HostBuffer gu_host(gu_geom.bytes, 4096);
    HostBuffer dn_host(dn_geom.bytes, 4096);
    std::memcpy(gu_host.data(), h_gu.data(), h_gu.size() * sizeof(std::uint16_t));
    std::memcpy(dn_host.data(), h_dn.data(), h_dn.size() * sizeof(std::uint16_t));

    HostRegistration gu_reg(gu_host.span(), 0);
    HostRegistration dn_reg(dn_host.span(), 0);

    WeightParent gu_host_parent{gu_geom, MemoryKind::Cpu, -1, gu_host.data(), {}};
    WeightParent dn_host_parent{dn_geom, MemoryKind::Cpu, -1, dn_host.data(), {}};

    const auto gu_bank_layout = describe_weight_bank(gu_geom, WeightBankRegion{0, E, 2U * I, 2U * I});
    const auto dn_bank_layout = describe_weight_bank(dn_geom, WeightBankRegion{0, E, H, H});

    ExpertBankSource bank_src{};
    bank_src.gate_up        = bind_weight_bank(gu_host_parent, gu_bank_layout);
    bank_src.down           = bind_weight_bank(dn_host_parent, dn_bank_layout);
    bank_src.gate_up_upload = gu_reg.view();
    bank_src.down_upload    = dn_reg.view();

    const auto preparer = ops::make_weight_preparer();
    std::vector<DeviceBuffer> prep_storage;
    const auto upload_prepared = [&](const WeightGeometry& g, const void* host_ptr,
                                     WeightUsage usage) -> WeightParent {
        const artifact::WeightPrepRequest prep_req{g, usage, 0U};
        const auto plan = preparer ? preparer->plan_device_weight(prep_req)
                                   : artifact::WeightPrepPlan{g.bytes, 0U, {}};
        const MemorySpan dst_span =
            prep_storage
                .emplace_back(0, std::max<std::size_t>(g.bytes, static_cast<std::size_t>(plan.total_bytes)))
                .span();
        copy_bytes(dst_span.subspan(0, g.bytes),
                   {reinterpret_cast<const std::byte*>(host_ptr), g.bytes, MemoryKind::Cpu, -1}, exec);
        WeightParent parent{g, MemoryKind::Device, 0, dst_span.data, {}};
        if (preparer && plan.meta.storage_tag != 0U) {
            MemorySpan scratch_span{};
            if (plan.scratch_bytes > 0U) {
                scratch_span =
                    prep_storage.emplace_back(0, static_cast<std::size_t>(plan.scratch_bytes)).span();
            }
            preparer->prepare_device_weight(parent, prep_req, dst_span, scratch_span, exec);
            parent.prepared = plan.meta;
        }
        return parent;
    };

    // Device resident WeightParents for ground-truth LocalResidentMoeBackend
    const WeightParent gu_dev_parent = upload_prepared(gu_geom, h_gu.data(), WeightUsage::ExpertBank);
    const WeightParent dn_dev_parent = upload_prepared(dn_geom, h_dn.data(), WeightUsage::ExpertBank);
    const ExpertBankDeviceView resident_bank =
        device_expert_bank(bind_weight_bank(gu_dev_parent, gu_bank_layout),
                           bind_weight_bank(dn_dev_parent, dn_bank_layout));

    // Router & SharedExpert weights on device
    const auto rt_geom    = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                            std::array<std::uint64_t, 2>{E + 1U, H});
    const auto sh_gu_geom = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                            std::array<std::uint64_t, 2>{2U * I_s, H});
    const auto sh_dn_geom = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                            std::array<std::uint64_t, 2>{H, I_s});
    const WeightParent rt_parent    = upload_prepared(rt_geom, h_router.data(), WeightUsage::LinearMatrix);
    const WeightParent sh_gu_parent = upload_prepared(sh_gu_geom, h_sh_gu.data(), WeightUsage::LinearMatrix);
    const WeightParent sh_dn_parent = upload_prepared(sh_dn_geom, h_sh_dn.data(), WeightUsage::LinearMatrix);
    const Weight w_rt    = native_weight({rt_geom.shape, {{&rt_parent, 0, rt_geom.elements}}});
    const Weight w_sh_gu = native_weight({sh_gu_geom.shape, {{&sh_gu_parent, 0, sh_gu_geom.elements}}});
    const Weight w_sh_dn = native_weight({sh_dn_geom.shape, {{&sh_dn_parent, 0, sh_dn_geom.elements}}});

    DeviceBuffer d_x(0, h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_res(0, h_res.size() * sizeof(std::uint16_t));
    DeviceBuffer d_out_ref(0, h_x.size() * sizeof(std::uint16_t));
    DeviceBuffer d_out_off(0, h_x.size() * sizeof(std::uint16_t));
    d_x.copy_from_host(h_x.data(), d_x.size());
    d_res.copy_from_host(h_res.data(), d_res.size());

    Tensor t_x(d_x.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
    Tensor t_res(d_res.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
    Tensor t_out_ref(d_out_ref.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
    Tensor t_out_off(d_out_off.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});

    // Build ExpertCache with capacity for all E experts (we will explicitly place subsets to test misses).
    const std::array<ExpertBankSource, 1> sources{bank_src};
    ExpertCacheConfig cfg{};
    cfg.capacity_bytes     = 8U * 1024U * 1024U;
    cfg.upload_slots       = 3;
    cfg.max_in_flight_uses = 4;
    auto expert_preparer = ops::make_expert_matrix_preparer();
    const auto cache_req = describe_expert_cache(sources, cfg, expert_preparer.get());
    const std::size_t entry_bytes = cache_req.banks[0].entry_bytes;

    std::vector<bool> busy_transitions;
    ExpertCache cache(sources, cache_req, ctx, ctx.transfer_view(), {},
                      [&](bool busy) { busy_transitions.push_back(busy); },
                      std::move(expert_preparer));

    // Reference: LocalResidentMoeBackend
    comm::MoeTopologySpec base_spec{};
    base_spec.num_global_experts   = E;
    base_spec.top_k                = K;
    base_spec.hidden_size          = H;
    base_spec.intermediate_size    = I;
    base_spec.ep_size              = 1;
    base_spec.etp_size             = 1;
    base_spec.max_tokens_per_step  = T;
    base_spec.min_tokens_per_step  = 1;
    base_spec.routing.kind         = ops::MoeRoutingKind::TopKSoftmax;
    base_spec.routing.experts      = static_cast<int>(E);
    base_spec.routing.hidden       = static_cast<int>(H);
    base_spec.routing.top_k        = static_cast<int>(K);
    base_spec.routing.renormalize  = true;
    base_spec.routing.has_shared_gate = true;
    base_spec.shared.kind          = ops::SharedExpertKind::Scaled;
    base_spec.shared.ffn.hidden    = static_cast<int>(H);
    base_spec.shared.ffn.intermediate = static_cast<int>(I_s);
    base_spec.epilogue             = ops::MoeEpilogue::AddResidual;
    base_spec.device_context       = &ctx;

    auto resident_backend = comm::MoeBackendRegistry::instance().select(base_spec);
    auto resident         = resident_backend->create(base_spec);
    resident->prepare(base_spec);
    DeviceBuffer ws_ref(0, resident->workspace_bytes(base_spec));

    comm::MoeDispatchInput din{};
    din.hidden                  = t_x;
    din.routing_weights         = ops::MoeRoutingInputs{w_rt, {}};
    din.shared_weights          = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
    din.epilogue                = ops::MoeEpilogue::AddResidual;
    din.exec_options.aux_residual = &t_res;
    din.offload_bank            = ExpertBankId{0};

    resident->dispatch_and_compute(din, resident_bank, t_out_ref, ws_ref.span(), exec);
    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
    std::vector<std::uint16_t> ref_bf16(H * T);
    d_out_ref.copy_to_host(ref_bf16.data(), d_out_ref.size());

    // Offload backend with TaskPool
    TaskPool pool(TaskPoolOptions{2, 64, {}, {}});
    comm::MoeTopologySpec off_spec  = base_spec;
    off_spec.host_offload_enabled   = true;
    off_spec.expert_cache           = &cache;
    off_spec.cpu_exec               = ops::CpuExecutionView{&pool, 2};
    auto offload_plugin             = comm::MoeBackendRegistry::instance().select(off_spec);
    REQUIRE(offload_plugin->name() == "local_offload");
    auto offload                    = offload_plugin->create(off_spec);
    offload->prepare(off_spec);
    DeviceBuffer ws_off(0, offload->workspace_bytes(off_spec));

    auto check_close = [&](const char* label) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        std::vector<std::uint16_t> got_bf16(H * T);
        d_out_off.copy_to_host(got_bf16.data(), d_out_off.size());
        float max_abs = 0.0F;
        for (std::size_t i = 0; i < ref_bf16.size(); ++i) {
            max_abs = std::max(max_abs,
                               std::fabs(bf16_bits_to_f32(ref_bf16[i]) - bf16_bits_to_f32(got_bf16[i])));
        }
        INFO("Mode: " << label << " max_abs=" << max_abs);
        CHECK(max_abs < 2.5e-2F);
    };

    // Case 1: Cold cache (0 GPU-ready experts -> 100% CPU routed + GPU SharedExpert + AddResidual)
    din.host_experts = ops::CpuMoeExpertsView{bank_src.gate_up, bank_src.down};
    d_out_off.fill(0);
    offload->dispatch_and_compute(din, {}, t_out_off, ws_off.span(), exec);
    check_close("cold_cpu_fallback");

    // Case 2: Hybrid GPU+CPU (place 8 of 16 experts in ExpertCache & upload -> hits GPU + misses CPU!)
    std::vector<ExpertPlacement> half_place;
    std::vector<ExpertKey> half_keys;
    for (std::uint32_t e = 0; e < 8U; ++e) {
        half_place.push_back(ExpertPlacement{ExpertKey{ExpertBankId{0}, e}, e * entry_bytes});
        half_keys.push_back(ExpertKey{ExpertBankId{0}, e});
    }
    cache.replace({0, cfg.capacity_bytes, 256}, half_place);
    cache.prepare({half_keys, {}});
    while (!cache.progress().required_published) { cache.wait_for_progress(); }
    ctx.synchronize(StreamDomain::Transfer);
    CHECK(!busy_transitions.empty());

    // Attach MoeHitCounter to verify GPU-resident hits are counted cleanly.
    DeviceBuffer d_hits(0, E * sizeof(std::uint32_t));
    d_hits.fill(0);
    din.exec_options.hit_counter.base = reinterpret_cast<std::uint32_t*>(d_hits.data());

    d_out_off.fill(0);
    offload->dispatch_and_compute(din, {}, t_out_off, ws_off.span(), exec);
    check_close("hybrid_gpu_cpu_overlap");

    std::vector<std::uint32_t> hits_h(E, 0);
    d_hits.copy_to_host(hits_h.data(), E * sizeof(std::uint32_t));
    std::uint32_t gpu_hit_sum = 0;
    for (std::uint32_t e = 0; e < 8U; ++e) { gpu_hit_sum += hits_h[e]; }
    CHECK(gpu_hit_sum > 0U);

    // Case 3: Pure GPU paging mode (host_experts = nullopt, all 16 experts placed in ExpertCache)
    std::vector<ExpertPlacement> full_place;
    for (std::uint32_t e = 0; e < E; ++e) {
        full_place.push_back(ExpertPlacement{ExpertKey{ExpertBankId{0}, e}, e * entry_bytes});
    }
    cache.replace({0, cfg.capacity_bytes, 256}, full_place);
    din.host_experts                 = std::nullopt;
    din.exec_options.hit_counter     = {};
    d_out_off.fill(0);
    offload->dispatch_and_compute(din, {}, t_out_off, ws_off.span(), exec);
    check_close("pure_gpu_paging");
}
