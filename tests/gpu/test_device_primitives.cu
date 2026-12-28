#include <doctest.h>

#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/memory_planner.h"
#include "ninfer/core/expert_cache.h"
#include "pdl.cuh"
#include "ninfer/core/transfer.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

namespace {

__global__ void add_const_kernel(std::uint32_t* data, std::uint32_t n, std::uint32_t delta) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { data[idx] += delta; }
}

__global__ void cooperative_add_kernel(std::uint32_t* data, std::uint32_t n, std::uint32_t delta) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { data[idx] += delta; }
}

__global__ void pdl_producer_kernel(std::uint32_t* buf, std::uint32_t n, std::uint32_t base) {
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { buf[idx] = base + idx; }
    ninfer::pdl::trigger_dependents();
}

__global__ void pdl_consumer_kernel(const std::uint32_t* in, std::uint32_t* out, std::uint32_t n,
                                    std::uint32_t scale) {
    ninfer::pdl::wait_for_dependencies();
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) { out[idx] = in[idx] * scale; }
}

__global__ void verify_cached_expert_kernel(const std::byte* base,
                                            const std::uint64_t* offsets,
                                            std::uint32_t expert_id, std::uint32_t count_u32,
                                            std::uint32_t* out) {
    const std::uint64_t off = offsets[expert_id];
    const auto* ptr         = reinterpret_cast<const std::uint32_t*>(base + off);
    const std::uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < count_u32) { out[idx] = ptr[idx]; }
}

} // namespace

TEST_CASE("DeviceContext streams, events, timer, and memory snapshot") {
    ninfer::DeviceContext ctx(0);
    CHECK(ctx.device_id() == 0);
    CHECK(ctx.multiprocessor_count() > 0);
    CHECK(ctx.total_vram() > 0);
    CHECK((ctx.properties().warp_size == 32 || ctx.properties().warp_size == 64));

    CHECK(ctx.has_stream(ninfer::StreamDomain::Compute));
    CHECK(ctx.has_stream(ninfer::StreamDomain::Transfer));
    CHECK(ctx.has_stream(ninfer::StreamDomain::Pipeline));
    CHECK(ctx.has_stream(ninfer::StreamDomain::Comm));

    auto pipe_view = ctx.view(ninfer::StreamDomain::Pipeline);
    CHECK(pipe_view.valid());
    CHECK(pipe_view.domain() == ninfer::StreamDomain::Pipeline);
    CHECK(ctx.has_stream(ninfer::StreamDomain::Pipeline));
    CHECK(cuda_stream_of(ctx, ninfer::StreamDomain::Pipeline) == cuda_stream_of(pipe_view));

    auto comm_view = ctx.view(ninfer::StreamDomain::Comm);
    CHECK(comm_view.valid());
    CHECK(comm_view.domain() == ninfer::StreamDomain::Comm);
    CHECK(ctx.has_stream(ninfer::StreamDomain::Comm));

    ninfer::DeviceStream extra(ctx);
    auto borrowed = ctx.borrowed_view(extra, ninfer::StreamDomain::Compute);
    CHECK(borrowed.native_stream() == extra.native_stream());

    CHECK(extra.view().aux_stream() == nullptr);
    CHECK(extra.view().aux_fork_event() == nullptr);
    CHECK(extra.view().aux_join_event() == nullptr);
    for (auto view : {ctx.compute_view(), ctx.transfer_view(), pipe_view, comm_view, borrowed}) {
        CHECK(view.aux_stream() != nullptr);
        CHECK(view.aux_fork_event() != nullptr);
        CHECK(view.aux_join_event() != nullptr);
    }

    auto env = ninfer::query_device_environment(0);
    CHECK_FALSE(env.gpu_name.empty());
    CHECK_FALSE(env.gpu_uuid.empty());
    CHECK(env.total_device_memory_bytes == ctx.total_vram());

    auto snap_before = ninfer::device_memory_snapshot(0);
    CHECK(snap_before.available_bytes() > 0);
    CHECK(snap_before.total_bytes > 0);

    const auto& profile = ctx.properties().memory_profile;
    const auto& fabric = ninfer::probe_device_fabric(0);
    CHECK(profile.device_uuid == fabric.gpu_uuid);
    CHECK(profile.host_node_id == ninfer::derive_host_node_id(fabric.host.boot_id));
    CHECK(profile.shared_physical_memory == snap_before.shared_physical_memory);

    // StartupMemoryPlanner integrates directly with live GPU snapshot.
    ninfer::MemoryPolicyConfig mem_pol{};
    ninfer::StartupMemoryPlanner planner(snap_before, mem_pol, profile);
    planner.record_device_alloc(ninfer::MemoryAllocCategory::Zone1Weights, std::size_t{64} << 20);
    planner.record_device_alloc(ninfer::MemoryAllocCategory::Zone2Workspace, std::size_t{32} << 20);
    planner.record_device_alloc(ninfer::MemoryAllocCategory::Zone2AuxAndMeta, std::size_t{16} << 20);
    ninfer::Zone3PlanRequest z3_req{};
    z3_req.min_zone3_device_bytes = std::size_t{4} << 20;
    const auto z3 = planner.plan_zone3(snap_before, z3_req);
    CHECK(z3.device_bytes > 0);
    CHECK((z3.device_bytes % (std::size_t{2} * 1024 * 1024)) == 0);

    // Cross-stream CompletionEvent & EventTimer.
    ninfer::DeviceBuffer buf(0, 64 * sizeof(std::uint32_t));
    buf.fill(0);
    ninfer::EventTimer timer(ctx);
    ninfer::CompletionEvent ev(ctx);
    timer.start();
    add_const_kernel<<<1, 64, 0, cuda_stream_of(ctx)>>>(reinterpret_cast<std::uint32_t*>(buf.data()), 64,
                                                 7u);
    ev.record(ctx.compute_view());
    ev.wait(ctx.transfer_view());
    const float ms = timer.stop_ms();
    CHECK(ms >= 0.0f);
    ev.synchronize();
    CHECK(ev.ready());
}

TEST_CASE("Buffers, ArenaBacking, and Transfer CopyBatch coalescing and overlap safety") {
    ninfer::DeviceContext ctx(0);

    // HostBuffer + HostRegistration + PinnedHostBuffer + ArenaBacking.
    ninfer::HostBuffer host_a(4096, 4096);
    CHECK((reinterpret_cast<std::uintptr_t>(host_a.data()) % 4096) == 0);
    std::memset(host_a.data(), 0x5a, host_a.size());
    ninfer::HostRegistration reg(host_a.span(), 0);
    CHECK(reg.view().device_address != nullptr);
    CHECK(reg.view().device_id == 0);

    ninfer::ArenaBacking dev_arena(ninfer::MemoryKind::Device, 0, std::size_t{4} * 1024 * 1024);
    CHECK(dev_arena.backing_kind() == ninfer::ArenaBackingKind::DirectMalloc);
    CHECK(dev_arena.span().kind == ninfer::MemoryKind::Device);
    CHECK(dev_arena.span().device_id == 0);
    dev_arena.zero_fill();

    ninfer::ArenaBacking host_arena(ninfer::MemoryKind::HostPinned, -1, std::size_t{1} * 1024 * 1024);
    CHECK(host_arena.backing_kind() == ninfer::ArenaBackingKind::DirectMalloc);
    CHECK(host_arena.span().kind == ninfer::MemoryKind::HostPinned);
    host_arena.zero_fill();

#if defined(NINFER_HAS_GPU_VMM) && NINFER_HAS_GPU_VMM
    {
        // Zero-byte VmmReserved allocation succeeds cleanly without mapping pages.
        ninfer::ArenaBacking empty_vmm(ninfer::MemoryKind::Device, 0, 0,
                                       ninfer::ArenaBackingKind::VmmReserved);
        CHECK(empty_vmm.backing_kind() == ninfer::ArenaBackingKind::VmmReserved);
        CHECK(empty_vmm.data() == nullptr);
        CHECK(empty_vmm.size() == 0);

        // Multi-chunk VmmReserved device arena (>256 MiB) crosses physical handle boundary
        // seamlessly under zero_fill, async H2D/D2H copies, and move semantics.
        constexpr std::size_t kVmmBytes    = std::size_t{260} << 20;
        constexpr std::size_t kCrossOffset = (std::size_t{256} << 20) - 2048;
        ninfer::ArenaBacking vmm_arena(ninfer::MemoryKind::Device, 0, kVmmBytes,
                                       ninfer::ArenaBackingKind::VmmReserved);
        CHECK(vmm_arena.backing_kind() == ninfer::ArenaBackingKind::VmmReserved);
        CHECK(vmm_arena.span().kind == ninfer::MemoryKind::Device);
        CHECK(vmm_arena.span().device_id == 0);
        CHECK(vmm_arena.size() == kVmmBytes);
        REQUIRE(vmm_arena.data() != nullptr);
        vmm_arena.zero_fill();

        ninfer::PinnedHostBuffer vmm_src(4096);
        ninfer::PinnedHostBuffer vmm_dst(4096);
        for (std::size_t i = 0; i < 4096; ++i) {
            vmm_src.data()[i] = static_cast<std::byte>((i * 53u + 19u) & 0xffu);
        }
        std::memset(vmm_dst.data(), 0, 4096);

        // Write across the 256 MiB physical chunk boundary inside the contiguous VMM VA range.
        ninfer::copy_bytes_async(vmm_arena.span().subspan(kCrossOffset, 4096), vmm_src.span(),
                                 ctx.transfer_view());
        ctx.synchronize(ninfer::StreamDomain::Transfer);

        ninfer::ArenaBacking moved_vmm(std::move(vmm_arena));
        CHECK(vmm_arena.data() == nullptr);
        CHECK(vmm_arena.size() == 0);
        CHECK(moved_vmm.backing_kind() == ninfer::ArenaBackingKind::VmmReserved);
        CHECK(moved_vmm.size() == kVmmBytes);

        ninfer::copy_bytes_async(vmm_dst.span(), moved_vmm.span().subspan(kCrossOffset, 4096),
                                 ctx.transfer_view());
        ctx.synchronize(ninfer::StreamDomain::Transfer);
        CHECK(std::memcmp(vmm_dst.data(), vmm_src.data(), 4096) == 0);
    }
    CHECK_THROWS_AS((void)ninfer::ArenaBacking(ninfer::MemoryKind::HostPinned, -1, 4096,
                                               ninfer::ArenaBackingKind::VmmReserved),
                    std::invalid_argument);
#else
    CHECK_THROWS_AS((void)ninfer::ArenaBacking(ninfer::MemoryKind::Device, 0, 4096,
                                               ninfer::ArenaBackingKind::VmmReserved),
                    std::logic_error);
#endif
    CHECK_THROWS_AS((void)ninfer::ArenaBacking(ninfer::MemoryKind::Cpu, -1, 4096),
                    std::invalid_argument);

    // Prepare pinned pattern and verify CopyBatch adjacent coalescing + multi-copy batch + overlap.
    ninfer::PinnedHostBuffer src_pinned(8192);
    ninfer::PinnedHostBuffer dst_pinned(8192);
    for (std::size_t i = 0; i < 8192; ++i) {
        src_pinned.data()[i] = static_cast<std::byte>((i * 37u + 13u) & 0xffu);
    }

    ninfer::CopyBatch batch(0, 8);
    // 4 adjacent 1 KiB chunks must coalesce into 1 entry.
    for (std::size_t c = 0; c < 4; ++c) {
        CHECK(batch.try_append(dev_arena.span().subspan(c * 1024, 1024),
                               src_pinned.span().subspan(c * 1024, 1024)));
    }
    CHECK(batch.size() == 1);
    // Add 2 non-adjacent chunks so batch.size() == 3 (exercises cudaMemcpyBatchAsync).
    CHECK(batch.try_append(dev_arena.span().subspan(8192, 1024),
                           src_pinned.span().subspan(4096, 1024)));
    CHECK(batch.try_append(dev_arena.span().subspan(16384, 1024),
                           src_pinned.span().subspan(6144, 1024)));
    CHECK(batch.size() == 3);
    // Overlapping write must be rejected until submitted and cleared.
    CHECK_FALSE(batch.try_append(dev_arena.span().subspan(512, 1024),
                                 src_pinned.span().subspan(0, 1024)));
    batch.submit(ctx.transfer_view());
    batch.clear();

    // D2D batch copy & D2H readback verification.
    CHECK(batch.try_append(dev_arena.span().subspan(65536, 4096),
                           dev_arena.span().subspan(0, 4096)));
    CHECK(batch.try_append(dev_arena.span().subspan(65536 + 4096, 1024),
                           dev_arena.span().subspan(8192, 1024)));
    CHECK(batch.try_append(dev_arena.span().subspan(65536 + 6144, 1024),
                           dev_arena.span().subspan(16384, 1024)));
    CHECK(batch.size() == 3);
    batch.submit(ctx.transfer_view());
    batch.clear();

    ninfer::copy_bytes_async(dst_pinned.span().subspan(0, 4096),
                             dev_arena.span().subspan(65536, 4096), ctx.transfer_view());
    ninfer::copy_bytes_async(dst_pinned.span().subspan(4096, 1024),
                             dev_arena.span().subspan(65536 + 4096, 1024), ctx.transfer_view());
    ninfer::copy_bytes_async(dst_pinned.span().subspan(6144, 1024),
                             dev_arena.span().subspan(65536 + 6144, 1024), ctx.transfer_view());
    ctx.synchronize(ninfer::StreamDomain::Transfer);

    CHECK(std::memcmp(dst_pinned.data(), src_pinned.data(), 4096) == 0);
    CHECK(std::memcmp(dst_pinned.data() + 4096, src_pinned.data() + 4096, 1024) == 0);
    CHECK(std::memcmp(dst_pinned.data() + 6144, src_pinned.data() + 6144, 1024) == 0);

    // 2D pitched copy check.
    ninfer::PinnedHostBuffer dst2d(1024);
    std::memset(dst2d.data(), 0, 1024);
    ninfer::copy_rows_async(dev_arena.span().subspan(131072, 4 * 256), 256,
                            src_pinned.span().subspan(0, 4 * 128), 128, 64, 4,
                            ctx.transfer_view());
    ninfer::copy_rows_async(dst2d.span().subspan(0, 4 * 64), 64,
                            dev_arena.span().subspan(131072, 4 * 256), 256, 64, 4,
                            ctx.transfer_view());
    ctx.synchronize(ninfer::StreamDomain::Transfer);
    for (std::size_t r = 0; r < 4; ++r) {
        CHECK(std::memcmp(dst2d.data() + r * 64, src_pinned.data() + r * 128, 64) == 0);
    }
}

TEST_CASE("DecodeGraph 64x leaf disable, memset rejection, cooperative toggle, and PDL slice patch") {
    ninfer::DeviceContext ctx(0);
    constexpr std::uint32_t kN = 64;
    ninfer::DeviceBuffer dev_a(0, kN * sizeof(std::uint32_t));
    ninfer::DeviceBuffer dev_b(0, kN * sizeof(std::uint32_t));
    dev_a.fill(0);
    dev_b.fill(0);

    // 1. 64x leaf-node disable/enable alternating regression (no tail sentinel!).
    {
        ninfer::DecodeGraphSection leaf_section;
        ninfer::DecodeGraphDefinition def;
        def.capture(cuda_stream_of(ctx), [&] {
            add_const_kernel<<<1, kN, 0, cuda_stream_of(ctx)>>>(
                reinterpret_cast<std::uint32_t*>(dev_a.data()), kN, 1u);
            leaf_section.capture(cuda_stream_of(ctx), [&] {
                add_const_kernel<<<1, kN, 0, cuda_stream_of(ctx)>>>(
                    reinterpret_cast<std::uint32_t*>(dev_a.data()), kN, 10u);
            });
        });
        ninfer::DecodeGraphExecutable exec;
        exec.instantiate(def);
        exec.upload(cuda_stream_of(ctx));

        std::uint32_t expected = 0;
        for (int iter = 0; iter < 64; ++iter) {
            const bool enable_leaf = (iter % 2) == 0;
            leaf_section.set_enabled(exec, enable_leaf);
            exec.launch(cuda_stream_of(ctx));
            expected += enable_leaf ? 11u : 1u;
        }
        ctx.synchronize();

        std::vector<std::uint32_t> host_out(kN, 0);
        dev_a.copy_to_host(host_out.data(), kN * sizeof(std::uint32_t));
        for (auto v : host_out) { CHECK(v == expected); }
    }

    // 2. Blackwell switchable-memset protection: capturing cudaMemsetAsync inside a
    //    DecodeGraphSection must throw std::logic_error.
    {
        ninfer::DecodeGraphSection bad_section;
        CHECK_THROWS_AS(
            [&] {
                ninfer::DecodeGraphCapture cap(cuda_stream_of(ctx));
                bad_section.capture(cuda_stream_of(ctx), [&] {
                    CUDA_CHECK(cudaMemsetAsync(dev_a.data(), 0, kN * sizeof(std::uint32_t),
                                               cuda_stream_of(ctx)));
                });
                (void)cap.finish();
            }(),
            std::logic_error);
    }

    // 3. Cooperative kernel toggle inside DecodeGraphSection (GB10 protection path).
    {
        dev_a.fill(0);
        auto* ptr           = reinterpret_cast<std::uint32_t*>(dev_a.data());
        std::uint32_t n     = kN;
        std::uint32_t delta = 0u;
        void* probe_args[]  = {&ptr, &n, &delta};
        const cudaError_t probe_rc = cudaLaunchCooperativeKernel(
            reinterpret_cast<const void*>(cooperative_add_kernel), dim3(1), dim3(kN), probe_args, 0,
            cuda_stream_of(ctx));
        if (probe_rc == cudaSuccess) {
            ctx.synchronize();
            ninfer::DecodeGraphSection coop_section;
            ninfer::DecodeGraphDefinition def;
            delta        = 5u;
            void* args[] = {&ptr, &n, &delta};
            def.capture(cuda_stream_of(ctx), [&] {
                coop_section.capture(cuda_stream_of(ctx), [&] {
                    CUDA_CHECK(cudaLaunchCooperativeKernel(
                        reinterpret_cast<const void*>(cooperative_add_kernel), dim3(1), dim3(kN), args,
                        0, cuda_stream_of(ctx)));
                });
            });
            ninfer::DecodeGraphExecutable exec;
            exec.instantiate(def);

            coop_section.set_enabled(exec, false);
            exec.launch(cuda_stream_of(ctx));
            ctx.synchronize();
            std::vector<std::uint32_t> out(kN, 99);
            dev_a.copy_to_host(out.data(), kN * sizeof(std::uint32_t));
            for (auto v : out) { CHECK(v == 0u); }

            coop_section.set_enabled(exec, true);
            exec.launch(cuda_stream_of(ctx));
            ctx.synchronize();
            dev_a.copy_to_host(out.data(), kN * sizeof(std::uint32_t));
            for (auto v : out) { CHECK(v == 5u); }
        } else {
            (void)cudaGetLastError();
            CHECK((probe_rc == cudaErrorNotSupported || probe_rc == cudaErrorNotYetImplemented));
        }
    }

    // 4. CUDA 13 PDL programmatic edge capture + DecodeGraphKernelSlice + KernelPatch hot update.
    {
        dev_a.fill(0);
        dev_b.fill(0);
        auto* a_ptr = reinterpret_cast<std::uint32_t*>(dev_a.data());
        auto* b_ptr = reinterpret_cast<std::uint32_t*>(dev_b.data());

        ninfer::DecodeGraphKernelSlice slice;
        ninfer::DecodeGraphDefinition def;
        def.capture(cuda_stream_of(ctx), [&] {
            slice.capture(cuda_stream_of(ctx), [&] {
                pdl_producer_kernel<<<1, kN, 0, cuda_stream_of(ctx)>>>(a_ptr, kN, 10u);
                ninfer::pdl::LaunchConfig cfg{dim3(1), dim3(kN), 0, cuda_stream_of(ctx)};
                CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, pdl_consumer_kernel,
                                                         static_cast<const std::uint32_t*>(a_ptr),
                                                         b_ptr, kN, std::uint32_t{2}));
            });
        });
        CHECK(slice.size() == 2);

        ninfer::DecodeGraphExecutable exec;
        exec.instantiate(def);
        exec.launch(cuda_stream_of(ctx));
        ctx.synchronize();

        std::vector<std::uint32_t> out(kN, 0);
        dev_b.copy_to_host(out.data(), kN * sizeof(std::uint32_t));
        for (std::uint32_t i = 0; i < kN; ++i) { CHECK(out[i] == (10u + i) * 2u); }

        // Hot-patch the PDL slice with base=100, scale=3 without re-instantiating the graph.
        ninfer::DecodeGraphKernelPatch patch;
        patch.capture(cuda_stream_of(ctx), [&] {
            pdl_producer_kernel<<<1, kN, 0, cuda_stream_of(ctx)>>>(a_ptr, kN, 100u);
            ninfer::pdl::LaunchConfig cfg{dim3(1), dim3(kN), 0, cuda_stream_of(ctx)};
            CUDA_CHECK(ninfer::pdl::launch_dependent(cfg, pdl_consumer_kernel,
                                                     static_cast<const std::uint32_t*>(a_ptr),
                                                     b_ptr, kN, std::uint32_t{3}));
        });
        exec.update_slice(slice, patch);
        exec.launch(cuda_stream_of(ctx));
        ctx.synchronize();

        dev_b.copy_to_host(out.data(), kN * sizeof(std::uint32_t));
        for (std::uint32_t i = 0; i < kN; ++i) { CHECK(out[i] == (100u + i) * 3u); }
    }

    // 5. External CompletionEvent record_external / wait_external across streams.
    {
        dev_a.fill(0);
        ninfer::CompletionEvent prod_done(ctx);
        ninfer::CompletionEvent graph_done(ctx);
        ninfer::DecodeGraphDefinition def;
        def.capture(cuda_stream_of(ctx), [&] {
            prod_done.wait_external(ctx.compute_view());
            add_const_kernel<<<1, kN, 0, cuda_stream_of(ctx)>>>(
                reinterpret_cast<std::uint32_t*>(dev_a.data()), kN, 4u);
            graph_done.record_external(ctx.compute_view());
        });
        ninfer::DecodeGraphExecutable exec;
        exec.instantiate(def);

        add_const_kernel<<<1, kN, 0, cuda_stream_of(ctx.transfer_view())>>>(
            reinterpret_cast<std::uint32_t*>(dev_a.data()), kN, 3u);
        prod_done.record(ctx.transfer_view());
        exec.launch(cuda_stream_of(ctx));
        graph_done.synchronize();

        std::vector<std::uint32_t> out(kN, 0);
        dev_a.copy_to_host(out.data(), kN * sizeof(std::uint32_t));
        for (auto v : out) { CHECK(v == 7u); }
    }
}

TEST_CASE("ExpertCache host offload lifecycle, GPU readback, and busy callback") {
    ninfer::DeviceContext ctx(0);

    // Build a small 4-expert BF16 bank on ordinary HostBuffer registered with CUDA.
    const std::array<std::uint64_t, 3> shape{4, 32, 64}; // 4 experts, 32x64 BF16 each (4096 B)
    const auto geom = ninfer::weight_geometry(ninfer::QType::BF16, ninfer::QuantLayout::Contiguous,
                                              shape);
    ninfer::HostBuffer gu_host(geom.bytes, 4096);
    ninfer::HostBuffer down_host(geom.bytes, 4096);

    const std::uint32_t words_per_expert = static_cast<std::uint32_t>((32 * 64 * 2) / sizeof(std::uint32_t));
    auto* gu_u32   = reinterpret_cast<std::uint32_t*>(gu_host.data());
    auto* down_u32 = reinterpret_cast<std::uint32_t*>(down_host.data());
    for (std::uint32_t e = 0; e < 4; ++e) {
        for (std::uint32_t i = 0; i < words_per_expert; ++i) {
            gu_u32[e * words_per_expert + i]   = (e + 1u) * 10000u + i;
            down_u32[e * words_per_expert + i] = (e + 5u) * 10000u + i;
        }
    }

    ninfer::HostRegistration gu_reg(gu_host.span(), 0);
    ninfer::HostRegistration down_reg(down_host.span(), 0);

    ninfer::WeightParent gu_parent;
    gu_parent.geometry    = geom;
    gu_parent.memory_kind = ninfer::MemoryKind::Cpu;
    gu_parent.device_id   = -1;
    gu_parent.data        = gu_host.data();

    ninfer::WeightParent down_parent;
    down_parent.geometry    = geom;
    down_parent.memory_kind = ninfer::MemoryKind::Cpu;
    down_parent.device_id   = -1;
    down_parent.data        = down_host.data();

    const ninfer::WeightBankRegion region{0, 4, 32, 32};
    const auto bank_layout = ninfer::describe_weight_bank(geom, region);
    ninfer::ExpertBankSource source;
    source.gate_up        = ninfer::bind_weight_bank(gu_parent, bank_layout);
    source.down           = ninfer::bind_weight_bank(down_parent, bank_layout);
    source.gate_up_upload = gu_reg.view();
    source.down_upload    = down_reg.view();

    ninfer::ExpertCacheConfig cfg;
    cfg.capacity_bytes = 64 * 1024; // 64 KiB pool (256B aligned)
    cfg.fixed_bytes    = 0;
    cfg.upload_slots   = 2;
    cfg.max_in_flight_uses = 4;

    const std::array<ninfer::ExpertBankSource, 1> sources{source};
    const auto req = ninfer::describe_expert_cache(sources, cfg);
    CHECK(req.entry_count == 4);
    const std::size_t entry_bytes = req.banks[0].entry_bytes;
    CHECK(entry_bytes >= 8192);
    CHECK((entry_bytes % 256) == 0);

    std::vector<bool> busy_transitions;
    ninfer::ExpertCache cache(sources, req, ctx, ctx.transfer_view(), {},
                              [&](bool busy) { busy_transitions.push_back(busy); });

    const ninfer::ExpertKey k1{{0}, 1};
    const ninfer::ExpertKey k3{{0}, 3};
    const std::array<ninfer::ExpertPlacement, 2> placements{
        ninfer::ExpertPlacement{k1, 0},
        ninfer::ExpertPlacement{k3, entry_bytes},
    };
    cache.replace({0, cfg.capacity_bytes, 256}, placements);

    const std::array<ninfer::ExpertKey, 2> req_keys{k1, k3};
    cache.prepare({req_keys, {}});
    auto prog = cache.progress();
    CHECK(prog.required_published);
    CHECK(prog.submitted_batches >= 1);
    CHECK(prog.submitted_bytes == 2 * req.banks[0].payload_bytes);

    auto use = cache.acquire(req_keys, ctx.compute_view());
    REQUIRE(use.has_value());

    const auto& dev_view = cache.view({0});
    ninfer::DeviceBuffer verify_buf(0, words_per_expert * sizeof(std::uint32_t));
    verify_cached_expert_kernel<<<(words_per_expert + 63) / 64, 64, 0, cuda_stream_of(ctx)>>>(
        dev_view.gate_up.codes, dev_view.gate_up.offsets, 3u, words_per_expert,
        reinterpret_cast<std::uint32_t*>(verify_buf.data()));
    cache.release(*use, ctx.compute_view());
    ctx.synchronize();

    std::vector<std::uint32_t> readback(words_per_expert, 0);
    verify_buf.copy_to_host(readback.data(), words_per_expert * sizeof(std::uint32_t));
    for (std::uint32_t i = 0; i < words_per_expert; ++i) {
        CHECK(readback[i] == 4u * 10000u + i);
    }

    cache.wait_for_progress();
    CHECK_FALSE(cache.has_pending_uploads());
    CHECK_FALSE(busy_transitions.empty());
    CHECK(busy_transitions.front() == true);
    CHECK(busy_transitions.back() == false);

    auto usage = cache.usage();
    CHECK(usage.published_experts == 2);
    CHECK(usage.data_bytes == 2 * req.banks[0].payload_bytes);
}
