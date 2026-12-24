#include "comm/internal_plugins.h"
#include "comm/moe/moe_spec_helpers.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/elementwise.h"
#include "ninfer/ops/moe/ep_wire.h"
#include "ninfer/ops/moe/moe.h"
#include "ninfer/ops/moe/routing.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

namespace ninfer::comm {
namespace {

using namespace moe_detail;

class LocalOffloadMoeBackend final : public MoeBackend {
public:
    explicit LocalOffloadMoeBackend(const MoeTopologySpec& spec) : spec_(spec) {}

    [[nodiscard]] std::string_view name() const noexcept override { return "local_offload"; }

    [[nodiscard]] std::size_t workspace_bytes(const MoeTopologySpec& spec) const override {
#if NINFER_HAS_GPU
        const auto [min_t, max_t] = token_range(spec);
        const auto rtspec         = make_routing_spec(spec);
        const auto rspec          = make_routed_spec(spec);
        const std::size_t route_ws =
            ops::route_tokens_workspace_capacity_bytes(rtspec, min_t, max_t);
        const std::size_t routed_mask_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, spec.shared, ops::ExpertSubsetKind::MaskOnes, spec.output_dtype, spec.epilogue,
            min_t, max_t);
        const std::size_t routed_all_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, spec.shared, ops::ExpertSubsetKind::All, spec.output_dtype, spec.epilogue,
            min_t, max_t);
        const std::size_t routed_none_ws = ops::routed_moe_workspace_capacity_bytes(
            rspec, spec.shared, ops::ExpertSubsetKind::None, spec.output_dtype, spec.epilogue,
            min_t, max_t);

        const std::size_t t_sz = static_cast<std::size_t>(max_t);
        const std::size_t k_sz = static_cast<std::size_t>(spec.top_k);
        const std::size_t h_sz = static_cast<std::size_t>(spec.hidden_size);

        std::size_t total = 0;
        // Route buffers + optional shared coefficients + CPU FP32 contribution + optional ETP temp.
        total += align_up(t_sz * k_sz * sizeof(std::int32_t), 256U);
        total += align_up(t_sz * k_sz * sizeof(float), 256U);
        total += align_up(t_sz * sizeof(float), 256U);
        total += align_up(t_sz * h_sz * sizeof(float), 256U);
        if (spec.etp_size > 1) {
            total += align_up(t_sz * h_sz * dtype_size(spec.output_dtype), 256U);
        }
        total += align_up(std::max({route_ws, routed_mask_ws, routed_all_ws, routed_none_ws}), 256U);
        return align_up(total + 8192U, 256U);
#else
        (void)spec;
        return 0;
#endif
    }

    void prepare(const MoeTopologySpec& spec) override {
#if NINFER_HAS_GPU
        if (spec.ep_size != 1) {
            throw std::invalid_argument("LocalOffloadMoeBackend requires ep_size == 1");
        }
        if (!spec.host_offload_enabled || spec.expert_cache == nullptr) {
            throw std::invalid_argument(
                "LocalOffloadMoeBackend requires host_offload_enabled and non-null expert_cache");
        }
        if (spec.etp_size > 1 && spec.etp_group == nullptr) {
            throw std::invalid_argument("LocalOffloadMoeBackend requires etp_group when etp_size > 1");
        }
        spec_ = spec;

        const auto [min_t, max_t] = token_range(spec_);
        const auto rspec          = make_routed_spec(spec_);
        const std::size_t t_sz    = static_cast<std::size_t>(max_t);
        const std::size_t k_sz    = static_cast<std::size_t>(spec_.top_k);
        const std::size_t h_sz    = static_cast<std::size_t>(spec_.hidden_size);
        const std::size_t e_sz    = static_cast<std::size_t>(spec_.num_global_experts);

        const std::int32_t dev_id =
            spec_.device_context != nullptr ? spec_.device_context->device_id() : 0;
        h_hidden_        = PinnedHostBuffer(align_up(t_sz * h_sz * sizeof(std::uint16_t), 256U));
        h_route_ids_     = PinnedHostBuffer(align_up(t_sz * k_sz * sizeof(std::int32_t), 256U));
        h_route_weights_ = PinnedHostBuffer(align_up(t_sz * k_sz * sizeof(float), 256U));
        h_mask_          = PinnedHostBuffer(align_up(e_sz * sizeof(std::int32_t), 256U));
        h_cpu_out_fp32_  = PinnedHostBuffer(align_up(t_sz * h_sz * sizeof(float), 256U));
        d_mask_          = DeviceBuffer(dev_id, align_up(e_sz * sizeof(std::int32_t), 256U));

        const std::size_t cpu_ws_bytes =
            ops::cpu_routed_moe_workspace_capacity_bytes(rspec, ops::ExpertSubsetKind::MaskZeros,
                                                         min_t, max_t);
        cpu_ws_ = HostBuffer(align_up(std::max<std::size_t>(cpu_ws_bytes, 4096U), 256U));

        const auto& ctx = spec_.device_context ? *spec_.device_context : owned_device_ctx_.emplace(dev_id);
        route_ready_event_ = CompletionEvent(ctx);

        ready_keys_.reserve(e_sz);
        gpu_keys_.reserve(e_sz);
        miss_keys_.reserve(e_sz);
        prefetch_keys_.reserve(e_sz * 2U);
        active_flags_.assign(e_sz, 0U);
        ready_flags_.assign(e_sz, 0U);

        prepared_ = true;
#else
        (void)spec;
        throw std::runtime_error("LocalOffloadMoeBackend requires a GPU build");
#endif
    }

    OffloadStageState enqueue_route_and_stage(const MoeDispatchInput& input, MemorySpan workspace,
                                              const ExecutionView& exec) override {
        if (input.split_shared_output != nullptr) {
            throw std::invalid_argument("local_offload does not support split_shared_output");
        }
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("LocalOffloadMoeBackend::enqueue_route_and_stage before prepare()");
        }
        const std::uint32_t local_tokens = static_cast<std::uint32_t>(input.hidden.ne[1]);
        OffloadStageState stage{};
        stage.local_tokens = local_tokens;
        stage.hybrid_cpu   = input.host_experts.has_value();
        if (local_tokens == 0U) { return stage; }
        if (local_tokens > static_cast<std::uint32_t>(token_range(spec_).second)) {
            throw std::invalid_argument(
                "LocalOffloadMoeBackend: token count exceeds max_tokens_per_step");
        }

        WorkspaceArena arena(workspace);
        const auto rtspec = make_routing_spec(spec_);

        // 1. Compute or adopt top-k routes and optional shared gate coefficients on GPU.
        if (input.routing_weights.has_value()) {
            stage.routes.ids          = alloc_2d(arena, DType::I32, spec_.top_k, local_tokens);
            stage.routes.coefficients = alloc_2d(arena, DType::FP32, spec_.top_k, local_tokens);
            Tensor* sh_ptr            = nullptr;
            if (spec_.shared.kind == ops::SharedExpertKind::Scaled) {
                stage.shared_coeff = alloc_1d(arena, DType::FP32, local_tokens);
                sh_ptr             = &stage.shared_coeff;
            }
            {
                auto route_scope = arena.scope();
                ops::route_tokens(input.hidden, rtspec, *input.routing_weights, stage.routes, sh_ptr,
                                  arena, exec, input.exec_options);
            }
        } else {
            if (!input.topk_ids.has_value() || !input.topk_weights.has_value()) {
                throw std::invalid_argument(
                    "LocalOffloadMoeBackend requires routing_weights or topk_ids/topk_weights");
            }
            stage.routes.ids          = *input.topk_ids;
            stage.routes.coefficients = *input.topk_weights;
            if (input.shared_coefficients.has_value()) {
                stage.shared_coeff = *input.shared_coefficients;
            }
        }
        // Observe while the full routes are available, even on an all-CPU cache miss.
        ops::observe_moe_routes(static_cast<const std::int32_t*>(stage.routes.ids.data), local_tokens,
                                spec_.top_k, spec_.num_global_experts, input.exec_options.validity,
                                input.exec_options.hit_counter, exec);
        stage.workspace_used_bytes = align_up(arena.used_bytes(), 256U);

        // Pure stream-capturable async D2H of routing IDs (+ weights & hidden in hybrid CPU mode).
        const std::size_t ids_bytes =
            static_cast<std::size_t>(local_tokens) * spec_.top_k * sizeof(std::int32_t);
        const std::size_t wts_bytes =
            static_cast<std::size_t>(local_tokens) * spec_.top_k * sizeof(float);
        const std::size_t x_bytes =
            static_cast<std::size_t>(local_tokens) * spec_.hidden_size * sizeof(std::uint16_t);

        copy_bytes_async(MemorySpan{h_route_ids_.data(), ids_bytes, MemoryKind::HostPinned, -1},
                         ConstMemorySpan{static_cast<const std::byte*>(stage.routes.ids.data),
                                         ids_bytes, stage.routes.ids.memory_kind,
                                         stage.routes.ids.device_id},
                         exec);
        if (stage.hybrid_cpu) {
            copy_bytes_async(
                MemorySpan{h_route_weights_.data(), wts_bytes, MemoryKind::HostPinned, -1},
                ConstMemorySpan{static_cast<const std::byte*>(stage.routes.coefficients.data),
                                wts_bytes, stage.routes.coefficients.memory_kind,
                                stage.routes.coefficients.device_id},
                exec);
            copy_bytes_async(
                MemorySpan{h_hidden_.data(), x_bytes, MemoryKind::HostPinned, -1},
                ConstMemorySpan{static_cast<const std::byte*>(input.hidden.data), x_bytes,
                                input.hidden.memory_kind, input.hidden.device_id},
                exec);
        }
        return stage;
#else
        (void)input; (void)workspace; (void)exec;
        throw std::runtime_error("LocalOffloadMoeBackend requires a GPU build");
#endif
    }

    MoeOverflowResult execute_routed_after_sync(const MoeDispatchInput& input,
                                                const OffloadStageState& stage, Tensor output,
                                                MemorySpan workspace,
                                                const ExecutionView& exec) override {
        if (input.split_shared_output != nullptr) {
            throw std::invalid_argument("local_offload does not support split_shared_output");
        }
#if NINFER_HAS_GPU
        if (!prepared_) {
            throw std::logic_error("LocalOffloadMoeBackend::execute_routed_after_sync before prepare()");
        }
        const std::uint32_t local_tokens = stage.local_tokens;
        if (local_tokens == 0U) { return MoeOverflowResult{false, 0}; }

        // Wait for Phase 1 async D2H (runs outside CUDA Graph capture).
        route_ready_event_.record(exec);
        route_ready_event_.synchronize();

        // Notify L4 HostTransferPacer while host expert paging / CPU MoE is active.
        struct ScopedOffloadBusy {
            std::atomic<bool>* flag = nullptr;
            explicit ScopedOffloadBusy(std::atomic<bool>* f) noexcept : flag(f) {
                if (flag != nullptr) { flag->store(true, std::memory_order_release); }
            }
            ~ScopedOffloadBusy() {
                if (flag != nullptr) { flag->store(false, std::memory_order_release); }
            }
        } busy_guard(spec_.host_offload_busy);

        WorkspaceArena arena(workspace.subspan(stage.workspace_used_bytes, workspace.bytes - stage.workspace_used_bytes));
        const auto rspec             = make_routed_spec(spec_);
        const auto& routes           = stage.routes;
        const auto& shared_coeff     = stage.shared_coeff;
        const bool hybrid_cpu        = stage.hybrid_cpu;

        // 2. Deduplicate active experts and partition into GPU-resident vs CPU-miss.
        const std::size_t e_sz = spec_.num_global_experts;
        std::fill(active_flags_.begin(), active_flags_.end(), 0U);
        std::fill(ready_flags_.begin(), ready_flags_.end(), 0U);
        const auto* ids_h = reinterpret_cast<const std::int32_t*>(h_route_ids_.data());
        const std::size_t total_routes = static_cast<std::size_t>(local_tokens) * spec_.top_k;
        for (std::size_t i = 0; i < total_routes; ++i) {
            const std::int32_t e = ids_h[i];
            if (e >= 0 && static_cast<std::size_t>(e) < e_sz) {
                active_flags_[static_cast<std::size_t>(e)] = 1U;
            }
        }

        ready_keys_.clear();
        spec_.expert_cache->ready_keys(input.offload_bank, ready_keys_);
        for (const auto& k : ready_keys_) {
            if (k.bank == input.offload_bank && k.expert < e_sz) { ready_flags_[k.expert] = 1U; }
        }

        gpu_keys_.clear();
        miss_keys_.clear();
        auto* mask_h = reinterpret_cast<std::int32_t*>(h_mask_.data());
        for (std::uint32_t e = 0; e < spec_.num_global_experts; ++e) {
            const bool is_ready = (ready_flags_[e] != 0U);
            mask_h[e]           = is_ready ? 1 : 0;
            if (active_flags_[e] != 0U) {
                if (is_ready) {
                    gpu_keys_.push_back(ExpertKey{input.offload_bank, e});
                } else {
                    miss_keys_.push_back(ExpertKey{input.offload_bank, e});
                }
            }
        }

        const bool etp_reduce = (spec_.etp_size > 1 && spec_.etp_group != nullptr);
        const auto inner_ep   = etp_reduce ? ops::MoeEpilogue::Write : input.epilogue;
        auto inner_opts       = input.exec_options;
        inner_opts.hit_counter = {};
        if (etp_reduce) { inner_opts.aux_residual = nullptr; }

        Tensor target_out = output;
        if (etp_reduce && input.epilogue == ops::MoeEpilogue::AddResidual) {
            target_out = arena.alloc_tensor(output.dtype, {output.ne[0], output.ne[1]});
        }

        const ops::SharedExpertTerm sh = make_shared_expert_term(spec_, input, shared_coeff);

        if (hybrid_cpu) {
            // 3A. Hybrid GPU-resident + concurrent CPU-miss fallback + async PCIe prefetch.
            if (!gpu_keys_.empty() || !input.offload_prefetch.empty()) {
                spec_.expert_cache->prepare(ExpertCacheRequest{gpu_keys_, input.offload_prefetch});
                (void)spec_.expert_cache->progress();
            }

            std::optional<ExpertCacheUse> use;
            if (!gpu_keys_.empty()) {
                use = spec_.expert_cache->acquire(gpu_keys_, exec);
                while (!use.has_value()) {
                    spec_.expert_cache->prepare(ExpertCacheRequest{gpu_keys_, input.offload_prefetch});
                    const auto prog = spec_.expert_cache->progress();
                    if (!prog.required_published) { spec_.expert_cache->wait_for_progress(); }
                    use = spec_.expert_cache->acquire(gpu_keys_, exec);
                }
            }

            const ExpertBankDeviceView& cache_view = spec_.expert_cache->view(input.offload_bank);
            const ops::MoeExpertsView exp_view{cache_view, input.calibration};

            if (!gpu_keys_.empty()) {
                const std::size_t mask_bytes = e_sz * sizeof(std::int32_t);
                copy_bytes_async(
                    MemorySpan{d_mask_.data(), mask_bytes, MemoryKind::Device, exec.device_id()},
                    ConstMemorySpan{h_mask_.data(), mask_bytes, MemoryKind::HostPinned, -1}, exec);
                Tensor d_mask_t = make_1d_tensor(d_mask_.data(), DType::I32, spec_.num_global_experts, MemoryKind::Device, exec.device_id());
                ops::routed_moe(input.hidden, rspec, exp_view, routes,
                                ops::ExpertSubset{ops::ExpertSubsetKind::MaskOnes, d_mask_t}, sh,
                                inner_ep, target_out, arena, exec, inner_opts);
            } else {
                ops::routed_moe(input.hidden, rspec, exp_view, routes,
                                ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}, sh, inner_ep,
                                target_out, arena, exec, inner_opts);
            }

            // Concurrently evaluate cache-miss experts on CPU while GPU runs resident + shared.
            if (!miss_keys_.empty()) {
                Tensor h_x_t = make_2d_tensor(h_hidden_.data(), DType::BF16, spec_.hidden_size, local_tokens, MemoryKind::HostPinned, -1);
                Tensor h_ids_t = make_2d_tensor(h_route_ids_.data(), DType::I32, spec_.top_k, local_tokens, MemoryKind::HostPinned, -1);
                Tensor h_wts_t = make_2d_tensor(h_route_weights_.data(), DType::FP32, spec_.top_k, local_tokens, MemoryKind::HostPinned, -1);
                Tensor h_mask_t = make_1d_tensor(h_mask_.data(), DType::I32, spec_.num_global_experts, MemoryKind::HostPinned, -1);
                Tensor h_out_t = make_2d_tensor(h_cpu_out_fp32_.data(), DType::FP32, spec_.hidden_size, local_tokens, MemoryKind::HostPinned, -1);
                WorkspaceArena cpu_arena(cpu_ws_.span());
                ops::cpu_routed_moe(h_x_t, rspec, *input.host_experts,
                                    ops::ExpertRoutes{h_ids_t, h_wts_t},
                                    ops::ExpertSubset{ops::ExpertSubsetKind::MaskZeros, h_mask_t},
                                    h_out_t, cpu_arena, spec_.cpu_exec);

                const std::size_t fp32_bytes =
                    static_cast<std::size_t>(local_tokens) * spec_.hidden_size * sizeof(float);
                Tensor d_cpu_fp32 =
                    alloc_2d(arena, DType::FP32, spec_.hidden_size, local_tokens);
                copy_bytes_async(
                    MemorySpan{static_cast<std::byte*>(d_cpu_fp32.data), fp32_bytes,
                               d_cpu_fp32.memory_kind, d_cpu_fp32.device_id},
                    ConstMemorySpan{h_cpu_out_fp32_.data(), fp32_bytes, MemoryKind::HostPinned, -1},
                    exec);
                const Tensor contribs[1] = {d_cpu_fp32};
                ops::sum_contributions(contribs, &target_out, target_out,
                                       input.exec_options.validity.valid_columns,
                                       input.exec_options.validity.stride_per_row, exec);
            }

            if (use.has_value()) { spec_.expert_cache->release(*use, exec); }
        } else {
            // 3B. Pure GPU paging mode: bring all active experts into cache, then run on GPU.
            gpu_keys_.insert(gpu_keys_.end(), miss_keys_.begin(), miss_keys_.end());
            std::optional<ExpertCacheUse> use;
            if (!gpu_keys_.empty()) {
                while (!use.has_value()) {
                    spec_.expert_cache->prepare(
                        ExpertCacheRequest{gpu_keys_, input.offload_prefetch});
                    const auto prog = spec_.expert_cache->progress();
                    if (!prog.required_published) { spec_.expert_cache->wait_for_progress(); }
                    use = spec_.expert_cache->acquire(gpu_keys_, exec);
                }
            }
            const ExpertBankDeviceView& cache_view = spec_.expert_cache->view(input.offload_bank);
            const ops::MoeExpertsView exp_view{cache_view, input.calibration};
            const ops::ExpertSubset sub =
                gpu_keys_.empty() ? ops::ExpertSubset{ops::ExpertSubsetKind::None, {}}
                                  : ops::ExpertSubset{ops::ExpertSubsetKind::All, {}};
            ops::routed_moe(input.hidden, rspec, exp_view, routes, sub, sh, inner_ep, target_out,
                            arena, exec, inner_opts);
            if (use.has_value()) { spec_.expert_cache->release(*use, exec); }
        }

        if (etp_reduce) {
            const std::size_t elems =
                static_cast<std::size_t>(target_out.ne[0]) * static_cast<std::size_t>(target_out.ne[1]);
            MemorySpan span{static_cast<std::byte*>(target_out.data),
                            elems * dtype_size(target_out.dtype), target_out.memory_kind,
                            target_out.device_id};
            CollectiveCall call{Collective::AllReduce, target_out.dtype, elems, Reduction::Sum, 0};
            spec_.etp_group->enqueue(call, span, span, &exec);
            if (input.epilogue == ops::MoeEpilogue::AddResidual) {
                const void* aux_ptr =
                    input.exec_options.aux_residual ? input.exec_options.aux_residual->data : nullptr;
                ops::ep_add_shared_and_epilogue(target_out.data, nullptr, output.data,
                                                spec_.hidden_size, local_tokens,
                                                ops::MoeEpilogue::AddResidual, exec,
                                                input.exec_options.validity, aux_ptr);
            }
        }
        return MoeOverflowResult{false, 0};
#else
        (void)input; (void)stage; (void)output; (void)workspace; (void)exec;
        throw std::runtime_error("LocalOffloadMoeBackend requires a GPU build");
#endif
    }

    MoeOverflowResult dispatch_and_compute(const MoeDispatchInput& input,
                                           const ExpertBankDeviceView& /*layer_experts*/,
                                           Tensor output, MemorySpan workspace,
                                           const ExecutionView& exec) override {
        if (input.graph_capture_mode) {
            throw std::invalid_argument(
                "LocalOffloadMoeBackend::dispatch_and_compute cannot run inside a single monolithic "
                "CUDA Graph; use segmented enqueue_route_and_stage + execute_routed_after_sync");
        }
        const auto stage = enqueue_route_and_stage(input, workspace, exec);
        return execute_routed_after_sync(input, stage, output, workspace, exec);
    }

private:
    MoeTopologySpec spec_;
    bool prepared_ = false;
#if NINFER_HAS_GPU
    std::optional<DeviceContext> owned_device_ctx_;
    CompletionEvent route_ready_event_;
    PinnedHostBuffer h_hidden_;
    PinnedHostBuffer h_route_ids_;
    PinnedHostBuffer h_route_weights_;
    PinnedHostBuffer h_mask_;
    PinnedHostBuffer h_cpu_out_fp32_;
    HostBuffer cpu_ws_;
    DeviceBuffer d_mask_;
    std::vector<ExpertKey> ready_keys_;
    std::vector<ExpertKey> gpu_keys_;
    std::vector<ExpertKey> miss_keys_;
    std::vector<ExpertKey> prefetch_keys_;
    std::vector<std::uint8_t> active_flags_;
    std::vector<std::uint8_t> ready_flags_;
#endif
};

class LocalOffloadMoePlugin final : public MoeBackendPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "local_offload"; }

    [[nodiscard]] int priority(const MoeTopologySpec& spec) const noexcept override {
#if NINFER_HAS_GPU
        if (spec.ep_size == 1 && spec.host_offload_enabled && spec.num_global_experts > 0) {
            return 200;
        }
#else
        (void)spec;
#endif
        return -1;
    }

    [[nodiscard]] std::unique_ptr<MoeBackend> create(const MoeTopologySpec& spec) const override {
        return std::make_unique<LocalOffloadMoeBackend>(spec);
    }
};

} // namespace

namespace detail {

std::shared_ptr<MoeBackendPlugin> make_local_offload_moe_plugin() {
    return std::make_shared<LocalOffloadMoePlugin>();
}

} // namespace detail

} // namespace ninfer::comm
