#pragma once

#include "models/qwen3_5/program/backend.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>

namespace ninfer::models::qwen3_5 {

struct DistributedLaunchConfig {
    std::string bootstrap_bind_host = "0.0.0.0";
    std::string bootstrap_host      = "127.0.0.1";
    std::uint16_t bootstrap_port    = 29500;
    std::string control_bind_host   = "0.0.0.0";
    std::uint16_t control_port      = 29501;
    int connect_timeout_ms          = 120000;
};

// Leader-side multi-rank ExecutionBackend coordinating local Rank 0 Qwen35Backend plus
// remote Ranks 1..W-1 over 12B MuxSession frames (100% platform-agnostic C++20).
class DistributedQwen35Backend final : public model::ExecutionBackend {
public:
    DistributedQwen35Backend(const Qwen35BackendConfig& rank0_cfg,
                             const DistributedLaunchConfig& dist_cfg);
    ~DistributedQwen35Backend() override;

    DistributedQwen35Backend(const DistributedQwen35Backend&)            = delete;
    DistributedQwen35Backend& operator=(const DistributedQwen35Backend&) = delete;

    void submit_envelope(const model::CollectiveEnvelope& envelope) override;
    [[nodiscard]] std::vector<model::DecisionNeeded> poll_decisions(std::uint64_t now_ns) override;
    void submit_decisions(const model::DecisionBatch& batch) override;
    [[nodiscard]] std::vector<model::StepOutcome> poll_outcomes(std::uint64_t now_ns) override;
    void on_refit_weights(std::uint64_t new_weight_epoch) override;
    void on_eplb_update(std::uint64_t new_eplb_epoch,
                        std::span<const std::vector<std::uint32_t>> expert_to_ranks) override;
    void on_release_sequence(std::uint32_t replica_id, context::SequenceId seq_id) override;

    [[nodiscard]] Qwen35Backend& local_backend() noexcept;
    [[nodiscard]] const Qwen35Backend& local_backend() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Remote worker rank (rank >= 1) main loop: joins Bootstrap, initializes sharded Qwen35Backend,
// connects to Leader control plane over MuxSession, and serves CollectiveEnvelopes until stop.
int run_qwen35_worker(const Qwen35BackendConfig& worker_cfg,
                      const DistributedLaunchConfig& dist_cfg,
                      const std::atomic<bool>& stop_flag);

} // namespace ninfer::models::qwen3_5
