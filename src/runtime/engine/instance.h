#pragma once

#include "runtime/engine/context_capacity.h"
#include "runtime/executor/executor.h"

#include <cstdint>
#include <memory>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::runtime {

struct StartupMemorySummary {
    std::vector<ContextCapacityResolution> context_capacities;
    std::size_t device_budget_bytes = 0;
    std::optional<GraphMemorySummary> cuda_graph;
    std::int64_t startup_retained_bytes = 0;
    std::vector<RankMemoryBudget> rank_budgets;
};

template <class Types>
struct ReplicaInstanceSpec {
    std::uint32_t replica_id        = 0;
    std::uint32_t domain_id         = 0;
    std::uint32_t failure_domain_id = 0;
    bool coupled_ep                 = false;
    bool coupled_mtp_ep             = false;
    bool coupled_vocab              = false;
    std::uint32_t pp_size           = 1;
    std::unique_ptr<Executor<typename Types::ExecutionTypes>> executor;
    typename Types::PreparedSession prepared_session;
};

template <class Types>
struct ReplicaInstance {
    using ModelContract = Types;
    std::uint32_t replica_id        = 0;
    std::uint32_t domain_id         = 0;
    std::uint32_t failure_domain_id = 0;
    bool coupled_ep                 = false;
    bool coupled_mtp_ep             = false;
    bool coupled_vocab              = false;
    std::uint32_t pp_size           = 1;
    typename Types::Frontend& frontend;
    std::unique_ptr<Executor<typename Types::ExecutionTypes>> executor;
    std::unique_ptr<typename Types::Session> session;

    ReplicaInstance(std::uint32_t replica_id, std::uint32_t domain_id,
                    std::uint32_t failure_domain_id, bool coupled_ep, bool coupled_mtp_ep,
                    bool coupled_vocab, std::uint32_t pp_size, typename Types::Frontend& frontend,
                    std::unique_ptr<Executor<typename Types::ExecutionTypes>> executor,
                    typename Types::PreparedSession prepared_session)
        : replica_id(replica_id), domain_id(domain_id), failure_domain_id(failure_domain_id),
          coupled_ep(coupled_ep), coupled_mtp_ep(coupled_mtp_ep), coupled_vocab(coupled_vocab),
          pp_size(pp_size), frontend(frontend), executor(std::move(executor)),
          session(std::make_unique<typename Types::Session>(std::move(prepared_session),
                                                            *this->executor)) {}

    ~ReplicaInstance() {
        if (executor) {
            try {
                executor->bind_to_current_thread();
                executor->drain();
            } catch (...) {}
        }
        session.reset();
        executor.reset();
    }

    ReplicaInstance(const ReplicaInstance&)            = delete;
    ReplicaInstance& operator=(const ReplicaInstance&) = delete;
};

template <class Types>
struct InferenceInstance : StartupMemorySummary {
    using ModelContract = Types;
    const std::shared_ptr<const typename Types::ModelDefinition> definition;
    typename Types::Frontend frontend;
    std::unique_ptr<Executor<typename Types::ExecutionTypes>> executor;
    std::unique_ptr<typename Types::Session> session;
    std::vector<std::unique_ptr<ReplicaInstance<Types>>> replicas;

    InferenceInstance(std::shared_ptr<const typename Types::ModelDefinition> definition,
                      typename Types::Frontend frontend,
                      std::unique_ptr<Executor<typename Types::ExecutionTypes>> executor,
                      typename Types::PreparedSession prepared_session, StartupMemorySummary memory)
        : StartupMemorySummary(std::move(memory)), definition(std::move(definition)),
          frontend(std::move(frontend)), executor(std::move(executor)),
          session(std::make_unique<typename Types::Session>(std::move(prepared_session),
                                                            *this->executor)) {}

    InferenceInstance(std::shared_ptr<const typename Types::ModelDefinition> definition,
                      typename Types::Frontend frontend,
                      std::vector<ReplicaInstanceSpec<Types>> replica_specs,
                      StartupMemorySummary memory)
        : StartupMemorySummary(std::move(memory)), definition(std::move(definition)),
          frontend(std::move(frontend)) {
        replicas.reserve(replica_specs.size());
        for (auto& spec : replica_specs) {
            replicas.push_back(std::make_unique<ReplicaInstance<Types>>(
                spec.replica_id, spec.domain_id, spec.failure_domain_id, spec.coupled_ep,
                spec.coupled_mtp_ep, spec.coupled_vocab, spec.pp_size, this->frontend,
                std::move(spec.executor), std::move(spec.prepared_session)));
        }
    }

    [[nodiscard]] bool is_cluster() const noexcept { return replicas.size() > 1; }

    ~InferenceInstance() {
        if (replicas.size() > 1) {
            std::vector<std::thread> drainers;
            drainers.reserve(replicas.size());
            for (auto& rep : replicas) {
                if (rep && rep->executor) {
                    drainers.emplace_back([exec = rep->executor.get()] {
                        try {
                            exec->bind_to_current_thread();
                            exec->drain();
                        } catch (...) {}
                    });
                }
            }
            for (auto& t : drainers)
                if (t.joinable()) t.join();
        }
        replicas.clear();
        if (executor) {
            try {
                executor->bind_to_current_thread();
                executor->drain();
            } catch (...) {}
        }
        session.reset();
        executor.reset();
    }

    InferenceInstance(const InferenceInstance&)            = delete;
    InferenceInstance& operator=(const InferenceInstance&) = delete;
};

} // namespace ninfer::runtime
