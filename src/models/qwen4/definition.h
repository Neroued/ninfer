#pragma once

#include "artifact/binder.h"
#include "artifact/materializer.h"
#include "models/common/moe/weights.h"
#include "models/common/qwen/frontend/resources.h"
#include "models/qwen4/config.h"
#include "models/qwen4/weights.h"
#include "models/qwen4/ple/parameters.h"

namespace ninfer::models::qwen4 {

struct InstanceInfo {
    std::string name;
};

// Immutable selected model semantics and representation descriptions. Resource bytes and
// geometry are owned here; no Reader, weight backing or execution address is borrowed.
class ModelDefinition {
public:
    ~ModelDefinition();
    ModelDefinition(const ModelDefinition&)            = delete;
    ModelDefinition& operator=(const ModelDefinition&) = delete;

    [[nodiscard]] const Config& config() const;
    [[nodiscard]] const LoadOptions& options() const;
    [[nodiscard]] const ModelWeights& weights() const;
    [[nodiscard]] const qwen::FrontendResources& resources() const;
    [[nodiscard]] const InstanceInfo& info() const;
    [[nodiscard]] const artifact::ArtifactId& artifact_id() const;
    [[nodiscard]] const artifact::ArtifactId& ple_artifact_id() const;
    [[nodiscard]] std::string_view ple_source_name() const noexcept;
    [[nodiscard]] bool has_external_ple() const noexcept;
    [[nodiscard]] const artifact::MaterializationStats& resource_stats() const;
    [[nodiscard]] const artifact::ParameterReference& parameter(WeightId) const;
    [[nodiscard]] std::span<const artifact::ParameterReference> parameters() const;
    [[nodiscard]] std::span<const WeightUse> uses(WeightId) const;
    [[nodiscard]] std::span<const BoundWeight> weight_data() const;
    [[nodiscard]] std::span<const moe::BankDescription> expert_banks() const;
    [[nodiscard]] ops::WeightInput input(WeightId) const;
    [[nodiscard]] const ple::LookupParameters& ple_parameters() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    explicit ModelDefinition(std::unique_ptr<Impl>);
    friend std::shared_ptr<const ModelDefinition> read_definition(const artifact::Reader&,
                                                                  LoadOptions,
                                                                  const artifact::Reader*,
                                                                  std::string);
};

[[nodiscard]] std::shared_ptr<const ModelDefinition>
read_definition(const artifact::Reader&, LoadOptions = {},
                const artifact::Reader* ple_reader = nullptr, std::string ple_source = {});

} // namespace ninfer::models::qwen4
