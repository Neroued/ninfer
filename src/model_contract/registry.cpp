#include "ninfer/model/registry.h"

#include "ninfer/json/json.h"

#include <algorithm>
#include <array>
#include <mutex>
#include <stdexcept>
#include <unordered_map>

namespace ninfer::model {
namespace {

struct RegistryState {
    mutable std::mutex mu;
    std::unordered_map<std::string, std::unique_ptr<ModelFactory>> factories;
};

RegistryState& state() {
    static RegistryState s;
    return s;
}

constexpr std::array<std::string_view, 3> eplb_modes{"off", "auto", "on"};
constexpr std::array<std::string_view, 4> eplb_pools{"auto", "unified", "prefill", "decode"};

} // namespace

eplb::EplbMode parse_eplb_mode(std::string_view text) {
    const auto it = std::ranges::find(eplb_modes, text);
    if (it == eplb_modes.end()) throw std::invalid_argument("unknown EPLB mode: " + std::string(text));
    return static_cast<eplb::EplbMode>(it - eplb_modes.begin());
}

eplb::EplbPoolMode parse_eplb_pool(std::string_view text) {
    const auto it = std::ranges::find(eplb_pools, text);
    if (it == eplb_pools.end()) throw std::invalid_argument("unknown EPLB pool: " + std::string(text));
    return static_cast<eplb::EplbPoolMode>(it - eplb_pools.begin());
}

std::string_view eplb_mode_name(eplb::EplbMode mode) {
    return eplb_modes.at(static_cast<std::size_t>(mode));
}

std::string_view eplb_pool_name(eplb::EplbPoolMode pool) {
    return eplb_pools.at(static_cast<std::size_t>(pool));
}

KvQuantKind parse_kv_quant_kind(std::string_view s) {
    if (s == "bf16" || s == "BF16") return KvQuantKind::Bf16;
    if (s == "int8" || s == "int8_g64" || s == "INT8") return KvQuantKind::Int8G64;
    if (s == "fp8" || s == "fp8_g128" || s == "FP8") return KvQuantKind::Fp8G128;
    if (s == "nvfp4" || s == "NVFP4") return KvQuantKind::Nvfp4G16;
    if (s == "k8v4" || s == "K8V4") return KvQuantKind::K8V4;
    throw std::invalid_argument("unknown kv_quant: " + std::string(s));
}

SpeculativeKind parse_speculative_kind(std::string_view s) {
    if (s == "none") return SpeculativeKind::None;
    if (s == "mtp") return SpeculativeKind::Mtp;
    if (s == "dflash") return SpeculativeKind::DFlash;
    if (s == "dspark") return SpeculativeKind::DSpark;
    throw std::invalid_argument("unknown speculative mode: " + std::string(s));
}

std::string_view kv_quant_kind_name(KvQuantKind kind) noexcept {
    switch (kind) {
        case KvQuantKind::Bf16: return "bf16";
        case KvQuantKind::Int8G64: return "int8";
        case KvQuantKind::Fp8G128: return "fp8";
        case KvQuantKind::Nvfp4G16: return "nvfp4";
        case KvQuantKind::K8V4: return "k8v4";
    }
    return "int8";
}

std::string_view speculative_kind_name(SpeculativeKind kind) noexcept {
    switch (kind) {
        case SpeculativeKind::None: return "none";
        case SpeculativeKind::Mtp: return "mtp";
        case SpeculativeKind::DFlash: return "dflash";
        case SpeculativeKind::DSpark: return "dspark";
    }
    return "none";
}

NgramPlacement parse_ngram_placement(std::string_view text) {
    if (text == "auto") return NgramPlacement::Auto;
    if (text == "device") return NgramPlacement::Device;
    if (text == "host") return NgramPlacement::Host;
    if (text == "disk") return NgramPlacement::Disk;
    throw std::invalid_argument("unknown ngram_placement: " + std::string(text));
}

std::string_view ngram_placement_name(NgramPlacement placement) noexcept {
    switch (placement) {
    case NgramPlacement::Auto:
        return "auto";
    case NgramPlacement::Device:
        return "device";
    case NgramPlacement::Host:
        return "host";
    case NgramPlacement::Disk:
        return "disk";
    }
    return "unknown";
}

ProposalHeadMode parse_proposal_head_mode(std::string_view text) {
    if (text == "dedicated") return ProposalHeadMode::Dedicated;
    if (text == "main") return ProposalHeadMode::Main;
    throw std::invalid_argument("unknown proposal_head: " + std::string(text));
}

std::string_view proposal_head_mode_name(ProposalHeadMode mode) noexcept {
    switch (mode) {
    case ProposalHeadMode::Dedicated:
        return "dedicated";
    case ProposalHeadMode::Main:
        return "main";
    }
    return "unknown";
}

std::optional<std::size_t> ArtifactMatcher::match_priority(json::Val config) const {
    if (const auto type = config.find("model_type").try_string();
        type && std::ranges::find(model_types, *type) != model_types.end())
        return 0;
    if (const auto names = config.find("architectures"); names.is_array()) {
        std::size_t index = 0;
        for (const auto name : names.array()) {
            ++index;
            if (const auto value = name.try_string();
                value && std::ranges::find(architectures, *value) != architectures.end())
                return index;
        }
    }
    return std::nullopt;
}

const ModelFactory* ModelRegistry::find_artifact(json::Val text_config) const {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const ModelFactory* best = nullptr;
    std::optional<std::size_t> priority;
    bool ambiguous = false;
    for (const auto& [_, factory] : st.factories) {
        const auto match = factory->artifact_matcher().match_priority(text_config);
        if (!match) continue;
        if (!priority || *match < *priority) {
            best      = factory.get();
            priority  = match;
            ambiguous = false;
        } else if (*match == *priority) {
            ambiguous = true;
        }
    }
    if (ambiguous) throw std::invalid_argument("ambiguous artifact model architecture");
    return best;
}

ModelRegistry& ModelRegistry::instance() {
    static ModelRegistry reg;
    return reg;
}

void ModelRegistry::register_factory(std::unique_ptr<ModelFactory> factory) {
    if (!factory) { throw std::invalid_argument("ModelRegistry: null factory"); }
    const std::string key(factory->architecture());
    if (key.empty()) { throw std::invalid_argument("ModelRegistry: empty architecture"); }
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    st.factories[key] = std::move(factory);
}

const ModelFactory* ModelRegistry::find(std::string_view architecture) const noexcept {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    const auto it = st.factories.find(std::string(architecture));
    return (it == st.factories.end()) ? nullptr : it->second.get();
}

std::vector<std::string> ModelRegistry::registered_architectures() const {
    auto& st = state();
    std::lock_guard<std::mutex> lk(st.mu);
    std::vector<std::string> out;
    out.reserve(st.factories.size());
    for (const auto& [k, _] : st.factories) { out.push_back(k); }
    return out;
}

} // namespace ninfer::model
