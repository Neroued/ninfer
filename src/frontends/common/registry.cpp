#include "ninfer/frontend/frontend.h"

#include <stdexcept>

namespace ninfer::frontend {

std::unique_ptr<FrontendFactory> generic_factory();
std::unique_ptr<FrontendFactory> qwen_factory();
std::unique_ptr<FrontendFactory> glm_factory();
std::unique_ptr<FrontendFactory> deepseek_factory();

FrontendRegistry& FrontendRegistry::instance() {
    static FrontendRegistry registry;
    return registry;
}

FrontendRegistry::FrontendRegistry() {
    register_factory(generic_factory());
    register_factory(qwen_factory());
    register_factory(glm_factory());
    register_factory(deepseek_factory());
}

void FrontendRegistry::register_factory(std::unique_ptr<FrontendFactory> factory) {
    const std::string family(factory->family_name());
    if (family.empty() || !factories_.emplace(family, std::move(factory)).second)
        throw std::invalid_argument("invalid or duplicate frontend family: " + family);
}

const FrontendFactory& FrontendRegistry::get(std::string_view family) const {
    const auto it = factories_.find(family);
    if (it == factories_.end())
        throw std::invalid_argument("unknown frontend family: " + std::string(family));
    return *it->second;
}

} // namespace ninfer::frontend
