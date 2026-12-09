#include "ninfer/core/graph.h"

#include "ninfer/core/decode_graph.h"
#include "ninfer/core/device.h"

#include <stdexcept>

namespace ninfer {

struct ExecutionGraph::Impl {
    DecodeGraphDefinition def;
    DecodeGraphExecutable exec;
};

ExecutionGraph::ExecutionGraph() : impl_(std::make_unique<Impl>()) {}
ExecutionGraph::~ExecutionGraph()                            = default;
ExecutionGraph::ExecutionGraph(ExecutionGraph&&) noexcept    = default;
ExecutionGraph& ExecutionGraph::operator=(ExecutionGraph&&) noexcept = default;

void ExecutionGraph::capture(const ExecutionView& exec, const std::function<void()>& body) {
    if (!exec.valid()) { throw std::invalid_argument("ExecutionGraph::capture: invalid ExecutionView"); }
    if (!impl_) { impl_ = std::make_unique<Impl>(); }
    impl_->def.capture(exec.stream(), body);
    impl_->exec.instantiate(impl_->def);
}

void ExecutionGraph::launch(const ExecutionView& exec) const {
    if (!exec.valid()) { throw std::invalid_argument("ExecutionGraph::launch: invalid ExecutionView"); }
    if (!impl_ || !impl_->exec.ready()) {
        throw std::logic_error("ExecutionGraph::launch called before capture()");
    }
    impl_->exec.launch(exec.stream());
}

bool ExecutionGraph::ready() const noexcept { return impl_ && impl_->exec.ready(); }

void ExecutionGraph::reset() noexcept {
    if (impl_) {
        impl_->exec.reset();
        impl_->def.reset();
    }
}

} // namespace ninfer
