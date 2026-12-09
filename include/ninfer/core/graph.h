#pragma once

#include <functional>
#include <memory>

namespace ninfer {

class ExecutionView;

// Platform-agnostic captured execution graph handle.
// Consumed by L2 model layers (src/models/) without including any target/CUDA runtime headers.
class ExecutionGraph {
public:
    ExecutionGraph();
    ~ExecutionGraph();

    ExecutionGraph(const ExecutionGraph&)            = delete;
    ExecutionGraph& operator=(const ExecutionGraph&) = delete;
    ExecutionGraph(ExecutionGraph&&) noexcept;
    ExecutionGraph& operator=(ExecutionGraph&&) noexcept;

    void capture(const ExecutionView& exec, const std::function<void()>& body);
    void launch(const ExecutionView& exec) const;

    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninfer
