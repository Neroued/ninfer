#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <functional>
#include <span>
#include <vector>

namespace ninfer {

// A child node belongs to its enclosing definition. Keep that definition alive while
// updating the executable instantiated from it.
struct DecodeGraphChild {
    cudaGraphNode_t node = nullptr;
};

class DecodeGraphExecutable;

// Switchable inline section within a parent capture (only kernels and copies; memset nodes
// are rejected because disabling captured memset nodes faults on native Linux Blackwell drivers).
class DecodeGraphSection {
public:
    DecodeGraphSection()                                         = default;
    DecodeGraphSection(const DecodeGraphSection&)                = delete;
    DecodeGraphSection& operator=(const DecodeGraphSection&)     = delete;
    DecodeGraphSection(DecodeGraphSection&&) noexcept            = default;
    DecodeGraphSection& operator=(DecodeGraphSection&&) noexcept = default;

    void begin(cudaStream_t stream);
    void end(cudaStream_t stream);
    void capture(cudaStream_t stream, const std::function<void()>& body);
    void set_enabled(const DecodeGraphExecutable& executable, bool enabled);

    [[nodiscard]] bool enabled() const noexcept { return enabled_; }
    [[nodiscard]] std::size_t node_count() const noexcept {
        return nodes_.size() + cooperative_.size();
    }

private:
    struct CooperativeKernel {
        cudaGraphNode_t node = nullptr;
        cudaKernelNodeParams original{};
    };

    std::vector<cudaGraphNode_t> nodes_;
    std::vector<CooperativeKernel> cooperative_;
    bool enabled_ = true;
};

class DecodeGraphDefinition {
public:
    DecodeGraphDefinition() = default;
    ~DecodeGraphDefinition();

    DecodeGraphDefinition(const DecodeGraphDefinition&)            = delete;
    DecodeGraphDefinition& operator=(const DecodeGraphDefinition&) = delete;
    DecodeGraphDefinition(DecodeGraphDefinition&& other) noexcept;
    DecodeGraphDefinition& operator=(DecodeGraphDefinition&& other) noexcept;

    void capture(cudaStream_t stream, const std::function<void()>& body);
    [[nodiscard]] DecodeGraphChild append_to(cudaStream_t capturing_stream) const;
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphCapture;
    friend class DecodeGraphExecutable;
    friend class DecodeGraphKernelPatch;
    cudaGraph_t graph_ = nullptr;
};

// Owns the captured graph nodes that back parameter arrays used to hot-patch a slice.
class DecodeGraphKernelPatch {
public:
    void capture(cudaStream_t stream, const std::function<void()>& body);

    [[nodiscard]] std::span<const cudaKernelNodeParams> params() const noexcept { return params_; }
    [[nodiscard]] bool ready() const noexcept { return definition_.ready(); }
    void reset() noexcept;

private:
    DecodeGraphDefinition definition_;
    std::vector<cudaKernelNodeParams> params_;
};

// Linear chain of ordinary kernel nodes inside one parent capture, eligible for hot parameter update.
class DecodeGraphKernelSlice {
public:
    DecodeGraphKernelSlice()                                             = default;
    DecodeGraphKernelSlice(const DecodeGraphKernelSlice&)                = delete;
    DecodeGraphKernelSlice& operator=(const DecodeGraphKernelSlice&)     = delete;
    DecodeGraphKernelSlice(DecodeGraphKernelSlice&&) noexcept            = default;
    DecodeGraphKernelSlice& operator=(DecodeGraphKernelSlice&&) noexcept = default;

    void begin(cudaStream_t stream);
    void end(cudaStream_t stream);
    void capture(cudaStream_t stream, const std::function<void()>& body);

    [[nodiscard]] std::size_t size() const noexcept { return nodes_.size(); }
    [[nodiscard]] bool empty() const noexcept { return nodes_.empty(); }

private:
    friend class DecodeGraphExecutable;
    cudaGraph_t capture_ = nullptr;
    std::vector<cudaGraphNode_t> before_;
    std::vector<cudaGraphNode_t> nodes_;
};

// RAII stream capture guard. Unfinished captures are discarded on scope exit.
class DecodeGraphCapture {
public:
    explicit DecodeGraphCapture(cudaStream_t stream);
    ~DecodeGraphCapture();

    DecodeGraphCapture(const DecodeGraphCapture&)            = delete;
    DecodeGraphCapture& operator=(const DecodeGraphCapture&) = delete;

    [[nodiscard]] DecodeGraphDefinition finish();

private:
    cudaStream_t stream_ = nullptr;
};

class DecodeGraphExecutable {
public:
    DecodeGraphExecutable() = default;
    ~DecodeGraphExecutable();

    DecodeGraphExecutable(const DecodeGraphExecutable&)            = delete;
    DecodeGraphExecutable& operator=(const DecodeGraphExecutable&) = delete;
    DecodeGraphExecutable(DecodeGraphExecutable&& other) noexcept;
    DecodeGraphExecutable& operator=(DecodeGraphExecutable&& other) noexcept;

    void instantiate(const DecodeGraphDefinition& definition);
    void update(const DecodeGraphDefinition& definition);
    void update_child(DecodeGraphChild child, const DecodeGraphDefinition& definition);
    void update_slice(const DecodeGraphKernelSlice& slice, const DecodeGraphKernelPatch& patch);
    void upload(cudaStream_t stream);
    void launch(cudaStream_t stream);
    [[nodiscard]] bool ready() const noexcept;
    void reset() noexcept;

private:
    friend class DecodeGraphSection;
    cudaGraphExec_t exec_ = nullptr;
};

} // namespace ninfer
