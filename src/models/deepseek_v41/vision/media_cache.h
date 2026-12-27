#pragma once

#include "common/vision/output_pool.h"
#include "deepseek_v41/vision/preprocessor.h"
#include "ninfer/model/multimodal.h"
#include "ninfer/text/tokenizer.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>

namespace ninfer::models::deepseek_v41::vision {

// Shared by the preprocessor and the encoder. A returned item pins its patches
// independently of the request's registration and of LRU eviction.
class VisionItemStore {
public:
    VisionItemStore();
    [[nodiscard]] std::shared_ptr<const PreparedVisionItem> materialize(std::uint64_t handle) const;
    [[nodiscard]] std::size_t size() const;

    // Directly registers a pre-built item (for synthetic GPU tests without PNG encoding).
    [[nodiscard]] std::uint64_t insert_ready(std::shared_ptr<const PreparedVisionItem> item);
    void erase(std::uint64_t handle);

private:
    friend class VisionPreprocessor;
    struct State;
    std::shared_ptr<State> state_;
};

class VisionPreprocessor final : public model::MultimodalPreprocessor {
public:
    VisionPreprocessor(ProcessorConfig config, std::uint32_t block_tokens,
                       std::shared_ptr<const text::Tokenizer> tokenizer, VisionItemStore store,
                       std::size_t cache_bytes, std::uint32_t max_unit_tokens,
                       const models::vision::VisionOutputPool* pool = nullptr);

    [[nodiscard]] model::MultimodalExpandResult
    expand(const model::MultimodalExpandInput& input) override;
    [[nodiscard]] std::shared_ptr<void>
    register_remote(const model::VisionRegistration& registration) override;
    [[nodiscard]] bool is_slice_ready(const model::MultimodalSliceRef& slice, std::uint32_t offset,
                                      std::uint32_t count) const override;
    void materialize_slices(std::span<const model::MultimodalSliceRef> slices,
                            const std::function<bool()>& cancelled) override;
    void release_slices(std::span<const model::MultimodalSliceRef> slices) override;

private:
    struct Cache;
    std::shared_ptr<Cache> cache_;
    std::uint32_t block_tokens_;
    std::shared_ptr<const text::Tokenizer> tokenizer_;
    VisionItemStore store_;
    std::uint32_t max_unit_tokens_;
    const models::vision::VisionOutputPool* pool_;

    [[nodiscard]] std::shared_ptr<void> bind(std::span<const model::RemoteMediaDescriptor> items);
};

} // namespace ninfer::models::deepseek_v41::vision
