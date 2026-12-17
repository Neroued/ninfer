#pragma once

#include "ninfer/model/multimodal.h"

namespace ninfer::engine {

struct VisionRange {
    std::uint32_t begin, current_end, horizon_end;
};

// One outstanding window per request. Registrations survive release and end at drop.
class VisionTransfer {
public:
    using Ready                                          = std::function<void(std::string error)>;
    virtual ~VisionTransfer()                            = default;
    virtual void prepare(std::uint32_t replica, model::RequestId id,
                         std::shared_ptr<const model::VisionRegistration> registration,
                         VisionRange range, Ready ready) = 0;
    virtual void release_decoded(std::uint32_t replica, model::RequestId id) = 0;
    virtual void drop(std::uint32_t replica, model::RequestId id)            = 0;
};

} // namespace ninfer::engine
