#pragma once

#include "distributed/wire.h"
#include "models/common/parallel_wire.h"
#include "models/common/vision/input_transport.h"
#include "models/glm5next/work.h"

namespace ninfer::models::glm5next {

using VisionInputBindings = models::vision::InputBindings<vision::Work>;

using models::decode_result;
using models::encode_result;

void encode_work(distributed::wire::Encoder&, const Work&, std::uint32_t rank);
[[nodiscard]] Work decode_work(distributed::wire::Decoder&, const VisionInputBindings& = {});
void encode_commit(distributed::wire::Encoder&, const Commit&, std::uint32_t rank);
[[nodiscard]] Commit decode_commit(distributed::wire::Decoder&);

} // namespace ninfer::models::glm5next
