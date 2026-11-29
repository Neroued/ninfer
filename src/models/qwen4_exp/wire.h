#pragma once

#include "distributed/wire.h"
#include "models/common/parallel_wire.h"
#include "models/common/vision/input_transport.h"
#include "models/qwen4_exp/work.h"

namespace ninfer::models::qwen4_exp {

using VisionInputBindings = models::vision::InputBindings<qwen::VisionWork>;

using models::decode_result;
using models::encode_result;

void encode_work(distributed::wire::Encoder&, const Work&, const VisionInputBindings&,
                 std::uint32_t rank, bool include_vision = true);
[[nodiscard]] Work decode_work(distributed::wire::Decoder&, const VisionInputBindings&);
void encode_commit(distributed::wire::Encoder&, const Commit&, std::uint32_t rank);
[[nodiscard]] Commit decode_commit(distributed::wire::Decoder&);

} // namespace ninfer::models::qwen4_exp
