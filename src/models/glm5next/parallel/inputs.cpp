#include "models/glm5next/parallel/codec.h"

#include "models/common/parallel_wire.h"

namespace ninfer::models::glm5next {

void ExecutionCodec::VisionBatchCodec::encode_batch(distributed::wire::Encoder& out,
                                                    const vision::EncoderBatch& batch) {
    out.u32(batch.features);
    encode_int32_vec<std::int32_t>(out, batch.positions);
    encode_int32_vec<std::int32_t>(out, batch.cu_seqlens);
}

void ExecutionCodec::VisionBatchCodec::decode_batch(distributed::wire::Decoder& in,
                                                    vision::EncoderBatch& batch) {
    batch.features   = in.u32();
    batch.positions  = decode_int32_vec<std::int32_t>(in);
    batch.cu_seqlens = decode_int32_vec<std::int32_t>(in);
}

std::vector<runtime::InputResource>
ExecutionCodec::prepare_inputs(const Work& work, const distributed::ExecutionTopology& topology) {
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    return forward ? vision_transport_.prepare(forward->visual, topology)
                   : std::vector<runtime::InputResource>{};
}

std::vector<runtime::InputRelease> ExecutionCodec::retire_inputs(const Work& work) {
    const auto* forward = std::get_if<ForwardWork>(&work.operation);
    return forward ? vision_transport_.retire(forward->visual)
                   : std::vector<runtime::InputRelease>{};
}

std::optional<std::uint64_t> ExecutionCodec::receive_input(distributed::wire::Kind kind,
                                                           std::span<const std::byte> bytes) {
    return vision_transport_.receive(kind, bytes);
}

} // namespace ninfer::models::glm5next
