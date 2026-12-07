#pragma once

#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

struct MuxPrefillRequest {
    std::vector<TokenId> tokens{};
    std::uint64_t namespace_id      = 0;
    std::uint32_t max_output_tokens = 1;
    std::string traceparent;
};

struct MuxPrefillManifest {
    std::uint64_t export_lease_id     = 0;
    std::uint64_t expires_in_ms       = 0;
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 0;
    std::vector<std::uint64_t> exported_node_ids{};
    std::optional<TokenId> first_token{};
    double prefill_ms = 0.0;
};

struct MuxDecodeRequest {
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 0;
    std::uint64_t export_lease_id     = 0;
    std::vector<TokenId> prompt_tokens{};
    std::uint32_t max_output_tokens = 128;
    std::string traceparent;
    bool is_unified_direct = false;
};

struct MuxTokenChunk {
    std::vector<TokenId> tokens{};
};

struct MuxStreamEnd {
    std::string finish_reason;
    std::uint32_t prompt_tokens     = 0;
    std::uint32_t completion_tokens = 0;
};

struct MuxErrorPayload {
    std::int32_t http_status = 500;
    std::string error_type;
    std::string message;
};

struct MuxDisconnectPeer {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;
};

struct MuxReleaseLease {
    std::uint64_t export_lease_id = 0;
};

[[nodiscard]] std::vector<std::byte> encode_mux_prefill_req(const MuxPrefillRequest& m);
[[nodiscard]] MuxPrefillRequest decode_mux_prefill_req(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_prefill_manifest(const MuxPrefillManifest& m);
[[nodiscard]] MuxPrefillManifest decode_mux_prefill_manifest(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_decode_req(const MuxDecodeRequest& m);
[[nodiscard]] MuxDecodeRequest decode_mux_decode_req(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_token_chunk(const MuxTokenChunk& m);
[[nodiscard]] MuxTokenChunk decode_mux_token_chunk(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_stream_end(const MuxStreamEnd& m);
[[nodiscard]] MuxStreamEnd decode_mux_stream_end(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_error(const MuxErrorPayload& m);
[[nodiscard]] MuxErrorPayload decode_mux_error(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_disconnect(const MuxDisconnectPeer& m);
[[nodiscard]] MuxDisconnectPeer decode_mux_disconnect(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_release_lease(const MuxReleaseLease& m);
[[nodiscard]] MuxReleaseLease decode_mux_release_lease(std::span<const std::byte> data);

} // namespace ninfer::serve
