#pragma once

#include "ninfer/context/store.h"
#include "ninfer/obs/types.h"
#include "ninfer/frontend/frontend.h"
#include "ninfer/hash.h"
#include "ninfer/media_placeholder.h"
#include "ninfer/protocol/types.h"
#include "ninfer/model/contract.h"
#include "ninfer/router/replica_router.h"
#include "ninfer/text/byte_span.h"
#include "ninfer/text/constraint.h"
#include "ninfer/core/small_vector.h"
#include "ninfer/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninfer::serve {

// Resolve the same sampling policy for direct execution, retries, and both PD stages.
[[nodiscard]] model::SamplingConfig resolve_sampling(const protocol::SamplingParams& params,
                                                     const SamplingPreset& defaults);

struct MuxSemanticBoundary {
    std::uint32_t token_offset = 0;
    bool is_system_or_tools_end = false;
};

struct MuxPrefillRequest {
    bool require_exact_swa = false;
    std::vector<TokenId> tokens{};
    std::uint64_t namespace_id      = 0;
    std::uint32_t max_output_tokens = 1;
    std::string traceparent;
    model::SamplingConfig sampling{};
    std::optional<text::OutputConstraint> constraint{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::string reasoning_close;
    std::string continuation;
    std::uint64_t lora_id            = 0;
    std::uint64_t decode_instance_id = 0;
    std::uint64_t decode_epoch       = 1;
    std::vector<protocol::MediaRef> media_refs{};
    std::string rendered_prompt;
    std::vector<text::ByteSpan> literal_spans{};
    std::vector<MediaPlaceholder> media_placeholders{};
    std::vector<std::uint64_t> semantic_byte_boundaries{};
    std::vector<std::string> semantic_boundary_roles{};
    std::optional<std::uint64_t> rewrite_recovery_boundary_index{};
    std::vector<MuxSemanticBoundary> semantic_boundaries{};
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::optional<std::uint32_t> target_replica_id{};
    std::vector<std::uint64_t> segment_boundaries{};
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_contract{};
    bool count_only = false;
    router::PrefillDispatch dispatch{};
    std::optional<std::uint32_t> thinking_budget{};
    std::vector<TokenId> reasoning_close_tokens{};
};

struct MuxPrefillManifest {
    std::uint64_t export_lease_id     = 0;
    std::uint64_t expires_in_ms       = 0;
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 0;
    std::vector<std::uint64_t> exported_node_ids{};
    std::optional<TokenId> first_token{};
    double prefill_ms                  = 0.0;
    bool hit_eos                       = false;
    std::uint32_t cached_prompt_tokens = 0;
    // Stage 5 generalized PD payload (opaque RLE PdContextManifest + VLM MRope + expanded tokens).
    std::vector<std::byte> context_manifest_blob{};
    model::MRopeDelta mrope{};
    std::vector<TokenId> expanded_prompt_tokens{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::vector<MuxSemanticBoundary> semantic_boundaries{};
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::optional<model::TokenLogprob> first_token_logprob{};
    bool has_draft_context             = false;
    std::uint32_t src_replica_id       = 0;
    // Worker-local ordering against ReplicaTelemetry::acked_export_seq.
    std::uint64_t export_seq           = 0;
    // Authoritative expanded prompt token count (populated even on immediate hit_eos).
    std::uint32_t expanded_prompt_token_count = 0;
    std::optional<obs::MuxRequestExecStats> exec_stats{};
};

struct MuxDecodeRequest {
    bool require_exact_swa            = false;
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 0;
    std::uint64_t export_lease_id     = 0;
    std::uint64_t namespace_id        = 0;
    std::vector<TokenId> prompt_tokens{};
    std::uint32_t max_output_tokens = 128;
    std::string traceparent;
    bool is_unified_direct = false;
    model::SamplingConfig sampling{};
    std::optional<text::OutputConstraint> constraint{};
    std::vector<context::MultimodalTag> mm_tags{};
    std::string reasoning_close;
    std::string continuation;
    std::vector<std::uint64_t> exported_node_ids{};
    std::uint64_t lora_id = 0;
    std::optional<TokenId> first_token{};
    std::vector<protocol::MediaRef> media_refs{};
    std::string rendered_prompt;
    std::vector<text::ByteSpan> literal_spans{};
    std::vector<MediaPlaceholder> media_placeholders{};
    std::vector<std::uint64_t> semantic_byte_boundaries{};
    std::vector<std::string> semantic_boundary_roles{};
    std::optional<std::uint64_t> rewrite_recovery_boundary_index{};
    std::vector<MuxSemanticBoundary> semantic_boundaries{};
    std::optional<std::uint32_t> rewrite_recovery_frontier{};
    std::vector<std::byte> context_manifest_blob{};
    std::vector<std::byte> prefill_layout_blob{};
    std::vector<std::byte> prefill_transport_caps_blob{};
    model::MRopeDelta mrope{};
    std::optional<model::TokenLogprob> first_token_logprob{};
    bool has_draft_context = false;
    std::optional<std::uint32_t> target_replica_id{};
    std::vector<std::uint64_t> segment_boundaries{};
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_contract{};
    bool count_only = false;
    std::uint64_t lease_expires_in_ms = 0;
    std::optional<std::uint32_t> thinking_budget{};
    std::vector<TokenId> reasoning_close_tokens{};
};

struct MuxTokenChunk {
    SmallVector<TokenId, 16> tokens{};
    std::vector<model::TokenLogprob> token_logprobs{};
};

struct MuxStreamEnd {
    std::string finish_reason;
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t completion_tokens    = 0;
    std::uint32_t cached_prompt_tokens = 0;
    std::optional<obs::MuxRequestExecStats> exec_stats{};
};

struct MuxErrorPayload {
    std::int32_t http_status = 500;
    std::string error_type;
    std::string message;
    std::string error_code{};
    std::string param{};
};

struct MuxAdmittedPayload {
    std::uint32_t prompt_tokens        = 0;
    std::uint32_t cached_prompt_tokens = 0;
};

struct MuxDisconnectPeer {
    std::uint64_t instance_id       = 0;
    std::uint64_t incarnation_epoch = 0;
    std::vector<std::uint64_t> active_lease_ids{};
    // Only this exporter incarnation can interpret the lease IDs above.
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch = 0;
};

struct MuxBindLeasePeer {
    std::uint64_t export_lease_id     = 0;
    std::uint64_t decode_instance_id  = 0;
    std::uint64_t decode_epoch        = 1;
};

struct MuxPdRankHandshakeEntry {
    std::uint32_t dst_rank            = 0;
    std::uint32_t src_rank            = 0;
    context::StorageTier tier         = context::StorageTier::Device;
    std::vector<std::byte> blob{};
};

struct MuxPdConnectReq {
    std::uint64_t connect_req_id      = 0;
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 1;
    std::uint64_t decode_instance_id  = 0;
    std::uint64_t decode_epoch        = 1;
    std::vector<MuxPdRankHandshakeEntry> entries{};
};

struct MuxPdConnectResp {
    std::uint64_t connect_req_id      = 0;
    std::uint64_t prefill_instance_id = 0;
    std::uint64_t prefill_epoch       = 1;
    std::uint64_t decode_instance_id  = 0;
    std::uint64_t decode_epoch        = 1;
    bool ok                           = true;
    std::string error;
    std::vector<MuxPdRankHandshakeEntry> entries{};
};

struct MuxReleaseLease {
    std::uint64_t export_lease_id = 0;
};

struct MuxHello {
    std::string instance_id;
    std::uint64_t numeric_instance_id = 0;
    std::uint64_t incarnation_epoch   = 1;
    ServingRole role                  = ServingRole::Unified;
    std::string frontend_family;
    std::string model_id;
    Hash128 kv_abi_fingerprint{};
    Locality locality{};
    std::uint32_t coupled_ep_domain_id = 0;
    std::uint32_t block_tokens         = 16;
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::vector<TokenId> eos_token_ids{};
    std::uint32_t max_context_tokens = 0;
    Hash128 draft_abi_hash{};
    std::vector<std::byte> pd_layout_blob{};
    std::vector<std::byte> pd_transport_caps_blob{};
    std::uint32_t replica_count      = 1;
    ModelSamplingDefaults sampling_defaults{};
    std::uint32_t vocab_size = 0;
    std::string default_chat_template_kwargs_json{};
    protocol::ToolStrictLevel tool_strict_level = protocol::ToolStrictLevel::Auto;
    Hash128 logical_abi_fingerprint{};
    std::uint64_t kv_bytes_per_block = 0;
    std::uint64_t state_bytes        = 0;
    bool supports_exact_swa                = true;
    model::PdHandoffMode pd_handoff_mode   = model::PdHandoffMode::FullState;
    std::uint32_t extra_decode_tail_tokens = 0;
    obs::WorkerStaticInfo static_info{};
};

// The optional trailing prefill_ms_per_token follows all dispatch acknowledgements.
// Workers without a measurement yield zero.
struct MuxTelemetryDelta {
    router::ReplicaTelemetry telemetry{};
    // Consumed on publication, never stored in cluster snapshots.
    std::vector<router::PrefillDispatch> acked_prefill_dispatches{};
    obs::WorkerTelemetryRollup rollup{};
};

enum class MuxObsQueryKind : std::uint8_t {
    Info,
    Snapshot,
    SnapshotCompact,
    Requests,
    EventsRecent,
};

struct MuxObsQueryReq {
    std::uint64_t query_id = 0;
    MuxObsQueryKind kind   = MuxObsQueryKind::Info;
    std::string query_string{};
};

struct MuxObsQueryResp {
    std::uint64_t query_id   = 0;
    std::int32_t http_status = 200;
    std::string body{};
};

struct MuxSetStepTiming {
    std::uint64_t query_id = 0;
    bool enabled           = false;
};

struct MuxPrefixDeltaBatch {
    std::vector<context::PrefixDelta> deltas{};
    bool overflowed = false;
};

struct MuxDrainNotice {
    bool draining = true;
    std::string reason;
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

[[nodiscard]] std::vector<std::byte> encode_mux_admitted(const MuxAdmittedPayload& m);
[[nodiscard]] MuxAdmittedPayload decode_mux_admitted(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_error(const MuxErrorPayload& m);
[[nodiscard]] MuxErrorPayload decode_mux_error(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_disconnect(const MuxDisconnectPeer& m);
[[nodiscard]] MuxDisconnectPeer decode_mux_disconnect(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_release_lease(const MuxReleaseLease& m);
[[nodiscard]] MuxReleaseLease decode_mux_release_lease(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_hello(const MuxHello& m);
[[nodiscard]] MuxHello decode_mux_hello(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_telemetry(const MuxTelemetryDelta& m);
[[nodiscard]] MuxTelemetryDelta decode_mux_telemetry(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_prefix_deltas(const MuxPrefixDeltaBatch& m);
[[nodiscard]] MuxPrefixDeltaBatch decode_mux_prefix_deltas(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_drain_notice(const MuxDrainNotice& m);
[[nodiscard]] MuxDrainNotice decode_mux_drain_notice(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_bind_lease_peer(const MuxBindLeasePeer& m);
[[nodiscard]] MuxBindLeasePeer decode_mux_bind_lease_peer(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_pd_connect_req(const MuxPdConnectReq& m);
[[nodiscard]] MuxPdConnectReq decode_mux_pd_connect_req(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_pd_connect_resp(const MuxPdConnectResp& m);
[[nodiscard]] MuxPdConnectResp decode_mux_pd_connect_resp(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_obs_query_req(const MuxObsQueryReq& m);
[[nodiscard]] MuxObsQueryReq decode_mux_obs_query_req(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_obs_query_resp(const MuxObsQueryResp& m);
[[nodiscard]] MuxObsQueryResp decode_mux_obs_query_resp(std::span<const std::byte> data);

[[nodiscard]] std::vector<std::byte> encode_mux_set_step_timing(const MuxSetStepTiming& m);
[[nodiscard]] MuxSetStepTiming decode_mux_set_step_timing(std::span<const std::byte> data);

} // namespace ninfer::serve
