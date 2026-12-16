#include "ninfer/serve/mux_wire.h"
#include "ninfer/protocol/codec.h"

#include <cstring>
#include <stdexcept>

namespace ninfer::serve {
namespace {

class BinWriter {
public:
    void u8(std::uint8_t v) { buf_.push_back(static_cast<std::byte>(v)); }
    void u32(std::uint32_t v) {
        const std::size_t off = buf_.size();
        buf_.resize(off + 4);
        buf_[off + 0] = static_cast<std::byte>(v & 0xFFU);
        buf_[off + 1] = static_cast<std::byte>((v >> 8) & 0xFFU);
        buf_[off + 2] = static_cast<std::byte>((v >> 16) & 0xFFU);
        buf_[off + 3] = static_cast<std::byte>((v >> 24) & 0xFFU);
    }
    void i32(std::int32_t v) { u32(static_cast<std::uint32_t>(v)); }
    void u64(std::uint64_t v) {
        u32(static_cast<std::uint32_t>(v & 0xFFFFFFFFULL));
        u32(static_cast<std::uint32_t>(v >> 32));
    }
    void f32(float v) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u32(bits);
    }
    void f64(double v) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
    }
    void h128(Hash128 h) {
        u64(h.lo);
        u64(h.hi);
    }
    void blob(std::span<const std::byte> b) {
        u32(static_cast<std::uint32_t>(b.size()));
        buf_.insert(buf_.end(), b.begin(), b.end());
    }
    void mrope(const model::MRopeDelta& mr) {
        u8(mr.enabled ? 1U : 0U);
        i32(mr.t_delta);
        i32(mr.h_delta);
        i32(mr.w_delta);
    }
    void logprob(const model::TokenLogprob& lp) {
        i32(lp.token_id);
        f32(lp.logprob);
        u32(static_cast<std::uint32_t>(lp.top_logprobs.size()));
        for (const auto& [tid, v] : lp.top_logprobs) {
            i32(tid);
            f32(v);
        }
    }
    void opt_logprob(const std::optional<model::TokenLogprob>& lp) {
        u8(lp.has_value() ? 1U : 0U);
        if (!lp.has_value()) { return; }
        logprob(*lp);
    }
    void logprob_vec(std::span<const model::TokenLogprob> lps) {
        u32(static_cast<std::uint32_t>(lps.size()));
        for (const auto& lp : lps) { logprob(lp); }
    }
    void str(std::string_view s) {
        u32(static_cast<std::uint32_t>(s.size()));
        if (!s.empty()) {
            const auto* bytes = reinterpret_cast<const std::byte*>(s.data());
            buf_.insert(buf_.end(), bytes, bytes + s.size());
        }
    }
    void tokens(std::span<const TokenId> toks) {
        u32(static_cast<std::uint32_t>(toks.size()));
        for (TokenId t : toks) i32(t);
    }
    void u64_vec(std::span<const std::uint64_t> vals) {
        u32(static_cast<std::uint32_t>(vals.size()));
        for (std::uint64_t v : vals) u64(v);
    }
    void mm_tags(std::span<const context::MultimodalTag> tags) {
        u32(static_cast<std::uint32_t>(tags.size()));
        for (const auto& t : tags) {
            u32(t.block_index);
            h128(t.mm_hash);
        }
    }
    void sampling(const model::SamplingConfig& s) {
        f32(s.temperature);
        i32(s.top_k);
        f32(s.top_p);
        f32(s.min_p);
        f32(s.presence_penalty);
        f32(s.frequency_penalty);
        f32(s.repetition_penalty);
        u64(s.seed);
        u32(s.sampling_position);
        tokens(s.stop_token_ids);
        u8(s.ignore_eos ? 1U : 0U);
        u32(s.min_tokens);
        u8(s.return_logprobs ? 1U : 0U);
        u32(s.top_logprobs);
    }
    void constraint(const std::optional<OutputConstraint>& c) {
        u8(c.has_value() ? 1U : 0U);
        if (!c.has_value()) return;
        u8(static_cast<std::uint8_t>(c->kind));
        str(c->source);
        u32(static_cast<std::uint32_t>(c->choices.size()));
        for (const auto& ch : c->choices) str(ch);
    }
    void literal_spans(std::span<const text::ByteSpan> spans) {
        u32(static_cast<std::uint32_t>(spans.size()));
        for (const auto& sp : spans) {
            u64(static_cast<std::uint64_t>(sp.begin));
            u64(static_cast<std::uint64_t>(sp.end));
        }
    }
    void media_placeholders(std::span<const MuxMediaPlaceholder> phs) {
        u32(static_cast<std::uint32_t>(phs.size()));
        for (const auto& ph : phs) {
            u64(ph.byte_begin);
            u64(ph.byte_end);
            u64(ph.media_index);
            u8(ph.is_video ? 1U : 0U);
        }
    }
    void media_refs(std::span<const protocol::MediaRef> v) {
        u32(static_cast<std::uint32_t>(v.size()));
        for (const auto& m : v) {
            str(m.kind);
            str(m.uri);
        }
    }
    void tool_contract(const std::shared_ptr<const frontend::ToolCallOutputContract>& tc) {
        u8(tc != nullptr ? 1U : 0U);
        if (tc == nullptr) return;
        u8(tc->required ? 1U : 0U);
        u8(tc->parallel ? 1U : 0U);
        u8(tc->constrained ? 1U : 0U);
        u32(static_cast<std::uint32_t>(tc->tools.size()));
        for (const auto& t : tc->tools) {
            u64(static_cast<std::uint64_t>(t.declaration_index));
            str(t.name);
            str(t.description);
            str(t.schema_json);
            u8(t.strict ? 1U : 0U);
            u32(static_cast<std::uint32_t>(t.parameters.size()));
            for (const auto& p : t.parameters) {
                str(p.name);
                u8(static_cast<std::uint8_t>(p.encoding));
                u8(static_cast<std::uint8_t>(p.policy));
                u8(p.types.bits);
            }
        }
    }
    std::vector<std::byte> take() { return std::move(buf_); }

private:
    std::vector<std::byte> buf_;
};

class BinReader {
public:
    explicit BinReader(std::span<const std::byte> data) : data_(data) {}

    std::uint8_t u8() {
        require(1);
        return static_cast<std::uint8_t>(data_[pos_++]);
    }
    std::uint32_t u32() {
        require(4);
        const std::uint32_t v = static_cast<std::uint32_t>(data_[pos_]) |
                                (static_cast<std::uint32_t>(data_[pos_ + 1]) << 8) |
                                (static_cast<std::uint32_t>(data_[pos_ + 2]) << 16) |
                                (static_cast<std::uint32_t>(data_[pos_ + 3]) << 24);
        pos_ += 4;
        return v;
    }
    std::int32_t i32() { return static_cast<std::int32_t>(u32()); }
    std::uint64_t u64() {
        const std::uint64_t lo = u32();
        const std::uint64_t hi = u32();
        return lo | (hi << 32);
    }
    float f32() {
        const std::uint32_t bits = u32();
        float v                  = 0.0f;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    double f64() {
        const std::uint64_t bits = u64();
        double v                 = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
    }
    Hash128 h128() {
        const std::uint64_t lo = u64();
        const std::uint64_t hi = u64();
        return Hash128{lo, hi};
    }
    std::vector<std::byte> blob() {
        const std::uint32_t n = u32();
        require(n);
        std::vector<std::byte> out(data_.begin() + static_cast<std::ptrdiff_t>(pos_),
                                   data_.begin() + static_cast<std::ptrdiff_t>(pos_ + n));
        pos_ += n;
        return out;
    }
    model::MRopeDelta mrope() {
        model::MRopeDelta mr{};
        mr.enabled = (u8() != 0);
        mr.t_delta = i32();
        mr.h_delta = i32();
        mr.w_delta = i32();
        return mr;
    }
    model::TokenLogprob logprob() {
        model::TokenLogprob lp{};
        lp.token_id = i32();
        lp.logprob  = f32();
        const std::uint32_t n = u32();
        require_array(n, 8);
        lp.top_logprobs.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const TokenId tid = i32();
            const float val   = f32();
            lp.top_logprobs.emplace_back(tid, val);
        }
        return lp;
    }
    std::optional<model::TokenLogprob> opt_logprob() {
        if (u8() == 0) { return std::nullopt; }
        return logprob();
    }
    std::vector<model::TokenLogprob> logprob_vec() {
        const std::uint32_t n = u32();
        require_array(n, 12);
        std::vector<model::TokenLogprob> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) { out.push_back(logprob()); }
        return out;
    }
    std::string str() {
        const std::uint32_t n = u32();
        require(n);
        std::string out(n, '\0');
        if (n > 0) std::memcpy(out.data(), data_.data() + pos_, n);
        pos_ += n;
        return out;
    }
    std::vector<TokenId> tokens() {
        const std::uint32_t n = u32();
        require_array(n, 4);
        std::vector<TokenId> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) out.push_back(i32());
        return out;
    }
    std::vector<std::uint64_t> u64_vec() {
        const std::uint32_t n = u32();
        require_array(n, 8);
        std::vector<std::uint64_t> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) out.push_back(u64());
        return out;
    }
    [[nodiscard]] bool has_more() const noexcept { return pos_ < data_.size(); }
    std::vector<text::ByteSpan> literal_spans() {
        const std::uint32_t n = u32();
        require_array(n, 16);
        std::vector<text::ByteSpan> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::size_t b = static_cast<std::size_t>(u64());
            const std::size_t e = static_cast<std::size_t>(u64());
            out.push_back(text::ByteSpan{b, e});
        }
        return out;
    }
    std::vector<MuxMediaPlaceholder> media_placeholders() {
        const std::uint32_t n = u32();
        require_array(n, 25);
        std::vector<MuxMediaPlaceholder> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            MuxMediaPlaceholder ph;
            ph.byte_begin  = u64();
            ph.byte_end    = u64();
            ph.media_index = u64();
            ph.is_video    = (u8() != 0);
            out.push_back(ph);
        }
        return out;
    }
    std::vector<protocol::MediaRef> media_refs() {
        const std::uint32_t n = u32();
        require_array(n, 8);
        std::vector<protocol::MediaRef> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            protocol::MediaRef m;
            m.kind = str();
            m.uri  = str();
            out.push_back(std::move(m));
        }
        return out;
    }
    frontend::QwenChatProtocol chat_protocol() {
        const auto raw = u8();
        if (raw > static_cast<std::uint8_t>(frontend::QwenChatProtocol::Qwen4)) {
            throw std::invalid_argument("mux_wire: invalid chat_protocol");
        }
        return static_cast<frontend::QwenChatProtocol>(raw);
    }
    std::shared_ptr<const frontend::ToolCallOutputContract> tool_contract() {
        if (u8() == 0U) return nullptr;
        auto tc         = std::make_shared<frontend::ToolCallOutputContract>();
        tc->required    = (u8() != 0U);
        tc->parallel    = (u8() != 0U);
        tc->constrained = (u8() != 0U);
        const std::uint32_t nt = u32();
        require_array(nt, 25);
        tc->tools.reserve(nt);
        for (std::uint32_t i = 0; i < nt; ++i) {
            frontend::ToolCallOutputContract::Tool t;
            t.declaration_index = static_cast<std::size_t>(u64());
            t.name              = str();
            t.description       = str();
            t.schema_json       = str();
            t.strict            = (u8() != 0U);
            const std::uint32_t np = u32();
            require_array(np, 7);
            t.parameters.reserve(np);
            for (std::uint32_t j = 0; j < np; ++j) {
                frontend::ToolCallOutputContract::Parameter p;
                p.name          = str();
                const auto enc  = u8();
                const auto pol  = u8();
                if (enc > static_cast<std::uint8_t>(
                              frontend::ToolCallOutputContract::Encoding::JsonValue) ||
                    pol > static_cast<std::uint8_t>(
                              frontend::ToolCallOutputContract::NormalizationPolicy::DeclaredTypes)) {
                    throw std::invalid_argument("mux_wire: invalid tool parameter policy");
                }
                p.encoding   = static_cast<frontend::ToolCallOutputContract::Encoding>(enc);
                p.policy     = static_cast<frontend::ToolCallOutputContract::NormalizationPolicy>(pol);
                p.types.bits = u8();
                t.parameters.push_back(std::move(p));
            }
            tc->tools.push_back(std::move(t));
        }
        return tc;
    }
    std::vector<context::MultimodalTag> mm_tags() {
        const std::uint32_t n = u32();
        require_array(n, 20);
        std::vector<context::MultimodalTag> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t bi = u32();
            const Hash128 mh       = h128();
            out.push_back(context::MultimodalTag{bi, mh});
        }
        return out;
    }
    model::SamplingConfig sampling() {
        model::SamplingConfig s;
        s.temperature        = f32();
        s.top_k              = i32();
        s.top_p              = f32();
        s.min_p              = f32();
        s.presence_penalty   = f32();
        s.frequency_penalty  = f32();
        s.repetition_penalty = f32();
        s.seed = u64();
        s.sampling_position = u32();
        s.stop_token_ids    = tokens();
        s.ignore_eos        = u8() != 0;
        s.min_tokens        = u32();
        s.return_logprobs   = u8() != 0;
        s.top_logprobs      = u32();
        return s;
    }
    std::optional<OutputConstraint> constraint() {
        if (u8() == 0) return std::nullopt;
        OutputConstraint c;
        c.kind   = static_cast<OutputConstraintKind>(u8());
        c.source = str();
        const std::uint32_t nc = u32();
        require_array(nc, 4);
        c.choices.reserve(nc);
        for (std::uint32_t i = 0; i < nc; ++i) c.choices.push_back(str());
        return c;
    }

    void require_array(std::size_t count, std::size_t elem_bytes) const {
        const std::size_t rem = data_.size() - pos_;
        if (elem_bytes == 0 || count > rem / elem_bytes) {
            throw std::runtime_error("truncated or oversized mux wire array");
        }
    }

private:
    void require(std::size_t n) const {
        if (n > data_.size() - pos_) {
            throw std::runtime_error("truncated mux wire payload");
        }
    }
    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

template <class Message>
void write_boundaries(BinWriter& w, const Message& m) {
    w.u32(static_cast<std::uint32_t>(m.semantic_boundaries.size()));
    for (const auto& sb : m.semantic_boundaries) {
        w.u32(sb.token_offset);
        w.u8(sb.is_system_or_tools_end ? 1U : 0U);
    }
    w.u8(m.rewrite_recovery_frontier.has_value() ? 1U : 0U);
    if (m.rewrite_recovery_frontier.has_value()) w.u32(*m.rewrite_recovery_frontier);
}

template <class Message>
void read_boundaries(BinReader& r, Message& m) {
    const std::uint32_t n = r.u32();
    r.require_array(n, 5);
    m.semantic_boundaries.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        m.semantic_boundaries.push_back({r.u32(), r.u8() != 0});
    }
    if (r.u8() != 0) m.rewrite_recovery_frontier = r.u32();
}

template <class Request>
void write_media_boundaries(BinWriter& w, const Request& m) {
    const auto n = m.semantic_byte_boundaries.size();
    if (n != m.semantic_boundary_roles.size() ||
        (m.rewrite_recovery_boundary_index && *m.rewrite_recovery_boundary_index >= n)) {
        throw std::invalid_argument("mux_wire: inconsistent media boundaries");
    }
    w.u64_vec(m.semantic_byte_boundaries);
    for (const auto& role : m.semantic_boundary_roles) w.str(role);
    w.u8(m.rewrite_recovery_boundary_index.has_value() ? 1U : 0U);
    if (m.rewrite_recovery_boundary_index) w.u64(*m.rewrite_recovery_boundary_index);
}

template <class Request>
void read_media_boundaries(BinReader& r, Request& m) {
    m.semantic_byte_boundaries = r.u64_vec();
    const auto n               = m.semantic_byte_boundaries.size();
    r.require_array(n, 4);
    m.semantic_boundary_roles.reserve(n);
    for (std::size_t i = 0; i < n; ++i) m.semantic_boundary_roles.push_back(r.str());
    if (r.u8() != 0) {
        const auto index = r.u64();
        if (index >= n) throw std::invalid_argument("mux_wire: invalid rewrite boundary index");
        m.rewrite_recovery_boundary_index = index;
    }
}

} // namespace

std::vector<std::byte> encode_mux_prefill_req(const MuxPrefillRequest& m) {
    BinWriter w;
    w.tokens(m.tokens);
    w.u64(m.namespace_id);
    w.u32(m.max_output_tokens);
    w.str(m.traceparent);
    w.sampling(m.sampling);
    w.constraint(m.constraint);
    w.mm_tags(m.mm_tags);
    w.str(m.reasoning_close);
    w.str(m.continuation);
    w.u64(m.lora_id);
    w.u64(m.decode_instance_id);
    w.u64(m.decode_epoch);
    w.media_refs(m.media_refs);
    w.str(m.rendered_prompt);
    w.literal_spans(m.literal_spans);
    w.media_placeholders(m.media_placeholders);
    write_media_boundaries(w, m);
    write_boundaries(w, m);
    w.u8(m.target_replica_id.has_value() ? 1U : 0U);
    if (m.target_replica_id.has_value()) w.u32(*m.target_replica_id);
    w.u64_vec(m.segment_boundaries);
    w.u8(static_cast<std::uint8_t>(m.chat_protocol));
    w.tool_contract(m.tool_contract);
    w.u8(m.count_only ? 1U : 0U);
    w.u64(m.dispatch.source);
    w.u64(m.dispatch.seq);
    w.u8(m.thinking_budget.has_value() ? 1U : 0U);
    if (m.thinking_budget) w.u32(*m.thinking_budget);
    w.tokens(m.reasoning_close_tokens);
    return w.take();
}

MuxPrefillRequest decode_mux_prefill_req(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPrefillRequest m;
    m.tokens             = r.tokens();
    m.namespace_id       = r.u64();
    m.max_output_tokens  = r.u32();
    m.traceparent        = r.str();
    m.sampling           = r.sampling();
    m.constraint         = r.constraint();
    m.mm_tags            = r.mm_tags();
    m.reasoning_close    = r.str();
    m.continuation       = r.str();
    m.lora_id            = r.u64();
    m.decode_instance_id = r.u64();
    m.decode_epoch       = r.u64();
    m.media_refs          = r.media_refs();
    m.rendered_prompt     = r.str();
    m.literal_spans       = r.literal_spans();
    m.media_placeholders  = r.media_placeholders();
    read_media_boundaries(r, m);
    read_boundaries(r, m);
    if (r.u8() != 0) m.target_replica_id = r.u32();
    m.segment_boundaries = r.u64_vec();
    m.chat_protocol      = r.chat_protocol();
    m.tool_contract      = r.tool_contract();
    m.count_only         = r.u8() != 0;
    if (r.has_more()) m.dispatch = {r.u64(), r.u64()};
    if (r.has_more()) {
        if (r.u8()) m.thinking_budget = r.u32();
        m.reasoning_close_tokens = r.tokens();
    }
    return m;
}

std::vector<std::byte> encode_mux_prefill_manifest(const MuxPrefillManifest& m) {
    BinWriter w;
    w.u64(m.export_lease_id);
    w.u64(m.expires_in_ms);
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u64_vec(m.exported_node_ids);
    w.u8(m.first_token.has_value() ? 1U : 0U);
    if (m.first_token.has_value()) w.i32(*m.first_token);
    w.f64(m.prefill_ms);
    w.u8(m.hit_eos ? 1U : 0U);
    w.u32(m.cached_prompt_tokens);
    w.blob(m.context_manifest_blob);
    w.mrope(m.mrope);
    w.tokens(m.expanded_prompt_tokens);
    w.mm_tags(m.mm_tags);
    write_boundaries(w, m);
    w.opt_logprob(m.first_token_logprob);
    w.u8(m.has_draft_context ? 1U : 0U);
    w.u32(m.src_replica_id);
    w.u64(m.export_seq);
    w.u32(m.expanded_prompt_token_count);
    return w.take();
}

MuxPrefillManifest decode_mux_prefill_manifest(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPrefillManifest m;
    m.export_lease_id     = r.u64();
    m.expires_in_ms       = r.u64();
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    m.exported_node_ids   = r.u64_vec();
    if (r.u8() != 0) m.first_token = r.i32();
    m.prefill_ms = r.f64();
    m.hit_eos    = r.u8() != 0;
    m.cached_prompt_tokens   = r.u32();
    m.context_manifest_blob  = r.blob();
    m.mrope                  = r.mrope();
    m.expanded_prompt_tokens = r.tokens();
    m.mm_tags                = r.mm_tags();
    read_boundaries(r, m);
    m.first_token_logprob = r.opt_logprob();
    m.has_draft_context   = r.u8() != 0;
    m.src_replica_id      = r.u32();
    if (r.has_more()) m.export_seq = r.u64();
    if (r.has_more()) m.expanded_prompt_token_count = r.u32();
    return m;
}

std::vector<std::byte> encode_mux_decode_req(const MuxDecodeRequest& m) {
    BinWriter w;
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u64(m.export_lease_id);
    w.u64(m.namespace_id);
    w.tokens(m.prompt_tokens);
    w.u32(m.max_output_tokens);
    w.str(m.traceparent);
    w.u8(m.is_unified_direct ? 1U : 0U);
    w.sampling(m.sampling);
    w.constraint(m.constraint);
    w.mm_tags(m.mm_tags);
    w.str(m.reasoning_close);
    w.str(m.continuation);
    w.u64_vec(m.exported_node_ids);
    w.u64(m.lora_id);
    w.u8(m.first_token.has_value() ? 1U : 0U);
    if (m.first_token.has_value()) w.i32(*m.first_token);
    w.media_refs(m.media_refs);
    w.str(m.rendered_prompt);
    w.literal_spans(m.literal_spans);
    w.media_placeholders(m.media_placeholders);
    write_media_boundaries(w, m);
    write_boundaries(w, m);
    w.blob(m.context_manifest_blob);
    w.blob(m.prefill_layout_blob);
    w.blob(m.prefill_transport_caps_blob);
    w.mrope(m.mrope);
    w.opt_logprob(m.first_token_logprob);
    w.u8(m.has_draft_context ? 1U : 0U);
    w.u8(m.target_replica_id.has_value() ? 1U : 0U);
    if (m.target_replica_id.has_value()) w.u32(*m.target_replica_id);
    w.u64_vec(m.segment_boundaries);
    w.u8(static_cast<std::uint8_t>(m.chat_protocol));
    w.tool_contract(m.tool_contract);
    w.u8(m.count_only ? 1U : 0U);
    w.u64(m.lease_expires_in_ms);
    w.u8(m.thinking_budget.has_value() ? 1U : 0U);
    if (m.thinking_budget) w.u32(*m.thinking_budget);
    w.tokens(m.reasoning_close_tokens);
    return w.take();
}

MuxDecodeRequest decode_mux_decode_req(std::span<const std::byte> data) {
    BinReader r(data);
    MuxDecodeRequest m;
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    m.export_lease_id     = r.u64();
    m.namespace_id        = r.u64();
    m.prompt_tokens       = r.tokens();
    m.max_output_tokens   = r.u32();
    m.traceparent         = r.str();
    m.is_unified_direct   = r.u8() != 0;
    m.sampling            = r.sampling();
    m.constraint          = r.constraint();
    m.mm_tags             = r.mm_tags();
    m.reasoning_close     = r.str();
    m.continuation        = r.str();
    m.exported_node_ids   = r.u64_vec();
    m.lora_id             = r.u64();
    if (r.u8() != 0) m.first_token = r.i32();
    m.media_refs          = r.media_refs();
    m.rendered_prompt     = r.str();
    m.literal_spans       = r.literal_spans();
    m.media_placeholders  = r.media_placeholders();
    read_media_boundaries(r, m);
    read_boundaries(r, m);
    m.context_manifest_blob = r.blob();
    m.prefill_layout_blob   = r.blob();
    m.prefill_transport_caps_blob   = r.blob();
    m.mrope                 = r.mrope();
    m.first_token_logprob   = r.opt_logprob();
    m.has_draft_context     = r.u8() != 0;
    if (r.u8() != 0) m.target_replica_id = r.u32();
    m.segment_boundaries = r.u64_vec();
    m.chat_protocol      = r.chat_protocol();
    m.tool_contract      = r.tool_contract();
    m.count_only         = r.u8() != 0;
    if (r.has_more()) m.lease_expires_in_ms = r.u64();
    if (r.has_more()) {
        if (r.u8()) m.thinking_budget = r.u32();
        m.reasoning_close_tokens = r.tokens();
    }
    return m;
}

std::vector<std::byte> encode_mux_token_chunk(const MuxTokenChunk& m) {
    BinWriter w;
    w.tokens(m.tokens);
    w.logprob_vec(m.token_logprobs);
    return w.take();
}

MuxTokenChunk decode_mux_token_chunk(std::span<const std::byte> data) {
    BinReader r(data);
    const std::uint32_t n = r.u32();
    r.require_array(n, 4);
    MuxTokenChunk out;
    out.tokens.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) out.tokens.push_back(r.i32());
    out.token_logprobs = r.logprob_vec();
    return out;
}

std::vector<std::byte> encode_mux_stream_end(const MuxStreamEnd& m) {
    BinWriter w;
    w.str(m.finish_reason);
    w.u32(m.prompt_tokens);
    w.u32(m.completion_tokens);
    w.u32(m.cached_prompt_tokens);
    return w.take();
}

MuxStreamEnd decode_mux_stream_end(std::span<const std::byte> data) {
    BinReader r(data);
    MuxStreamEnd m;
    m.finish_reason     = r.str();
    m.prompt_tokens     = r.u32();
    m.completion_tokens = r.u32();
    if (r.has_more()) m.cached_prompt_tokens = r.u32();
    return m;
}

std::vector<std::byte> encode_mux_error(const MuxErrorPayload& m) {
    BinWriter w;
    w.i32(m.http_status);
    w.str(m.error_type);
    w.str(m.message);
    w.str(m.error_code);
    w.str(m.param);
    return w.take();
}

MuxErrorPayload decode_mux_error(std::span<const std::byte> data) {
    BinReader r(data);
    MuxErrorPayload m;
    m.http_status = r.i32();
    m.error_type  = r.str();
    m.message     = r.str();
    if (r.has_more()) { m.error_code = r.str(); }
    if (r.has_more()) { m.param = r.str(); }
    return m;
}

std::vector<std::byte> encode_mux_admitted(const MuxAdmittedPayload& m) {
    BinWriter w;
    w.u32(m.prompt_tokens);
    w.u32(m.cached_prompt_tokens);
    return w.take();
}

MuxAdmittedPayload decode_mux_admitted(std::span<const std::byte> data) {
    BinReader r(data);
    MuxAdmittedPayload m;
    m.prompt_tokens        = r.u32();
    m.cached_prompt_tokens = r.u32();
    return m;
}

std::vector<std::byte> encode_mux_disconnect(const MuxDisconnectPeer& m) {
    BinWriter w;
    w.u64(m.instance_id);
    w.u64(m.incarnation_epoch);
    w.u64_vec(m.active_lease_ids);
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    return w.take();
}

MuxDisconnectPeer decode_mux_disconnect(std::span<const std::byte> data) {
    BinReader r(data);
    MuxDisconnectPeer m;
    m.instance_id       = r.u64();
    m.incarnation_epoch = r.u64();
    if (r.has_more()) { m.active_lease_ids = r.u64_vec(); }
    if (r.has_more()) {
        m.prefill_instance_id = r.u64();
        m.prefill_epoch       = r.u64();
    }
    return m;
}

std::vector<std::byte> encode_mux_release_lease(const MuxReleaseLease& m) {
    BinWriter w;
    w.u64(m.export_lease_id);
    return w.take();
}

MuxReleaseLease decode_mux_release_lease(std::span<const std::byte> data) {
    BinReader r(data);
    return MuxReleaseLease{r.u64()};
}

model::SamplingConfig resolve_sampling(const protocol::SamplingParams& p,
                                       const SamplingPreset& defaults) {
    model::SamplingConfig s;
    s.temperature        = p.temperature.value_or(defaults.temperature);
    s.top_k              = p.top_k.value_or(defaults.top_k);
    s.top_p              = p.top_p.value_or(defaults.top_p);
    s.min_p              = p.min_p.value_or(defaults.min_p);
    s.presence_penalty   = p.presence_penalty.value_or(defaults.presence_penalty);
    s.frequency_penalty  = p.frequency_penalty.value_or(defaults.frequency_penalty);
    s.repetition_penalty = p.repetition_penalty;
    s.seed =
        p.seed.has_value() ? static_cast<std::uint64_t>(*p.seed) : protocol::next_sampling_seed();
    s.ignore_eos      = p.ignore_eos;
    s.min_tokens      = p.min_tokens;
    s.return_logprobs = p.return_logprobs;
    s.top_logprobs    = p.top_logprobs;
    return s;
}

std::vector<std::byte> encode_mux_hello(const MuxHello& m) {
    BinWriter w;
    w.str(m.instance_id);
    w.u64(m.numeric_instance_id);
    w.u64(m.incarnation_epoch);
    w.u8(static_cast<std::uint8_t>(m.role));
    w.str(m.model_id);
    w.h128(m.kv_abi_fingerprint);
    w.u32(m.locality.node_id);
    w.u32(m.locality.domain_id);
    w.u32(m.locality.clique_id);
    w.u32(m.locality.numa_node);
    w.u32(m.coupled_ep_domain_id);
    w.u32(m.block_tokens);
    w.str(m.tokenizer_json);
    w.str(m.tokenizer_config_json);
    w.str(m.chat_template_jinja);
    w.tokens(m.eos_token_ids);
    w.u32(m.max_context_tokens);
    w.h128(m.draft_abi_hash);
    w.blob(m.pd_layout_blob);
    w.blob(m.pd_transport_caps_blob);
    w.u32(m.replica_count);
    auto write_preset = [&](const SamplingPreset& p) {
        w.f32(p.temperature);
        w.u32(static_cast<std::uint32_t>(p.top_k));
        w.f32(p.top_p);
        w.f32(p.min_p);
        w.f32(p.presence_penalty);
        w.f32(p.frequency_penalty);
    };
    w.u8(m.sampling_defaults.has_presets ? 1U : 0U);
    write_preset(m.sampling_defaults.thinking);
    write_preset(m.sampling_defaults.non_thinking);
    w.u32(m.vocab_size);
    w.str(m.default_chat_template_kwargs_json);
    w.u8(static_cast<std::uint8_t>(m.tool_strict_level));
    w.h128(m.logical_abi_fingerprint);
    return w.take();
}

MuxHello decode_mux_hello(std::span<const std::byte> data) {
    BinReader r(data);
    MuxHello m;
    m.instance_id          = r.str();
    m.numeric_instance_id  = r.u64();
    m.incarnation_epoch    = r.u64();
    m.role                 = static_cast<ServingRole>(r.u8());
    m.model_id             = r.str();
    m.kv_abi_fingerprint   = r.h128();
    m.locality.node_id     = r.u32();
    m.locality.domain_id   = r.u32();
    m.locality.clique_id   = r.u32();
    m.locality.numa_node   = r.u32();
    m.coupled_ep_domain_id = r.u32();
    m.block_tokens         = r.u32();
    m.tokenizer_json            = r.str();
    m.tokenizer_config_json     = r.str();
    m.chat_template_jinja       = r.str();
    m.eos_token_ids             = r.tokens();
    m.max_context_tokens        = r.u32();
    m.draft_abi_hash            = r.h128();
    m.pd_layout_blob            = r.blob();
    m.pd_transport_caps_blob            = r.blob();
    m.replica_count             = r.u32();
    auto read_preset = [&]() -> SamplingPreset {
        SamplingPreset p;
        p.temperature       = r.f32();
        p.top_k             = static_cast<std::int32_t>(r.u32());
        p.top_p             = r.f32();
        p.min_p             = r.f32();
        p.presence_penalty  = r.f32();
        p.frequency_penalty = r.f32();
        return p;
    };
    m.sampling_defaults.has_presets  = (r.u8() != 0U);
    m.sampling_defaults.thinking     = read_preset();
    m.sampling_defaults.non_thinking = read_preset();
    m.vocab_size                     = r.u32();
    if (r.has_more()) {
        m.default_chat_template_kwargs_json = r.str();
        const auto level                    = r.u8();
        if (level > static_cast<std::uint8_t>(protocol::ToolStrictLevel::Parameter))
            throw std::invalid_argument("mux_wire: invalid tool strictness");
        m.tool_strict_level = static_cast<protocol::ToolStrictLevel>(level);
    }
    if (r.has_more()) { m.logical_abi_fingerprint = r.h128(); }
    return m;
}

std::vector<std::byte> encode_mux_telemetry(const MuxTelemetryDelta& m) {
    const auto& t = m.telemetry;
    BinWriter w;
    w.u8(t.healthy ? 1U : 0U);
    w.u8(t.draining ? 1U : 0U);
    w.u32(t.active_requests);
    w.u32(t.max_prefill_concurrency);
    w.u64(t.queued_prefill_tokens);
    w.u32(t.importing_count);
    w.u32(t.max_concurrent_imports);
    w.u64(t.importing_bytes);
    w.u32(t.active_export_leases);
    w.u32(t.max_export_leases);
    w.u64(t.device_avail_bytes);
    w.u64(t.host_avail_bytes);
    w.u64(t.device_evictable_bytes);
    w.f64(t.peak_kv_utilization);
    w.f64(t.decode_step_ms);
    w.u64(t.sample_seq);
    w.u64(t.acked_export_seq);
    w.u32(static_cast<std::uint32_t>(m.acked_prefill_dispatches.size()));
    for (const auto ack : m.acked_prefill_dispatches) {
        w.u64(ack.source);
        w.u64(ack.seq);
    }
    return w.take();
}

MuxTelemetryDelta decode_mux_telemetry(std::span<const std::byte> data) {
    BinReader r(data);
    MuxTelemetryDelta m;
    auto& t                   = m.telemetry;
    t.healthy                 = r.u8() != 0;
    t.draining                = r.u8() != 0;
    t.active_requests         = r.u32();
    t.max_prefill_concurrency = r.u32();
    t.queued_prefill_tokens   = r.u64();
    t.importing_count         = r.u32();
    t.max_concurrent_imports  = r.u32();
    t.importing_bytes         = static_cast<std::size_t>(r.u64());
    t.active_export_leases    = r.u32();
    t.max_export_leases       = r.u32();
    t.device_avail_bytes      = static_cast<std::size_t>(r.u64());
    t.host_avail_bytes        = static_cast<std::size_t>(r.u64());
    t.device_evictable_bytes  = static_cast<std::size_t>(r.u64());
    t.peak_kv_utilization     = r.f64();
    t.decode_step_ms          = r.f64();
    if (r.has_more()) {
        t.sample_seq       = r.u64();
        t.acked_export_seq = r.u64();
        const auto n       = r.u32();
        r.require_array(n, 16);
        m.acked_prefill_dispatches.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i)
            m.acked_prefill_dispatches.push_back({r.u64(), r.u64()});
    }
    return m;
}

std::vector<std::byte> encode_mux_prefix_deltas(const MuxPrefixDeltaBatch& m) {
    BinWriter w;
    w.u8(m.overflowed ? 1U : 0U);
    w.u32(static_cast<std::uint32_t>(m.deltas.size()));
    for (const auto& d : m.deltas) {
        w.u8(static_cast<std::uint8_t>(d.kind));
        w.u8(static_cast<std::uint8_t>(d.tier));
        w.h128(d.key);
        w.u64(d.seq_no);
    }
    return w.take();
}

MuxPrefixDeltaBatch decode_mux_prefix_deltas(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPrefixDeltaBatch m;
    m.overflowed          = r.u8() != 0;
    const std::uint32_t n = r.u32();
    r.require_array(n, 26);
    m.deltas.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        context::PrefixDelta d;
        d.kind     = static_cast<context::PrefixDeltaKind>(r.u8());
        d.tier   = static_cast<context::StorageTier>(r.u8());
        d.key    = r.h128();
        d.seq_no = r.u64();
        m.deltas.push_back(d);
    }
    return m;
}

std::vector<std::byte> encode_mux_drain_notice(const MuxDrainNotice& m) {
    BinWriter w;
    w.u8(m.draining ? 1U : 0U);
    w.str(m.reason);
    return w.take();
}

MuxDrainNotice decode_mux_drain_notice(std::span<const std::byte> data) {
    BinReader r(data);
    MuxDrainNotice m;
    m.draining = r.u8() != 0;
    m.reason   = r.str();
    return m;
}


std::vector<std::byte> encode_mux_bind_lease_peer(const MuxBindLeasePeer& m) {
    BinWriter w;
    w.u64(m.export_lease_id);
    w.u64(m.decode_instance_id);
    w.u64(m.decode_epoch);
    return w.take();
}

MuxBindLeasePeer decode_mux_bind_lease_peer(std::span<const std::byte> data) {
    BinReader r(data);
    MuxBindLeasePeer m;
    m.export_lease_id    = r.u64();
    m.decode_instance_id = r.u64();
    m.decode_epoch       = r.u64();
    return m;
}

std::vector<std::byte> encode_mux_pd_connect_req(const MuxPdConnectReq& m) {
    BinWriter w;
    w.u64(m.connect_req_id);
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u64(m.decode_instance_id);
    w.u64(m.decode_epoch);
    w.u32(static_cast<std::uint32_t>(m.entries.size()));
    for (const auto& e : m.entries) {
        w.u32(e.dst_rank);
        w.u32(e.src_rank);
        w.u8(static_cast<std::uint8_t>(e.tier));
        w.blob(e.blob);
    }
    return w.take();
}

MuxPdConnectReq decode_mux_pd_connect_req(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPdConnectReq m;
    m.connect_req_id      = r.u64();
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    m.decode_instance_id  = r.u64();
    m.decode_epoch        = r.u64();
    const std::uint32_t n = r.u32();
    r.require_array(n, 13);
    m.entries.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        MuxPdRankHandshakeEntry e;
        e.dst_rank = r.u32();
        e.src_rank = r.u32();
        e.tier     = static_cast<context::StorageTier>(r.u8());
        e.blob     = r.blob();
        m.entries.push_back(std::move(e));
    }
    return m;
}

std::vector<std::byte> encode_mux_pd_connect_resp(const MuxPdConnectResp& m) {
    BinWriter w;
    w.u64(m.connect_req_id);
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u64(m.decode_instance_id);
    w.u64(m.decode_epoch);
    w.u8(m.ok ? 1U : 0U);
    w.str(m.error);
    w.u32(static_cast<std::uint32_t>(m.entries.size()));
    for (const auto& e : m.entries) {
        w.u32(e.dst_rank);
        w.u32(e.src_rank);
        w.u8(static_cast<std::uint8_t>(e.tier));
        w.blob(e.blob);
    }
    return w.take();
}

MuxPdConnectResp decode_mux_pd_connect_resp(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPdConnectResp m;
    m.connect_req_id      = r.u64();
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    m.decode_instance_id  = r.u64();
    m.decode_epoch        = r.u64();
    m.ok                  = (r.u8() != 0);
    m.error               = r.str();
    const std::uint32_t n = r.u32();
    r.require_array(n, 13);
    m.entries.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) {
        MuxPdRankHandshakeEntry e;
        e.dst_rank = r.u32();
        e.src_rank = r.u32();
        e.tier     = static_cast<context::StorageTier>(r.u8());
        e.blob     = r.blob();
        m.entries.push_back(std::move(e));
    }
    return m;
}

} // namespace ninfer::serve
