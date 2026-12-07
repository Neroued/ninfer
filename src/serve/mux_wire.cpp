#include "ninfer/serve/mux_wire.h"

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
    void f64(double v) {
        std::uint64_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        u64(bits);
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
    double f64() {
        const std::uint64_t bits = u64();
        double v                 = 0.0;
        std::memcpy(&v, &bits, sizeof(v));
        return v;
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
        require(static_cast<std::size_t>(n) * 4);
        std::vector<TokenId> out;
        out.reserve(n);
        for (std::uint32_t i = 0; i < n; ++i) out.push_back(i32());
        return out;
    }

private:
    void require(std::size_t n) const {
        if (pos_ + n > data_.size()) throw std::runtime_error("truncated mux wire payload");
    }
    std::span<const std::byte> data_;
    std::size_t pos_ = 0;
};

} // namespace

std::vector<std::byte> encode_mux_prefill_req(const MuxPrefillRequest& m) {
    BinWriter w;
    w.tokens(m.tokens);
    w.u64(m.namespace_id);
    w.u32(m.max_output_tokens);
    w.str(m.traceparent);
    return w.take();
}

MuxPrefillRequest decode_mux_prefill_req(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPrefillRequest m;
    m.tokens            = r.tokens();
    m.namespace_id      = r.u64();
    m.max_output_tokens = r.u32();
    m.traceparent       = r.str();
    return m;
}

std::vector<std::byte> encode_mux_prefill_manifest(const MuxPrefillManifest& m) {
    BinWriter w;
    w.u64(m.export_lease_id);
    w.u64(m.expires_in_ms);
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u32(static_cast<std::uint32_t>(m.exported_node_ids.size()));
    for (std::uint64_t nid : m.exported_node_ids) w.u64(nid);
    w.u8(m.first_token.has_value() ? 1U : 0U);
    if (m.first_token.has_value()) w.i32(*m.first_token);
    w.f64(m.prefill_ms);
    return w.take();
}

MuxPrefillManifest decode_mux_prefill_manifest(std::span<const std::byte> data) {
    BinReader r(data);
    MuxPrefillManifest m;
    m.export_lease_id     = r.u64();
    m.expires_in_ms       = r.u64();
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    const std::uint32_t n = r.u32();
    m.exported_node_ids.reserve(n);
    for (std::uint32_t i = 0; i < n; ++i) m.exported_node_ids.push_back(r.u64());
    if (r.u8() != 0) m.first_token = r.i32();
    m.prefill_ms = r.f64();
    return m;
}

std::vector<std::byte> encode_mux_decode_req(const MuxDecodeRequest& m) {
    BinWriter w;
    w.u64(m.prefill_instance_id);
    w.u64(m.prefill_epoch);
    w.u64(m.export_lease_id);
    w.tokens(m.prompt_tokens);
    w.u32(m.max_output_tokens);
    w.str(m.traceparent);
    w.u8(m.is_unified_direct ? 1U : 0U);
    return w.take();
}

MuxDecodeRequest decode_mux_decode_req(std::span<const std::byte> data) {
    BinReader r(data);
    MuxDecodeRequest m;
    m.prefill_instance_id = r.u64();
    m.prefill_epoch       = r.u64();
    m.export_lease_id     = r.u64();
    m.prompt_tokens       = r.tokens();
    m.max_output_tokens   = r.u32();
    m.traceparent         = r.str();
    m.is_unified_direct   = r.u8() != 0;
    return m;
}

std::vector<std::byte> encode_mux_token_chunk(const MuxTokenChunk& m) {
    BinWriter w;
    w.tokens(m.tokens);
    return w.take();
}

MuxTokenChunk decode_mux_token_chunk(std::span<const std::byte> data) {
    BinReader r(data);
    return MuxTokenChunk{r.tokens()};
}

std::vector<std::byte> encode_mux_stream_end(const MuxStreamEnd& m) {
    BinWriter w;
    w.str(m.finish_reason);
    w.u32(m.prompt_tokens);
    w.u32(m.completion_tokens);
    return w.take();
}

MuxStreamEnd decode_mux_stream_end(std::span<const std::byte> data) {
    BinReader r(data);
    MuxStreamEnd m;
    m.finish_reason     = r.str();
    m.prompt_tokens     = r.u32();
    m.completion_tokens = r.u32();
    return m;
}

std::vector<std::byte> encode_mux_error(const MuxErrorPayload& m) {
    BinWriter w;
    w.i32(m.http_status);
    w.str(m.error_type);
    w.str(m.message);
    return w.take();
}

MuxErrorPayload decode_mux_error(std::span<const std::byte> data) {
    BinReader r(data);
    MuxErrorPayload m;
    m.http_status = r.i32();
    m.error_type  = r.str();
    m.message     = r.str();
    return m;
}

std::vector<std::byte> encode_mux_disconnect(const MuxDisconnectPeer& m) {
    BinWriter w;
    w.u64(m.instance_id);
    w.u64(m.incarnation_epoch);
    return w.take();
}

MuxDisconnectPeer decode_mux_disconnect(std::span<const std::byte> data) {
    BinReader r(data);
    return MuxDisconnectPeer{r.u64(), r.u64()};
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

} // namespace ninfer::serve
