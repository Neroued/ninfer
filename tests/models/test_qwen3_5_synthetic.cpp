#include "common/qwen/vision/media_cache.h"
#include <atomic>
#include <chrono>
#include <thread>
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "eplb_synthetic.h"

#include "common/coupled_vocab.h"
#include "common/dflash/executor.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/execution/dflash.h"
#include "qwen3_5/execution/mtp.h"
#include "qwen3_5/execution/text.h"
#include "qwen3_5/program/internal.h"
#include "qwen3_5/program/register.h"
#include "qwen3_5/weights.h"
#include "ninfer/ops/linear/linear.h"
#include "ninfer/ops/weight_preparer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/topology.h"
#include "ninfer/ops/indexing.h"
#include "ninfer/ops/linear_attention/types.h"
#include "ninfer/ops/sequence.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <bit>
#include <future>
#include <memory>
#include <unordered_map>
#include <utility>
#include <string>
#include <string_view>
#include <spawn.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models;
using namespace ninfer::models::qwen3_5;

std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

void write_u64_le(std::byte* dst, std::uint64_t v) {
    for (unsigned i = 0; i < 8; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8 * i)) & 0xffu);
    }
}

struct SynthBuilder {
    struct Obj {
        std::string id;
        std::vector<std::uint64_t> shape;
        std::string format;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };

    struct Use {
        std::string parameter, input;
        std::string policy = "A16Only";
        std::string auxiliary{};
        std::string role = "activation_input_divisor";
    };

    std::vector<Use> uses;

    Use& use(const std::string& parameter) {
        auto it = std::ranges::find(uses, parameter, &Use::parameter);
        if (it == uses.end()) { throw std::logic_error("missing fixture use " + parameter); }
        return *it;
    }

    void projections(const std::string& p, const std::string& input,
                     std::initializer_list<const char*> names) {
        for (const auto* name : names) { uses.push_back({p + name, p + input}); }
    }
    std::vector<Obj> objs;
    std::vector<std::pair<std::string, std::string>> bindings;
    std::vector<std::byte> payload;

    std::span<std::uint16_t> fill_bf16(const std::string& name, float value = 0.F) {
        auto it = std::ranges::find(objs, "obj/" + name, &Obj::id);
        if (it == objs.end() || it->format != "bf16") { throw std::logic_error(name); }
        std::span<std::uint16_t> vals(reinterpret_cast<std::uint16_t*>(payload.data() + it->offset),
                                      it->bytes / 2);
        std::ranges::fill(vals, f32_to_bf16(value));
        return vals;
    }

    struct Slice {
        std::string object;
        std::uint64_t begin, end;
    };

    std::unordered_map<std::string, Slice> slices;

    void encode_zero_nvfp4(std::initializer_list<std::string> names, bool multiplier = false) {
        // Each fused matrix must share one weight scale domain even when its
        // individual logical projections have distinct context Uses.
        const auto id   = "quant/" + *names.begin();
        std::uint64_t n = 0, k = 0;
        for (const auto& name : names) {
            const auto it = std::ranges::find(objs, "obj/" + name, &Obj::id);
            if (it == objs.end() || it->shape.size() != 2 || (k && k != it->shape[1])) {
                throw std::logic_error("invalid synthetic NVFP4 matrix");
            }
            k = it->shape[1];
            slices.emplace(it->id, Slice{id, n * k, (n + it->shape[0]) * k});
            n += it->shape[0];
        }
        const auto g = weight_geometry(multiplier ? QType::NVFP4_MUL : QType::NVFP4,
                                       QuantLayout::BlockScaleK16M128x4, std::array{n, k});
        const auto offset = artifact::align_up(payload.size(), 256, "quantized matrix");
        payload.resize(offset + g.bytes, std::byte{0});
        const float one = 1.F;
        std::memcpy(payload.data() + offset + g.matrix_scale_offset, &one, sizeof(one));
        objs.push_back({id, {n, k}, multiplier ? "nvfp4_mul" : "nvfp4", offset, g.bytes});
    }

    void add_bf16(const std::string& bind_name, std::vector<std::uint64_t> shape, float val = 0.02F) {
        std::uint64_t elems = 1;
        for (auto d : shape) { elems *= d; }
        const std::uint64_t off = artifact::align_up(payload.size(), 256, "off");
        const std::uint64_t sz  = elems * 2U;
        payload.resize(static_cast<std::size_t>(off + sz), std::byte{0});
        auto* p = reinterpret_cast<std::uint16_t*>(payload.data() + off);
        for (std::uint64_t i = 0; i < elems; ++i) {
            const float sign = ((i * 1315423911ULL) & 1ULL) ? -1.0F : 1.0F;
            const float v    = (val == 0.0F) ? 0.0F : (sign * val * (0.5F + 0.5F * float(i % 7) / 7.0F));
            p[i]             = f32_to_bf16(v);
        }
        const std::string oid = "obj/" + bind_name;
        objs.push_back(Obj{oid, std::move(shape), "bf16", off, sz});
        bindings.emplace_back(bind_name, oid);
    }

    void add_fp32(const std::string& bind_name, std::vector<std::uint64_t> shape, float val = 0.01F) {
        std::uint64_t elems = 1;
        for (auto d : shape) { elems *= d; }
        const std::uint64_t off = artifact::align_up(payload.size(), 256, "off");
        const std::uint64_t sz  = elems * 4U;
        payload.resize(static_cast<std::size_t>(off + sz), std::byte{0});
        auto* p = reinterpret_cast<float*>(payload.data() + off);
        for (std::uint64_t i = 0; i < elems; ++i) { p[i] = val; }
        const std::string oid = "obj/" + bind_name;
        objs.push_back(Obj{oid, std::move(shape), "fp32", off, sz});
        bindings.emplace_back(bind_name, oid);
    }

    void add_i32_seq(const std::string& bind_name, std::uint64_t n) {
        const std::uint64_t off = artifact::align_up(payload.size(), 256, "off");
        const std::uint64_t sz  = n * 4U;
        payload.resize(static_cast<std::size_t>(off + sz), std::byte{0});
        auto* p = reinterpret_cast<std::int32_t*>(payload.data() + off);
        for (std::uint64_t i = 0; i < n; ++i) { p[i] = static_cast<std::int32_t>(i); }
        const std::string oid = "obj/" + bind_name;
        objs.push_back(Obj{oid, {n}, "int32", off, sz});
        bindings.emplace_back(bind_name, oid);
    }

    void add_full_attn(const std::string& pref, std::uint64_t H, std::uint64_t HqD,
                       std::uint64_t HkD, std::uint64_t D) {
        projections(pref, "mixer_input",
                    {"attention/query", "attention/key", "attention/gate", "attention/value"});
        projections(pref, "attention/gated_output", {"attention/output"});
        add_bf16(pref + "attention/query", {HqD, H});
        add_bf16(pref + "attention/key", {HkD, H});
        add_bf16(pref + "attention/gate", {HqD, H});
        add_bf16(pref + "attention/value", {HkD, H});
        add_bf16(pref + "attention/query_norm", {D}, 0.0F);
        add_bf16(pref + "attention/key_norm", {D}, 0.0F);
        add_bf16(pref + "attention/output", {H, HqD});
    }

    void add_dense_mlp(const std::string& pref, std::uint64_t H, std::uint64_t I) {
        const bool draft = pref.starts_with("dflash");
        projections(pref, draft ? "mlp_input" : "ffn_input", {"mlp/gate", "mlp/up"});
        projections(pref, draft ? "mlp_product" : "mlp/product", {"mlp/down"});
        add_bf16(pref + "mlp/gate", {I, H});
        add_bf16(pref + "mlp/up", {I, H});
        add_bf16(pref + "mlp/down", {H, I});
    }

    void add_moe_ffn(const std::string& pref, std::uint64_t H, std::uint64_t E, std::uint64_t Ir,
                     std::uint64_t Is) {
        projections(pref, "ffn_input",
                    {"moe/router", "moe/shared_score", "moe/shared/gate", "moe/shared/up"});
        projections(pref, "moe/shared/product", {"moe/shared/down"});
        add_bf16(pref + "moe/router", {E, H});
        add_bf16(pref + "moe/shared_score", {1, H});
        add_bf16(pref + "moe/shared/gate", {Is, H});
        add_bf16(pref + "moe/shared/up", {Is, H});
        add_bf16(pref + "moe/shared/down", {H, Is});
        for (std::uint64_t e = 0; e < E; ++e) {
            const std::string ep = pref + "moe/experts/" + std::to_string(e) + "/";
            for (auto role : {"gate", "up"}) { uses.push_back({ep + role, pref + "ffn_input"}); }
            projections(ep, "product", {"down"});
            add_bf16(ep + "gate", {Ir, H});
            add_bf16(ep + "up", {Ir, H});
            add_bf16(ep + "down", {H, Ir});
        }
    }

    void add_resource(const std::string& name, std::string_view value) {
        const auto offset = artifact::align_up(payload.size(), 64, "resource");
        payload.resize(offset + value.size());
        std::memcpy(payload.data() + offset, value.data(), value.size());
        objs.push_back(Obj{name, {}, "resource", offset, value.size()});
    }

    void write_to(const std::filesystem::path& path, const std::string& components_json) {
        const std::uint64_t payload_total = artifact::align_up(payload.size(), 4096, "total");
        payload.resize(static_cast<std::size_t>(payload_total), std::byte{0});

        std::string json = "{";
        json += R"("files":[{"path":null,"payload_bytes":)" + std::to_string(payload_total) + "}],";
        json += R"("objects":[)";
        for (std::size_t i = 0; i < objs.size(); ++i) {
            if (i > 0) { json += ","; }
            const auto& o = objs[i];
            if (o.format == "resource") {
                json += R"({"id":")" + o.id +
                        R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)" +
                        std::to_string(o.offset) + R"(,"bytes":)" + std::to_string(o.bytes) + "}";
                continue;
            }
            json += R"({"id":")" + o.id + R"(","kind":"tensor","shape":[)";
            for (std::size_t j = 0; j < o.shape.size(); ++j) {
                if (j > 0) { json += ","; }
                json += std::to_string(o.shape[j]);
            }
            const auto layout =
                o.format.starts_with("nvfp4") ? "block_scale_k16_m128x4_v1" : "contiguous_le_v1";
            json += R"(],"format":")" + o.format + R"(","layout":")" + layout + R"(","offset":)" +
                    std::to_string(o.offset) + R"(,"bytes":)" + std::to_string(o.bytes) + "}";
        }
        json += "],";
        json += R"("components":{)" + components_json + "},";
        json += R"("bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) { json += ","; }
            const auto& [name, obj] = bindings[i];
            json += R"(")" + name + R"(":)";
            if (auto it = slices.find(obj); it != slices.end()) {
                const auto& s = it->second;
                json += R"({"parts":[{"object":")" + s.object + R"(","range":[)" +
                        std::to_string(s.begin) + "," + std::to_string(s.end) + "]}]}";
            } else {
                json += R"({"object":")" + obj + R"("})";
            }
        }
        json += R"(},"uses":[)";
        for (std::size_t i = 0; i < uses.size(); ++i) {
            const auto& u = uses[i];
            if (i) { json += ","; }
            json += R"({"parameter":")" + u.parameter + R"(","input":")" + u.input +
                    R"(","activation_policy":")" + u.policy + "\"";
            if (!u.auxiliary.empty()) {
                json += R"(,"auxiliaries":{")" + u.role + R"(":{"object":"obj/)" + u.auxiliary +
                        R"("}})";
            }
            json += "}";
        }
        json += R"(],"metadata":{"name":"synthetic-qwen3_5"}})";

        std::array<std::byte, 32> header{};
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        write_u64_le(header.data() + 8, json.size());
        const auto payload_start = artifact::align_up(32 + json.size(), artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total), std::byte{0});
        std::memcpy(file_buf.data(), header.data(), 32);
        std::memcpy(file_buf.data() + 32, json.data(), json.size());
        std::memcpy(file_buf.data() + payload_start, payload.data(), payload.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
    }
};

std::string byte_tokenizer(std::uint32_t merge_id) {
    std::string json = R"({"pre_tokenizer":{"type":"Sequence","pretokenizers":[
        {"type":"Split","pattern":{"Regex":"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+"},"behavior":"Isolated"},
        {"type":"ByteLevel","add_prefix_space":false,"use_regex":false}]},
        "decoder":{"type":"ByteLevel"},"model":{"type":"BPE","merges":[["a","b"]],"vocab":{)";
    int next         = 256;
    for (int b = 0; b < 256; ++b) {
        const int cp = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174 ? b : next++;
        char field[32];
        std::snprintf(field, sizeof(field), R"("\u%04x":%d,)", cp, b);
        json += field;
    }
    return json + R"("ab":)" + std::to_string(merge_id) + R"(}},"added_tokens":[]})";
}

struct SynthOptions {
    bool tied              = false;
    bool drafts            = true;
    bool proposal          = true;
    bool full_proposal     = false;
    bool invalid_index     = false;
    bool zero_context      = false;
    bool padded_logits     = false;
    bool capture_all       = false;
    std::uint32_t layers   = 2;
    std::uint32_t merge_id = 256;
    std::uint32_t mask_id  = 257; // First non-public embedding row, like 248077 of 248320
    std::string generation = R"({"eos_token_id":255})";
    std::string mtp_config = "{}";
    std::string axes       = "[11,11,10]";
    std::string factor     = "0.25";
    unsigned first_capture = 0;
    std::string theta      = "10000000.0";
    unsigned experts_per_token = 2;
    std::function<void(SynthBuilder&)> edit{};
};

std::filesystem::path build_synthetic_qwen35(bool is_moe, bool dflash_v2,
                                             const SynthOptions& opt = {}) {
    const std::filesystem::path p =
        std::filesystem::temp_directory_path() /
        ("synth_qwen35_" + std::string(is_moe ? "moe_" : "dense_") +
         std::string(dflash_v2 ? "df2_" : "df1_") + std::to_string(::getpid()) + ".ninfer");

    constexpr std::uint64_t H   = 512;
    constexpr std::uint64_t V   = 512;
    constexpr std::uint64_t Hq  = 4;
    constexpr std::uint64_t Hk  = 2;
    constexpr std::uint64_t D   = 256;
    constexpr std::uint64_t HqD = Hq * D;
    constexpr std::uint64_t HkD = Hk * D;
    constexpr std::uint64_t Gqk = 4;
    constexpr std::uint64_t Gdk = 128;
    constexpr std::uint64_t Gv  = 8;
    constexpr std::uint64_t Gdv = 128;
    constexpr std::uint64_t Kq  = Gqk * Gdk;
    constexpr std::uint64_t Kv  = Gv * Gdv;
    constexpr std::uint64_t Cc  = 2 * Kq + Kv;
    constexpr std::uint64_t I   = 1024;
    constexpr std::uint64_t E   = 8;
    constexpr std::uint64_t Ir  = 256;
    constexpr std::uint64_t Is  = 256;

    SynthBuilder b;
    b.add_bf16("text/token_embedding", {V, H});
    b.add_bf16("text/final_norm", {H}, 0.0F);
    auto add_head = [&](const std::string& name) {
        b.add_bf16(name, {V, H}, opt.padded_logits ? 0.0F : 0.02F);
        if (opt.padded_logits) {
            // Uniform public logits. Opposite extreme padding rows would dominate the partition.
            auto* head = reinterpret_cast<std::uint16_t*>(b.payload.data() + b.objs.back().offset);
            head[(V - 1) * H] = f32_to_bf16(1000.F);
            head[(V - 2) * H] = f32_to_bf16(-1000.F);
        }
    };
    if (!opt.tied) { add_head("text/output_head"); }
    if (opt.proposal) {
        if (opt.full_proposal) {
            add_head("proposal/head");
        } else {
            b.add_bf16("proposal/head", {256, H});
            b.add_i32_seq("proposal/token_ids", 256);
            if (opt.invalid_index) {
                const std::int32_t invalid = 257;
                std::memcpy(b.payload.data() + b.objs.back().offset, &invalid, sizeof(invalid));
            }
        }
    }

    // Layer 0: GDN, Layer 1: FullAttention
    for (std::uint32_t l = 0; l < 2; ++l) {
        const std::string lp = "text/layers/" + std::to_string(l) + "/";
        b.add_bf16(lp + "input_norm", {H}, 0.0F);
        b.add_bf16(lp + "post_attention_norm", {H}, 0.0F);
        if (l == 0) {
            b.projections(lp, "mixer_input",
                          {"gdn/query", "gdn/key", "gdn/value", "gdn/z", "gdn/a_projection",
                           "gdn/b_projection"});
            b.projections(lp, "gdn/gated_output", {"gdn/output"});
            b.add_bf16(lp + "gdn/query", {Kq, H});
            b.add_bf16(lp + "gdn/key", {Kq, H});
            b.add_bf16(lp + "gdn/value", {Kv, H});
            b.add_bf16(lp + "gdn/z", {Kv, H});
            b.add_bf16(lp + "gdn/a_projection", {Gv, H});
            b.add_bf16(lp + "gdn/b_projection", {Gv, H});
            b.add_fp32(lp + "gdn/a_log", {Gv}, -1.0F);
            b.add_fp32(lp + "gdn/dt_bias", {Gv}, 0.0F);
            b.add_bf16(lp + "gdn/convolution", {4, Cc});
            b.add_bf16(lp + "gdn/norm", {Gdv}, 1.0F);
            b.add_bf16(lp + "gdn/output", {H, Kv});
        } else {
            b.add_full_attn(lp, H, HqD, HkD, D);
        }
        if (is_moe) {
            b.add_moe_ffn(lp, H, E, Ir, Is);
        } else {
            b.add_dense_mlp(lp, H, I);
        }
    }

    // Reuse the full-attention layer objects when adding synthetic pipeline stages.
    const auto base = b.bindings;
    const auto base_uses = b.uses;
    for (std::uint32_t layer = 2; layer < opt.layers; ++layer) {
        for (const auto& u : base_uses) {
            if (u.parameter.starts_with("text/layers/1/")) {
                const auto prefix = "text/layers/" + std::to_string(layer);
                b.uses.push_back({prefix + u.parameter.substr(13), prefix + u.input.substr(13)});
            }
        }
        for (const auto& [name, object] : base) {
            if (name.starts_with("text/layers/1/")) {
                b.bindings.emplace_back("text/layers/" + std::to_string(layer) + name.substr(13),
                                        object);
            }
        }
    }

    // MTP 1-layer
    b.add_bf16("mtp/embedding_norm", {H}, 0.0F);
    b.add_bf16("mtp/hidden_norm", {H}, 0.0F);
    b.uses.push_back({"mtp/input_projection", "mtp/stem_input"});
    b.add_bf16("mtp/input_projection", {H, 2 * H});
    b.add_bf16("mtp/final_norm", {H}, 0.0F);
    b.add_bf16("mtp/layers/0/input_norm", {H}, 0.0F);
    b.add_bf16("mtp/layers/0/post_attention_norm", {H}, 0.0F);
    b.add_full_attn("mtp/layers/0/", H, HqD, HkD, D);
    if (is_moe) {
        b.add_moe_ffn("mtp/layers/0/", H, E, Ir, Is);
    } else {
        b.add_dense_mlp("mtp/layers/0/", H, I);
    }

    // DFlash1 (2 layers: 1 SWA + 1 Full) or DFlash2 (1 layer SWA + dynamic_grouped_conv + candidate_selector)
    const std::string dfp = dflash_v2 ? "dflash2" : "dflash";
    const std::uint32_t df_layers = dflash_v2 ? 1U : 2U;
    const auto captured           = opt.capture_all ? opt.layers : 2U;
    if (!opt.tied) {
        for (auto input : {std::string("text/final_hidden"), std::string("mtp/final_hidden"),
                           dfp + "/final_hidden"}) {
            b.uses.push_back({"text/output_head", input});
        }
    }
    if (opt.proposal) {
        b.uses.push_back({"proposal/head", "mtp/final_hidden"});
        b.uses.push_back({"proposal/head", dfp + "/final_hidden"});
    }
    b.uses.push_back({dfp + "/feature_projection", dfp + "/target_features"});
    b.add_bf16(dfp + "/feature_projection", {H, captured * H}, opt.zero_context ? 0.F : 0.02F);
    b.add_bf16(dfp + "/context_norm", {H}, 1.0F);
    b.add_bf16(dfp + "/final_norm", {H}, 1.0F);
    for (std::uint32_t l = 0; l < df_layers; ++l) {
        const std::string lp = dfp + "/layers/" + std::to_string(l) + "/";
        b.add_bf16(lp + "input_norm", {H}, 1.0F);
        b.add_bf16(lp + "post_attention_norm", {H}, 1.0F);
        b.projections(lp, "query_projection_input",
                      {"attention/query", "attention/key", "attention/value"});
        b.projections(lp, "attention_output", {"attention/output"});
        for (auto role : {"key", "value"}) {
            const auto alias = lp + "attention/context_" + role;
            b.uses.push_back({alias, dfp + "/context_input"});
            b.bindings.emplace_back(alias, "obj/" + lp + "attention/" + role);
        }
        b.add_bf16(lp + "attention/query", {HqD, H});
        b.add_bf16(lp + "attention/key", {HkD, H});
        b.add_bf16(lp + "attention/value", {HkD, H});
        b.add_bf16(lp + "attention/query_norm", {D}, 1.0F);
        b.add_bf16(lp + "attention/key_norm", {D}, 1.0F);
        b.add_bf16(lp + "attention/output", {H, HqD});
        b.add_dense_mlp(lp, H, I);
        if (dflash_v2) {
            b.projections(lp, "attention_conv_input", {"attention_conv/kernel_projection"});
            b.projections(lp, "mlp_conv_input", {"mlp_conv/kernel_projection"});
            const std::uint64_t G = H / 16;
            b.add_bf16(lp + "attention_conv/base_kernel", {2, 2, H});
            b.add_bf16(lp + "attention_conv/kernel_projection", {4 * G, H});
            b.add_bf16(lp + "mlp_conv/base_kernel", {2, 2, H});
            b.add_bf16(lp + "mlp_conv/kernel_projection", {4 * G, H});
        }
    }
    if (dflash_v2) {
        b.uses.push_back({dfp + "/candidate_selector/hidden_projection", dfp + "/final_hidden"});
        b.add_bf16(dfp + "/candidate_selector/hidden_projection", {256, H});
        b.add_bf16(dfp + "/candidate_selector/predecessor_codebook", {V, 256});
        b.add_bf16(dfp + "/candidate_selector/successor_codebook", {V, 256});
    }

    std::string text_cfg =
        std::string(R"("model_type":")") + (is_moe ? "qwen3_5_moe_text" : "qwen3_5_text") +
        R"(","hidden_size":512,"vocab_size":512,"num_hidden_layers":2,"max_position_embeddings":4096,"tie_word_embeddings":false,"rms_norm_eps":1e-6,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"rope_parameters":{"rope_theta":10000000.0,"partial_rotary_factor":0.25,"mrope_section":[11,11,10]},"linear_num_key_heads":4,"linear_key_head_dim":128,"linear_num_value_heads":8,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,"layer_types":["linear_attention","full_attention"],)" +
        (is_moe ? R"("num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":256,"shared_expert_intermediate_size":256)"
                : R"("intermediate_size":1024)");

    auto replace = [](std::string& str, std::string_view old, const std::string& value) {
        str.replace(str.find(old), old.size(), value);
    };
    if (is_moe) replace(text_cfg, R"("num_experts_per_tok":2)",
                        R"("num_experts_per_tok":)" + std::to_string(opt.experts_per_token));
    if (opt.tied) { replace(text_cfg, "false", "true"); }
    replace(text_cfg, "[11,11,10]", opt.axes);
    replace(text_cfg, "0.25", opt.factor);
    replace(text_cfg, "10000000.0", opt.theta);
    replace(text_cfg, R"("num_hidden_layers":2)",
            R"("num_hidden_layers":)" + std::to_string(opt.layers));
    std::string layers = R"(["linear_attention")";
    for (std::uint32_t i = 1; i < opt.layers; ++i) { layers += R"(,"full_attention")"; }
    replace(text_cfg, R"(["linear_attention","full_attention"])", layers + "]");

    std::string df_cfg =
        dflash_v2
            ? R"("dflash2":{"target":"text","config":{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","max_position_embeddings":4096,"num_hidden_layers":1,"intermediate_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"sliding_window":64,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0},"layer_types":["sliding_attention"],"dflash_config":{"target_layer_ids":[0,1],"mask_token_id":500,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}})"
            : R"("dflash":{"target":"text","config":{"architectures":["DFlashDraftModel"],"model_type":"qwen3","max_position_embeddings":4096,"num_hidden_layers":2,"intermediate_size":1024,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,"sliding_window":64,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0},"layer_types":["sliding_attention","full_attention"],"dflash_config":{"target_layer_ids":[0,1],"mask_token_id":500}}})";

    replace(df_cfg, "500", std::to_string(opt.mask_id));
    std::string targets = "[" + std::to_string(opt.first_capture);
    for (std::uint32_t i = 1; i < captured; ++i) {
        targets += "," + std::to_string(i + opt.first_capture);
    }
    replace(df_cfg, "[0,1]", targets + "]");
    b.add_resource("generation", opt.generation);
    b.add_resource("tokenizer", byte_tokenizer(opt.merge_id));
    b.add_resource("tokenizer_config", R"({"tokenizer_class":"Qwen2Tokenizer"})");
    std::string comps =
        R"("text":{"config":{)" + text_cfg +
        R"(},"resources":{"generation_config.json":"generation","tokenizer.json":"tokenizer","tokenizer_config.json":"tokenizer_config"})";
    if (opt.full_proposal) { comps += R"(,"proposal":{"domain":"full"})"; }
    comps += "}";
    if (opt.drafts) { comps += R"(,"mtp":{"config":)" + opt.mtp_config + "}," + df_cfg; }
    if (opt.edit) { opt.edit(b); }
    b.write_to(p, comps);
    return p;
}

struct SyntheticArtifact {
    std::filesystem::path path;
    ~SyntheticArtifact() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

model::KvQuantKind default_test_kv_quant() noexcept {
    return ops::common::target_capabilities().supports_attention_kv(
               context::KvQuantFormat::Fp8Group128Ue8m0, context::KvQuantFormat::Fp8Group128Ue8m0)
               ? model::KvQuantKind::Fp8G128
               : model::KvQuantKind::Int8G64;
}

model::ModelLoadOptions load_options(const SyntheticArtifact& file) {
    model::ModelLoadOptions opt{};
    opt.artifact_path          = file.path.string();
    opt.kv_quant               = default_test_kv_quant();
    opt.enable_graph           = false;
    opt.enable_vision          = false;
    opt.max_batch_size         = 2;
    opt.max_prefill_tokens     = 128;
    opt.max_context_tokens     = 256;
    opt.memory.kv_cache_budget = std::size_t{128} << 20;
    return opt;
}

model::StepCommand prefill_command(const model::ModelInstance& instance, std::uint32_t tokens,
                                   std::uint32_t slots = 1) {
    const auto& desc   = instance.descriptor();
    const auto& schema = desc.model_spec.context_schema;
    model::StepCommand cmd{};
    cmd.step_id   = 1;
    cmd.mode      = model::StepMode::Prefill;
    auto& w       = cmd.work.emplace_back();
    w.request_id  = 1;
    w.seq_id      = 1;
    w.table_row   = 0;
    w.token_count = tokens;
    w.input_tokens.assign(tokens, 7);
    w.zero_init_state  = true;
    w.dst_state_offset = 0;
    std::size_t cursor = slots * schema.state_image.value().stride_bytes;
    for (const auto& track : schema.paged_tracks) {
        const auto pages =
            (desc.effective_max_context_tokens + schema.block_tokens - 1) / schema.block_tokens;
        for (std::uint32_t page = 0; page < pages; ++page) {
            cmd.context_patch.device_page_writes.push_back({
                .track_id     = track.track_id,
                .table_row    = 0,
                .logical_page = page,
                .offset       = context::PageOffset256::from_bytes(cursor),
            });
            cursor += track.stride_bytes;
        }
    }
    REQUIRE(cursor <= desc.context_device_bytes);
    return cmd;
}

model::SequenceStepOutput run_step(model::ModelInstance& instance, const model::StepCommand& cmd,
                                   std::uint32_t approved = 0) {
    auto& backend = instance.execution_backend();
    model::CollectiveEnvelope envelope{};
    envelope.step_id = cmd.step_id;
    envelope.replica_commands.push_back(cmd);
    backend.submit_envelope(envelope);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
    std::vector<model::SequenceStepOutput> outputs;
    for (;;) {
        for (const auto& decision : backend.poll_decisions(0)) {
            REQUIRE(decision.requests.size() == 1);
            const auto& request = decision.requests.front();
            REQUIRE(request.proposed_drafts.size() >= approved);
            model::DecisionBatch answer{};
            answer.step_id  = decision.step_id;
            answer.stage    = decision.stage;
            auto& row       = answer.inputs.emplace_back();
            row.seq_id      = request.seq_id;
            row.request_id  = request.request_id;
            row.mask_active = true;
            row.approved_drafts.assign(request.proposed_drafts.begin(),
                                       request.proposed_drafts.begin() + approved);
            const auto domain = instance.descriptor().model_spec.vocab_size;
            const auto words  = (domain + 31) / 32;
            row.grammar_mask.resize((approved + 1) * words);
            for (auto draft : request.proposed_drafts) {
                REQUIRE(draft >= 0);
                REQUIRE(static_cast<std::uint32_t>(draft) < domain);
            }
            // Admit only the actual draft in each requested column, then a single bonus token.
            for (std::uint32_t col = 0; col <= approved; ++col) {
                const auto id = col == approved
                                    ? domain - 1
                                    : static_cast<std::uint32_t>(row.approved_drafts[col]);

                row.grammar_mask[col * words + id / 32] = 1U << (id % 32);
            }
            backend.submit_decisions(answer);
        }
        for (auto& result : backend.poll_outcomes(0)) {
            REQUIRE_MESSAGE(result.ok(), result.error);
            if (result.tokens_ready) { outputs = std::move(result.outputs); }
            if (result.device_retired) {
                REQUIRE(outputs.size() == 1);
                return std::move(outputs.front());
            }
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("step timed out");
        }
        std::this_thread::yield();
    }
}

void run_fullstack_exercise(bool is_moe, bool dflash_v2, model::KvQuantKind kv_kind) {
    const SyntheticArtifact file{build_synthetic_qwen35(is_moe, dflash_v2)};

    DeviceContext dev(0);
    auto exec = dev.compute_view();

    artifact::Reader reader(file.path);
    REQUIRE(is_qwen3_5_artifact(reader));
    const auto cfg = parse_config(reader);

    model::ParallelConfig pcfg{};
    const auto topo = model::build_topology(pcfg);
    const auto& rid = topo.rank(0);

    Qwen35LoadOptions lopts{};
    lopts.load_vision   = false;
    lopts.load_mtp      = true;
    lopts.load_dflash   = true;
    lopts.load_proposal = true;
    auto weights        = load_weights(reader, cfg, topo, 0, 0, exec, lopts);
    dev.synchronize(StreamDomain::Compute);
    REQUIRE(weights.mtp_proposal.indexed);

    ContextBuildOptions copts{};
    copts.kv_quant      = kv_kind;
    copts.block_tokens  = 64;
    copts.enable_mtp    = true;
    copts.enable_dflash = true;
    const auto ctx_layout = build_context_layout(cfg, topo, 0, copts);

    ParallelCommBindings comm{};
    std::unique_ptr<comm::MoeBackend> moe_be;
    if (is_moe) {
        const auto mspec = make_qwen35_moe_topology_spec(cfg, weights.layers[0].moe, rid, comm, 64);
        auto plug        = comm::MoeBackendRegistry::instance().select(mspec);
        REQUIRE(plug != nullptr);
        moe_be = plug->create(mspec);
        moe_be->prepare(mspec);
        comm.moe_backend = moe_be.get();
    }

    Qwen35TextExecutor text_exec(cfg, ctx_layout, weights, topo, 0, comm, 64, 4);
    Qwen35MtpExecutor mtp_exec(cfg, ctx_layout, weights, topo, 0, comm, 64, 4);
    common::dflash::DFlashExecutor dflash_exec(
        bind_dflash(cfg, ctx_layout, weights, topo, 0, comm));

    common::CoupledVocabConfig vcfg{};
    vcfg.vocab_size     = static_cast<std::int32_t>(weights.token_domain());
    vcfg.shard_begin    = 0;
    vcfg.shard_rows     = static_cast<std::int32_t>(cfg.text.vocab_size);
    vcfg.hidden_size    = static_cast<std::int32_t>(cfg.text.hidden_size);
    vcfg.max_batch      = 4;
    vcfg.max_width      = 8;
    vcfg.lm_head_qtype  = weights.output_head.weight.qtype;
    vcfg.lm_head_layout = weights.output_head.weight.layout;
    vcfg.policy         = weights.output_head.policy;
    common::CoupledVocabExecutor vocab_exec(vcfg);

    const std::size_t ws_bytes =
        std::max({text_exec.workspace_bytes(64, 4), mtp_exec.workspace_bytes(64, 4),
                  dflash_exec.workspace_bytes(64, 4), common::CoupledVocabExecutor::workspace_bytes(vcfg)}) +
        (std::size_t{4} << 20);
    DeviceBuffer ws_dev(0, ws_bytes);
    WorkspaceArena ws(ws_dev.span());

    FixedAuxPoolSpec aux_spec{};
    aux_spec.schema            = ctx_layout.compiled;
    aux_spec.max_active_seqs   = 4;
    aux_spec.max_logical_pages = 4;
    const auto aux_plan        = plan_fixed_aux_pool(aux_spec);
    DeviceBuffer aux_dev(0, aux_plan.device_bytes);
    FixedAuxPool aux_pool(aux_plan, aux_dev.span());
    DeviceBuffer arena_dev(0, std::size_t{16} << 20);
    zero_device_bytes_kernel_async(arena_dev.span(), exec);

    // Populate page table: seq 0 -> page 0 on all tracks
    for (std::uint32_t tr = 0; tr < ctx_layout.compiled.paged_tracks.size(); ++tr) {
        std::int32_t zero_off = static_cast<std::int32_t>(tr * (std::size_t{2} << 20) / 256);
        auto pt = aux_pool.device_page_table_span(tr);
        copy_bytes(pt.subspan(0, 4),
                   ConstMemorySpan(reinterpret_cast<const std::byte*>(&zero_off), 4, MemoryKind::Cpu),
                   exec);
    }

    const std::int32_t H = static_cast<std::int32_t>(cfg.text.hidden_size);
    const std::int32_t N = 12;
    std::vector<std::int32_t> h_ids(N), h_pos(N);
    for (std::int32_t i = 0; i < N; ++i) { h_ids[i] = 10 + i; h_pos[i] = i; }
    std::array<std::int32_t, 2> h_cu{0, N};
    std::int32_t h_row = 0;
    std::int64_t h_src = static_cast<std::int64_t>(context::kInvalidByteOffset);
    std::int64_t h_dst = static_cast<std::int64_t>(std::size_t{8} << 20);

    DeviceBuffer d_ids(0, N * 4), d_pos(0, N * 4), d_cu(0, 8), d_row(0, 4), d_sst(0, 8), d_dst(0, 8);
    copy_bytes(d_ids.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(h_ids.data()), N * 4, MemoryKind::Cpu), exec);
    copy_bytes(d_pos.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(h_pos.data()), N * 4, MemoryKind::Cpu), exec);
    copy_bytes(d_cu.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(h_cu.data()), 8, MemoryKind::Cpu), exec);
    copy_bytes(d_row.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_row), 4, MemoryKind::Cpu), exec);
    copy_bytes(d_sst.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_src), 8, MemoryKind::Cpu), exec);
    copy_bytes(d_dst.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_dst), 8, MemoryKind::Cpu), exec);

    ops::StateImageBatchView sv{arena_dev.span(), Tensor(d_sst.span(), DType::I64, {1}),
                                Tensor(d_dst.span(), DType::I64, {1}),
                                ctx_layout.compiled.device_state_bytes, 1};
    auto main_kv = ctx_layout.bind_paged_track(ctx_layout.main_kv_track_id, arena_dev.span(), aux_pool);
    auto mtp_kv  = ctx_layout.bind_paged_track(ctx_layout.mtp_kv_track_id, arena_dev.span(), aux_pool);
    ops::PagedKvTrackView df_full{};
    const ops::PagedKvTrackView* df_full_ptr = nullptr;
    if (ctx_layout.dflash_full_kv_track_id != UINT32_MAX) {
        df_full     = ctx_layout.bind_paged_track(ctx_layout.dflash_full_kv_track_id, arena_dev.span(), aux_pool);
        df_full_ptr = &df_full;
    }

    // 1. Ragged Prefill + DFlash capture + Sample
    {
        auto sc = ws.scope();
        RaggedTextStepInput rin{};
        rin.token_ids          = Tensor(d_ids.span(), DType::I32, {N});
        rin.positions          = Tensor(d_pos.span(), DType::I32, {N});
        rin.batch.cu_seqlens   = Tensor(d_cu.span(), DType::I32, {2});
        rin.batch.table_rows   = Tensor(d_row.span(), DType::I32, {1});
        rin.batch.positions    = Tensor(d_pos.span(), DType::I32, {N});
        rin.batch.num_seqs     = 1;
        rin.batch.total_tokens = N;
        rin.batch.max_seqlen   = N;
        rin.main_kv            = main_kv;
        rin.state              = sv;
        rin.dflash_captures    = ws.alloc_tensor(DType::BF16, {2 * H, N});
        Tensor norm_h          = ws.alloc_tensor(DType::BF16, {H, N});
        Tensor raw_h           = ws.alloc_tensor(DType::BF16, {H, N});
        text_exec.forward_ragged(rin, norm_h, &raw_h, ws, exec);
        dflash_exec.materialize_ragged(rin.dflash_captures, rin.batch, sv, df_full_ptr, ws, exec);

        Tensor last_h(norm_h.memory_span().subspan(static_cast<std::size_t>(N - 1) * H * 2U, H * 2U),
                      DType::BF16, {H, 1});
        Tensor out_tok = ws.alloc_tensor(DType::I32, {1});
        Tensor live1   = ws.alloc_tensor(DType::I32, {1});
        std::int32_t one = 1;
        copy_bytes(live1.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&one), 4, MemoryKind::Cpu), exec);
        ops::SamplingRowDesc row{};
        DeviceBuffer desc(0, sizeof(row));
        desc.copy_from_host(&row, sizeof(row));
        common::SamplingBatchView batch;
        batch.rows_all_dev = batch.rows_local_dev =
            reinterpret_cast<const ops::SamplingRowDesc*>(desc.data());
        batch.live_rows_all = batch.live_rows_local = batch.valid_columns_all = live1;
        batch.positions_all = batch.positions_local = rin.positions.slice(0, N - 1, 1);
        vocab_exec.sample_step(last_h, weights.output_head.weight, batch,
                               ops::SamplePurpose::Prefill, out_tok, {}, ws, exec);
        std::int32_t tok0 = -1;
        copy_bytes(MemorySpan(reinterpret_cast<std::byte*>(&tok0), 4, MemoryKind::Cpu),
                   out_tok.const_memory_span(), exec);
        dev.synchronize(StreamDomain::Compute);
        CHECK(tok0 >= 0);
        CHECK(tok0 < 257);
    }

    // 2. SpecVerify (W=4) with MTP propose + ReplaySSM record/fold + DFlash propose!
    {
        auto sc = ws.scope();
        copy_bytes(d_sst.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_dst), 8, MemoryKind::Cpu), exec);
        const std::int32_t W = 4, K = 3;
        std::int32_t h_anc = 42, h_p = N, h_ext = K, h_vc = W, h_lv = 1;
        Tensor d_anc = ws.alloc_tensor(DType::I32, {1});
        Tensor d_fp  = ws.alloc_tensor(DType::I32, {1});
        Tensor d_ext = ws.alloc_tensor(DType::I32, {1});
        Tensor d_vc  = ws.alloc_tensor(DType::I32, {1});
        Tensor d_lv  = ws.alloc_tensor(DType::I32, {1});
        copy_bytes(d_anc.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_anc), 4, MemoryKind::Cpu), exec);
        copy_bytes(d_fp.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_p), 4, MemoryKind::Cpu), exec);
        copy_bytes(d_ext.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_ext), 4, MemoryKind::Cpu), exec);
        copy_bytes(d_vc.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_vc), 4, MemoryKind::Cpu), exec);
        copy_bytes(d_lv.memory_span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_lv), 4, MemoryKind::Cpu), exec);

        // MTP propose 1 draft token via indexed proposal head
        Tensor cond_h = ws.alloc_tensor(DType::BF16, {H, 1});
        ops::gather_state_field(sv, ctx_layout.state_field(ctx_layout.continuation_field_idx), 0, d_lv, cond_h, exec);
        Tensor mtp_norm = ws.alloc_tensor(DType::BF16, {H, 1});
        MtpStepInput min{};
        min.token_ids         = d_anc.view({1, 1});
        min.conditioning      = cond_h;
        min.embedding_enabled = d_lv;
        min.positions         = d_fp.view({1, 1});
        min.valid_columns     = d_lv;
        min.table_rows        = Tensor(d_row.span(), DType::I32, {1});
        min.mtp_kv            = mtp_kv;
        mtp_exec.forward_batched(min, mtp_norm, nullptr, ws, exec);
        Tensor mtp_tok = ws.alloc_tensor(DType::I32, {1});
        mtp_exec.propose_top1(mtp_norm, vocab_exec, d_fp, d_lv, model::ProposalHeadMode::Dedicated,
                              mtp_tok, ws, exec);

        // DFlash1/DFlash2 propose K=3 block
        Tensor drafts_kb = ws.alloc_tensor(DType::I32, {K, 1});
        DFlashProposeInput din{};
        din.anchors              = d_anc;
        din.frontiers            = d_fp;
        din.valid_columns        = d_vc;
        din.table_rows           = Tensor(d_row.span(), DType::I32, {1});
        din.live_rows            = d_lv;
        din.state                = sv;
        if (df_full_ptr != nullptr) { din.full_kv = df_full; }
        ops::SamplingRowDesc h_sc{};
        h_sc.temperature = 0.0F;
        DeviceBuffer d_sc(0, sizeof(ops::SamplingRowDesc));
        copy_bytes(d_sc.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_sc), sizeof(h_sc), MemoryKind::Cpu), exec);
        const auto* d_sc_ptr = reinterpret_cast<const ops::SamplingRowDesc*>(d_sc.data());
        din.block_width      = W;
        din.proposal_head    = model::ProposalHeadMode::Dedicated;
        din.sampling_rows    = d_sc_ptr;
        DFlashProposeOutputs dout{};
        dout.drafts = drafts_kb;
        Tensor cids{}, pq{}, conf{};
        if (dflash_v2) {
            cids               = ws.alloc_tensor(DType::I32, {16, K, 1});
            pq                 = ws.alloc_tensor(DType::FP32, {16, K, 1});
            conf               = ws.alloc_tensor(DType::FP32, {K, 1});
            dout.candidate_ids = cids;
            dout.proposal_q    = pq;
            dout.confidence    = conf;
        }
        dflash_exec.propose_block(din, vocab_exec, dout, ws, exec);

        // Target SpecVerify with ReplaySSM record + Verify/Accept + ReplaySSM Fold!
        ops::LinearReplayRecordSpec rspec{};
        rspec.layers          = static_cast<std::int32_t>(ctx_layout.local_gdn_layers);
        rspec.record_capacity = 4;
        rspec.width           = W;
        rspec.conv_channels   = static_cast<std::int32_t>(ctx_layout.local_gdn_conv_ch);
        rspec.geometry        = ops::LinearAttentionGeometry{128, 128, 4, 8};
        rspec.normalize_qk    = true;
        const auto rlay       = ops::plan_linear_replay_records(rspec);
        DeviceBuffer rbuf(0, rlay.total_bytes);
        auto rview = ops::bind_linear_replay_records(rbuf.span(), rlay);

        Tensor v_ids = ws.alloc_tensor(DType::I32, {W, 1});
        Tensor v_pos = ws.alloc_tensor(DType::I32, {W, 1});
        ops::prepare_verify_inputs(d_anc, drafts_kb, d_fp, d_ext, v_ids, v_pos, exec);

        Tensor norm_wb = ws.alloc_tensor(DType::BF16, {H, W});
        BatchedTextStepInput bin{};
        bin.token_ids      = v_ids;
        bin.positions      = v_pos;
        bin.valid_columns  = d_vc;
        bin.table_rows     = Tensor(d_row.span(), DType::I32, {1});
        bin.main_kv        = main_kv;
        bin.state          = sv;
        bin.replay_records = &rview;
        text_exec.forward_batched(bin, norm_wb, ws, exec);

        Tensor lic_tok = ws.alloc_tensor(DType::I32, {W, 1});
        Tensor lic_cnt = ws.alloc_tensor(DType::I32, {1});
        common::SamplingBatchView batch;
        batch.rows_all_dev = batch.rows_local_dev = d_sc_ptr;
        batch.live_rows_all = batch.live_rows_local = d_lv;
        batch.valid_columns_all                     = d_vc;
        batch.positions_all = batch.positions_local = d_fp;
        vocab_exec.verify_and_accept(norm_wb, weights.output_head.weight, batch, drafts_kb, d_ext,
                                     lic_tok, lic_cnt, ws, exec, dflash_v2 ? cids : Tensor{},
                                     dflash_v2 ? pq : Tensor{});
        text_exec.fold_speculative_state(rview, sv, lic_cnt, exec);
        dev.synchronize(StreamDomain::Compute);

        std::int32_t cnt = 0;
        copy_bytes(MemorySpan(reinterpret_cast<std::byte*>(&cnt), 4, MemoryKind::Cpu),
                   lic_cnt.const_memory_span(), exec);
        CHECK(cnt >= 1);
        CHECK(cnt <= W);
    }
}

} // namespace

TEST_CASE("Text-only startup audits the ledger with and without warmup") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false)};
    for (const bool warmup : {false, true}) {
        CAPTURE(warmup);
        auto options = load_options(file);
        options.enable_warmup = warmup;
        options.enable_vision = true;
        options.memory.media_cache_bytes = std::size_t{64} << 20;
        auto instance = create_qwen3_5_instance(options);
        if (warmup) (void)instance->warmup(model::ModelWarmupOptions{});
        const auto& descriptor = instance->descriptor();
        CHECK_FALSE(descriptor.vision_enabled);
        CHECK(descriptor.memory_report.node_media_cache_bytes == 0U);
        CHECK(descriptor.memory_report.post_warmup_reconciled);
        CHECK(descriptor.memory_report.zone3_device_bytes == options.memory.kv_cache_budget);
        if (!warmup) CHECK(descriptor.memory_report.warmup_driver_growth_dev == 0);
    }
}

TEST_CASE("Synthetic Qwen3.5 Dense + FP8 KV + MTP + DFlash2 full-stack") {
    run_fullstack_exercise(/*is_moe=*/false, /*dflash_v2=*/true, model::KvQuantKind::Fp8G128);
}

TEST_CASE("Synthetic Qwen3.5 MoE + INT8 KV + MTP + DFlash1 full-stack") {
    run_fullstack_exercise(/*is_moe=*/true, /*dflash_v2=*/false, default_test_kv_quant());
}

TEST_CASE("Qwen3.5 rejects explicit non-Auto PLE placement and companion n-gram override fail-fast") {
    const SyntheticArtifact synth{build_synthetic_qwen35(/*is_moe=*/false, /*dflash_v2=*/false)};
    for (const auto placement :
         {model::NgramPlacement::Device, model::NgramPlacement::Host, model::NgramPlacement::Disk}) {
        CAPTURE(placement);
        model::ModelLoadOptions opt{};
        opt.artifact_path = synth.path.string();
        opt.ngram_placement = placement;
        CHECK_THROWS_AS((void)models::qwen3_5::create_qwen3_5_instance(opt), std::invalid_argument);
    }
    {
        model::ModelLoadOptions opt{};
        opt.artifact_path       = synth.path.string();
        opt.ngram_artifact_path = "/tmp/nonexistent-ngram-override.ninfer";
        CHECK_THROWS_WITH_AS((void)models::qwen3_5::create_qwen3_5_instance(opt),
                             doctest::Contains("--ngram-artifact"), std::invalid_argument);
    }
}

TEST_CASE("Qwen3.5 rejects missing draft components, invalid geometry and invalid token IDs") {
    using Kind = model::SpeculativeKind;

    struct Case {
        const char* rejected_field;
        SynthOptions options;
        Kind kind = Kind::None;
    };

    for (const auto& test : std::array{
             Case{"mtp", {.drafts = false}, Kind::Mtp},
             Case{"dflash", {.drafts = false}, Kind::DFlash},
             Case{"dedicated", {.proposal = false}, Kind::Mtp},
             Case{"dedicated", {.proposal = false}, Kind::DFlash},
             Case{"proposal ID", {.invalid_index = true}, Kind::Mtp},
             Case{"tokenizer", {.merge_id = 257}},
             Case{"tokenizer", {.merge_id = 512}},
             Case{"EOS", {.generation = "{}"}},
             Case{"EOS", {.generation = R"({"eos_token_id":[12,257]})"}},
             Case{"mrope_section", {.axes = "[11,10,10]"}},
             Case{"mrope_section", {.axes = "[-1,22,11]"}},
             Case{"hidden_size", {.mtp_config = R"({"hidden_size":256})"}},
             Case{"num_attention_heads", {.mtp_config = R"({"num_attention_heads":8})"}},
             Case{"num_key_value_heads", {.mtp_config = R"({"num_key_value_heads":4})"}},
             Case{"head_dim", {.mtp_config = R"({"head_dim":128})"}},
         }) {
        CAPTURE(test.kind);
        CAPTURE(test.options.mtp_config);
        CAPTURE(test.options.generation);
        CAPTURE(test.options.axes);
        const SyntheticArtifact file{build_synthetic_qwen35(false, false, test.options)};
        auto opt        = load_options(file);
        opt.speculative = test.kind;
        CHECK_THROWS_WITH_AS(static_cast<void>(create_qwen3_5_instance(opt)),
                             doctest::Contains(test.rejected_field),
                             std::invalid_argument);
    }
}

TEST_CASE("Qwen3.5 rejects incompatible collectives and capture before attempting rendezvous") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false)};
    auto opt              = load_options(file);
    opt.speculative       = model::SpeculativeKind::DFlash;
    opt.parallel.pcp_size = 2;
    CHECK_THROWS_WITH_AS(static_cast<void>(create_qwen3_5_instance(opt)),
                         doctest::Contains("full-attention DFlash"), std::invalid_argument);

    opt                   = load_options(file);
    opt.index_cache_quant = model::KvQuantKind::Fp8G128;
    CHECK_THROWS_WITH_AS(static_cast<void>(create_qwen3_5_instance(opt)),
                         doctest::Contains("--index-cache-quant"), std::invalid_argument);
}

TEST_CASE("Qwen3.5 pipeline stages share the tied vocabulary shard without repeating embedding") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.tied = true})};
    artifact::Reader reader(file.path);
    const auto cfg = parse_config(reader);
    DeviceContext device(0);
    const auto exec = device.compute_view();
    model::ParallelConfig pc{};
    pc.pp_size          = 2;
    pc.tp_size          = 2;
    pc.vocab_tp_size    = 2;
    pc.stage_layers     = {{0, 1}, {1, 2}};
    const auto topology = model::build_topology(pc);
    for (const bool draft : {false, true}) {
        Qwen35LoadOptions opts{};
        opts.load_mtp      = draft;
        opts.load_dflash   = false;
        opts.load_proposal = false;
        for (std::uint32_t shard = 0; shard < 2; ++shard) {
            CAPTURE(shard);
            CAPTURE(draft);
            auto stem = load_weights(reader, cfg, topology, shard, 0, exec, opts);
            auto head = load_weights(reader, cfg, topology, shard + 2, 0, exec, opts);
            REQUIRE(stem.owns_embedding);
            CHECK_FALSE(stem.owns_lm_head);
            CHECK_FALSE(head.owns_embedding);
            REQUIRE(head.owns_lm_head);
            REQUIRE(head.vocab_shard_begin == static_cast<int>(shard * 256));
            REQUIRE(head.vocab_shard_rows == 256);
            const auto& w = head.output_head.weight;
            REQUIRE(w.qdata != nullptr);
            REQUIRE(w.n == 256);
            REQUIRE(w.k == 512);
            const auto read = [&](const Weight& weight, std::int32_t first_row) {
                REQUIRE(weight.k == w.k);
                REQUIRE(first_row + head.vocab_shard_rows <= weight.n);
                const auto offset = static_cast<std::size_t>(first_row) * w.k;
                std::vector<std::uint16_t> values(static_cast<std::size_t>(w.n) * w.k);
                const auto bytes = values.size() * sizeof(std::uint16_t);
                const auto* src  = static_cast<const std::uint16_t*>(weight.qdata) + offset;
                copy_bytes({reinterpret_cast<std::byte*>(values.data()), bytes, MemoryKind::Cpu},
                           {reinterpret_cast<const std::byte*>(src), bytes, weight.memory_kind,
                            weight.device_id},
                           exec);
                return values;
            };
            const auto expected = read(stem.token_embedding, head.vocab_shard_begin);
            CHECK(expected.front() != 0);
            if (w.prepared.storage_tag == 0U) {
                const auto rows = read(w, 0);
                CHECK(rows == expected);
            } else {
                constexpr int probe_cols = 4;
                std::vector<std::uint16_t> x_host(static_cast<std::size_t>(w.k) * probe_cols);
                for (int c = 0; c < probe_cols; ++c) {
                    for (int k_i = 0; k_i < w.k; ++k_i) {
                        const float v = ((k_i + 7 * c) % 13 == 0) ? 1.0F
                                      : ((k_i + 3 * c) % 17 == 0) ? -0.5F
                                                                  : 0.0F;
                        x_host[static_cast<std::size_t>(c) * w.k + k_i] = f32_to_bf16(v);
                    }
                }
                DeviceBuffer x_dev(0, x_host.size() * sizeof(std::uint16_t));
                DeviceBuffer y_dev(0, static_cast<std::size_t>(w.n) * probe_cols * sizeof(std::uint16_t));
                copy_bytes(x_dev.span(),
                           {reinterpret_cast<const std::byte*>(x_host.data()), x_dev.size()}, exec);
                Tensor x_t(x_dev.span(), DType::BF16, {w.k, probe_cols});
                Tensor y_t(y_dev.span(), DType::BF16, {w.n, probe_cols});
                DeviceBuffer ws_dev(0, 4U * 1024U * 1024U);
                WorkspaceArena ws(ws_dev.span());
                ops::linear(x_t, w, y_t, ops::ActivationPolicy::A16Only, ws, exec);
                device.synchronize();
                std::vector<std::uint16_t> y_host(static_cast<std::size_t>(w.n) * probe_cols);
                copy_bytes({reinterpret_cast<std::byte*>(y_host.data()), y_dev.size(), MemoryKind::Cpu},
                           ConstMemorySpan{y_dev.data(), y_dev.size(), MemoryKind::Device, 0}, exec);
                auto bf16_f32 = [](std::uint16_t bits) -> float {
                    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
                };
                float max_err = 0.0F;
                for (int c = 0; c < probe_cols; ++c) {
                    for (int r = 0; r < w.n; ++r) {
                        float acc = 0.0F;
                        for (int k_i = 0; k_i < w.k; ++k_i) {
                            acc += bf16_f32(expected[static_cast<std::size_t>(r) * w.k + k_i]) *
                                   bf16_f32(x_host[static_cast<std::size_t>(c) * w.k + k_i]);
                        }
                        const float got = bf16_f32(y_host[static_cast<std::size_t>(c) * w.n + r]);
                        max_err = std::max(max_err, std::abs(got - acc));
                    }
                }
                CHECK(max_err <= 1e-2F);
            }
            if (draft) {
                CHECK(expected == read(head.mtp_token_embedding, head.vocab_shard_begin));
            }
        }
    }
}

TEST_CASE("Qwen3.5 host experts are ready in local banks on a late pipeline stage") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false, {.layers = 22})};
    artifact::Reader reader(file.path);
    const auto cfg = parse_config(reader);
    DeviceContext device(0);
    model::ParallelConfig pc{};
    pc.pp_size          = 2;
    pc.stage_layers     = {{0, 20}, {20, 22}};
    const auto topology = model::build_topology(pc);
    Qwen35LoadOptions opts{};
    opts.load_mtp = opts.load_dflash = opts.load_proposal = false;
    opts.offload_moe_experts                              = true;
    auto stage = load_weights(reader, cfg, topology, 1, 0, device.compute_view(), opts);
    device.synchronize();
    REQUIRE(stage.layers.size() == 2);
    REQUIRE(stage.layers[0].global_layer_idx == 20);
    REQUIRE(stage.layers[1].global_layer_idx == 21);
    StartupMemoryPlanner planner(device_memory_snapshot(0), MemoryPolicyConfig{},
                                 probe_device_memory_profile(0));
    constexpr std::size_t entry_bytes = 3 * 512 * 256 * sizeof(std::uint16_t);
    CHECK_THROWS_AS(StageExpertCache(stage, device, planner, entry_bytes - 1),
                    std::invalid_argument);
    StageExpertCache local(stage, device, planner, 5 * entry_bytes + 255);
    auto& cache      = local.cache();
    const auto usage = cache.usage();
    CHECK(usage.ready_cache_bytes == 5 * entry_bytes);
    CHECK(usage.in_flight_bytes == 0);
    CHECK(cache.uploaded_bytes() >= 5 * entry_bytes);
    CHECK_FALSE(cache.has_pending_uploads());
    CHECK(stage.layers[0].moe.offload_bank != stage.layers[1].moe.offload_bank);
    for (const auto& layer : stage.layers) {
        std::vector<ExpertKey> ready;
        cache.ready_keys(layer.moe.offload_bank, ready);
        REQUIRE(ready.size() >= 2);
        REQUIRE(ready.size() <= 3);
        CHECK(cache.view(layer.moe.offload_bank).count == 8);
        const auto use = cache.acquire(ready, device.compute_view());
        REQUIRE(use.has_value());
        cache.release(*use, device.compute_view());
    }
    device.synchronize();
    // Submit a real last-stage decode with a supplied pipeline activation. This also
    // exercises the bank ID passed by the text executor to the host-offload backend.
    ContextBuildOptions ctx_opts{};
    ctx_opts.kv_quant = default_test_kv_quant();
    const auto layout = build_context_layout(cfg, topology, 1, ctx_opts);
    ParallelCommBindings groups{};
    const auto spec = make_qwen35_moe_topology_spec(cfg, stage.layers.front().moe, topology.rank(1),
                                                    groups, 1, true, &device, &cache);
    auto plugin     = comm::MoeBackendRegistry::instance().select(spec);
    REQUIRE(plugin != nullptr);
    auto backend = plugin->create(spec);
    backend->prepare(spec);
    groups.moe_backend = backend.get();
    Qwen35TextExecutor text(cfg, layout, stage, topology, 1, groups, 1, 1);
    DeviceBuffer storage(0, text.workspace_bytes(1, 1));
    WorkspaceArena ws(storage.span());
    FixedAuxPoolSpec aux{};
    aux.schema            = layout.compiled;
    aux.max_active_seqs   = 1;
    aux.max_logical_pages = 1;
    const auto plan       = plan_fixed_aux_pool(aux);
    DeviceBuffer tables(0, plan.device_bytes);
    FixedAuxPool pool(plan, tables.span());
    const auto exec = device.compute_view();
    zero_device_bytes_kernel_async(tables.span(), exec); // row 0 points to page 0 at arena offset 0
    DeviceBuffer pages(0, layout.compiled.paged_tracks.at(layout.main_kv_track_id).stride_bytes);
    DeviceBuffer io(0, 4096);
    WorkspaceArena inputs(io.span());
    Tensor zero              = inputs.alloc_tensor(DType::I32, {1});
    Tensor one               = inputs.alloc_tensor(DType::I32, {1});
    const std::int32_t valid = 1;
    zero_device_bytes_kernel_async(zero.memory_span(), exec);
    copy_bytes(one.memory_span(),
               {reinterpret_cast<const std::byte*>(&valid), sizeof(valid), MemoryKind::Cpu}, exec);
    BatchedTextStepInput in{};
    in.token_ids          = zero.view({1, 1});
    in.positions          = zero.view({1, 1});
    in.valid_columns      = one;
    in.table_rows         = zero;
    in.main_kv            = layout.bind_paged_track(layout.main_kv_track_id, pages.span(), pool);
    in.external_pp_io     = true;
    in.external_hidden_in = inputs.alloc_tensor(DType::BF16, {512, 1});
    // Zero activation and bias-free projections have a zero output regardless of routing.
    zero_device_bytes_kernel_async(in.external_hidden_in.memory_span(), exec);
    auto norm = inputs.alloc_tensor(DType::BF16, {512, 1});
    text.forward_batched(in, norm, ws, exec);
    std::array<std::uint16_t, 512> result{};
    copy_bytes({reinterpret_cast<std::byte*>(result.data()), sizeof(result), MemoryKind::Cpu},
               norm.const_memory_span(), exec);
    CHECK(
        std::all_of(result.begin(), result.end(), [](auto bits) { return (bits & 0x7fff) == 0; }));
}

TEST_CASE("Qwen3.5 long prefill keeps capture buffers live and excludes padded logits") {
    using Kind = model::SpeculativeKind;
    for (const auto kind : {Kind::Mtp, Kind::DFlash}) {
        CAPTURE(kind);
        const SyntheticArtifact file{build_synthetic_qwen35(
            false, kind == Kind::DFlash,
            {.full_proposal = true, .padded_logits = true, .capture_all = true, .layers = 6})};
        auto opt                   = load_options(file);
        opt.max_prefill_tokens     = 4096;
        opt.max_context_tokens     = 4096;
        opt.memory.kv_cache_budget = 256U << 20;
        opt.speculative            = kind;
        opt.draft_tokens           = 3;
        auto instance              = create_qwen3_5_instance(opt);
        const auto& desc           = instance->descriptor();
        REQUIRE(desc.model_spec.vocab_size == 257U);
        CHECK(desc.local_mask_word_count == 9U);
        auto cmd = prefill_command(*instance, opt.max_prefill_tokens);
        cmd.work.front().sampling.return_logprobs = true;
        cmd.work.front().sampling.top_logprobs    = 4;
        const auto out                            = run_step(*instance, cmd);
        REQUIRE(out.token_logprobs.size() == 1);
        const auto& lp = out.token_logprobs.front();
        CHECK(lp.token_id >= 0);
        CHECK(lp.token_id < 257);
        CHECK(lp.logprob == doctest::Approx(-std::log(257.F)).epsilon(1.e-4));
        REQUIRE(lp.top_logprobs.size() == 4);
        for (const auto& [id, score] : lp.top_logprobs) {
            CHECK(id >= 0);
            CHECK(id < 257);
            CHECK(score == doctest::Approx(-std::log(257.F)).epsilon(1.e-4));
        }

        // Also exercise the separate full-domain dedicated proposal head. The grammar
        // handshake exposes every proposed ID before any target verification decision.
        auto short_prompt    = prefill_command(*instance, 12);
        short_prompt.step_id = 2;
        const auto prompt    = run_step(*instance, short_prompt);
        REQUIRE(prompt.generated_tokens.size() == 1);
        model::StepCommand verify{};
        verify.step_id       = 3;
        verify.mode          = model::StepMode::SpeculativeVerify;
        verify.verify_width  = 1 + opt.draft_tokens;
        auto& row            = verify.work.emplace_back();
        row.seq_id           = 1;
        row.request_id       = 1;
        row.kind             = model::SequenceWorkKind::SpecVerify;
        row.table_row        = 0;
        row.token_offset     = 12;
        row.token_count      = verify.verify_width;
        row.input_tokens     = {prompt.generated_tokens.front()};
        row.draft_budget     = opt.draft_tokens;
        row.has_grammar_mask = true;
        row.src_state_offset = row.dst_state_offset = 0;
        auto result                                 = run_step(*instance, verify);
        REQUIRE(result.generated_tokens.size() == 1);
        CHECK(result.generated_tokens.front() == 256);
    }
}

TEST_CASE("Qwen3.5 DFlash snapshots retain the full history at the intermediate block boundary") {
    // Zero context projection gives an independent exact mathematical reference for new K and V.
    // Pre-existing slots carry distinct finite values per position, head and plane.
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, false, {.proposal = false, .zero_context = true, .padded_logits = true})};
    auto opt          = load_options(file);
    opt.speculative   = model::SpeculativeKind::DFlash;
    opt.proposal_head = model::ProposalHeadMode::Main;
    opt.draft_tokens  = 4;
    opt.enable_graph  = true;
    auto instance     = create_qwen3_5_instance(opt);
    DeviceContext device(0);
    const auto exec              = device.compute_view();
    const auto& schema           = instance->descriptor().model_spec.context_schema;
    const auto& image            = schema.state_image.value();
    const auto arena             = instance->device_arena()->span();
    const auto stride            = image.stride_bytes;
    const auto checkpoint        = 2 * stride;
    const auto boundary          = 2 * schema.block_tokens;
    constexpr std::size_t window = 64, heads = 2, dim = 256;
    std::vector<context::CompiledStateFieldLayout> rings;
    for (const auto& field : image.fields) {
        if (field.spec.name == "dflash_swa_k" || field.spec.name == "dflash_swa_v") {
            REQUIRE(field.total_bytes == heads * window * dim * 2);
            rings.push_back(field);
        }
    }
    REQUIRE(rings.size() == 2);
    auto run_id = model::StepId{1};
    for (const auto cap : {1U, 2U}) {
        const auto start = boundary - cap;
        for (std::uint32_t accepted = 0; accepted <= opt.draft_tokens; ++accepted) {
            CAPTURE(cap);
            CAPTURE(accepted);
            const auto live   = accepted % 2 ? stride : 0;
            auto pre          = prefill_command(*instance, start, 3);
            pre.step_id       = run_id++;
            const auto prompt = run_step(*instance, pre);
            REQUIRE(prompt.generated_tokens.size() == 1);
            REQUIRE(prompt.generated_tokens.front() >= 0);
            REQUIRE(prompt.generated_tokens.front() < 257);

            auto history = [&](const auto& field, std::uint32_t end) {
                std::vector<std::uint16_t> values(heads * window * dim);
                for (auto pos = end - window; pos < end; ++pos) {
                    for (std::size_t head = 0; head < heads; ++head) {
                        const auto tag = (field.spec.dtype == DType::BF16 ? 0x3e00U : 0x3400U) +
                                         head * 128 + pos;
                        const auto index = (head * window + pos % window) * dim;
                        std::fill_n(values.begin() + index, dim, pos < start ? tag : 0U);
                    }
                }
                return values;
            };
            for (const auto& field : rings) {
                const auto initial = history(field, start);
                copy_bytes(arena.subspan(field.offset_bytes, field.total_bytes),
                           {reinterpret_cast<const std::byte*>(initial.data()), field.total_bytes,
                            MemoryKind::Cpu},
                           exec);
            }
            model::StepCommand cmd{};
            cmd.mode              = model::StepMode::SpeculativeVerify;
            cmd.step_id           = run_id++;
            cmd.verify_width      = opt.draft_tokens + 1;
            cmd.use_graph         = (cap == 1);
            cmd.graph_bucket_rows = 1;
            auto& w               = cmd.work.emplace_back();
            w.kind                = model::SequenceWorkKind::SpecVerify;
            w.seq_id = w.request_id = 1;
            w.token_offset          = start;
            w.token_count           = cmd.verify_width;
            w.input_tokens          = {prompt.generated_tokens.front()};
            w.draft_budget          = opt.draft_tokens;
            w.table_row             = 0;
            w.src_state_offset      = 0;
            w.dst_state_offset      = live;
            w.has_grammar_mask      = true;
            cmd.spec_capture_targets.push_back({.work_index         = 0,
                                                .cap_cols           = cap,
                                                .src_state_offset   = 0,
                                                .live_state_offset  = live,
                                                .dst_state_offset   = checkpoint,
                                                .target_block_index = 1});
            const auto out = run_step(*instance, cmd, accepted);
            REQUIRE(out.accepted_drafts == accepted);
            REQUIRE(out.generated_tokens.size() == accepted + 1);
            CHECK(out.generated_tokens.back() == 256);

            const auto frontier = start + accepted + 1;
            auto check_history  = [&](std::size_t offset, std::uint32_t end) {
                for (const auto& field : rings) {
                    CAPTURE(field.spec.name);
                    CAPTURE(end);
                    auto expected = history(field, end);
                    std::vector<std::uint16_t> actual(expected.size());
                    copy_bytes({reinterpret_cast<std::byte*>(actual.data()), field.total_bytes,
                                MemoryKind::Cpu},
                                arena.subspan(offset + field.offset_bytes, field.total_bytes), exec);
                    // Both signed zeros represent the same newly projected value.
                    for (auto& bits : actual) {
                        if (bits == 0x8000U) { bits = 0; }
                    }
                    CHECK(std::equal(actual.begin(), actual.end(), expected.begin()));
                }
            };
            check_history(live, frontier);
            // Only reached slots can be published and restored by the engine.
            if (frontier >= boundary) {
                copy_bytes(arena.subspan(0, image.image_bytes),
                           arena.subspan(checkpoint, image.image_bytes), exec);
                check_history(0, boundary);
            }
        }
    }
}

TEST_CASE("Shared DFlash parser checks the draft geometry and target domain") {
    const SyntheticArtifact file{std::filesystem::temp_directory_path() /
                                 ("synth_dflash_config_" + std::to_string(::getpid()) + ".ninfer")};
    SynthBuilder builder;
    builder.add_bf16("text/token_embedding", {1, 1});
    const auto parse = [&](const std::string& config, std::uint32_t rows = 512) {
        std::string components = R"("text":{"config":{}})";
        if (!config.empty()) { components += "," + config; }
        builder.write_to(file.path, components);
        return common::dflash::parse_dflash_config(artifact::Reader(file.path), 2, rows);
    };
    CHECK_FALSE(parse("").present);
    const std::string base =
        R"("dflash2":{"target":"text","config":{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","max_position_embeddings":4096,"num_hidden_layers":1,"intermediate_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0},"layer_types":["sliding_attention"],"sliding_window":64,"is_causal":true,"dflash_config":{"target_layer_ids":[1,0],"mask_token_id":511,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}})";
    auto padded = base;
    padded.replace(padded.find("511"), 3, "248077");
    CHECK(parse(padded, 248320).mask_token_id == 248077);
    CHECK_THROWS_AS((void)parse(padded, 248077), artifact::ArtifactError);
    const auto df = parse(base);
    CHECK(df.is_causal);
    CHECK(df.num_sliding_layers() == 1);
    CHECK(df.target_layer_ids == std::vector<std::uint32_t>{1, 0});
    const auto full = parse(
        R"("dflash":{"target":"text","config":{"architectures":["DFlashDraftModel"],"model_type":"qwen3","max_position_embeddings":4096,"num_hidden_layers":1,"intermediate_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0},"layer_types":["full_attention"],"dflash_config":{"target_layer_ids":[0],"mask_token_id":0}}})");
    CHECK_FALSE(full.is_causal);
    CHECK(full.num_full_layers() == 1);

    struct Invalid {
        std::string_view field;
        std::string_view replacement;
    };

    for (const auto& [field, replacement] :
         std::array{Invalid{"true", "1"}, Invalid{"true", "null"}, Invalid{"true", R"("false")"},
                    Invalid{R"("sliding_window":64,)", ""}, Invalid{"[1,0]", "[]"},
                    Invalid{"[1,0]", "[1,1]"}, Invalid{"[1,0]", "[2]"},
                    Invalid{"[1,0]", "[4294967296]"}, Invalid{"511", "512"}, Invalid{"128", "127"},
                    Invalid{R"("num_attention_heads":4)", R"("num_attention_heads":3)"},
                    Invalid{R"("conv_group_size":16)", R"("conv_group_size":0)"}}) {
        CAPTURE(field);
        CAPTURE(replacement);
        std::string bad = base;
        bad.replace(bad.find(field), field.size(), replacement);
        CHECK_THROWS_AS((void)parse(bad), artifact::ArtifactError);
    }
}

// Uniform attention makes the first mask's output depend only on how many masks are
// visible. Both codebook formats represent the same single nonzero transition exactly.
TEST_CASE("Shared DFlash selects causal or symmetric drafts and resolves global head rows") {
    using namespace common::dflash;
    constexpr int H = 256, D = 128, Q = 4 * D, KV = 2 * D, I = 512;
    constexpr int begin = 256, rows = 256, vocab_size = begin + rows;
    constexpr int window = 64, rank = 256, top_k = 16;
    constexpr std::size_t ring_bytes = KV * window * sizeof(std::uint16_t);
    DeviceContext device(0);
    auto exec = device.compute_view();
    std::vector<DeviceBuffer> storage;
    const auto upload = [&](const auto& data) {
        const auto bytes = data.size() * sizeof(data[0]);
        auto span        = storage.emplace_back(0, bytes).span();
        copy_bytes(span, {reinterpret_cast<const std::byte*>(data.data()), bytes}, exec);
        return span;
    };
    const auto preparer = ops::make_weight_preparer();
    const auto matrix = [&](int n, int k, const auto& init, QType type = QType::BF16,
                            WeightUsage usage = WeightUsage::LinearMatrix) {
        const auto layout = type == QType::BF16 ? QuantLayout::Contiguous : QuantLayout::RowSplit;
        auto g            = weight_geometry(type, layout,
                                            std::array<std::uint64_t, 2>{static_cast<std::uint64_t>(n),
                                                                         static_cast<std::uint64_t>(k)});
        std::vector<std::byte> data(g.bytes);
        if (type == QType::BF16) {
            auto* values = reinterpret_cast<std::uint16_t*>(data.data());
            for (int i = 0; i < n * k; ++i) { values[i] = f32_to_bf16(init(i)); }
        } else {
            for (int i = 0; i < n * k; ++i) { data[i] = static_cast<std::byte>(init(i)); }
            // FP16 scale 1/2, stored Q8 codes 0 or 2
            std::fill_n(reinterpret_cast<std::uint16_t*>(data.data() + g.scale_offset),
                        g.scale_bytes / 2, 0x3800);
        }
        const artifact::WeightPrepRequest prep_req{g, usage, 0U};
        const auto prep = preparer ? preparer->plan_device_weight(prep_req)
                                   : artifact::WeightPrepPlan{g.bytes, 0U, {}};
        auto dst = storage.emplace_back(
            0, std::max<std::size_t>(g.bytes, static_cast<std::size_t>(prep.total_bytes))).span();
        copy_bytes(dst.subspan(0, g.bytes), {data.data(), g.bytes}, exec);
        WeightParent parent{g, MemoryKind::Device, 0, dst.data, {}};
        if (preparer && prep.meta.storage_tag != 0U) {
            DeviceBuffer scratch;
            MemorySpan scratch_span{};
            if (prep.scratch_bytes > 0U) {
                scratch      = DeviceBuffer(0, static_cast<std::size_t>(prep.scratch_bytes));
                scratch_span = scratch.span();
            }
            preparer->prepare_device_weight(parent, prep_req, dst, scratch_span, exec);
            parent.prepared = prep.meta;
            device.synchronize();
        }
        return native_weight({g.shape, {{&parent, 0, g.elements}}});
    };
    const auto zero = [](int) { return 0; };
    const auto ones = [&](int n) {
        return Tensor(upload(std::vector<std::uint16_t>(n, f32_to_bf16(1))), DType::BF16, {n});
    };
    const auto scalar = [&](int value) {
        return Tensor(upload(std::array{value}), DType::I32, {1});
    };
    const auto read = [&]<typename T>(const Tensor& tensor) {
        std::vector<T> data(tensor.numel());
        copy_bytes({reinterpret_cast<std::byte*>(data.data()), data.size() * sizeof(T)},
                   tensor.const_memory_span(), exec);
        return data;
    };

    // Anchor embedding +1, masks -1. The first residual channel becomes -1 - 4*mean(V).
    // For the first mask this is -1 with causal visibility and +1 with four visible tokens.
    // DFlash looks up global token IDs in the replicated embedding. Only the heads are sharded.
    const auto embedding = matrix(vocab_size, H, [](int i) { return i / H == begin ? 1 : -1; },
                                  QType::BF16, WeightUsage::LookupTable);
    const ProjWeight output{matrix(rows, H, [](int i) { return i == 9 * H + 1 ? -4 : 0; })};
    ProposalHeadView proposal{};
    proposal.loaded = true;
    proposal.head.weight =
        matrix(rows, H, [](int i) { return i == 3 * H ? 1 : (i == 7 * H ? -1 : 0); });
    const DFlashGeometry geometry{
        .hidden_size       = H,
        .vocab_size        = vocab_size,
        .vocab_shard_begin = begin,
        .swa_capacity      = window,
        .swa_padded_cap    = window,
        .swa_k_field       = {0, ring_bytes, ring_bytes, DType::BF16, 1},
        .swa_v_field       = {ring_bytes, ring_bytes, ring_bytes, DType::FP16, 1},
        .has_swa_fields    = true};
    DFlashConfig cfg{};
    cfg.present             = true;
    cfg.num_hidden_layers   = 1;
    cfg.intermediate_size   = I;
    cfg.num_attention_heads = Q / D;
    cfg.num_key_value_heads = KV / D;
    cfg.head_dim            = D;
    cfg.sliding_window      = window;
    cfg.layer_types         = {DraftLayerKind::SlidingAttention};
    cfg.mask_token_id       = begin + 1;
    cfg.conv_kernel_size    = 2;
    cfg.conv_group_size     = 16;
    cfg.selector_rank       = rank;
    cfg.selector_top_k      = top_k;

    DFlashWeights weights{};
    weights.loaded       = true;
    weights.context_norm = weights.final_norm = ones(H);
    weights.feature_projection.weight         = matrix(H, H, zero);
    auto& layer                               = weights.layers.emplace_back();
    layer.input_norm = layer.post_attention_norm = ones(H);
    layer.query_norm = layer.key_norm = ones(D);
    layer.qkv.weight = matrix(Q + 2 * KV, H, [](int i) { return i == (Q + KV) * H ? 1 : 0; });
    layer.context_k = layer.context_v = matrix(KV, H, zero);
    layer.output.weight               = matrix(H, Q, [](int i) { return i == 0 ? -4 : 0; });
    layer.mlp.gate_up.weight          = matrix(2 * I, H, zero);
    layer.mlp.down.weight             = matrix(H, I, zero);
    std::vector<std::uint16_t> taps(4 * H);
    for (int i = 0; i < 4 * H; ++i) { taps[i] = f32_to_bf16((i / H) % 2 == 0 ? 1 : 0); }
    layer.attn_conv_base = layer.mlp_conv_base = Tensor(upload(taps), DType::BF16, {H, 2, 2});
    layer.attn_conv_proj.weight = layer.mlp_conv_proj.weight = matrix(4 * H / 16, H, zero);
    weights.selector_hidden_proj.weight = matrix(rank, H, [](int i) { return i == 1 ? -8 : 0; });

    DeviceBuffer ring(0, 2 * ring_bytes);
    zero_device_bytes_kernel_async(ring.span(), exec);
    const Tensor offsets(upload(std::array<std::int64_t, 1>{0}), DType::I64, {1});
    // Fork a ring with an unrelated state field between K and V. The zero projections
    // overwrite only the accepted slot, leaving the source and unaccepted slot intact.
    {
        constexpr std::size_t gap = 256, image = 2 * ring_bytes + gap;
        auto separated = geometry;
        separated.swa_v_field.offset_bytes += gap;
        const DFlashExecutor executor({cfg, weights, proposal, embedding, output, separated});
        DeviceBuffer scratch(0, executor.workspace_bytes(2, 1));
        WorkspaceArena ws(scratch.span());
        std::vector<std::uint16_t> state(image, 0);
        std::fill_n(state.begin(), image / 2, 0x3c00);
        const auto images = upload(state);
        const Tensor dst(upload(std::array<std::int64_t, 1>{image}), DType::I64, {1});
        const Tensor positions(upload(std::array{1, 2}), DType::I32, {2, 1});
        executor.materialize_prefix(ones(2 * H).view({H, 2}), positions, scalar(1), {}, 0, 2,
                                    {images, offsets, dst, image, 1}, nullptr, ws, exec);
        device.synchronize(StreamDomain::Compute);
        copy_bytes({reinterpret_cast<std::byte*>(state.data()), 2 * image}, images, exec);
        CHECK(state[image / 2 + ring_bytes / 2] == 0);
        for (const auto field : {std::size_t{0}, (ring_bytes + gap) / 2}) {
            CHECK(state[field + D] == 0x3c00);
            CHECK(state[image / 2 + field] == 0x3c00);
            CHECK(state[image / 2 + field + D] == 0);
            CHECK(state[image / 2 + field + 2 * D] == 0x3c00);
        }
    }

    ops::SamplingRowDesc sampling{};
    sampling.temperature = 0.F;
    DFlashProposeInput in{};
    in.anchors   = scalar(begin);
    in.frontiers = scalar(0);
    in.live_rows = scalar(1);
    in.state     = {ring.span(), offsets, offsets, ring.size(), 1};
    in.sampling_rows =
        reinterpret_cast<const ops::SamplingRowDesc*>(upload(std::array{sampling}).data);
    const common::CoupledVocabExecutor vocab(
        {.vocab_size = vocab_size, .shard_begin = begin, .shard_rows = rows, .hidden_size = H});
    const auto run = [&](int width, bool causal, model::ProposalHeadMode mode) {
        CAPTURE(width);
        CAPTURE(causal);
        CAPTURE(mode);
        cfg.is_causal    = causal;
        in.block_width   = width;
        in.valid_columns = scalar(width);
        in.proposal_head = mode;
        const int steps  = width - 1;
        const DFlashExecutor executor({cfg, weights, proposal, embedding, output, geometry});
        DeviceBuffer scratch(0, executor.workspace_bytes(width, 1));
        WorkspaceArena ws(scratch.span());
        DeviceBuffer drafts(0, steps * 4), ids(0, top_k * steps * 4), pq(0, top_k * steps * 4),
            confidence(0, steps * 4);
        DFlashProposeOutputs out{Tensor(drafts.span(), DType::I32, {steps, 1}),
                                 Tensor(ids.span(), DType::I32, {top_k, steps, 1}),
                                 Tensor(pq.span(), DType::FP32, {top_k, steps, 1}),
                                 Tensor(confidence.span(), DType::FP32, {steps, 1})};
        executor.propose_block(in, vocab, out, ws, exec);
        device.synchronize(StreamDomain::Compute);
        const auto tokens = read.operator()<std::int32_t>(out.drafts);
        if (cfg.is_v2) {
            const auto candidates    = read.operator()<std::int32_t>(out.candidate_ids);
            const auto probabilities = read.operator()<float>(out.proposal_q);
            const auto conf          = read.operator()<float>(out.confidence);
            for (int t = 0; t < steps; ++t) {
                const auto first = candidates.begin() + t * top_k;
                CHECK(std::count(first, first + top_k, tokens[t]) == 1);
                CHECK(std::isfinite(conf[t]));
                CHECK(conf[t] > 0.F);
                CHECK(conf[t] <= 1.F);
                for (int k = 0; k < top_k; ++k) {
                    const auto i = t * top_k + k;
                    CHECK(candidates[i] >= begin);
                    CHECK(candidates[i] < vocab_size);
                    CHECK(probabilities[i] == (candidates[i] == tokens[t] ? 1.F : 0.F));
                }
            }
        }
        return tokens;
    };
    using enum model::ProposalHeadMode;
    CHECK(run(4, true, Dedicated).front() == begin + 7);
    CHECK(run(4, false, Dedicated).front() == begin + 3);
    CHECK(run(4, true, Main).front() == begin + 9);
    cfg.is_v2 = weights.is_v2 = true;
    for (const auto type : {QType::BF16, QType::Q8_G32_FP16}) {
        CAPTURE(type);
        // Predecessor 7 boosts successor 11 above the unary winner at the second step.
        const auto codebook = [&](int token) {
            const int code = type == QType::BF16 ? 1 : 2;
            return matrix(
                vocab_size, rank, [&](int i) { return i == token * rank ? code : 0; }, type,
                WeightUsage::LookupTable);
        };
        weights.selector_pred_codebook = codebook(begin + 7);
        weights.selector_succ_codebook = codebook(begin + 11);
        const auto causal              = run(4, true, Dedicated);
        const auto symmetric           = run(4, false, Dedicated);
        CHECK(causal[0] == begin + 7);
        CHECK(causal[1] == begin + 11);
        CHECK(symmetric[0] == begin + 3);
        CHECK(symmetric[1] == begin + 3);
        CHECK(run(4, true, Main).front() == begin + 9);
        CHECK(run(18, true, Dedicated)[1] == begin + 11);
    }
}

TEST_CASE("MediaPreprocessCache enforces bounded LRU eviction and concurrent singleflight") {
    using namespace ninfer::models::qwen::vision;
    auto make_item = [](std::size_t elems, std::uint16_t fill) {
        PreparedVisionItem item{};
        item.modality           = MediaModality::Image;
        item.feature_count      = 4;
        item.patch_count        = 16;
        item.features_per_patch = 1536;
        item.patches_bf16.assign(elems, fill);
        return item;
    };

    // 1. Concurrent 8-thread singleflight builds the same key strictly once.
    {
        MediaPreprocessCache cache(std::size_t{4} << 20);
        const MediaCacheKey key{ninfer::Hash128{11, 22}, MediaModality::Image, ninfer::Hash128{1, 2}};
        std::atomic<int> builds{0};
        std::vector<std::shared_ptr<const PreparedVisionItem>> outs(8);
        std::vector<std::thread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&, t]() {
                outs[static_cast<std::size_t>(t)] = cache.get_or_build(key, [&]() {
                    builds.fetch_add(1, std::memory_order_relaxed);
                    std::this_thread::sleep_for(std::chrono::milliseconds(15));
                    return make_item(256, 7);
                });
            });
        }
        for (auto& th : threads) th.join();
        CHECK(builds.load() == 1);
        for (int t = 1; t < 8; ++t) {
            CHECK(outs[static_cast<std::size_t>(t)].get() == outs[0].get());
        }
        const auto st = cache.stats();
        CHECK(st.misses == 1);
        CHECK(st.singleflight_waits + st.hits == 7);
    }

    // 2. Bounded LRU evicts oldest entries when capacity is exceeded.
    {
        // Each item ~ sizeof(PreparedVisionItem) + 2048 bytes. Capacity holds 2 items, not 3.
        const std::size_t one = sizeof(PreparedVisionItem) + 1024 * sizeof(std::uint16_t);
        MediaPreprocessCache cache(one * 2 + 64);
        const MediaCacheKey k1{ninfer::Hash128{1, 0}, MediaModality::Image, {}};
        const MediaCacheKey k2{ninfer::Hash128{2, 0}, MediaModality::Image, {}};
        const MediaCacheKey k3{ninfer::Hash128{3, 0}, MediaModality::Image, {}};
        (void)cache.get_or_build(k1, [&] { return make_item(1024, 1); });
        (void)cache.get_or_build(k2, [&] { return make_item(1024, 2); });
        // Touch k1 so k2 becomes LRU victim.
        (void)cache.get_or_build(k1, [&] { return make_item(1024, 99); });
        (void)cache.get_or_build(k3, [&] { return make_item(1024, 3); });
        const auto st = cache.stats();
        CHECK(st.entries == 2);
        CHECK(st.evictions == 1);
        CHECK(st.hits == 1);
        // k1 still hits; k2 was evicted and rebuilds.
        int rebuilt_k1 = 0;
        int rebuilt_k2 = 0;
        (void)cache.get_or_build(k1, [&] { ++rebuilt_k1; return make_item(1024, 1); });
        (void)cache.get_or_build(k2, [&] { ++rebuilt_k2; return make_item(1024, 2); });
        CHECK(rebuilt_k1 == 0);
        CHECK(rebuilt_k2 == 1);
    }
}

TEST_CASE("Qwen3.5 penalty rows rebuild from explicit generated_tokens without counting prompt tails") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.drafts = false})};
    auto opt        = load_options(file);
    auto instance   = create_qwen3_5_instance(opt);
    const auto mask = [&](TokenId a, TokenId b) {
        const auto domain = instance->descriptor().model_spec.vocab_size;
        std::vector<std::uint32_t> words((domain + 31U) / 32U, 0U);
        words[static_cast<std::size_t>(a) / 32U] |= (1U << (static_cast<std::uint32_t>(a) % 32U));
        words[static_cast<std::size_t>(b) / 32U] |= (1U << (static_cast<std::uint32_t>(b) % 32U));
        return words;
    };

    // Establish initial state for positions [0..4).
    auto init_cmd = prefill_command(*instance, 4U);
    init_cmd.step_id = 1U;
    (void)run_step(*instance, init_cmd);

    // Baseline unpenalized 1-token prefill tail at offset 4 restricted to {10, 11}.
    auto make_tail = [&](model::StepId sid, TokenId tok, float pres, float freq,
                         std::vector<TokenId> history) {
        auto cmd = prefill_command(*instance, 1U);
        cmd.step_id = sid;
        auto& w     = cmd.work.front();
        w.token_offset     = 4U;
        w.input_tokens     = {tok};
        w.zero_init_state  = false;
        w.src_state_offset = 0U;
        w.dst_state_offset = 0U;
        w.reset_penalties  = true;
        w.has_grammar_mask = true;
        w.grammar_mask     = mask(10, 11);
        w.sampling.temperature       = 0.0F;
        w.sampling.presence_penalty  = pres;
        w.sampling.frequency_penalty = freq;
        if (!history.empty()) { w.own_generated_tokens(std::move(history)); }
        return cmd;
    };

    const auto base_out = run_step(*instance, make_tail(2U, 10, 0.0F, 0.0F, {}));
    REQUIRE(base_out.generated_tokens.size() == 1U);
    const TokenId winner = base_out.generated_tokens.front();
    const TokenId runner = (winner == 10) ? 11 : 10;
    REQUIRE((winner == 10 || winner == 11));

    // 1. Prompt-tail 1-token prefill with reset_penalties=true and empty generated_tokens
    //    must clear counts only and never penalize the prompt input token.
    const auto tail_out = run_step(*instance, make_tail(3U, winner, 50.0F, 0.0F, {}));
    REQUIRE(tail_out.generated_tokens.size() == 1U);
    CHECK(tail_out.generated_tokens.front() == winner);

    // 2. Preemption recovery with frequency_penalty=50 and {winner, winner, runner}
    //    penalizes winner by -100 vs runner by -50, deterministically flipping to runner.
    auto make_decode = [&](model::StepId sid, TokenId tok, std::vector<TokenId> history) {
        model::StepCommand cmd{};
        cmd.step_id = sid;
        cmd.mode    = model::StepMode::Decode;
        auto& w     = cmd.work.emplace_back();
        w.request_id = 1U;
        w.seq_id     = 1U;
        w.kind       = model::SequenceWorkKind::Decode;
        w.table_row  = 0U;
        w.token_offset     = 5U;
        w.token_count      = 1U;
        w.input_tokens     = {tok};
        w.zero_init_state  = false;
        w.src_state_offset = 0U;
        w.dst_state_offset = 0U;
        w.reset_penalties  = true;
        w.has_grammar_mask = true;
        w.grammar_mask     = mask(10, 11);
        w.sampling.temperature       = 0.0F;
        w.sampling.frequency_penalty = 50.0F;
        w.own_generated_tokens(std::move(history));
        return cmd;
    };

    const auto rec_a = run_step(*instance, make_decode(4U, runner, {winner, winner, runner}));
    REQUIRE(rec_a.generated_tokens.size() == 1U);
    CHECK(rec_a.generated_tokens.front() == runner);

    const auto rec_b = run_step(*instance, make_decode(5U, winner, {runner, runner, winner}));
    REQUIRE(rec_b.generated_tokens.size() == 1U);
    CHECK(rec_b.generated_tokens.front() == winner);
}

TEST_CASE("Qwen3.5 truncates partial rotary width and respects bounded interleaving") {
    for (const auto& axes : {"[16,8,8]", "[11,11,10]"}) {
        const SyntheticArtifact file{build_synthetic_qwen35(
            false, false, {.axes = axes, .factor = "0.2529296875"})}; // 64.75
        const auto cfg = parse_config(artifact::Reader(file.path));
        CHECK(cfg.text.rotary_dim == 64U);
        CHECK(cfg.text.mrope_interleaved);
        CHECK(cfg.text.mrope_section[0] == (std::string_view(axes) == "[16,8,8]" ? 16 : 11));
        if (std::string_view(axes) == "[16,8,8]") {
            auto opt      = load_options(file);
            auto instance = create_qwen3_5_instance(opt);
            model::StepCommand cmd{};
            cmd.step_id = 1U;
            cmd.mode    = model::StepMode::Prefill;
            auto& w     = cmd.work.emplace_back();
            w.request_id      = 1U;
            w.seq_id          = 1U;
            w.kind            = model::SequenceWorkKind::Prefill;
            w.table_row       = 0U;
            w.token_offset    = 0U;
            w.token_count     = 4U;
            w.input_tokens    = {3, 5, 7, 11};
            w.zero_init_state = true;
            w.dst_state_offset = 0U;
            w.sampling.temperature = 0.0F;
            const auto out = run_step(*instance, cmd);
            REQUIRE(out.generated_tokens.size() == 1U);
            CHECK(out.generated_tokens.front() >= 0);
            CHECK(static_cast<std::uint32_t>(out.generated_tokens.front()) <
                  instance->descriptor().model_spec.vocab_size);
        }
    }
    for (const auto& opt :
         {SynthOptions{.axes = "[10,12,10]"}, SynthOptions{.factor = "0.2490234375"}}) { // 63.75
        const SyntheticArtifact file{build_synthetic_qwen35(false, false, opt)};
        CHECK_THROWS_AS(static_cast<void>(parse_config(artifact::Reader(file.path))),
                        std::invalid_argument);
    }
}

TEST_CASE("Qwen3.5 validates media offsets before reading images and preserves literal pads") {
    Qwen35Config cfg{};
    cfg.vision.emplace();
    Qwen35ContextLayout layout{};
    VisionItemStore store;
    cfg.vision_preprocessor.image_min_pixels = 4096;
    cfg.vision_preprocessor.image_max_pixels = 4096;
    auto json = byte_tokenizer(256);
    json.insert(json.rfind(']'),
                R"({"id":257,"content":"<|image_pad|>","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false})");
    auto tok = std::make_shared<text::Tokenizer>(
        text::TokenizerResources{json, R"({"tokenizer_class":"Qwen2Tokenizer"})"});
    const auto mm = make_qwen35_multimodal_preprocessor(cfg, layout, tok, store);

    struct Case {
        std::string prompt, kind;
        std::vector<MediaPlaceholder> pads{};
        std::vector<text::ByteSpan> literals{};
    };

    for (const auto& c : {Case{"<|image_pad|>", "audio"}, Case{"<|video_pad|>", "image"},
                          Case{"<|image_pad|>", "video", {{0, 13, 0, true}}},
                          Case{"<|image_pad|>", "image", {{0, 13, 0, false}}, {{1, 2}}},
                          Case{"<|image_pad|>", "image", {}, {{0, 13}}},
                          Case{"<|image_pad|><|image_pad|>", "image"},
                          Case{"x", "image", {{0, 1, 0, false}}}, Case{"", "video"}}) {
        CAPTURE(c.prompt);
        const std::array media{model::MediaInput{c.kind, "missing-media-for-invalid-prompt"}};
        CHECK_THROWS_WITH_AS(static_cast<void>(mm->expand({c.prompt, media, c.literals, c.pads})),
                             doctest::Contains("placeholder"), std::invalid_argument);
    }
    CHECK_THROWS_AS(static_cast<void>(mm->expand({"<|video_pad|>"})), std::invalid_argument);

    const std::array media{model::MediaInput{
        "image", "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+"
                 "A8AAQUBAScY42YAAAAASUVORK5CYII="}};
    const std::array literals{text::ByteSpan{0, 13}};
    const std::array pads{MediaPlaceholder{13, 26, 0, false}};
    for (bool located : {true, false}) {
        CAPTURE(located);
        model::MultimodalExpandInput input{"<|image_pad|><|image_pad|>", media, literals};
        if (located) input.placeholders = pads;
        const auto result = mm->expand(input);
        REQUIRE(result.slices.size() == 1U);
        CHECK(result.slices[0].token_position == 13U);
        CHECK(result.slices[0].token_count == 4U);
        REQUIRE(result.expanded_tokens.size() == 17U);
        CHECK(tok->decode(std::span(result.expanded_tokens).first(13)) == "<|image_pad|>");
        CHECK(std::ranges::count(result.expanded_tokens, 257) == 4);
    }
}

TEST_CASE("Qwen3.5 EP2 EPLB migrates experts during graph replay") {
    SynthOptions fixture;
    fixture.experts_per_token = 3;
    fixture.edit = [](SynthBuilder& b) {
        // Route the three tied winners to one rank and give every expert distinct,
        // non-collinear projections so a stale physical mapping changes the logits.
        std::uint32_t seed = 41;
        for (const auto& obj : b.objs) {
            if (obj.format != "bf16" || !obj.id.starts_with("obj/text/") ||
                obj.shape.size() != 2) continue;
            auto values = b.fill_bf16(obj.id.substr(4));
            if (obj.id.ends_with("moe/router")) continue;
            for (auto& v : values) {
                seed = seed * 1664525U + 1013904223U;
                v = f32_to_bf16((float(seed >> 24) - 128.F) / 4096.F);
            }
        }
    };
    const SyntheticArtifact file{build_synthetic_qwen35(true, false, fixture)};
    test::check_live_eplb(file.path, 512, 256);
}

TEST_CASE("Qwen3.5 binds activation metadata by consumer and logical expert") {
    const SyntheticArtifact file{build_synthetic_qwen35(
        true, true, {.edit = [](SynthBuilder& b) {
            const std::string p = "text/layers/0/";
            b.uses.push_back({p + "gdn/output", "aaa", "AllowA4"});
            b.use(p + "gdn/output").policy = "AllowA8";
            for (auto& u : b.uses) {
                if (u.parameter == "proposal/head" && u.input == "mtp/final_hidden") {
                    u.policy = "AllowA8";
                }
            }
            for (int e = 0; e < 8; ++e) {
                const auto ep = p + "moe/experts/" + std::to_string(e) + "/";
                b.encode_zero_nvfp4({ep + "gate", ep + "up"});
                b.encode_zero_nvfp4({ep + "down"});
                b.add_fp32(ep + "gu_scale", {1}, float(e + 1));
                b.add_fp32(ep + "dn_scale", {1}, float(16 - e));
                for (auto role : {"gate", "up"}) {
                    auto& u     = b.use(ep + role);
                    u.policy    = "AllowA4";
                    u.auxiliary = ep + "gu_scale";
                }
                b.use(ep + "down").auxiliary = ep + "dn_scale";
            }
            b.add_fp32("uniform_scale", {1}, 4.F);
            for (int e = 0; e < 8; ++e) {
                const auto ep = "text/layers/1/moe/experts/" + std::to_string(e) + "/";
                for (auto role : {"gate", "up", "down"})
                    b.use(ep + role).auxiliary = "uniform_scale";
            }
            const std::string a = "dflash2/layers/0/attention/";
            b.encode_zero_nvfp4({a + "query", a + "key", a + "value"}, true);
            b.add_fp32("ks", {1}, 0.125F);
            b.use(a + "context_key").role = "activation_input_multiplier";
            b.add_fp32("vs", {1}, 0.25F);
            b.use(a + "context_key").policy      = "AllowA8";
            b.use(a + "context_key").auxiliary   = "ks";
            b.use(a + "context_value").auxiliary = "vs";
            b.use(a + "context_value").role      = "activation_input_multiplier";
        }})};
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    artifact::Reader reader(file.path);
    const auto cfg  = parse_config(reader);
    const auto topo = model::build_topology({});
    const auto w    = load_weights(reader, cfg, topo, 0, 0, exec);
    using Policy    = ops::ActivationPolicy;
    CHECK(w.layers.front().gdn.output.policy == Policy::AllowA8);
    CHECK(w.mtp_proposal.head.policy == Policy::AllowA8);
    const auto& uniform = w.layers.at(1).moe.calibration;
    CHECK(uniform.gate_up_scalar == 4.F);
    CHECK(uniform.gate_up_scales == nullptr);
    CHECK(uniform.gate_up_count == 0);
    CHECK(uniform.down_scalar == 4.F);
    CHECK(uniform.down_scales == nullptr);
    CHECK(uniform.down_count == 0);
    const auto& m    = w.layers.front().moe;
    const auto mspec = make_qwen35_moe_topology_spec(cfg, m, topo.rank(0), {}, 8);
    CHECK(mspec.gate_up_policy == Policy::AllowA4);
    CHECK(mspec.down_policy == Policy::A16Only);
    const auto& cal = m.calibration;
    CHECK(cal.gate_up_scalar == 0.F);
    CHECK(cal.down_scalar == 0.F);
    REQUIRE(cal.gate_up_count == 8);
    REQUIRE(cal.down_count == 8);
    std::array<float, 8> gu{}, dn{};
    copy_bytes(
        {reinterpret_cast<std::byte*>(gu.data()), sizeof(gu)},
        {reinterpret_cast<const std::byte*>(cal.gate_up_scales), sizeof(gu), MemoryKind::Device, 0},
        exec);
    copy_bytes(
        {reinterpret_cast<std::byte*>(dn.data()), sizeof(dn)},
        {reinterpret_cast<const std::byte*>(cal.down_scales), sizeof(dn), MemoryKind::Device, 0},
        exec);
    for (int i = 0; i < 8; ++i) {
        CHECK(gu[i] == float(i + 1));
        CHECK(dn[i] == float(16 - i));
    }
    const auto layout = build_context_layout(cfg, topo, 0, {.enable_dflash = true});
    const auto df     = bind_dflash(cfg, layout, w, topo, 0, {});
    REQUIRE(df.context_policies.size() == 1);
    CHECK(df.geometry.vtp_replicas == 1U);
    CHECK(df.proposal.head.policy == Policy::A16Only);
    CHECK(df.context_policies.front()[0] == Policy::AllowA8);
    CHECK(df.context_policies.front()[1] == Policy::A16Only);
    CHECK(df.weights.layers[0].context_k.input_scale == 8.F);
    CHECK(df.weights.layers[0].context_v.input_scale == 4.F);
    model::ParallelConfig coupled_p{};
    coupled_p.dp_size = coupled_p.ep_size = coupled_p.vocab_tp_size = 2U;
    const auto coupled_topo = model::build_topology(coupled_p);
    CHECK(bind_dflash(cfg, layout, w, coupled_topo, 0, {}).geometry.vtp_replicas == 2U);
}

TEST_CASE("Qwen3.5 rejects conflicting fused uses and missing required calibration") {
    DeviceContext dev(0);
    const auto topo = model::build_topology({});
    for (int i : {0, 1, 2, 3}) {
        CAPTURE(i);
        const SyntheticArtifact file{build_synthetic_qwen35(
            false, true, {.edit = [i](SynthBuilder& b) {
                if (i == 0) { b.use("text/layers/1/attention/key").policy = "AllowA8"; }
                if (i == 1) {
                    b.add_fp32("unused_scale", {1}, 3.F);
                    b.use("text/layers/0/mlp/up").auxiliary = "unused_scale";
                }
                if (i == 2) { b.use("dflash2/layers/0/attention/value").policy = "AllowA8"; }
                if (i == 3) {
                    const std::string p = "text/layers/0/mlp/down";
                    b.encode_zero_nvfp4({p});
                    b.use(p).policy = "AllowA4";
                }
            }})};
        artifact::Reader reader(file.path);
        CHECK_THROWS_WITH_AS(
            static_cast<void>(
                load_weights(reader, parse_config(reader), topo, 0, 0, dev.compute_view())),
            doctest::Contains(i == 3 ? "missing A4 calibration" : "inconsistent fused"),
            std::invalid_argument);
    }
}

namespace {
float as_float(std::uint16_t x) { return std::bit_cast<float>(std::uint32_t{x} << 16); }

template <typename T>
std::vector<T> download(ConstMemorySpan src, const ExecutionView& exec) {
    std::vector<T> out(src.bytes / sizeof(T));
    copy_bytes({reinterpret_cast<std::byte*>(out.data()), src.bytes}, src, exec);
    return out;
}

// The four-process tests start fresh CUDA contexts and exchange small fixture
// tensors over packet sockets. Child tests inherit just their three peer sockets.
struct ProcessRanks;
ProcessRanks* process_ranks = nullptr;

struct ProcessRanks {
    int rank = 0;
    std::array<int, 4> peers{};
    std::vector<pid_t> children;

    // The socket transport synchronizes the GPU, which is illegal inside capture.
    // Save one eager exchange at the target shape. During capture verify every
    // collective extent and inject its recorded result via a graph-safe copy.
    struct Exchange {
        model::GroupId group;
        comm::CollectiveCall call;
        std::size_t source_bytes;
        PinnedHostBuffer result;
    };

    std::vector<Exchange> exchanges;
    bool record        = false;
    std::size_t cursor = 0;

    explicit ProcessRanks(std::string filter) {
        process_ranks = this;
        if (const char* spec = std::getenv("NINFER_TEST_RANK_FDS")) {
            REQUIRE(std::sscanf(spec, "%d,%d,%d,%d,%d", &rank, &peers[0], &peers[1], &peers[2],
                                &peers[3]) == 5);
            return;
        }
        int links[4][4]{};
        for (int i = 0; i < 4; ++i) {
            for (int j = i + 1; j < 4; ++j) {
                int pair[2];
                REQUIRE(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, pair) == 0);
                const timeval timeout{30, 0};
                for (int fd : pair) {
                    REQUIRE(setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ==
                            0);
                    REQUIRE(setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ==
                            0);
                }
                links[i][j] = pair[0];
                links[j][i] = pair[1];
            }
        }
        filter             = "--test-case=" + filter;
        std::string binary = "/proc/self/exe";
        char* args[]{binary.data(), filter.data(), nullptr};
        for (int i = 1; i < 4; ++i) {
            std::string spec = "NINFER_TEST_RANK_FDS=" + std::to_string(i);
            for (int fd : links[i]) spec += "," + std::to_string(fd);
            std::vector<char*> env;
            for (auto e = environ; *e; ++e) env.push_back(*e);
            env.insert(env.end(), {spec.data(), nullptr});
            posix_spawn_file_actions_t actions;
            REQUIRE(posix_spawn_file_actions_init(&actions) == 0);
            for (int j = 0; j < 4; ++j) {
                if (i == j) continue;
                for (int fd : links[j]) {
                    if (fd) REQUIRE(posix_spawn_file_actions_addclose(&actions, fd) == 0);
                }
            }
            pid_t pid;
            REQUIRE(posix_spawn(&pid, binary.c_str(), &actions, nullptr, args, env.data()) == 0);
            posix_spawn_file_actions_destroy(&actions);
            children.push_back(pid);
        }
        std::ranges::copy(links[0], peers.begin());
        for (int i = 1; i < 4; ++i)
            for (int fd : links[i])
                if (fd) close(fd);
    }

    ~ProcessRanks() {
        process_ranks = nullptr;
        for (int fd : peers)
            if (fd) close(fd);
        for (auto pid : children) {
            int status = 0;
            CHECK(waitpid(pid, &status, 0) == pid);
            CHECK(status == 0);
        }
    }
};

// Two ranks on one GPU. The transport exchanges actual inputs, and checks the
// operation, type and extent at every rendezvous, including empty-source steps.
struct PairExchange {
    struct Packet {
        comm::CollectiveCall call;
        std::vector<std::byte> data;
    };

    std::promise<Packet> packets[2];
};

inline bool pair_single_rank_pp_bypass = true;

struct PairGroup : comm::CollectiveGroup {
    comm::CommGroupCreateParams params;
    comm::CollectiveCall last_all_to_all{};

    explicit PairGroup(const comm::CommGroupCreateParams& p) : params(p) {}

    std::string_view backend_name() const noexcept override { return "synthetic_pair"; }

    model::GroupId group_id() const noexcept override { return params.description.id; }

    std::uint32_t rank() const noexcept override { return params.local_group_rank; }

    std::uint32_t size() const noexcept override { return params.description.members.size(); }

    StreamDomain stream_domain() const noexcept override {
        return params.description.stream_domain;
    }

    Locality locality() const noexcept override { return params.locality; }

    model::GroupFabricProfile fabric_profile() const noexcept override {
        return params.description.fabric;
    }

    comm::SymmetricWindowHandle register_window(MemorySpan s) override { return {1, s}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    void exchange(std::span<const comm::PeerTransfer> transfers, const ExecutionView* exec,
                  comm::CommExecutionHint hint) override {
        // Forward the packed hidden and position payload from pipeline stage 0 to 1.
        if (size() != 2 || transfers.size() != 1 || transfers.front().peer != 1 - rank()) {
            throw std::logic_error("unexpected pipeline transfer");
        }
        const auto& x              = transfers.front();
        const ConstMemorySpan data = rank() == 0 ? x.send : ConstMemorySpan(x.receive);
        enqueue({comm::Collective::Broadcast, DType::U8, data.bytes}, data, x.receive, exec, hint);
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {
        throw std::logic_error("unexpected variable all-to-all");
    }

    void enqueue(const comm::CollectiveCall& c, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView* exec, comm::CommExecutionHint) override {
        using Op = comm::Collective;
        if (c.operation == Op::AllToAll) { last_all_to_all = c; }
        // The single-rank PP test drives only the last stage, the sender of acceptance counts.
        if (pair_single_rank_pp_bypass && c.operation == Op::Broadcast && c.root == 1 &&
            rank() == 1) {
            return;
        }
        if (process_ranks && !process_ranks->record && !process_ranks->exchanges.empty()) {
            const auto& ref = process_ranks->exchanges.at(process_ranks->cursor++);
            REQUIRE(ref.group == group_id());
            REQUIRE(ref.call == c);
            REQUIRE(ref.source_bytes == src.bytes);
            REQUIRE(ref.result.size() == dst.bytes);
            copy_bytes_async(dst, ref.result.span(), *exec);
            return;
        }
        const auto local = (c.operation == Op::Broadcast && rank() != c.root)
                               ? std::vector<std::byte>(src.bytes)
                               : download<std::byte>(src, *exec);
        std::vector<std::vector<std::byte>> packets(size());
        packets[rank()] = local;
        if (process_ranks) {
            if (c.operation == Op::Broadcast && rank() == c.root && c.dtype == DType::BF16) {
                // The receiver may eventually overwrite a bad broadcast. Inspect the actual
                // source on every use, including the first use of a poisoned arena.
                for (std::size_t j = 0; j < local.size(); j += 2) {
                    std::uint16_t word;
                    std::memcpy(&word, local.data() + j, 2);
                    REQUIRE(std::isfinite(as_float(word)));
                }
            }
            const auto peer_fd = [&](unsigned i) {
                return process_ranks->peers.at(params.description.members.at(i));
            };
            for (unsigned i = 0; i < size(); ++i) {
                if (i == rank()) continue;
                REQUIRE(send(peer_fd(i), local.data(), src.bytes, MSG_NOSIGNAL) ==
                        static_cast<ssize_t>(src.bytes));
            }
            for (unsigned i = 0; i < size(); ++i) {
                if (i == rank()) continue;
                packets[i].resize(src.bytes);
                REQUIRE(recv(peer_fd(i), packets[i].data(), src.bytes, MSG_TRUNC) ==
                        static_cast<ssize_t>(src.bytes));
            }
        } else {
            static std::mutex mu;
            static std::unordered_map<model::GroupId, std::weak_ptr<PairExchange>> waiting;
            std::shared_ptr<PairExchange> round;
            {
                std::lock_guard lock(mu);
                round = waiting[group_id()].lock();
                if (round) {
                    waiting.erase(group_id());
                } else {
                    round               = std::make_shared<PairExchange>();
                    waiting[group_id()] = round;
                }
            }
            auto peer = round->packets[1 - rank()].get_future();
            round->packets[rank()].set_value({c, local});
            if (peer.wait_for(std::chrono::seconds(10)) != std::future_status::ready) {
                throw std::runtime_error("missing collective participant");
            }
            const auto other = peer.get();
            if (other.call != c || local.size() != other.data.size()) {
                throw std::runtime_error("mismatched collective");
            }
            packets[1 - rank()] = other.data;
        }
        std::vector<std::byte> out(dst.bytes);
        if (c.operation == Op::Broadcast) {
            out = packets.at(c.root);
        } else if (c.operation == Op::AllGather || c.operation == Op::AllToAll) {
            const auto n     = out.size() / size();
            const auto start = c.operation == Op::AllGather ? 0 : rank() * n;
            if (start + n > src.bytes) throw std::logic_error("invalid peer size");
            for (unsigned i = 0; i < size(); ++i)
                std::memcpy(out.data() + i * n, packets[i].data() + start, n);
        } else {
            const auto start = c.operation == Op::AllReduce ? 0 : rank() * out.size();
            if (c.dtype != DType::BF16 || start + out.size() > src.bytes)
                throw std::logic_error("invalid BF16 reduction");
            for (std::size_t j = 0; j < out.size(); j += 2) {
                float sum = 0;
                for (const auto& packet : packets) {
                    std::uint16_t word;
                    std::memcpy(&word, packet.data() + start + j, 2);
                    sum += as_float(word);
                }
                const auto v = f32_to_bf16(sum);
                std::memcpy(out.data() + j, &v, 2);
            }
        }
        if (process_ranks && process_ranks->record) {
            auto& ref = process_ranks->exchanges.emplace_back(group_id(), c, src.bytes,
                                                              PinnedHostBuffer(out.size()));
            std::memcpy(ref.result.data(), out.data(), out.size());
        }
        if (dst.bytes) copy_bytes(dst, {out.data(), out.size()}, *exec);
    }
};

struct PairPlugin final : comm::CommBackendPlugin {
    std::string_view name() const noexcept override { return "synthetic_pair"; }

    int priority(const comm::CommGroupCreateParams& p) const noexcept override {
        return p.policy.backend_name == name() &&
                       (p.description.members.size() == 2 || p.description.members.size() == 4)
                   ? 1
                   : -1;
    }

    std::unique_ptr<comm::CollectiveGroup>
    create_group(const comm::CommGroupCreateParams& p) const override {
        return std::make_unique<PairGroup>(p);
    }
};

model::ModelLoadOptions parallel_options(const SyntheticArtifact& file) {
    auto& registry = comm::CommBackendRegistry::instance();
    if (!registry.find("synthetic_pair")) {
        registry.register_plugin(std::make_shared<PairPlugin>());
    }
    auto opt              = load_options(file);
    opt.kv_quant          = model::KvQuantKind::Bf16;
    opt.comm_backend      = "synthetic_pair";
    opt.endpoint_exchange = [](auto, auto n, auto, auto ep, int) {
        return std::vector<std::vector<std::byte>>(n, std::vector<std::byte>(ep.begin(), ep.end()));
    };
    return opt;
}

GpuStepContext step_context(Qwen35InstanceState& st, const model::StepCommand& cmd) {
    return {
        cmd, 0, st.dev_ctx.compute_view(), st.zone3_device_arena, nullptr, st.aux_pool, st.ws_arena,
        {},  {}};
}

std::size_t page_address(std::uint32_t track, std::uint32_t row) {
    return (8U + 2U * track + row) << 20;
}

void bind_pages(Qwen35InstanceState& st) {
    for (std::uint32_t t = 0; t < st.ctx_layout.compiled.paged_tracks.size(); ++t) {
        for (std::uint32_t row = 0; row < 2; ++row) {
            const auto offset = static_cast<std::int32_t>(page_address(t, row) / 256);
            copy_bytes(st.aux_pool.device_page_table_span(t).subspan(
                           row * st.aux_pool.max_logical_pages() * sizeof(offset), sizeof(offset)),
                       {reinterpret_cast<const std::byte*>(&offset), sizeof(offset)},
                       st.dev_ctx.compute_view());
        }
    }
}

model::SequenceStepWork prompt_row(int row, int start, int n) {
    model::SequenceStepWork w{};
    w.request_id = w.seq_id = row;
    w.table_row             = row;
    w.token_count           = n;
    w.token_offset          = start;
    w.sample                = false;
    w.zero_init_state       = start == 0;
    w.src_state_offset = w.dst_state_offset = row * (4U << 20);
    for (int t = 0; t < n; ++t) { w.input_tokens.push_back(10 + start + t); }
    return w;
}

void run_ragged(Qwen35InstanceState& st, const model::StepCommand& cmd) {
    auto scope = st.ws_arena.scope();
    st.step_executor->execute_ragged(step_context(st, cmd), {});
    st.dev_ctx.synchronize(StreamDomain::Compute);
}

void run_pair(Qwen35InstanceState& a, Qwen35InstanceState& b, const model::StepCommand& cmd) {
    auto first  = std::async(std::launch::async, [&] { run_ragged(a, cmd); });
    auto second = std::async(std::launch::async, [&] { run_ragged(b, cmd); });
    first.get();
    second.get();
}
} // namespace

TEST_CASE("Qwen3.5 PP replay commits count every licensed token across restores") {
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, false, {.padded_logits = true, .layers = 3, .first_capture = 1})};
    {
        struct ExplicitPpCase {
            const char* name;
            std::uint32_t pp_size;
            std::vector<model::StageLayerRange> ranges;
            bool valid;
        };
        const std::vector<ExplicitPpCase> cases = {
            {"pp2_exact", 2U, {{0U, 1U}, {1U, 3U}}, true},
            {"pp2_short", 2U, {{0U, 1U}, {1U, 2U}}, false},
            {"pp2_over", 2U, {{0U, 1U}, {1U, 4U}}, false},
            {"pp1_short", 1U, {{0U, 2U}}, false},
        };
        for (const auto& tc : cases) {
            CAPTURE(tc.name);
            model::ParallelConfig pc{};
            pc.pp_size      = tc.pp_size;
            pc.stage_layers = tc.ranges;
            if (tc.valid) {
                CHECK_NOTHROW(normalize_qwen35_parallel_config(file.path.string(), pc));
            } else {
                CHECK_THROWS_AS(normalize_qwen35_parallel_config(file.path.string(), pc),
                                std::invalid_argument);
                auto bad_opt                  = parallel_options(file);
                bad_opt.parallel.pp_size      = tc.pp_size;
                bad_opt.parallel.stage_layers = tc.ranges;
                CHECK_THROWS_AS(static_cast<void>(Qwen35InstanceState{bad_opt}),
                                std::invalid_argument);
            }
        }
    }
    auto opt                  = parallel_options(file);
    opt.parallel.pp_size      = 2;
    opt.parallel.stage_layers = {{0, 1}, {1, 3}};
    opt.parallel.tp_size      = 1;
    opt.rank                  = 1;
    opt.enable_graph          = true;
    opt.draft_tokens          = 2;
    opt.speculative           = model::SpeculativeKind::DFlash;
    Qwen35InstanceState st(opt);
    bind_pages(st);
    auto& steps     = *st.step_executor;
    const auto exec = st.dev_ctx.compute_view();
    for (bool penalties_first : {false, true}) {
        CAPTURE(penalties_first);
        st.graph_suite.invalidate_all();
        st.penalties->clear(exec);
        std::vector<std::uint16_t> expected(st.weights.vocab_shard_rows);
        std::vector<TokenId> history{13, 13, 17};
        bool multiple = false;
        int counted   = 0;
        for (int i = 0; i < 7; ++i) {
            const bool penalty =
                i == 0 ? penalties_first : (i == 1 ? !penalties_first : i != 4);
            model::StepCommand cmd{};
            cmd.mode                     = model::StepMode::SpeculativeVerify;
            cmd.verify_width             = 3;
            cmd.use_graph                = true;
            auto& w                      = cmd.work.emplace_back(prompt_row(0, 3 * i, 1));
            w.kind                       = model::SequenceWorkKind::SpecVerify;
            w.draft_budget               = i == 3 ? 0 : 2;
            w.sampling.frequency_penalty = penalty ? 1.F : 0.F;
            w.reset_penalties            = penalty && (counted == 0 || i == 5);
            if (w.reset_penalties) {
                if (i == 5) { history = {9, 9, 9, 25}; }
                w.own_generated_tokens(std::vector<TokenId>(history));
                std::ranges::fill(expected, 0);
                for (auto tok : history) { ++expected.at(tok); }
            }
            auto scope   = st.ws_arena.scope();
            auto ctx     = step_context(st, cmd);
            st.penalties->prepare_penalty_slots(cmd.work, st.ws_arena, exec);
            const auto b = steps.pack_batched_step(ctx, {}, true);
            REQUIRE(b.use_graph);
            const std::array<int, 3> positions{3 * i, 3 * i + 1, 3 * i + 2};
            copy_bytes(steps.g_verify_pos.memory_span().subspan(0, sizeof(positions)),
                       {reinterpret_cast<const std::byte*>(positions.data()), sizeof(positions)},
                       exec);
            steps.run_spec_decision_stage(b, st.ws_arena, exec);
            const int n = download<int>(steps.g_licensed_counts.const_memory_span(), exec)[0];
            REQUIRE(n >= 1);
            REQUIRE(n <= 3);
            const auto tokens = download<int>(steps.g_licensed_tokens.const_memory_span(), exec);
            if (penalty) {
                for (int j = 0; j < n; ++j) { ++expected.at(tokens[j]); }
                multiple |= n > 1;
                ++counted;
            }
            const auto actual = download<std::uint16_t>(
                {reinterpret_cast<const std::byte*>(st.penalties->view().output_counts),
                 expected.size() * sizeof(std::uint16_t), MemoryKind::Device, 0},
                exec);
            CHECK(actual == expected);
        }
        CHECK(multiple);
    }
}

TEST_CASE("Qwen3.5 PCP and SP materialize both target taps into cyclic KV for each chunk") {
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, true, {.edit = [](SynthBuilder& b) {
            const auto one = f32_to_bf16(1.F);
            // First residual is all ones except a token-dependent sign. Layer 1
            // increments channel 2 by silu(1) times that sign.
            auto emb = b.fill_bf16("text/token_embedding", 1);
            for (int i = 1; i < 512; i += 2) { emb[i * 512] = f32_to_bf16(-1); }
            b.fill_bf16("text/layers/0/gdn/output");
            b.fill_bf16("text/layers/0/mlp/down");
            b.fill_bf16("text/layers/1/attention/output");
            b.fill_bf16("text/layers/1/mlp/gate")[1]        = one;
            b.fill_bf16("text/layers/1/mlp/up")[0]          = one;
            b.fill_bf16("text/layers/1/mlp/down")[2 * 1024] = one;
            auto feature = b.fill_bf16("dflash2/feature_projection");
            feature[0] = feature[1024 + 512 + 2] = feature[2048 + 2] = one;
            b.fill_bf16("dflash2/context_norm", 1);
            b.fill_bf16("dflash2/layers/0/attention/key_norm", 1);
            for (auto role : {"key", "value"}) {
                auto proj = b.fill_bf16(std::string("dflash2/layers/0/attention/") + role);
                for (int i = 0; i < 3; ++i) { proj[i * 512 + i] = proj[(256 + i) * 512 + i] = one; }
            }
        }})};
    for (bool pcp : {true, false}) {
        CAPTURE(pcp);
        auto opt = parallel_options(file);
        if (pcp) {
            opt.parallel.pcp_size = 2;
        } else {
            opt.parallel.sp_size = opt.parallel.tp_size = 2;
        }
        opt.speculative = model::SpeculativeKind::DFlash;
        Qwen35InstanceState a(opt);
        opt.rank = 1;
        Qwen35InstanceState b(opt);
        bind_pages(a);
        bind_pages(b);
        for (auto [start, n] : {std::pair{0, 5}, std::pair{5, 4}}) {
            model::StepCommand cmd{};
            cmd.mode = model::StepMode::Prefill;
            cmd.work.push_back(prompt_row(0, start, n));
            run_pair(a, b, cmd);
            for (auto* st : {&a, &b}) {
                const auto& layout = st->ctx_layout;
                const auto arena   = st->zone3_device_arena.span();
                const auto get     = [&](auto id) {
                    const auto f = layout.state_field(id);
                    return download<std::uint16_t>(arena.subspan(f.offset_bytes, f.per_layer_bytes),
                                                       st->dev_ctx.compute_view());
                };
                const auto key   = get(layout.dflash_swa_k_field_idx);
                const auto value = get(layout.dflash_swa_v_field_idx);
                for (int t = 0; t < start + n; ++t) {
                    CAPTURE(t);
                    const float sign = t % 2 ? -1.F : 1.F;
                    const float y    = 1 + sign / (1 + std::exp(-1.F));
                    const std::array x{sign, y, 1.F};
                    for (int i = 0; i < 3; ++i) {
                        const auto expected_v = x[i] * std::sqrt(512.F / (2 + y * y));
                        const auto angle      = t * std::pow(10000000., -i / 128.);
                        const auto scale      = x[i] * std::sqrt(256.F / (2 + y * y));
                        const auto slot       = t * 256 + i;
                        CHECK(static_cast<float>(std::bit_cast<_Float16>(value[slot])) ==
                              doctest::Approx(expected_v).epsilon(0.015));
                        CHECK(as_float(key[slot]) ==
                              doctest::Approx(scale * std::cos(angle)).epsilon(0.015));
                        CHECK(as_float(key[slot + 128]) ==
                              doctest::Approx(scale * std::sin(angle)).epsilon(0.015));
                    }
                }
            }
        }
    }
}

namespace {
// These pairs exercise t/h/w respectively under the standard [11,11,10] axes.
constexpr std::array axis_pairs{0, 13, 23};

void coordinate_keys(SynthBuilder& b) {
    b.fill_bf16("text/token_embedding", 1);
    b.fill_bf16("text/layers/0/gdn/output");
    b.fill_bf16("text/layers/0/mlp/down");
    b.fill_bf16("text/layers/1/attention/output");
    b.fill_bf16("text/layers/1/mlp/down");
    // MTP keys observe the preceding hidden column, independent of the new token embedding.
    b.fill_bf16("mtp/input_projection")[512] = f32_to_bf16(1);
    for (auto name : {"text/layers/1/attention/key", "mtp/layers/0/attention/key"}) {
        auto k = b.fill_bf16(name);
        for (int h = 0; h < 2; ++h) {
            for (auto i : axis_pairs) { k[(h * 256 + i) * 512] = f32_to_bf16(1); }
        }
    }
}

using Coordinates = std::array<int, 3>;

VisionHostEntry positions_entry(std::span<const Coordinates> positions) {
    VisionHostEntry e{};
    e.seq_len = positions.size();
    for (int a = 0; a < 3; ++a) {
        for (const auto& p : positions) { e.mrope_positions.push_back(p[a]); }
    }
    return e;
}

void check_key(Qwen35InstanceState& st, unsigned track, int row, int t, Coordinates coords,
               int sign) {
    CAPTURE(row);
    CAPTURE(t);
    const auto& plane = st.ctx_layout.compiled.paged_tracks.at(track).planes.at(0);
    const auto offset = page_address(track, row) + plane.offset_bytes + t * 256 * 2;
    const auto key    = download<std::uint16_t>(st.zone3_device_arena.span().subspan(offset, 512),
                                                st.dev_ctx.compute_view());
    for (int a = 0; a < 3; ++a) {
        CAPTURE(a);
        const auto pair      = axis_pairs[a];
        const auto magnitude = sign * std::sqrt(256. / 3);
        CHECK(as_float(key[pair]) ==
              doctest::Approx(magnitude * std::cos(coords[a])).epsilon(0.01));
        CHECK(as_float(key[pair + 32]) ==
              doctest::Approx(magnitude * std::sin(coords[a])).epsilon(0.01));
    }
}
} // namespace

TEST_CASE("Qwen3.5 MTP history rotates at preceding visual coordinates across chunk boundaries") {
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = coordinate_keys})};
    const std::array<Coordinates, 8> coords{
        {{0, 0, 0}, {1, 1, 1}, {1, 1, 2}, {1, 2, 1}, {1, 2, 2}, {3, 3, 3}, {4, 4, 4}, {5, 5, 5}}};
    for (bool graph : {false, true}) {
        CAPTURE(graph);
        auto opt         = load_options(file);
        opt.kv_quant     = model::KvQuantKind::Bf16;
        opt.speculative  = model::SpeculativeKind::Mtp;
        opt.enable_graph = graph;
        Qwen35InstanceState st(opt);
        bind_pages(st);
        std::vector<std::uint64_t> handles;
        auto guard = st.vision_store.insert_batch({positions_entry(coords)}, handles);
        for (int cut : {3, 5}) {
            CAPTURE(cut);
            const auto track = st.ctx_layout.mtp_kv_track_id;
            zero_device_bytes_kernel_async(
                st.zone3_device_arena.span().subspan(page_address(track, 0), 1U << 16),
                st.dev_ctx.compute_view());
            for (auto [start, n] : {std::pair{0, cut}, std::pair{cut, 8 - cut}}) {
                model::StepCommand cmd{};
                cmd.mode  = model::StepMode::Prefill;
                auto& row = cmd.work.emplace_back(prompt_row(0, start, n));
                row.mrope = {-2, -2, -2, true, handles.front()};
                run_ragged(st, cmd);
                for (int t = 0; t < start + n - 1; ++t) {
                    check_key(st, track, 0, t, coords[t], 1);
                }
            }
        }
    }
}

namespace {
using VisionCoordinates = std::array<std::vector<Coordinates>, 2>;

struct SignedVision {
    std::vector<DeviceBuffer> buffers;
    std::vector<std::uint64_t> handles;
    std::shared_ptr<void> guard;

    SignedVision(Qwen35InstanceState& a, const VisionCoordinates& coords) {
        using namespace qwen::vision;
        // A patch's first component becomes a signed feature via two opposite
        // channels and GELU(x)-GELU(-x). Only rank 0 owns the encoder and host entries.
        VisionConfig cfg{};
        cfg.depth             = 0;
        cfg.hidden_size       = 128;
        cfg.num_heads         = 2;
        cfg.intermediate_size = cfg.output_hidden_size = 512;
        cfg.patch_size                                 = 8;
        cfg.position_grid_side                         = 2;
        cfg.num_position_embeddings                    = 4;
        a.model_cfg.vision                             = cfg;
        if (a.config.rank != 0) return;
        const auto upload = [&](const std::vector<std::uint16_t>& host) {
            auto dst = buffers.emplace_back(0, host.size() * 2).span();
            copy_bytes(dst, {reinterpret_cast<const std::byte*>(host.data()), dst.bytes},
                       a.dev_ctx.compute_view());
            return dst;
        };
        const auto preparer = ops::make_weight_preparer();
        const auto matrix = [&](unsigned rows, unsigned cols, bool subtract) {
            const auto g = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                           std::array<std::uint64_t, 2>{rows, cols});
            std::vector<std::uint16_t> host(rows * cols);
            host[0]                   = f32_to_bf16(1);
            host[subtract ? 1 : cols] = f32_to_bf16(-1);
            const artifact::WeightPrepRequest prep_req{g, WeightUsage::LinearMatrix, 0U};
            const auto prep = preparer ? preparer->plan_device_weight(prep_req)
                                       : artifact::WeightPrepPlan{g.bytes, 0U, {}};
            auto dst = buffers.emplace_back(
                0, std::max<std::size_t>(g.bytes, static_cast<std::size_t>(prep.total_bytes))).span();
            copy_bytes(dst.subspan(0, g.bytes),
                       {reinterpret_cast<const std::byte*>(host.data()), g.bytes},
                       a.dev_ctx.compute_view());
            WeightParent parent{g, MemoryKind::Device, 0, dst.data, {}};
            if (preparer && prep.meta.storage_tag != 0U) {
                DeviceBuffer scratch;
                MemorySpan scratch_span{};
                if (prep.scratch_bytes > 0U) {
                    scratch      = DeviceBuffer(0, static_cast<std::size_t>(prep.scratch_bytes));
                    scratch_span = scratch.span();
                }
                preparer->prepare_device_weight(parent, prep_req, dst, scratch_span,
                                                a.dev_ctx.compute_view());
                parent.prepared = prep.meta;
                a.dev_ctx.synchronize();
            }
            return native_weight({g.shape, {{&parent, 0, g.elements}}});
        };
        const auto constant = [&](int n, float v = 0.F) {
            return Tensor(upload(std::vector<std::uint16_t>(n, f32_to_bf16(v))), DType::BF16, {n});
        };
        VisionWeights weights{};
        weights.patch_embedding      = matrix(128, cfg.patch_width(), false);
        weights.patch_embedding_bias = constant(128);
        weights.position_embedding   = constant(512).view({128, 4});
        weights.merger_norm_weight   = constant(128, 1);
        weights.merger_norm_bias     = constant(128);
        weights.merger_fc1           = matrix(512, 512, false);
        weights.merger_fc1_bias      = constant(512);
        weights.merger_fc2           = matrix(512, 512, true);
        weights.merger_fc2_bias      = constant(512);
        a.vision_encoder             = std::make_unique<QwenVisionEncoder>(cfg, std::move(weights));
        a.vision_output_dev          = DeviceBuffer(0, 4096);
        a.vision_output_pool.emplace(vision::VisionOutputPoolConfig{1024, 1, 4},
                                     a.vision_output_dev.span());
        a.vision_staging_ring.emplace(a.dev_ctx, a.vision_encoder->staging_bytes(8));

        std::vector<VisionHostEntry> entries;
        for (int row = 0; row < 2; ++row) {
            auto item                = std::make_shared<PreparedVisionItem>();
            item->grid               = {1, 2, 2 * (row + 1)};
            item->features_per_patch = cfg.patch_width();
            item->feature_count      = row + 1;
            item->patch_count        = item->grid.total_patches();
            item->patches_bf16.resize(item->features_per_patch * item->patch_count);
            for (int j = 0; j <= row; ++j) {
                item->patches_bf16[4 * j * item->features_per_patch] =
                    f32_to_bf16(row == j ? 1 : -1);
            }
            auto& entry = entries.emplace_back(1, [item](auto, auto, const auto&) {
                return std::vector<VisionHostEntry::Unit>{item};
            });
            auto positions = positions_entry(coords[row]);
            entry.mrope_positions = std::move(positions.mrope_positions);
            entry.seq_len = positions.seq_len;
        }
        guard = a.vision_store.insert_batch(std::move(entries), handles);
    }
};

float continuation(Qwen35InstanceState& st, int row, int channel) {
    const auto& layout = st.ctx_layout;
    const auto field   = layout.state_field(layout.continuation_field_idx);
    const auto offset  = (row * (4U << 20)) + field.offset_bytes + 2 * channel;
    return as_float(download<std::uint16_t>(st.zone3_device_arena.span().subspan(offset, 2),
                                            st.dev_ctx.compute_view())
                        .front());
}
} // namespace

TEST_CASE(
    "Qwen3.5 TP routes unequal cached and uncached media and coordinates to their own rows") {
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = coordinate_keys})};
    auto opt             = parallel_options(file);
    opt.parallel.tp_size = 2;
    Qwen35InstanceState a(opt);
    opt.rank = 1;
    Qwen35InstanceState b(opt);
    bind_pages(a);
    bind_pages(b);

    std::array<std::vector<Coordinates>, 2> coords{
        {{{0, 0, 0}, {1, 3, 4}, {2, 2, 2}}, {{0, 0, 0}, {2, 5, 1}, {2, 5, 2}, {3, 3, 3}}}};
    SignedVision vision(a, coords);
    b.model_cfg.vision  = a.model_cfg.vision;
    const auto& handles = vision.handles;
    for (bool both : {false, true}) {
        model::StepCommand cmd{};
        cmd.mode = model::StepMode::Prefill;
        for (int row = 1; row >= (both ? 0 : 1); --row) {
            auto& w              = cmd.work.emplace_back(prompt_row(row, 0, coords[row].size()));
            w.mrope              = {-1, -1, -1, true, handles[row]};
            auto& slice          = w.multimodal_slices.emplace_back();
            slice.media_handle   = handles[row];
            slice.token_position = 1;
            slice.token_count    = row + 1;
        }
        for (int pass = 0; pass < 2; ++pass) {
            CAPTURE(both);
            CAPTURE(pass);
            run_pair(a, b, cmd);
            for (int row = 1; row >= (both ? 0 : 1); --row) {
                for (auto* st : {&a, &b}) {
                    for (int t = 0; t < static_cast<int>(coords[row].size()); ++t) {
                        check_key(*st, st->ctx_layout.main_kv_track_id, row, t, coords[row][t],
                                  row == 1 && t == 1 ? -1 : 1);
                    }
                }
            }
        }
    }
    const auto stats = a.vision_output_pool->stats();
    CHECK(stats.misses == 2);
    CHECK(stats.hits == 4);
}

TEST_CASE("Qwen3.5 four ranks sum all projection shards and broadcast only from valid roots") {
    ProcessRanks ranks("Qwen3.5 four ranks*");
    CAPTURE(ranks.rank);
    {
        const SyntheticArtifact file{
            build_synthetic_qwen35(false, false, {.edit = [](SynthBuilder& b) {
                                       b.fill_bf16("text/token_embedding", 1);
                                       b.fill_bf16("text/layers/0/gdn/output");
                                       b.fill_bf16("text/layers/0/mlp/down");
                                       b.fill_bf16("text/layers/1/attention/output");
                                       auto gate = b.fill_bf16("text/layers/1/mlp/gate");
                                       auto up   = b.fill_bf16("text/layers/1/mlp/up");
                                       auto down = b.fill_bf16("text/layers/1/mlp/down");
                                       for (int shard = 0; shard < 4; ++shard) {
                                           const int k   = shard * 256;
                                           gate[k * 512] = up[k * 512] = f32_to_bf16(1);
                                           down[shard * 1024 + k]      = f32_to_bf16(shard + 1);
                                       }
                                   }})};
        auto opt                   = parallel_options(file);
        opt.parallel.tp_size       = 4;
        opt.parallel.sp_size       = 2;
        opt.parallel.vocab_tp_size = 1;
        opt.rank                   = ranks.rank;
        Qwen35InstanceState state(opt);
        bind_pages(state);
        model::StepCommand cmd{};
        cmd.mode = model::StepMode::Prefill;
        cmd.work.push_back(prompt_row(0, 0, 3));
        run_ragged(state, cmd);
        for (int shard = 0; shard < 4; ++shard) {
            CHECK(continuation(state, 0, shard) ==
                  doctest::Approx(1 + (shard + 1) / (1 + std::exp(-1.))).epsilon(.01));
        }
    }
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = coordinate_keys})};
    auto opt              = parallel_options(file);
    opt.parallel.tp_size  = 2;
    opt.parallel.pcp_size = 2;
    opt.rank              = ranks.rank;
    Qwen35InstanceState state(opt);
    bind_pages(state);
    const VisionCoordinates coords{{{{0, 0, 0}}, {{0, 0, 0}, {1, 1, 1}, {1, 1, 2}}}};
    SignedVision vision(state, coords);
    model::StepCommand cmd{};
    cmd.mode          = model::StepMode::Prefill;
    auto& row         = cmd.work.emplace_back(prompt_row(1, 0, 2));
    const auto handle = ranks.rank == 0 ? vision.handles[1] : 0;
    row.mrope         = {0, 0, 0, true, handle};
    row.multimodal_slices.push_back({handle, {77, 1}, 0, 1, 2});
    for (int pass = 0; pass < 2; ++pass) {
        fill_bytes_async(state.ws_dev.span(), 0xff, state.dev_ctx.compute_view());
        run_ragged(state, cmd);
        CHECK(continuation(state, 1, 0) < 0);
    }
    if (ranks.rank == 0) {
        CHECK(state.vision_output_pool->stats().misses == 1);
        CHECK(state.vision_output_pool->stats().hits == 1);
    }
}

TEST_CASE(
    "Qwen3.5 ragged MTP replay pairs each row with its preceding text or image hidden state") {
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = [](SynthBuilder& b) {
                                                  coordinate_keys(b);
                                                  auto emb = b.fill_bf16("text/token_embedding", 1);
                                                  emb[20 * 512] = f32_to_bf16(-1);
                                              }})};
    auto opt         = load_options(file);
    opt.enable_graph = true;
    opt.kv_quant     = model::KvQuantKind::Bf16;
    opt.speculative  = model::SpeculativeKind::Mtp;
    Qwen35InstanceState state(opt);
    bind_pages(state);
    VisionCoordinates coords;
    for (int row = 0; row < 2; ++row) {
        for (int t = 0; t < 10; ++t) coords[row].push_back({t, t + row, 2 * t + row});
    }
    SignedVision vision(state, coords);
    const auto track = state.ctx_layout.mtp_kv_track_id;
    std::array<std::vector<int>, 2> signs;
    const auto prefill = [&](std::initializer_list<int> order, int image_row) {
        model::StepCommand cmd{};
        cmd.mode = model::StepMode::Prefill;
        for (int row : order) {
            const auto start  = signs[row].size();
            auto& w           = cmd.work.emplace_back(prompt_row(row, start, 2));
            const auto handle = vision.handles[row];
            w.mrope           = {0, 0, 0, true, handle};
            w.input_tokens.assign(2, row ? 20 : 10);
            signs[row].insert(signs[row].end(), 2, row ? -1 : 1);
            if (row == image_row) {
                w.multimodal_slices.push_back(
                    {handle, {}, 0, static_cast<unsigned>(start), static_cast<unsigned>(row + 1)});
                signs[row][start] = row ? -1 : 1;
                if (row == 1) signs[row][start + 1] = 1;
            }
        }
        run_ragged(state, cmd);
        for (int row : order) {
            for (unsigned t = 0; t + 1 < signs[row].size(); ++t) {
                check_key(state, track, row, t, coords[row][t], signs[row][t]);
            }
        }
    };
    prefill({0}, -1); // Compact ragged prefill runs eager (no ragged body graph).
    prefill({1}, -1);
    prefill({0, 1}, -1);
    prefill({0, 1}, 1);
    prefill({1, 0}, 0);
    CHECK(state.graph_suite.body_hits() == 0);
}

TEST_CASE("Qwen3.5 shifted visual embeddings distinguish identical pads in cold and resumed rows") {
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, false, {.theta = "1.0", .edit = [](SynthBuilder& b) {
                           coordinate_keys(b);
                           // Select only the current pair embedding. The preceding hidden is
                           // irrelevant.
                           b.fill_bf16("mtp/input_projection")[0] = f32_to_bf16(1);
                       }})};
    for (const auto& [graph, pipeline] :
         {std::pair{false, false}, std::pair{true, false}, std::pair{false, true}}) {
        CAPTURE(graph);
        CAPTURE(pipeline);
        auto opt = pipeline ? parallel_options(file) : load_options(file);
        if (pipeline) {
            opt.parallel.pp_size      = 2;
            opt.parallel.stage_layers = {{0, 1}, {1, 2}};
        }
        opt.enable_graph = graph;
        opt.kv_quant     = model::KvQuantKind::Bf16;
        opt.speculative  = model::SpeculativeKind::Mtp;
        Qwen35InstanceState stem(opt);
        bind_pages(stem);
        std::unique_ptr<Qwen35InstanceState> head;
        if (pipeline) {
            opt.rank = 1;
            head     = std::make_unique<Qwen35InstanceState>(opt);
            bind_pages(*head);
        }
        auto& state = pipeline ? *head : stem;
        VisionCoordinates coords;
        for (int row = 0; row < 2; ++row) {
            for (int t = 0; t < 5; ++t) coords[row].push_back({t, t + row, 2 * t + row});
        }
        SignedVision vision(stem, coords);
        if (pipeline) head->model_cfg.vision = stem.model_cfg.vision;
        const auto track = state.ctx_layout.mtp_kv_track_id;
        CHECK(state.ctx_layout.compiled.paged_tracks.at(track).spec.frontier_lag_tokens == 1);
        for (int cut : {0, 1, 2}) {
            CAPTURE(cut);
            const auto prefill = [&](int start, int n, bool packed) {
                model::StepCommand cmd{};
                cmd.mode = model::StepMode::Prefill;
                if (packed) {
                    auto& first = cmd.work.emplace_back(prompt_row(0, 0, 2));
                    first.mrope = {0, 0, 0, true, vision.handles[0]};
                    first.multimodal_slices.push_back({vision.handles[0], {}, 0, 0, 1});
                }
                auto& row = cmd.work.emplace_back(prompt_row(1, start, n));
                row.mrope = {0, 0, 0, true, vision.handles[1]};
                row.input_tokens.assign(n, 10);
                row.multimodal_slices.push_back({vision.handles[1], {}, 0, 1, 2});
                if (pipeline)
                    run_pair(stem, *head, cmd);
                else
                    run_ragged(state, cmd);
            };
            if (cut) prefill(0, cut, false);
            prefill(cut, 5 - cut, true);
            check_key(state, track, 0, 0, coords[0][0], 1);
            // Slots 0 and 1 pair the two signed features with positions 0 and 1.
            for (int i = 0; i < 4; ++i) {
                check_key(state, track, 1, i, coords[1][i], i == 0 ? -1 : 1);
            }
        }
        if (graph) CHECK(state.graph_suite.body_hits() == 0);
    }
}

TEST_CASE("Vision encoder preserves signed features across packed and chunked multi-image uploads") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.edit = coordinate_keys})};
    Qwen35InstanceState state(load_options(file));
    SignedVision fixture(state, {});
    const auto& encoder = *state.vision_encoder;
    const auto exec = state.dev_ctx.compute_view();
    constexpr std::size_t columns = 9, width = 512;
    DeviceBuffer output(0, columns * width * sizeof(std::uint16_t));
    DeviceBuffer scratch(0, encoder.workspace_bytes(2));
    WorkspaceArena ws(scratch.span());
    const auto packed = encoder.staging_bytes(8, 1);
    for (auto slot_bytes : {packed, std::size_t{257}}) {
        CAPTURE(slot_bytes);
        qwen::vision::VisionStagingRing ring(state.dev_ctx, slot_bytes);
        std::size_t offset = 0;
        for (int i = 0; i < 6; ++i) {
            const auto entry = state.vision_store.find(fixture.handles[i % 2]);
            const auto unit = entry->materialize_unit(0);
            auto batch = qwen::vision::build_unit_encoder_batch(*unit, 0, encoder.config());
            const auto patches = batch.patch_spans.front();
            batch.patch_spans = {patches.subspan(0, 514), patches.subspan(514, patches.bytes - 514)};
            const auto n = static_cast<std::int32_t>(batch.features);
            auto dst = output.span().subspan(offset, n * width * sizeof(std::uint16_t));
            Tensor out(dst, DType::BF16, {static_cast<int>(width), n});
            encoder.encode(batch, out, ws, ring, exec);
            offset += dst.bytes;
        }
        REQUIRE(offset == output.size());
        const auto actual = download<std::uint16_t>(output.span(), exec);
        // LayerNorm scales the two nonzero channels by sqrt(128 / 2).
        // GELU(x) - GELU(-x) preserves the signed first channel of each feature.
        double max_error = 0;
        for (std::size_t i = 0; i < actual.size(); ++i) {
            const double ref = i % width == 0 ? ((i / width) % 3 == 1 ? -8.0 : 8.0) : 0.0;
            const double error = std::abs(as_float(actual[i]) - ref);
            REQUIRE(std::isfinite(error));
            max_error = std::max(max_error, error);
        }
        CHECK(max_error <= 0.0625);
        CHECK(ring.slot_bytes() == slot_bytes);
    }
}

TEST_CASE("Qwen3.5 retries a failed vision batch and encodes duplicate keys once") {
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = coordinate_keys})};
    auto opt     = load_options(file);
    opt.kv_quant = model::KvQuantKind::Bf16;
    opt.max_prefill_tokens = 4;
    Qwen35InstanceState state(opt);
    bind_pages(state);
    const VisionCoordinates coords{{{{0, 0, 0}, {1, 1, 1}, {2, 2, 2}, {2, 2, 3}}, {{0, 0, 0}}}};
    SignedVision vision(state, coords);
    model::StepCommand cmd{};
    cmd.mode              = model::StepMode::Prefill;
    auto& row             = cmd.work.emplace_back(prompt_row(0, 0, 4));
    row.mrope             = {0, 0, 0, true, vision.handles[0]};
    row.multimodal_slices = {{vision.handles[0], {1, 2}, 0, 0, 1},
                             {vision.handles[0], {1, 2}, 0, 1, 1},
                             {0, {3, 4}, 0, 2, 2}};
    CHECK_THROWS_AS(run_ragged(state, cmd), std::runtime_error);
    CHECK(state.vision_output_pool->stats().free_blocks == 3);
    row.multimodal_slices.back().media_handle = vision.handles[1];
    run_ragged(state, cmd);
    for (int t = 0; t < 4; ++t) {
        check_key(state, state.ctx_layout.main_kv_track_id, 0, t, coords[0][t], t == 2 ? -1 : 1);
    }
    CHECK(state.vision_output_pool->stats().misses == 3);
    CHECK(state.vision_output_pool->stats().hits == 1);

    // Both units and the repeated first unit fill the entire configured chunk.
    state.vision_output_pool.emplace(vision::VisionOutputPoolConfig{1024, 1, 0}, MemorySpan{});
    run_ragged(state, cmd);
    CHECK(state.vision_output_pool->stats().misses == 2);
    for (int t = 0; t < 4; ++t) {
        check_key(state, state.ctx_layout.main_kv_track_id, 0, t, coords[0][t], t == 2 ? -1 : 1);
    }
}

namespace {
// Each expert applies the same function. Thus the normalized top-k mixture
// sums to one regardless of routing, and the shared sigmoid gate is 1/2.
// Each half of the intermediate axis contributes a different nonzero term.
void signed_experts(SynthBuilder& b) {
    auto emb = b.fill_bf16("text/token_embedding", 1);
    for (int token = 1; token < 512; token += 2) emb[token * 512] = f32_to_bf16(-1);
    b.fill_bf16("text/layers/0/gdn/output");
    b.fill_bf16("text/layers/1/attention/output");
    b.fill_bf16("mtp/layers/0/attention/output");
    auto stem = b.fill_bf16("mtp/input_projection");
    for (int i = 0; i < 512; ++i) stem[i * 1024 + i] = f32_to_bf16(1);
    for (int layer = 0; layer < 3; ++layer) {
        const auto prefix =
            layer == 2 ? "mtp/layers/0/moe/" : "text/layers/" + std::to_string(layer) + "/moe/";
        b.fill_bf16(prefix + "shared_score");
        for (int expert = -1; expert < 8; ++expert) {
            const auto name =
                prefix + (expert < 0 ? "shared/" : "experts/" + std::to_string(expert) + "/");
            auto gate         = b.fill_bf16(name + "gate");
            auto up           = b.fill_bf16(name + "up");
            auto down         = b.fill_bf16(name + "down");
            const int channel = 2 + 2 * layer + (expert < 0);
            for (int shard : {0, 1}) {
                const int k       = 128 * shard;
                gate[k * 512 + 1] = up[k * 512] = f32_to_bf16(1);
                down[channel * 256 + k]         = f32_to_bf16((shard + 1) * .5F);
            }
        }
    }
}

void check_experts(Qwen35InstanceState& st, int row, int token) {
    const double sign = token % 2 ? -1. : 1.;
    double sum_sq     = 512;
    for (int layer : {0, 1}) {
        const double x     = 1 / std::sqrt(sum_sq / 512 + 1.e-6);
        const double delta = 1.5 * sign * x * x / (1 + std::exp(-x));
        for (int shared : {0, 1}) {
            const auto value = 1 + (shared ? delta / 2 : delta);
            CHECK(continuation(st, row, 2 + 2 * layer + shared) ==
                  doctest::Approx(value).epsilon(.015));
            sum_sq += value * value - 1;
        }
    }
}

void submit_step(Qwen35InstanceState& st, const model::StepCommand& cmd) {
    model::CollectiveEnvelope env{};
    env.step_id     = cmd.step_id;
    env.flight_slot = cmd.flight_slot;
    env.replica_commands.push_back(cmd);
    st.gpu_backend->submit_envelope(env);
}

std::vector<model::SequenceStepOutput> finish_step(Qwen35InstanceState& st) {
    st.dev_ctx.synchronize();
    std::vector<model::SequenceStepOutput> outputs;
    bool retired = false;
    for (auto& result : st.gpu_backend->poll_outcomes(0)) {
        REQUIRE_MESSAGE(result.ok(), result.error);
        if (result.tokens_ready) outputs = std::move(result.outputs);
        retired |= result.device_retired;
    }
    REQUIRE(retired);
    return outputs;
}

template <class F>
void on_pair(Qwen35InstanceState& a, Qwen35InstanceState& b, F fn) {
    auto other = std::async(std::launch::async, [&] { fn(b); });
    fn(a);
    other.get();
}

// Observe the public backend contract at actual dispatch, leaving all arithmetic
// and scratch allocation requirements to the production resident implementation.
using PolicyCall = std::pair<comm::MoeRegime, ops::ActivationPolicy>;

struct PolicyObserver final : comm::MoeBackendPlugin {
    std::shared_ptr<comm::MoeBackendPlugin> resident = [] {
        auto plugin = comm::MoeBackendRegistry::instance().find("local_resident");
        if (!plugin) { throw std::runtime_error("missing local_resident MoE plugin"); }
        return plugin;
    }();
    mutable std::vector<PolicyCall> calls;

    struct Backend final : comm::MoeBackend {
        std::unique_ptr<comm::MoeBackend> impl;
        std::vector<PolicyCall>* calls;
        PolicyCall call{};
        std::size_t needed = 0;

        std::string_view name() const noexcept override { return "observed"; }

        std::size_t workspace_bytes(const comm::MoeTopologySpec& spec) const override {
            return impl->workspace_bytes(spec);
        }

        void prepare(const comm::MoeTopologySpec& spec) override {
            impl->prepare(spec);
            call   = {spec.regime, spec.shared.ffn.down_policy};
            needed = workspace_bytes(spec);
        }

        comm::MoeOverflowResult dispatch_and_compute(const comm::MoeDispatchInput& input,
                                                     const ExpertBankDeviceView& experts,
                                                     Tensor out, MemorySpan workspace,
                                                     const ExecutionView& exec) override {
            REQUIRE(workspace.bytes >= needed);
            calls->push_back(call);
            return impl->dispatch_and_compute(input, experts, out, workspace, exec);
        }

    };

    std::string_view name() const noexcept override { return "observed"; }

    int priority(const comm::MoeTopologySpec& spec) const noexcept override {
        return resident->priority(spec) >= 0 ? 0 : -1;
    }

    std::unique_ptr<comm::MoeBackend> create(const comm::MoeTopologySpec& spec) const override {
        auto backend   = std::make_unique<Backend>();
        backend->calls = &calls;
        backend->impl  = resident->create(spec);
        return backend;
    }
};
} // namespace

TEST_CASE("Padded speculative replay leaves a row without drafts outside the proposal cache") {
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, false, {.theta = "1.0", .edit = coordinate_keys})};
    auto opt         = load_options(file);
    opt.kv_quant     = model::KvQuantKind::Bf16;
    opt.speculative  = model::SpeculativeKind::Mtp;
    opt.draft_tokens = 4;
    opt.enable_graph = true;
    Qwen35InstanceState st(opt);
    bind_pages(st);
    const auto track = st.ctx_layout.mtp_kv_track_id;
    const auto page  = [&](int row) {
        return download<std::uint16_t>(
            st.zone3_device_arena.span().subspan(
                page_address(track, row),
                st.ctx_layout.compiled.paged_tracks.at(track).record_bytes),
            st.dev_ctx.compute_view());
    };
    model::StepCommand pre{};
    pre.mode = model::StepMode::Prefill;
    pre.work = {prompt_row(0, 0, 4), prompt_row(1, 0, 4)};
    run_ragged(st, pre);
    for (int active : {1, 0}) {
        const auto inactive_before = page(1 - active);
        const auto active_before   = page(active);
        model::StepCommand cmd{};
        cmd.step_id           = 3 - active;
        cmd.mode              = model::StepMode::SpeculativeVerify;
        cmd.use_graph         = true;
        cmd.graph_bucket_rows = 2;
        cmd.verify_width      = 2;
        for (int row : {0, 1}) {
            auto& w        = cmd.work.emplace_back(prompt_row(row, 5 - active, 1));
            w.kind         = row == active ? model::SequenceWorkKind::SpecVerify
                                           : model::SequenceWorkKind::Decode;
            w.sample       = true;
            w.draft_budget = row == active ? 1 : 0;
        }
        submit_step(st, cmd);
        const auto output = finish_step(st);
        REQUIRE(output.size() == 2);
        CHECK(output[1 - active].generated_tokens.size() == 1);
        CHECK(output[active].proposed_drafts == 1);
        CHECK(page(1 - active) == inactive_before);
        CHECK(page(active) != active_before);
    }
}

TEST_CASE("Qwen3.5 dispatches same-format expert layers with their own policies and scratch") {
    const auto observer = std::make_shared<PolicyObserver>();
    comm::MoeBackendRegistry::instance().register_plugin(observer);
    for (bool reverse : {false, true}) {
        const SyntheticArtifact file{build_synthetic_qwen35(
            true, false, {.edit = [reverse](SynthBuilder& b) {
                signed_experts(b);
                const auto p = std::string("text/layers/") + (reverse ? "1/" : "0/");
                b.use(p + "moe/shared/down").policy = "AllowA8";
            }})};
        auto opt        = load_options(file);
        opt.moe_backend = observer->name();
        opt.speculative = model::SpeculativeKind::Mtp;
        Qwen35InstanceState state(opt);
        bind_pages(state);
        for (bool decode : {false, true}) {
            observer->calls.clear();
            model::StepCommand cmd{};
            cmd.step_id = 1 + decode;
            cmd.mode    = decode ? model::StepMode::Decode : model::StepMode::Prefill;
            auto& w     = cmd.work.emplace_back(prompt_row(0, decode ? 63 : 0, decode ? 1 : 63));
            if (decode) {
                w.kind   = model::SequenceWorkKind::Decode;
                w.sample = true;
            }
            submit_step(state, cmd);
            (void)finish_step(state);
            check_experts(state, 0, w.input_tokens.back());
            const auto regime = decode ? comm::MoeRegime::Decode : comm::MoeRegime::Prefill;
            using enum ops::ActivationPolicy;
            // MTP history/alignment runs KV-only (no wasted MoE FFN); only the two text layers dispatch.
            CHECK(observer->calls == std::vector<PolicyCall>{{regime, reverse ? A16Only : AllowA8},
                                                             {regime, reverse ? AllowA8 : A16Only}});
        }
        // Speculative verify runs MTP proposal (1 MoE dispatch) + target verify (2 text MoE layers),
        // while post-verify MTP alignment stays KV-only.
        observer->calls.clear();
        model::StepCommand spec_cmd{};
        spec_cmd.step_id      = 3;
        spec_cmd.mode         = model::StepMode::SpeculativeVerify;
        spec_cmd.verify_width = 2;
        auto& sw              = spec_cmd.work.emplace_back(prompt_row(0, 64, 1));
        sw.kind          = model::SequenceWorkKind::SpecVerify;
        sw.sample        = true;
        sw.draft_budget  = 1;
        submit_step(state, spec_cmd);
        (void)finish_step(state);
        using enum ops::ActivationPolicy;
        CHECK(observer->calls ==
              std::vector<PolicyCall>{{comm::MoeRegime::Decode, A16Only},
                                      {comm::MoeRegime::Decode, reverse ? A16Only : AllowA8},
                                      {comm::MoeRegime::Decode, reverse ? AllowA8 : A16Only}});
    }
}

TEST_CASE("Qwen3.5 rejects incompatible shared-expert reductions") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false)};
    auto opt              = parallel_options(file);
    opt.parallel.tp_size  = 2;
    opt.parallel.etp_size = 1;
    CHECK_THROWS_WITH_AS(Qwen35InstanceState{opt}, doctest::Contains("ETP = TP"),
                         std::invalid_argument);
}

TEST_CASE("Qwen3.5 expert reductions keep SP slices aligned in prefill and decode") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false, {.edit = signed_experts})};
    auto opt             = parallel_options(file);
    opt.parallel.tp_size = 2;
    opt.parallel.sp_size = 2;
    opt.speculative      = model::SpeculativeKind::Mtp;
    Qwen35InstanceState a(opt);
    opt.rank = 1;
    Qwen35InstanceState b(opt);
    bind_pages(a);
    bind_pages(b);
    for (bool single : {true, false}) {
        model::StepCommand cmd{};
        cmd.mode = model::StepMode::Prefill;
        cmd.work.push_back(prompt_row(1, 0, 3));
        if (!single) cmd.work.push_back(prompt_row(0, 0, 2));
        run_pair(a, b, cmd);
        for (auto& w : cmd.work) {
            for (auto* st : {&a, &b}) {
                check_experts(*st, w.table_row, w.input_tokens.back());
            }
            w.token_offset    = w.input_tokens.size();
            w.kind            = model::SequenceWorkKind::Decode;
            w.input_tokens    = {static_cast<int>(20 + w.seq_id)};
            w.token_count     = 1;
            w.zero_init_state = false;
            w.sample          = true;
        }
        cmd.mode    = model::StepMode::Decode;
        cmd.step_id = single ? 1 : 2;
        on_pair(a, b, [&](auto& st) { submit_step(st, cmd); });
        for (auto* st : {&a, &b}) {
            (void)finish_step(*st);
            for (const auto& w : cmd.work) {
                check_experts(*st, w.table_row, w.input_tokens.back());
            }
        }
    }
}

namespace {
void check_token_counts(Qwen35InstanceState& state, int row, std::span<const TokenId> history) {
    const auto table = state.penalties->view();
    std::vector<std::uint16_t> expected(table.shard_rows);
    for (auto id : history) {
        if (id >= table.shard_begin && id < table.shard_begin + table.shard_rows)
            ++expected.at(id - table.shard_begin);
    }
    const auto actual = download<std::uint16_t>(
        {reinterpret_cast<const std::byte*>(table.output_counts + row * table.shard_rows),
         expected.size() * sizeof(std::uint16_t), MemoryKind::Device, table.device_id},
        state.dev_ctx.compute_view());
    CHECK(actual == expected);
}
} // namespace

TEST_CASE("Qwen3.5 VTP exchanges fixed-size summaries for prefill, decode and verification") {
    model::SpeculativeKind kind{};
    SUBCASE("MTP") { kind = model::SpeculativeKind::Mtp; }
    SUBCASE("DFlash") { kind = model::SpeculativeKind::DFlash; }
    const SyntheticArtifact file{
        build_synthetic_qwen35(false, kind == model::SpeculativeKind::DFlash)};
    auto opt                   = parallel_options(file);
    opt.parallel.dp_size       = 2;
    opt.parallel.vocab_tp_size = 2;
    opt.speculative            = kind;
    opt.proposal_head          = model::ProposalHeadMode::Main;
    opt.draft_tokens           = 1;
    Qwen35InstanceState idle(opt);
    opt.rank = 1;
    Qwen35InstanceState active(opt);
    bind_pages(idle);
    bind_pages(active);

    model::CollectiveEnvelope env;
    env.replica_commands.resize(2);
    auto& zero     = env.replica_commands.front();
    auto& cmd      = env.replica_commands.back();
    zero.mode      = model::StepMode::ZeroSource;
    cmd.replica_id = 1;
    auto& row      = cmd.work.emplace_back(prompt_row(0, 0, 4));
    auto run       = [&]() {
        zero.step_id = cmd.step_id = ++env.step_id;
        CAPTURE(env.step_id);
        on_pair(idle, active, [&](auto& st) { st.gpu_backend->submit_envelope(env); });
        for (auto* st : {&idle, &active}) {
            const auto outputs = finish_step(*st);
            REQUIRE(outputs.size() == (st == &active ? 1U : 0U));
            if (st == &active) {
                const auto& ids = outputs.front().generated_tokens;
                REQUIRE_FALSE(ids.empty());
                row.token_offset +=
                    cmd.mode == model::StepMode::Prefill ? row.token_count : ids.size();
                row.input_tokens = {ids.back()};
            }
            auto& group = dynamic_cast<PairGroup&>(*st->comm_bindings.vtp_group);
            // Proposal exchange precedes the final sampling exchange.
            const auto call = std::exchange(group.last_all_to_all, comm::CollectiveCall{});
            REQUIRE(call.operation == comm::Collective::AllToAll);
            CHECK(call.dtype == DType::I64);
            CHECK(call.count == std::max(cmd.verify_width, 1U) * ops::kShardSummaryI64Words);
        }
    };

    cmd.mode                 = model::StepMode::Prefill;
    row.sample               = true;
    row.sampling.temperature = 0.7F;
    run();

    zero.is_decode_step = cmd.is_decode_step = true;
    cmd.mode            = model::StepMode::Decode;
    row.kind            = model::SequenceWorkKind::Decode;
    row.token_count     = 1;
    row.zero_init_state = false;
    run();
    row.has_grammar_mask = true;
    row.grammar_mask.assign((active.runtime_desc.model_spec.vocab_size + 31U) / 32U, 1U);
    run();

    row.has_grammar_mask = false;
    row.grammar_mask.clear();
    cmd.mode          = model::StepMode::SpeculativeVerify;
    zero.verify_width = cmd.verify_width = 2;
    row.kind          = model::SequenceWorkKind::SpecVerify;
    row.draft_budget  = 1;
    run();
    row.sampling.presence_penalty = 0.5F;
    run();

    const auto words = (active.weights.token_domain() + 31) / 32;
    auto forced      = [&](Qwen35InstanceState& st, model::DecisionStage stage, TokenId id) {
        st.dev_ctx.synchronize();
        const auto needs = st.gpu_backend->poll_decisions(0);
        REQUIRE(needs.size() == 1);
        const auto& need = needs.front();
        REQUIRE(need.stage == stage);
        REQUIRE(need.requests.size() == 1);
        model::DecisionBatch reply{};
        reply.replica_id  = need.replica_id;
        reply.step_id     = need.step_id;
        reply.stage       = stage;
        auto& input       = reply.inputs.emplace_back();
        input.request_id  = need.requests.front().request_id;
        input.seq_id      = need.requests.front().seq_id;
        input.mask_active = true;
        input.grammar_mask.resize(words);
        input.grammar_mask[id / 32] = 1U << (id % 32);
        return reply;
    };

    // Only replica 1 needs a draft decision. Its idle peer still contributes a vocabulary shard.
    row.has_grammar_mask = true;
    zero.step_id = cmd.step_id = ++env.step_id;
    on_pair(idle, active, [&](auto& st) { st.gpu_backend->submit_envelope(env); });
    const auto draft = forced(active, model::DecisionStage::DraftProposal, 19);
    CHECK(idle.gpu_backend->poll_decisions(0).empty());
    on_pair(idle, active, [&](auto& st) { st.gpu_backend->submit_decisions(draft); });
    CHECK(finish_step(idle).empty());
    const auto sampled = finish_step(active);
    REQUIRE(sampled.size() == 1);
    REQUIRE(sampled.front().generated_tokens.size() == 1);
    CHECK(sampled.front().generated_tokens.front() == 19);

    // Both replicas now have a row with the same sequence ID. Deliver replies in opposite
    // orders and force IDs on opposite shards, including the last public token.
    ++row.token_offset;
    row.input_tokens             = {19};
    row.kind                     = model::SequenceWorkKind::Decode;
    row.draft_budget             = 0;
    row.sampling.return_logprobs = true;
    cmd.mode                     = model::StepMode::Decode;
    cmd.verify_width             = 1;
    cmd.split_head_decision      = true;
    cmd.step_id                  = ++env.step_id;
    zero                         = cmd;
    zero.replica_id              = 0;
    zero.work[0].zero_init_state = true;
    zero.work[0].token_offset    = 0;
    on_pair(idle, active, [&](auto& st) { st.gpu_backend->submit_envelope(env); });
    const std::array replies{forced(idle, model::DecisionStage::HeadSampling, 23),
                             forced(active, model::DecisionStage::HeadSampling, 256)};
    for (unsigned i = 0; i < 2; ++i) {
        on_pair(idle, active, [&](auto& st) {
            st.gpu_backend->submit_decisions(replies[&st == &idle ? i : 1 - i]);
        });
        if (!i) {
            CHECK(idle.gpu_backend->poll_outcomes(0).empty());
            CHECK(active.gpu_backend->poll_outcomes(0).empty());
        }
    }
    for (auto* st : {&idle, &active}) {
        const auto out = finish_step(*st);
        REQUIRE(out.size() == 1);
        REQUIRE(out[0].generated_tokens.size() == 1);
        CHECK(out[0].generated_tokens.front() == (st == &idle ? 23 : 256));
        REQUIRE(out[0].token_logprobs.size() == 1);
        CHECK(out[0].token_logprobs.front().logprob == doctest::Approx(0.0));
    }
}

TEST_CASE("Qwen3.5 TP grammar commits follow sequence IDs across reordered rows") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false)};
    auto opt                   = parallel_options(file);
    opt.parallel.tp_size       = 2;
    opt.parallel.vocab_tp_size = 1;
    opt.speculative                              = model::SpeculativeKind::Mtp;
    opt.draft_tokens                             = 2;
    Qwen35InstanceState a(opt);
    opt.rank = 1;
    Qwen35InstanceState b(opt);
    bind_pages(a);
    bind_pages(b);
    model::StepCommand pre{};
    pre.mode = model::StepMode::Prefill;
    pre.work = {prompt_row(1, 0, 4), prompt_row(0, 0, 4)};
    run_pair(a, b, pre);

    std::array<std::vector<TokenId>, 2> history{{{13, 13, 17}, {3, 4, 4, 7, 3}}};
    const auto words = (a.weights.token_domain() + 31) / 32;
    for (int round = 0; round < 2; ++round) {
        model::StepCommand cmd{};
        cmd.mode         = model::StepMode::SpeculativeVerify;
        cmd.step_id      = 2 + round;
        cmd.flight_slot  = round;
        cmd.verify_width = 3;
        for (int row : {1 - round, round}) {
            const int restored = row ? 5 : 3;
            auto& w = cmd.work.emplace_back(prompt_row(row, 4 + history[row].size() - restored, 1));
            w.kind  = model::SequenceWorkKind::SpecVerify;
            w.token_count                = 3;
            w.input_tokens               = {history[row].back()};
            w.sample                     = true;
            w.draft_budget               = 2;
            w.has_grammar_mask           = true;
            w.sampling.frequency_penalty = .25F;
            w.reset_penalties            = round == 0;
            if (w.reset_penalties) w.own_generated_tokens(history[row]);
        }
        on_pair(a, b, [&](auto& state) { submit_step(state, cmd); });
        a.dev_ctx.synchronize();
        const auto decisions = a.gpu_backend->poll_decisions(0);
        REQUIRE(decisions.size() == 1);
        const auto& decision = decisions.front();
        REQUIRE(decision.requests.size() == 2);
        REQUIRE(decision.stage == model::DecisionStage::DraftProposal);
        REQUIRE(decision.flight_slot == cmd.flight_slot);
        model::DecisionBatch answer{};
        answer.step_id     = decision.step_id;
        answer.flight_slot = decision.flight_slot;
        answer.stage       = decision.stage;
        std::array<std::vector<TokenId>, 2> licensed;
        for (const auto& request : decision.requests) {
            const auto row     = request.seq_id;
            const int approved = row == 1 ? 2 : 1;
            REQUIRE(request.proposed_drafts.size() == 2);
            auto& input       = answer.inputs.emplace_back();
            input.request_id  = request.request_id;
            input.seq_id      = row;
            input.mask_active = true;
            input.approved_drafts.assign(request.proposed_drafts.begin(),
                                         request.proposed_drafts.begin() + approved);
            auto& tokens = licensed.at(row);
            tokens       = input.approved_drafts;
            tokens.push_back(50 + row + round * 2);
            input.grammar_mask.resize(tokens.size() * words);
            for (unsigned i = 0; i < tokens.size(); ++i) {
                const auto id = static_cast<unsigned>(tokens[i]);
                REQUIRE(id < a.weights.token_domain());
                input.grammar_mask[i * words + id / 32] = 1U << (id % 32);
            }
        }
        std::ranges::reverse(answer.inputs);
        on_pair(a, b, [&](auto& state) { state.gpu_backend->submit_decisions(answer); });
        const auto outputs = finish_step(a);
        (void)finish_step(b);
        REQUIRE(outputs.size() == 2);
        for (const auto& out : outputs) {
            const auto row = out.seq_id;
            CHECK(std::ranges::equal(out.generated_tokens, licensed.at(row)));
            auto& expected = history.at(row);
            expected.insert(expected.end(), licensed[row].begin(), licensed[row].end());
        }
        for (auto* state : {&a, &b}) {
            for (int row : {0, 1}) check_token_counts(*state, row, history[row]);
        }
    }
}

TEST_CASE("Qwen3.5 DFlash2 sparse grammar rejection uses the original proposal across TP ranks") {
    // Zero logits and selector projections give Q uniform on IDs 0..15. Each
    // terminal mask exchanges the rejected ID for 16, so only 16 has P > Q.
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, true, {.padded_logits = true, .edit = [](SynthBuilder& b) {
                          b.fill_bf16("dflash2/candidate_selector/hidden_projection");
                      }})};
    auto opt                   = parallel_options(file);
    opt.parallel.tp_size       = 2;
    opt.parallel.vocab_tp_size = 1;
    opt.speculative                              = model::SpeculativeKind::DFlash;
    opt.proposal_head                            = model::ProposalHeadMode::Main;
    opt.draft_tokens                             = 2;
    Qwen35InstanceState a(opt);
    opt.rank = 1;
    Qwen35InstanceState b(opt);
    bind_pages(a);
    bind_pages(b);
    model::StepCommand pre{};
    pre.mode = model::StepMode::Prefill;
    pre.work = {prompt_row(1, 0, 4), prompt_row(0, 0, 4)};
    run_pair(a, b, pre);

    model::StepCommand cmd{};
    cmd.mode         = model::StepMode::SpeculativeVerify;
    cmd.step_id      = 2;
    cmd.verify_width = 3;
    for (int row : {1, 0}) {
        auto& w                    = cmd.work.emplace_back(prompt_row(row, 4, 1));
        w.kind                     = model::SequenceWorkKind::SpecVerify;
        w.sample                   = true;
        w.draft_budget             = 2;
        w.has_grammar_mask         = true;
        w.sampling.temperature     = 1.F;
        w.sampling.return_logprobs = true;
        w.sampling.seed            = 100 + row;
    }
    on_pair(a, b, [&](auto& state) { submit_step(state, cmd); });
    a.dev_ctx.synchronize();
    const auto decisions = a.gpu_backend->poll_decisions(0);
    REQUIRE(decisions.size() == 1);
    REQUIRE(decisions.front().requests.size() == 2);
    model::DecisionBatch answer{};
    answer.step_id   = cmd.step_id;
    answer.stage     = model::DecisionStage::DraftProposal;
    const auto words = (a.weights.token_domain() + 31) / 32;
    for (const auto& request : decisions.front().requests) {
        REQUIRE(request.proposed_drafts.size() == 2);
        const auto col = request.seq_id;
        for (TokenId id : request.proposed_drafts) {
            REQUIRE(id >= 0);
            REQUIRE(id < 16);
        }
        auto& input                     = answer.inputs.emplace_back();
        input.request_id                = request.request_id;
        input.seq_id                    = col;
        input.mask_active               = true;
        input.grammar_rejected_proposal = true;
        input.grammar_mask.resize((col + 1) * words);
        if (col) {
            input.approved_drafts.push_back(request.proposed_drafts[0]);
            input.grammar_mask[0] = 1U << request.proposed_drafts[0];
        }
        input.grammar_mask[col * words] = 0x1ffffU & ~(1U << request.proposed_drafts[col]);
    }
    on_pair(a, b, [&](auto& state) { state.gpu_backend->submit_decisions(answer); });
    const auto outputs = finish_step(a);
    (void)finish_step(b);
    REQUIRE(outputs.size() == 2);
    for (const auto& out : outputs) {
        CHECK(out.accepted_drafts == out.seq_id);
        REQUIRE(out.generated_tokens.size() == out.seq_id + 1);
        CHECK(out.generated_tokens.back() == 16);
        REQUIRE(out.token_logprobs.size() == out.generated_tokens.size());
        CHECK(out.token_logprobs.back().logprob == doctest::Approx(-std::log(16.F)));
    }
}

TEST_CASE("Qwen3.5 TP=2 DFlash2 sharded feature_projection matches TP=1 materialize and propose") {
    // Use well-conditioned deterministic pseudo-random weights for DFlash2 projections so
    // feature_projection * [L0; L1] does not suffer rank-1 cancellation from periodic add_bf16.
    const SyntheticArtifact file{build_synthetic_qwen35(
        false, true, {.edit = [](SynthBuilder& b) {
            std::uint32_t seed = 0x13579BDFU;
            auto randomize = [&](const std::string& name, float scale) {
                auto span = b.fill_bf16(name);
                for (auto& w : span) {
                    seed       = seed * 1664525U + 1013904223U;
                    const float v = (float(int((seed >> 16) & 0xFFU) - 128) / 128.F) * scale;
                    w          = f32_to_bf16(v);
                }
            };
            randomize("dflash2/feature_projection", 0.05F);
            randomize("dflash2/layers/0/attention/key", 0.05F);
            randomize("dflash2/layers/0/attention/value", 0.05F);
            randomize("dflash2/layers/0/attention/query", 0.05F);
            randomize("dflash2/layers/0/attention/output", 0.05F);
        }})};
    auto opt1           = load_options(file);
    opt1.kv_quant       = model::KvQuantKind::Bf16;
    opt1.speculative    = model::SpeculativeKind::DFlash;
    opt1.proposal_head  = model::ProposalHeadMode::Main;
    opt1.draft_tokens   = 3;
    Qwen35InstanceState ref(opt1);
    bind_pages(ref);

    auto opt2                   = parallel_options(file);
    opt2.parallel.tp_size       = 2;
    opt2.parallel.vocab_tp_size = 1;
    opt2.speculative            = model::SpeculativeKind::DFlash;
    opt2.proposal_head          = model::ProposalHeadMode::Main;
    opt2.draft_tokens           = 3;
    Qwen35InstanceState a(opt2);
    opt2.rank = 1;
    Qwen35InstanceState b(opt2);
    bind_pages(a);
    bind_pages(b);

    // Verify feature_projection is TP-row-sharded on both TP=2 ranks.
    const auto full_h = ref.weights.dflash.feature_projection.weight.n;
    CHECK(full_h == static_cast<std::int32_t>(ref.model_cfg.text.hidden_size));
    CHECK(a.weights.dflash.feature_projection.weight.n == full_h / 2);
    CHECK(b.weights.dflash.feature_projection.weight.n == full_h / 2);

    model::StepCommand pre{};
    pre.step_id        = 1;
    pre.mode           = model::StepMode::Prefill;
    pre.work           = {prompt_row(0, 0, 8)};
    pre.work[0].sample = true;
    submit_step(ref, pre);
    const auto pout_ref = finish_step(ref);
    on_pair(a, b, [&](auto& st) { submit_step(st, pre); });
    const auto pout_tp2 = finish_step(a);
    (void)finish_step(b);
    REQUIRE(pout_ref.size() == 1U);
    REQUIRE(pout_tp2.size() == 1U);
    REQUIRE(pout_ref[0].generated_tokens.size() == 1U);
    REQUIRE(pout_tp2[0].generated_tokens.size() == 1U);

    // Compare each TP=2 rank's materialized cyclic SWA K/V head against TP=1.
    const auto read_swa = [](Qwen35InstanceState& st, std::uint32_t field_idx) {
        const auto f = st.ctx_layout.state_field(field_idx);
        return download<std::uint16_t>(
            st.zone3_device_arena.span().subspan(f.offset_bytes, f.per_layer_bytes),
            st.dev_ctx.compute_view());
    };
    const auto k_ref             = read_swa(ref, ref.ctx_layout.dflash_swa_k_field_idx);
    const auto v_ref             = read_swa(ref, ref.ctx_layout.dflash_swa_v_field_idx);
    const std::size_t head_words = k_ref.size() / 2U;
    const std::size_t D          = ref.model_cfg.dflash.head_dim;
    std::array<Qwen35InstanceState*, 2> ranks{&a, &b};
    for (std::size_t r = 0; r < 2U; ++r) {
        const auto kr = read_swa(*ranks[r], ranks[r]->ctx_layout.dflash_swa_k_field_idx);
        const auto vr = read_swa(*ranks[r], ranks[r]->ctx_layout.dflash_swa_v_field_idx);
        REQUIRE(kr.size() == head_words);
        REQUIRE(vr.size() == head_words);
        for (std::size_t t = 0; t < 8U; ++t) {
            double k_dot = 0, k1_sq = 0, k2_sq = 0, v_dot = 0, v1_sq = 0, v2_sq = 0;
            for (std::size_t d = 0; d < D; ++d) {
                const std::size_t i = t * D + d;
                const float k1      = as_float(k_ref[r * head_words + i]);
                const float k2      = as_float(kr[i]);
                const float v1 =
                    static_cast<float>(std::bit_cast<_Float16>(v_ref[r * head_words + i]));
                const float v2 = static_cast<float>(std::bit_cast<_Float16>(vr[i]));
                CHECK(std::isfinite(k2));
                CHECK(std::isfinite(v2));
                k_dot += double(k1) * k2;
                k1_sq += double(k1) * k1;
                k2_sq += double(k2) * k2;
                v_dot += double(v1) * v2;
                v1_sq += double(v1) * v1;
                v2_sq += double(v2) * v2;
            }
            const double k_cos = k_dot / std::sqrt(k1_sq * k2_sq + 1e-30);
            const double v_cos = v_dot / std::sqrt(v1_sq * v2_sq + 1e-30);
            CHECK(k_cos > 0.999);
            CHECK(v_cos > 0.999);
        }
    }

    // Run SpeculativeVerify (propose_block + materialize_prefix) on both TP=1 and TP=2.
    model::StepCommand sv{};
    sv.mode         = model::StepMode::SpeculativeVerify;
    sv.step_id      = 2;
    sv.verify_width = 4;
    auto& w         = sv.work.emplace_back(prompt_row(0, 8, 1));
    w.kind          = model::SequenceWorkKind::SpecVerify;
    w.sample        = true;
    w.draft_budget  = 3;
    submit_step(ref, sv);
    const auto out_ref = finish_step(ref);
    on_pair(a, b, [&](auto& st) { submit_step(st, sv); });
    const auto out_tp2 = finish_step(a);
    (void)finish_step(b);
    REQUIRE(out_ref.size() == 1U);
    REQUIRE(out_tp2.size() == 1U);
    CHECK(out_tp2[0].proposed_drafts == 3U);
    CHECK(!out_tp2[0].generated_tokens.empty());
}

TEST_CASE("Qwen3.5 suppresses tokens when a collective fails during cached graph replay") {
    struct ReplayGroup final : PairGroup {
        using PairGroup::PairGroup;
        std::exception_ptr failure;
        mutable bool publish_after_read = false;
        std::exception_ptr async_error() const noexcept override {
            // Publish just after the backend's preliminary check, as a GPU wait wakes.
            if (std::exchange(publish_after_read, false)) { return {}; }
            return failure;
        }
    };

    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.drafts = false})};
    auto opt         = load_options(file);
    opt.enable_graph = true;
    Qwen35InstanceState state(opt);
    auto group = std::make_unique<ReplayGroup>(comm::CommGroupCreateParams{});
    auto& transport = *group;
    state.comm_groups.push_back(std::move(group));
    bind_pages(state);
    model::StepCommand pre{};
    pre.mode = model::StepMode::Prefill;
    pre.work = {prompt_row(0, 0, 4)};
    run_ragged(state, pre);
    model::StepCommand cmd{};
    cmd.step_id           = 2;
    cmd.mode              = model::StepMode::Decode;
    cmd.use_graph         = true;
    cmd.graph_bucket_rows = 1;
    auto& work = cmd.work.emplace_back(prompt_row(0, 4, 1));
    work.kind   = model::SequenceWorkKind::Decode;
    work.sample = true;
    submit_step(state, cmd);
    REQUIRE(finish_step(state).size() == 1);
    const auto hits = state.graph_suite.body_hits();
    ++cmd.step_id;
    ++work.token_offset;
    cmd.flight_slot = 1;
    submit_step(state, cmd);
    state.dev_ctx.synchronize();
    REQUIRE(state.graph_suite.body_hits() > hits);

    transport.failure = std::make_exception_ptr(std::runtime_error("transport lost"));
    transport.publish_after_read = true;
    const auto outcomes = state.gpu_backend->poll_outcomes(0);
    REQUIRE(outcomes.size() == 1);
    CHECK(outcomes[0].flight_slot == cmd.flight_slot);
    CHECK(outcomes[0].step_id == cmd.step_id);
    CHECK_FALSE(outcomes[0].tokens_ready);
    CHECK_FALSE(outcomes[0].device_retired);
    CHECK(outcomes[0].outputs.empty());
    CHECK(outcomes[0].error.find("transport lost") != std::string::npos);
    transport.failure = {};
    CHECK(state.step_executor->unrecoverable_error() != nullptr);
    CHECK_THROWS_WITH_AS(submit_step(state, cmd), doctest::Contains("transport lost"),
                         std::runtime_error);
}

TEST_CASE("Qwen3.5 attempts graceful close before cancellation and absorbs finalize errors") {
    struct Result {
        bool closed = false;
        bool stopped_at_close = false;
        bool aborted = false;
    };
    struct FinalizeGroup final : PairGroup {
        Result& result;
        bool fail;
        FinalizeGroup(const comm::CommGroupCreateParams& p, Result& r, bool fail_close)
            : PairGroup(p), result(r), fail(fail_close) {}
        void close(std::chrono::steady_clock::time_point) override {
            result.closed = true;
            result.stopped_at_close = params.stop->load();
            if (fail) { throw std::runtime_error("finalize timed out"); }
        }
        void abort() noexcept override { result.aborted = true; }
    };
    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.drafts = false})};
    for (bool fail : {false, true}) {
        Result first, second;
        comm::CommGroupCreateParams params{};
        {
            Qwen35InstanceState state(load_options(file));
            params.stop = state.comm_stop;
            state.comm_groups.push_back(std::make_unique<FinalizeGroup>(params, first, fail));
            state.comm_groups.push_back(std::make_unique<FinalizeGroup>(params, second, false));
        }
        CHECK(first.closed);
        CHECK_FALSE(first.stopped_at_close);
        CHECK(first.aborted == fail);
        CHECK(second.aborted == fail);
        CHECK(second.closed == !fail);
        CHECK_FALSE(second.stopped_at_close);
        CHECK(params.stop->load());
    }
}

TEST_CASE("Qwen3.5 restores independent histories with two unretired decode submissions") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false, {.drafts = false})};
    auto opt         = load_options(file);
    opt.enable_graph = true;
    Qwen35InstanceState state(opt);
    bind_pages(state);
    model::StepCommand pre{};
    pre.mode = model::StepMode::Prefill;
    pre.work = {prompt_row(0, 0, 4), prompt_row(1, 0, 4)};
    run_ragged(state, pre);
    std::array<std::vector<TokenId>, 2> history{{{11, 11, 12}, {23, 23, 23, 28, 28}}};
    for (int slot : {0, 1}) {
        const int row = 1 - slot;
        model::StepCommand cmd{};
        cmd.mode                     = model::StepMode::Decode;
        cmd.step_id                  = 2 + slot;
        cmd.flight_slot              = slot;
        cmd.use_graph                = true;
        auto& w                      = cmd.work.emplace_back(prompt_row(row, 4, 1));
        w.kind                       = model::SequenceWorkKind::Decode;
        w.input_tokens               = {history[row].back()};
        w.sample                     = true;
        w.sampling.frequency_penalty = .25F;
        w.reset_penalties            = true;
        w.own_generated_tokens(history[row]);
        submit_step(state, cmd);
    }
    state.dev_ctx.synchronize();
    std::array<bool, 2> retired{}, ready{};
    for (const auto& result : state.gpu_backend->poll_outcomes(0)) {
        REQUIRE_MESSAGE(result.ok(), result.error);
        const auto row = 1 - result.flight_slot;
        if (result.device_retired) retired.at(row) = true;
        if (!result.tokens_ready) continue;
        REQUIRE(result.outputs.size() == 1);
        const auto& output = result.outputs.front();
        REQUIRE(output.seq_id == row);
        REQUIRE(output.generated_tokens.size() == 1);
        history.at(row).push_back(output.generated_tokens.front());
        ready.at(row) = true;
    }
    for (int row : {0, 1}) {
        CHECK(ready[row]);
        CHECK(retired[row]);
        check_token_counts(state, row, history[row]);
    }
}

TEST_CASE("Qwen3.5 SP with ETP=1 slices valid_columns for whole-row and mid-row batches") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false, {.edit = signed_experts})};
    auto opt               = parallel_options(file);
    opt.max_batch_size     = 4;
    opt.parallel.tp_size   = 2;
    opt.parallel.sp_size   = 2;
    opt.parallel.ep_size   = 2;
    opt.parallel.etp_size  = 1;
    opt.moe_backend        = "ep_dense_agrs";
    opt.speculative        = model::SpeculativeKind::None;
    Qwen35InstanceState a(opt);
    opt.rank = 1;
    Qwen35InstanceState b(opt);
    for (auto* st : {&a, &b}) {
        for (std::uint32_t t = 0; t < st->ctx_layout.compiled.paged_tracks.size(); ++t) {
            for (std::uint32_t row = 0; row < 4; ++row) {
                const auto offset = static_cast<std::int32_t>(((16U + 4U * t + row) << 20) / 256);
                copy_bytes(st->aux_pool.device_page_table_span(t).subspan(
                               row * st->aux_pool.max_logical_pages() * sizeof(offset),
                               sizeof(offset)),
                           {reinterpret_cast<const std::byte*>(&offset), sizeof(offset)},
                           st->dev_ctx.compute_view());
            }
        }
    }

    auto run_masked = [&](std::vector<int> valid_cols, int W) {
        const int B = static_cast<int>(valid_cols.size());
        const int T = B * W;
        std::vector<int> ids(static_cast<std::size_t>(T));
        std::vector<int> pos(static_cast<std::size_t>(T));
        std::vector<int> rows(static_cast<std::size_t>(B));
        for (int r = 0; r < B; ++r) {
            rows[static_cast<std::size_t>(r)] = r;
            for (int c = 0; c < W; ++c) {
                ids[static_cast<std::size_t>(r * W + c)] = 10 + 2 * r + c;
                pos[static_cast<std::size_t>(r * W + c)] = c;
            }
        }
        auto run_one = [&](Qwen35InstanceState& st) {
            auto& ws        = st.ws_arena;
            auto scope      = ws.scope();
            const auto exec = st.dev_ctx.compute_view();
            auto upload_i32 = [&](const std::vector<int>& v, std::initializer_list<int> shape) {
                Tensor t = ws.alloc_tensor(DType::I32, shape);
                copy_bytes(t.memory_span(),
                           {reinterpret_cast<const std::byte*>(v.data()), t.bytes()}, exec);
                return t;
            };
            BatchedTextStepInput bin{};
            bin.token_ids     = upload_i32(ids, {W, B});
            bin.positions     = upload_i32(pos, {W, B});
            bin.valid_columns = upload_i32(valid_cols, {B});
            bin.table_rows    = upload_i32(rows, {B});
            bin.main_kv       = st.ctx_layout.bind_paged_track(
                st.ctx_layout.main_kv_track_id, st.zone3_device_arena.span(), st.aux_pool);
            std::vector<std::int64_t> offs(static_cast<std::size_t>(B));
            const auto st_stride =
                ((st.ctx_layout.compiled.device_state_bytes + 4095U) / 4096U) * 4096U;
            for (int r = 0; r < B; ++r) {
                offs[static_cast<std::size_t>(r)] = static_cast<std::int64_t>(r) * st_stride;
            }
            Tensor d_offs = ws.alloc_tensor(DType::I64, {B});
            copy_bytes(d_offs.memory_span(),
                       {reinterpret_cast<const std::byte*>(offs.data()), d_offs.bytes()}, exec);
            bin.state.arena_base  = st.zone3_device_arena.span();
            bin.state.src_offsets = d_offs;
            bin.state.dst_offsets = d_offs;
            bin.state.image_bytes = st.ctx_layout.compiled.device_state_bytes;
            bin.state.num_seqs    = B;
            bin.residual_out      = ws.alloc_tensor(DType::BF16, {512, T});
            Tensor norm_out       = ws.alloc_tensor(DType::BF16, {512, T});
            auto scratch          = ws.sub_arena(st.text_exec->workspace_bytes(T, B));
            st.text_exec->forward_batched(bin, norm_out, scratch, exec);
            const auto out = download<std::uint16_t>(bin.residual_out.const_memory_span(), exec);
            for (int r = 0; r < B; ++r) {
                for (int c = 0; c < W; ++c) {
                    const int col = r * W + c;
                    const int tok = ids[static_cast<std::size_t>(col)];
                    CAPTURE(r);
                    CAPTURE(c);
                    CAPTURE(valid_cols[static_cast<std::size_t>(r)]);
                    if (c < valid_cols[static_cast<std::size_t>(r)]) {
                        const double sign = tok % 2 ? -1. : 1.;
                        double sum_sq     = 512.;
                        for (int layer : {0, 1}) {
                            const double x     = 1. / std::sqrt(sum_sq / 512. + 1.e-6);
                            const double delta = 1.5 * sign * x * x / (1. + std::exp(-x));
                            for (int shared : {0, 1}) {
                                const double expected = 1. + (shared ? delta / 2. : delta);
                                const int ch          = 2 + 2 * layer + shared;
                                CHECK(as_float(out[static_cast<std::size_t>(col) * 512 + ch]) ==
                                      doctest::Approx(expected).epsilon(.02));
                                sum_sq += expected * expected - 1.;
                            }
                        }
                    } else {
                        // Masked-out column must keep pure unmodified embedding residual (1.0).
                        for (int ch : {2, 3, 4, 5}) {
                            CHECK(as_float(out[static_cast<std::size_t>(col) * 512 + ch]) ==
                                  doctest::Approx(1.0).epsilon(.005));
                        }
                    }
                }
            }
        };
        on_pair(a, b, run_one);
    };

    // Whole-row SP splits (including R3 P0-2 exact counterexamples [1, 2] and [2, 1])
    run_masked({1, 2}, 2);
    run_masked({2, 1}, 2);
    // Mid-row SP split (B=3, W=2 -> T=6, t_loc=3 splits row 1 across SP ranks 0 and 1)
    run_masked({1, 2, 1}, 2);
}

TEST_CASE("Qwen3.5 cross-replica EP aligns SP and TP slots across four ranks") {
    ProcessRanks ranks("Qwen3.5 cross-replica EP aligns*");
    CAPTURE(ranks.rank);
    const SyntheticArtifact file{build_synthetic_qwen35(true, false, {.edit = signed_experts})};

    // 1. SP + ETP + cross-replica EP (DP=TP=SP=EP=ETP=2):
    //    active N=3 vs ZeroSource, active N=3 vs active N=2, and active N=3 vs short non-SP N=1.
    {
        auto opt              = parallel_options(file);
        opt.parallel.dp_size  = 2;
        opt.parallel.tp_size  = 2;
        opt.parallel.sp_size  = 2;
        opt.parallel.ep_size  = 2;
        opt.parallel.etp_size = 2;
        opt.moe_backend       = "ep_dense_agrs";
        opt.speculative       = model::SpeculativeKind::Mtp;
        opt.rank              = ranks.rank;
        Qwen35InstanceState state(opt);
        bind_pages(state);

        const auto submit_coupled = [&](std::uint64_t step_id, const model::StepCommand& rep0,
                                        const model::StepCommand& rep1) {
            model::CollectiveEnvelope env{};
            env.step_id     = step_id;
            env.flight_slot = 0U;
            env.replica_commands.push_back(rep0);
            env.replica_commands.push_back(rep1);
            state.gpu_backend->submit_envelope(env);
            (void)finish_step(state);
        };

        const auto replica = state.topo.rank(opt.rank).dp.rank;
        for (int peer_n : {0, 2, 1}) {
            CAPTURE(peer_n);
            model::StepCommand r0{};
            r0.step_id    = static_cast<std::uint64_t>(10 + peer_n);
            r0.replica_id = 0U;
            r0.mode       = model::StepMode::Prefill;
            r0.work.push_back(prompt_row(0, 0, 3));

            model::StepCommand r1{};
            r1.step_id    = r0.step_id;
            r1.replica_id = 1U;
            if (peer_n == 0) {
                r1.mode = model::StepMode::ZeroSource;
            } else {
                r1.mode = model::StepMode::Prefill;
                r1.work.push_back(prompt_row(1, 0, peer_n));
            }
            submit_coupled(r0.step_id, r0, r1);
            if (replica == 0U) {
                check_experts(state, 0, r0.work[0].input_tokens.back());
            } else if (peer_n > 0) {
                check_experts(state, 1, r1.work[0].input_tokens.back());
            }
        }
    }

    // Check eager execution, first capture and replay on every rank, including ZeroSource.
    enum class Wave { Eager, Record, Capture, Replay };
    auto run_wave = [&](Qwen35InstanceState& state, model::CollectiveEnvelope& env, Wave wave) {
        ranks.record      = wave == Wave::Record;
        const auto misses = state.graph_suite.body_misses();
        const auto hits   = state.graph_suite.body_hits();
        state.gpu_backend->submit_envelope(env);
        auto outputs = finish_step(state);
        CHECK(state.graph_suite.body_misses() == misses + (wave == Wave::Capture));
        CHECK(state.graph_suite.body_hits() == hits + (wave == Wave::Replay));
        if (ranks.record) REQUIRE_FALSE(ranks.exchanges.empty());
        if (wave == Wave::Capture) CHECK(ranks.cursor == ranks.exchanges.size());
        return outputs;
    };

    // 2. TP + cross-replica EP (DP=TP=2, EP=4, ETP=1):
    //    active replica vs ZeroSource in Prefill (+MTP), Decode, and SpecVerify graph capture/replay.
    {
        auto opt                   = parallel_options(file);
        opt.parallel.dp_size       = 2;
        opt.parallel.tp_size       = 2;
        opt.parallel.ep_size       = 4;
        opt.parallel.etp_size      = 1;
        opt.parallel.vocab_tp_size = 1;
        opt.moe_backend            = "ep_dense_agrs";
        opt.speculative            = model::SpeculativeKind::Mtp;
        opt.enable_graph           = true;
        opt.draft_tokens           = 1;
        opt.rank                   = ranks.rank;
        Qwen35InstanceState state(opt);
        bind_pages(state);

        const auto rid     = state.topo.rank(opt.rank);
        const auto replica = rid.dp.rank;

        model::StepCommand pre0{};
        pre0.step_id    = 20U;
        pre0.replica_id = 0U;
        pre0.mode       = model::StepMode::Prefill;
        pre0.work       = {prompt_row(0, 0, 2), prompt_row(1, 0, 2)};
        model::StepCommand pre1{};
        pre1.step_id    = 20U;
        pre1.replica_id = 1U;
        pre1.mode       = model::StepMode::ZeroSource;

        model::CollectiveEnvelope env{};
        env.step_id          = 20U;
        env.flight_slot      = 0U;
        env.replica_commands = {pre0, pre1};
        state.gpu_backend->submit_envelope(env);
        (void)finish_step(state);
        if (replica == 0U) {
            for (int row : {0, 1}) {
                check_experts(state, row,
                              pre0.work[static_cast<std::size_t>(row)].input_tokens.back());
            }
        }

        model::StepCommand dec0{};
        dec0.step_id        = 21U;
        dec0.replica_id     = 0U;
        dec0.mode           = model::StepMode::Decode;
        dec0.is_decode_step = true;
        for (int row : {0, 1}) {
            auto w            = prompt_row(row, 2, 1);
            w.kind            = model::SequenceWorkKind::Decode;
            w.input_tokens    = {20 + row};
            w.token_count     = 1;
            w.zero_init_state = false;
            w.sample          = true;
            dec0.work.push_back(std::move(w));
        }
        model::StepCommand dec1{};
        dec1.step_id        = 21U;
        dec1.replica_id     = 1U;
        dec1.mode           = model::StepMode::ZeroSource;
        dec1.is_decode_step = true;

        env.step_id          = 21U;
        env.replica_commands = {dec0, dec1};
        state.gpu_backend->submit_envelope(env);
        (void)finish_step(state);
        if (replica == 0U) {
            for (int row : {0, 1}) {
                check_experts(state, row,
                              dec0.work[static_cast<std::size_t>(row)].input_tokens.back());
            }
        }

        dec0.mode         = model::StepMode::SpeculativeVerify;
        dec0.verify_width = dec1.verify_width = 2;
        for (auto& row : dec0.work) {
            row.kind         = model::SequenceWorkKind::SpecVerify;
            row.draft_budget = 1;
            row.token_offset = 3;
        }
        for (auto wave : {Wave::Record, Wave::Capture, Wave::Replay}) {
            dec0.use_graph = dec1.use_graph = wave != Wave::Record;
            dec0.graph_bucket_rows = dec1.graph_bucket_rows = dec0.use_graph ? 2U : 0U;
            dec0.step_id = dec1.step_id = ++env.step_id;
            env.replica_commands        = {dec0, dec1};
            const auto outs             = run_wave(state, env, wave);
            REQUIRE(outs.size() == (replica == 0U ? 2U : 0U));
            for (const auto& out : outs) {
                CHECK_FALSE(out.generated_tokens.empty());
                CHECK(out.generated_tokens.size() <= 2U);
                for (auto tok : out.generated_tokens)
                    CHECK(static_cast<std::uint32_t>(tok) < state.weights.token_domain());
            }
        }
    }
    ranks.exchanges.clear();
    ranks.cursor = 0;

    // 3. Coupled TP decode with 9 rows (eager B=9 vs graph bucket 10) and
    //    distinct per-row grammar masks -> decode_outputs must return exact per-request tokens.
    {
        auto opt                   = parallel_options(file);
        opt.max_batch_size         = 10;
        opt.enable_graph           = true;
        opt.parallel.dp_size       = 2;
        opt.parallel.tp_size       = 2;
        opt.parallel.ep_size       = 4;
        opt.parallel.etp_size      = 1;
        opt.parallel.vocab_tp_size = 1;
        opt.moe_backend            = "ep_dense_agrs";
        opt.speculative            = model::SpeculativeKind::None;
        opt.rank                   = ranks.rank;
        Qwen35InstanceState state(opt);
        const auto st_stride =
            ((state.ctx_layout.compiled.device_state_bytes + 4095U) / 4096U) * 4096U;
        for (std::uint32_t t = 0; t < state.ctx_layout.compiled.paged_tracks.size(); ++t) {
            for (std::uint32_t row = 0; row < 10; ++row) {
                const auto offset = static_cast<std::int32_t>(((16U + 10U * t + row) << 20) / 256);
                copy_bytes(state.aux_pool.device_page_table_span(t).subspan(
                               row * state.aux_pool.max_logical_pages() * sizeof(offset),
                               sizeof(offset)),
                           {reinterpret_cast<const std::byte*>(&offset), sizeof(offset)},
                           state.dev_ctx.compute_view());
            }
        }

        const auto replica     = state.topo.rank(opt.rank).dp.rank;
        const auto vocab_words = (state.weights.token_domain() + 31U) / 32U;
        model::StepCommand dec0{};
        dec0.step_id           = 30U;
        dec0.replica_id        = 0U;
        dec0.mode              = model::StepMode::Decode;
        dec0.is_decode_step    = true;
        dec0.graph_bucket_rows = 10U;
        for (int i = 0; i < 10; ++i) {
            model::SequenceStepWork w{};
            w.request_id       = static_cast<std::uint64_t>(2 * i + 1);
            w.seq_id           = static_cast<std::uint64_t>(2 * i + 1);
            w.table_row        = static_cast<std::uint32_t>(i);
            w.kind             = model::SequenceWorkKind::Decode;
            w.token_offset     = 0U;
            w.token_count      = 1U;
            w.input_tokens     = {10 + i};
            w.zero_init_state  = true;
            w.src_state_offset = static_cast<std::uint64_t>(i) * st_stride;
            w.dst_state_offset = static_cast<std::uint64_t>(i) * st_stride;
            w.sample           = true;
            w.has_grammar_mask = true;
            std::vector<std::uint32_t> mask(vocab_words, 0U);
            const std::uint32_t target_tok = static_cast<std::uint32_t>(100 + i);
            mask[target_tok / 32U]         = 1U << (target_tok % 32U);
            w.grammar_mask                 = std::move(mask);
            dec0.work.push_back(std::move(w));
        }
        model::StepCommand dec1{};
        dec1.step_id           = 30U;
        dec1.replica_id        = 1U;
        dec1.mode              = model::StepMode::ZeroSource;
        dec1.is_decode_step    = true;
        dec1.graph_bucket_rows = 10U;

        model::CollectiveEnvelope env{};
        // A peer veto must keep the 9-row wave eager. Record a full bucket
        // for the graph transport, then drop the last row and vary the live
        // grammar masks between capture and replay.
        env.step_id = 29U;
        for (auto wave : {Wave::Eager, Wave::Record, Wave::Capture, Wave::Replay}) {
            dec0.step_id = dec1.step_id = ++env.step_id;
            dec0.flight_slot = dec1.flight_slot = env.flight_slot = env.step_id % 2;
            dec0.use_graph       = wave != Wave::Record;
            dec1.use_graph       = wave == Wave::Capture || wave == Wave::Replay;
            env.replica_commands = {dec0, dec1};
            auto& rows           = env.replica_commands.front().work;
            if (wave != Wave::Record) rows.pop_back();
            if (wave == Wave::Replay) std::ranges::reverse(rows);
            const auto outs = run_wave(state, env, wave);
            REQUIRE(outs.size() == (replica == 0U ? rows.size() : 0U));
            for (std::size_t j = 0; j < outs.size(); ++j) {
                const auto& row = rows[j];
                REQUIRE(outs[j].generated_tokens.size() == 1U);
                CHECK(outs[j].request_id == row.request_id);
                CHECK(outs[j].seq_id == row.seq_id);
                CHECK(outs[j].generated_tokens[0] == static_cast<TokenId>(100 + row.table_row));
            }
        }
    }
    ranks.exchanges.clear();

    // 4. Coupled hybrid Decode (Replica 0) + Prefill (Replica 1) must select ONE uniform
    //    MoeRegime::Prefill across both replicas, even after pure-Decode graph capture.
    {
        struct EpRegimeSpy final : comm::MoeBackendPlugin {
            std::shared_ptr<comm::MoeBackendPlugin> inner =
                comm::MoeBackendRegistry::instance().find("ep_dense_agrs");
            mutable std::vector<comm::MoeRegime> observed;

            struct Backend final : comm::MoeBackend {
                std::unique_ptr<comm::MoeBackend> impl;
                std::vector<comm::MoeRegime>* observed;
                comm::MoeRegime regime;
                std::string_view name() const noexcept override { return "ep_regime_spy"; }
                std::size_t workspace_bytes(const comm::MoeTopologySpec& s) const override {
                    return impl->workspace_bytes(s);
                }
                void prepare(const comm::MoeTopologySpec& s) override {
                    regime = s.regime;
                    impl->prepare(s);
                }
                comm::MoeOverflowResult dispatch_and_compute(const comm::MoeDispatchInput& in,
                                                             const ExpertBankDeviceView& exp,
                                                             Tensor out, MemorySpan ws,
                                                             const ExecutionView& exec) override {
                    observed->push_back(regime);
                    return impl->dispatch_and_compute(in, exp, out, ws, exec);
                }
            };
            std::string_view name() const noexcept override { return "ep_regime_spy"; }
            int priority(const comm::MoeTopologySpec& s) const noexcept override {
                return inner && inner->priority(s) >= 0 ? 0 : -1;
            }
            std::unique_ptr<comm::MoeBackend> create(const comm::MoeTopologySpec& s) const override {
                auto b      = std::make_unique<Backend>();
                b->impl     = inner->create(s);
                b->observed = &observed;
                return b;
            }
        };
        const auto spy = std::make_shared<EpRegimeSpy>();
        comm::MoeBackendRegistry::instance().register_plugin(spy);

        auto opt              = parallel_options(file);
        opt.enable_graph      = true;
        opt.parallel.dp_size  = 2;
        opt.parallel.tp_size  = 2;
        opt.parallel.ep_size  = 2;
        opt.parallel.etp_size = 2;
        opt.moe_backend       = spy->name();
        opt.speculative       = model::SpeculativeKind::None;
        opt.rank              = ranks.rank;
        Qwen35InstanceState state(opt);
        bind_pages(state);

        // Step A: pure coupled Decode (eager on synthetic_pair): both replicas must use Decode.
        auto make_dec_cmd = [](std::uint64_t sid, std::uint32_t rep, int row, int tok,
                               bool use_graph) {
            model::StepCommand c{};
            c.step_id           = sid;
            c.replica_id        = rep;
            c.mode              = model::StepMode::Decode;
            c.is_decode_step    = true;
            c.use_graph         = use_graph;
            c.graph_bucket_rows = 1U;
            auto w              = prompt_row(row, 0, 1);
            w.kind              = model::SequenceWorkKind::Decode;
            w.input_tokens      = {tok};
            w.sample            = true;
            c.work.push_back(std::move(w));
            return c;
        };
        spy->observed.clear();
        model::CollectiveEnvelope env{};
        env.step_id          = 40U;
        env.flight_slot      = 0U;
        env.replica_commands = {make_dec_cmd(40U, 0U, 0, 10, false),
                                make_dec_cmd(40U, 1U, 1, 11, false)};
        state.gpu_backend->submit_envelope(env);
        (void)finish_step(state);
        CHECK(spy->observed == std::vector<comm::MoeRegime>{comm::MoeRegime::Decode,
                                                            comm::MoeRegime::Decode});

        // Step B: hybrid Decode (Replica 0, B=1, use_graph=true) + Prefill (Replica 1, N=1).
        // Both replicas MUST stay eager (no capture on synthetic_pair!) with MoeRegime::Prefill.
        model::StepCommand pre1{};
        pre1.step_id    = 41U;
        pre1.replica_id = 1U;
        pre1.mode       = model::StepMode::Prefill;
        pre1.work.push_back(prompt_row(1, 0, 1));
        spy->observed.clear();
        env.step_id          = 41U;
        env.replica_commands = {make_dec_cmd(41U, 0U, 0, 12, true), pre1};
        state.gpu_backend->submit_envelope(env);
        (void)finish_step(state);
        CHECK(spy->observed == std::vector<comm::MoeRegime>{comm::MoeRegime::Prefill,
                                                            comm::MoeRegime::Prefill});
    }
}

TEST_CASE("Qwen3.5 PP2 cross-stage DFlash relays features across SWA clipping, full KV, decode and spec verify") {
    struct BypassGuard {
        bool prev = pair_single_rank_pp_bypass;
        BypassGuard() { pair_single_rank_pp_bypass = false; }
        ~BypassGuard() { pair_single_rank_pp_bypass = prev; }
    } bypass_guard;

    auto bind_multi_pages = [](Qwen35InstanceState& st, std::uint32_t rows, std::uint32_t pages) {
        std::size_t off = 16U << 20;
        for (std::uint32_t t = 0; t < st.ctx_layout.compiled.paged_tracks.size(); ++t) {
            const std::size_t rec =
                std::max<std::size_t>(256U, st.ctx_layout.compiled.paged_tracks[t].record_bytes);
            for (std::uint32_t row = 0; row < rows; ++row) {
                for (std::uint32_t pg = 0; pg < pages; ++pg) {
                    const auto page_off = static_cast<std::int32_t>(off / 256U);
                    copy_bytes(st.aux_pool.device_page_table_span(t).subspan(
                                   (row * st.aux_pool.max_logical_pages() + pg) * sizeof(page_off),
                                   sizeof(page_off)),
                               {reinterpret_cast<const std::byte*>(&page_off), sizeof(page_off)},
                               st.dev_ctx.compute_view());
                    off += (rec + 255U) & ~std::size_t{255U};
                }
            }
        }
    };

    auto run_step_single = [](Qwen35InstanceState& st, const model::StepCommand& cmd,
                              PinnedHostBuffer& staging) {
        auto scope = st.ws_arena.scope();
        GpuStepContext ctx{cmd,
                           0,
                           st.dev_ctx.compute_view(),
                           st.zone3_device_arena,
                           nullptr,
                           st.aux_pool,
                           st.ws_arena,
                           {},
                           staging.span()};
        REQUIRE(st.step_executor->execute_step(ctx) == StepSubmitStatus::Completed);
        st.dev_ctx.synchronize(StreamDomain::Compute);
        if (st.dev_ctx.has_stream(StreamDomain::Pipeline)) {
            st.dev_ctx.synchronize(StreamDomain::Pipeline);
        }
        return st.step_executor->decode_outputs(cmd, staging.span());
    };

    auto run_step_pair = [&](Qwen35InstanceState& stem, Qwen35InstanceState& head,
                             const model::StepCommand& cmd, PinnedHostBuffer& s0,
                             PinnedHostBuffer& s1) {
        auto f0 = std::async(std::launch::async, [&] { return run_step_single(stem, cmd, s0); });
        auto f1 = std::async(std::launch::async, [&] { return run_step_single(head, cmd, s1); });
        (void)f0.get();
        return f1.get();
    };

    auto read_state_field = [](Qwen35InstanceState& st, std::uint32_t field_idx,
                               std::size_t state_off) {
        const auto f = st.ctx_layout.state_field(field_idx);
        return download<std::uint16_t>(
            st.zone3_device_arena.span().subspan(state_off + f.offset_bytes, f.per_layer_bytes),
            st.dev_ctx.compute_view());
    };

    auto check_bf16_close = [](const std::vector<std::uint16_t>& a,
                               const std::vector<std::uint16_t>& b, float tol = 1.0e-3F) {
        REQUIRE(a.size() == b.size());
        float max_diff = 0.0F;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float fa = as_float(a[i]);
            const float fb = as_float(b[i]);
            REQUIRE(std::isfinite(fa));
            REQUIRE(std::isfinite(fb));
            max_diff = std::max(max_diff, std::fabs(fa - fb));
        }
        CHECK(max_diff <= tol);
    };

    auto check_fp16_close = [](const std::vector<std::uint16_t>& a,
                               const std::vector<std::uint16_t>& b, float tol = 1.0e-3F) {
        REQUIRE(a.size() == b.size());
        float max_diff = 0.0F;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const float fa = static_cast<float>(std::bit_cast<_Float16>(a[i]));
            const float fb = static_cast<float>(std::bit_cast<_Float16>(b[i]));
            REQUIRE(std::isfinite(fa));
            REQUIRE(std::isfinite(fb));
            max_diff = std::max(max_diff, std::fabs(fa - fb));
        }
        CHECK(max_diff <= tol);
    };

    // Part 1: SWA-only DFlash2 (sliding_window=64, target_layer_ids=[0,1], stage_layers=[0,1)+[1,2)).
    // Covers contiguous SWA clipping, multi-seq gather clipping, graphed Decode & SpecVerify + checkpoints.
    {
        const SyntheticArtifact file{build_synthetic_qwen35(
            false, true, {.edit = [](SynthBuilder& b) {
                const auto one = f32_to_bf16(1.F);
                auto emb       = b.fill_bf16("text/token_embedding", 0.5F);
                for (int i = 1; i < 512; i += 2) { emb[i * 512] = f32_to_bf16(-0.5F); }
                b.fill_bf16("text/layers/0/gdn/output");
                b.fill_bf16("text/layers/0/mlp/down");
                b.fill_bf16("text/layers/1/attention/output");
                b.fill_bf16("text/layers/1/mlp/gate")[1]        = one;
                b.fill_bf16("text/layers/1/mlp/up")[0]          = one;
                b.fill_bf16("text/layers/1/mlp/down")[2 * 1024] = one;
                auto feature = b.fill_bf16("dflash2/feature_projection");
                feature[0] = feature[1024 + 512 + 2] = feature[2048 + 2] = one;
                b.fill_bf16("dflash2/context_norm", 1);
                b.fill_bf16("dflash2/layers/0/attention/key_norm", 1);
                for (auto role : {"key", "value"}) {
                    auto proj = b.fill_bf16(std::string("dflash2/layers/0/attention/") + role);
                    for (int i = 0; i < 3; ++i) {
                        proj[i * 512 + i] = proj[(256 + i) * 512 + i] = one;
                    }
                }
            }})};

        auto ref_opt               = load_options(file);
        ref_opt.kv_quant           = model::KvQuantKind::Bf16;
        ref_opt.speculative        = model::SpeculativeKind::DFlash;
        ref_opt.draft_tokens       = 2;
        ref_opt.max_batch_size     = 2;
        ref_opt.max_prefill_tokens = 128;
        ref_opt.max_context_tokens = 256;
        ref_opt.enable_graph       = true;
        Qwen35InstanceState ref(ref_opt);
        bind_multi_pages(ref, 2, 4);

        auto pp_opt                  = parallel_options(file);
        pp_opt.speculative           = model::SpeculativeKind::DFlash;
        pp_opt.draft_tokens          = 2;
        pp_opt.max_batch_size        = 2;
        pp_opt.max_prefill_tokens    = 128;
        pp_opt.max_context_tokens    = 256;
        pp_opt.enable_graph          = true;
        pp_opt.parallel.pp_size      = 2;
        pp_opt.parallel.stage_layers = {{0, 1}, {1, 2}};
        pp_opt.rank                  = 0;
        Qwen35InstanceState stem(pp_opt);
        pp_opt.rank = 1;
        Qwen35InstanceState head(pp_opt);
        bind_multi_pages(stem, 2, 4);
        bind_multi_pages(head, 2, 4);

        CHECK(stem.dflash_relay.active);
        CHECK(stem.dflash_relay.is_swa_only);
        CHECK(stem.dflash_relay.sends_to_next());
        CHECK(head.dflash_relay.active);
        CHECK(head.dflash_relay.receives_from_prev());
        CHECK(head.dflash_relay.relay_is_identity);

        PinnedHostBuffer stg_ref(1U << 20), stg_s0(1U << 20), stg_s1(1U << 20);
        std::uint64_t step_id = 1U;

        // 1a. Long single-seq Prefill (N=80 > sliding_window=64 -> contiguous SWA tail clipping).
        {
            model::StepCommand cmd{};
            cmd.step_id = step_id++;
            cmd.mode    = model::StepMode::Prefill;
            auto w      = prompt_row(0, 0, 80);
            w.sample    = true;
            cmd.work.push_back(std::move(w));
            const auto out_ref = run_step_single(ref, cmd, stg_ref);
            const auto out_pp  = run_step_pair(stem, head, cmd, stg_s0, stg_s1);
            REQUIRE(out_ref.size() == 1U);
            REQUIRE(out_pp.size() == 1U);
            CHECK(out_pp[0].generated_tokens == out_ref[0].generated_tokens);
            check_bf16_close(read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, 0U),
                             read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, 0U));
            check_fp16_close(read_state_field(ref, ref.ctx_layout.dflash_swa_v_field_idx, 0U),
                             read_state_field(head, head.ctx_layout.dflash_swa_v_field_idx, 0U));
        }

        // 1b. Packed multi-seq mixed short+long Prefill (row0=10, row1=75 -> gather_batch_rows clip).
        {
            model::StepCommand cmd{};
            cmd.step_id = step_id++;
            cmd.mode    = model::StepMode::Prefill;
            auto w0     = prompt_row(0, 0, 10);
            w0.sample   = true;
            auto w1     = prompt_row(1, 0, 75);
            w1.sample   = true;
            cmd.work.push_back(std::move(w0));
            cmd.work.push_back(std::move(w1));
            const auto out_ref = run_step_single(ref, cmd, stg_ref);
            const auto out_pp  = run_step_pair(stem, head, cmd, stg_s0, stg_s1);
            REQUIRE(out_ref.size() == 2U);
            REQUIRE(out_pp.size() == 2U);
            CHECK(out_pp[0].generated_tokens == out_ref[0].generated_tokens);
            CHECK(out_pp[1].generated_tokens == out_ref[1].generated_tokens);
            for (std::size_t row = 0U; row < 2U; ++row) {
                const std::size_t off = row * (4U << 20);
                check_bf16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, off),
                    read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, off));
                check_fp16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_v_field_idx, off),
                    read_state_field(head, head.ctx_layout.dflash_swa_v_field_idx, off));
            }
        }

        // 1c. Two graphed Batched Decode steps (capture + replay) on B=2.
        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand cmd{};
            cmd.step_id           = step_id++;
            cmd.mode              = model::StepMode::Decode;
            cmd.is_decode_step    = true;
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = 2U;
            auto w0               = prompt_row(0, 10 + iter, 1);
            w0.kind               = model::SequenceWorkKind::Decode;
            w0.sample             = true;
            auto w1               = prompt_row(1, 75 + iter, 1);
            w1.kind               = model::SequenceWorkKind::Decode;
            w1.sample             = true;
            cmd.work.push_back(std::move(w0));
            cmd.work.push_back(std::move(w1));
            const auto out_ref = run_step_single(ref, cmd, stg_ref);
            const auto out_pp  = run_step_pair(stem, head, cmd, stg_s0, stg_s1);
            REQUIRE(out_ref.size() == 2U);
            REQUIRE(out_pp.size() == 2U);
            CHECK(out_pp[0].generated_tokens == out_ref[0].generated_tokens);
            CHECK(out_pp[1].generated_tokens == out_ref[1].generated_tokens);
            for (std::size_t row = 0U; row < 2U; ++row) {
                const std::size_t off = row * (4U << 20);
                check_bf16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, off),
                    read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, off));
            }
        }

        // 1d. Two graphed SpeculativeVerify steps (W=3, capture + replay + checkpoint capture).
        std::array<int, 2> pos{12, 77};
        for (int iter = 0; iter < 2; ++iter) {
            model::StepCommand cmd{};
            cmd.step_id           = step_id++;
            cmd.mode              = model::StepMode::SpeculativeVerify;
            cmd.verify_width      = 3U;
            cmd.use_graph         = true;
            cmd.graph_bucket_rows = 2U;
            auto w0               = prompt_row(0, pos[0], 1);
            w0.kind               = model::SequenceWorkKind::SpecVerify;
            w0.draft_budget       = 2U;
            w0.sample             = true;
            auto w1               = prompt_row(1, pos[1], 1);
            w1.kind               = model::SequenceWorkKind::SpecVerify;
            w1.draft_budget       = 2U;
            w1.sample             = true;
            cmd.work.push_back(std::move(w0));
            cmd.work.push_back(std::move(w1));
            if (iter == 1) {
                cmd.spec_capture_targets.push_back(model::SpecCaptureTarget{
                    .work_index       = 0U,
                    .cap_cols         = 1U,
                    .src_state_offset = 0U,
                    .dst_state_offset = 8U << 20,
                });
            }
            const auto out_ref = run_step_single(ref, cmd, stg_ref);
            const auto out_pp  = run_step_pair(stem, head, cmd, stg_s0, stg_s1);
            REQUIRE(out_ref.size() == 2U);
            REQUIRE(out_pp.size() == 2U);
            for (std::size_t row = 0U; row < 2U; ++row) {
                CHECK(out_pp[row].generated_tokens == out_ref[row].generated_tokens);
                pos[row] += static_cast<int>(out_ref[row].generated_tokens.size());
                const std::size_t off = row * (4U << 20);
                check_bf16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, off),
                    read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, off));
                check_fp16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_v_field_idx, off),
                    read_state_field(head, head.ctx_layout.dflash_swa_v_field_idx, off));
            }
            if (iter == 1) {
                check_bf16_close(
                    read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, 8U << 20),
                    read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, 8U << 20));
            }
        }
    }

    // Part 2: Mixed SWA+Full DFlash1 (dflash_v2=false) must NOT pre-clip long prefill and must
    // match PP=1 on both full paged KV and cyclic SWA KV.
    {
        const SyntheticArtifact file{build_synthetic_qwen35(false, false)};
        auto ref_opt               = load_options(file);
        ref_opt.kv_quant           = model::KvQuantKind::Bf16;
        ref_opt.speculative        = model::SpeculativeKind::DFlash;
        ref_opt.draft_tokens       = 2;
        ref_opt.max_batch_size     = 2;
        ref_opt.max_prefill_tokens = 128;
        ref_opt.max_context_tokens = 256;
        ref_opt.enable_graph       = false;
        Qwen35InstanceState ref(ref_opt);
        bind_multi_pages(ref, 1, 4);

        auto pp_opt                  = parallel_options(file);
        pp_opt.speculative           = model::SpeculativeKind::DFlash;
        pp_opt.draft_tokens          = 2;
        pp_opt.max_batch_size        = 2;
        pp_opt.max_prefill_tokens    = 128;
        pp_opt.max_context_tokens    = 256;
        pp_opt.enable_graph          = false;
        pp_opt.parallel.pp_size      = 2;
        pp_opt.parallel.stage_layers = {{0, 1}, {1, 2}};
        pp_opt.rank                  = 0;
        Qwen35InstanceState stem(pp_opt);
        pp_opt.rank = 1;
        Qwen35InstanceState head(pp_opt);
        bind_multi_pages(stem, 1, 4);
        bind_multi_pages(head, 1, 4);

        CHECK(stem.dflash_relay.active);
        CHECK_FALSE(stem.dflash_relay.is_swa_only);
        CHECK(head.dflash_relay.active);

        PinnedHostBuffer stg_ref(1U << 20), stg_s0(1U << 20), stg_s1(1U << 20);
        model::StepCommand cmd{};
        cmd.step_id = 1U;
        cmd.mode    = model::StepMode::Prefill;
        auto w      = prompt_row(0, 0, 72);
        w.sample    = true;
        cmd.work.push_back(std::move(w));
        const auto out_ref = run_step_single(ref, cmd, stg_ref);
        const auto out_pp  = run_step_pair(stem, head, cmd, stg_s0, stg_s1);
        REQUIRE(out_ref.size() == 1U);
        REQUIRE(out_pp.size() == 1U);
        CHECK(out_pp[0].generated_tokens == out_ref[0].generated_tokens);
        check_bf16_close(read_state_field(ref, ref.ctx_layout.dflash_swa_k_field_idx, 0U),
                         read_state_field(head, head.ctx_layout.dflash_swa_k_field_idx, 0U));
        check_fp16_close(read_state_field(ref, ref.ctx_layout.dflash_swa_v_field_idx, 0U),
                         read_state_field(head, head.ctx_layout.dflash_swa_v_field_idx, 0U));
        REQUIRE(ref.ctx_layout.dflash_full_kv_track_id != UINT32_MAX);
        const auto tid  = ref.ctx_layout.dflash_full_kv_track_id;
        const auto rec  = ref.ctx_layout.compiled.paged_tracks[tid].record_bytes;
        const auto pg0_ref = download<std::uint16_t>(
            ref.zone3_device_arena.span().subspan(
                static_cast<std::size_t>(
                    download<std::int32_t>(ref.aux_pool.device_page_table_span(tid).subspan(0, 4),
                                           ref.dev_ctx.compute_view())[0]) *
                    256U,
                rec),
            ref.dev_ctx.compute_view());
        const auto pg0_pp = download<std::uint16_t>(
            head.zone3_device_arena.span().subspan(
                static_cast<std::size_t>(
                    download<std::int32_t>(head.aux_pool.device_page_table_span(tid).subspan(0, 4),
                                           head.dev_ctx.compute_view())[0]) *
                    256U,
                rec),
            head.dev_ctx.compute_view());
        check_bf16_close(pg0_ref, pg0_pp);
    }
}

namespace {

void bind_cp_test_pages(Qwen35InstanceState& st, std::uint32_t rows, std::uint32_t pages) {
    std::size_t off = 16U << 20;
    for (std::uint32_t t = 0; t < st.ctx_layout.compiled.paged_tracks.size(); ++t) {
        const std::size_t rec =
            std::max<std::size_t>(256U, st.ctx_layout.compiled.paged_tracks[t].record_bytes);
        for (std::uint32_t row = 0; row < rows; ++row) {
            for (std::uint32_t pg = 0; pg < pages; ++pg) {
                const auto page_off = static_cast<std::int32_t>(off / 256U);
                copy_bytes(st.aux_pool.device_page_table_span(t).subspan(
                               (row * st.aux_pool.max_logical_pages() + pg) * sizeof(page_off),
                               sizeof(page_off)),
                           {reinterpret_cast<const std::byte*>(&page_off), sizeof(page_off)},
                           st.dev_ctx.compute_view());
                off += (rec + 255U) & ~std::size_t{255U};
            }
        }
    }
}

std::vector<model::SequenceStepOutput> run_cp_step(Qwen35InstanceState& st,
                                                   const model::StepCommand& cmd,
                                                   PinnedHostBuffer& staging) {
    auto scope = st.ws_arena.scope();
    GpuStepContext ctx{cmd,
                       0,
                       st.dev_ctx.compute_view(),
                       st.zone3_device_arena,
                       nullptr,
                       st.aux_pool,
                       st.ws_arena,
                       {},
                       staging.span()};
    REQUIRE(st.step_executor->execute_step(ctx) == StepSubmitStatus::Completed);
    st.dev_ctx.synchronize(StreamDomain::Compute);
    return st.step_executor->decode_outputs(cmd, staging.span());
}

std::vector<std::uint16_t> read_continuation_vec(Qwen35InstanceState& st, int row) {
    const auto f   = st.ctx_layout.state_field(st.ctx_layout.continuation_field_idx);
    const auto off = static_cast<std::size_t>(row) * (4U << 20) + f.offset_bytes;
    return download<std::uint16_t>(st.zone3_device_arena.span().subspan(off, f.per_layer_bytes),
                                   st.dev_ctx.compute_view());
}

std::vector<std::uint16_t> run_direct_mtp_batched(Qwen35InstanceState& st, int pos,
                                                  const std::vector<std::uint16_t>& cond_h) {
    auto exec             = st.dev_ctx.compute_view();
    const std::int32_t H  = static_cast<std::int32_t>(st.model_cfg.text.hidden_size);
    const std::int32_t tid = 42;
    const std::int32_t en  = 1;
    const std::int32_t vc  = 1;
    const std::int32_t tr  = 0;

    DeviceBuffer d_tid(0, 4), d_cond(0, cond_h.size() * 2U), d_en(0, 4), d_pos(0, 4), d_vc(0, 4),
        d_tr(0, 4), d_out(0, static_cast<std::size_t>(H) * 2U);
    copy_bytes(d_tid.span(), {reinterpret_cast<const std::byte*>(&tid), 4}, exec);
    copy_bytes(d_cond.span(), {reinterpret_cast<const std::byte*>(cond_h.data()), d_cond.size()},
               exec);
    copy_bytes(d_en.span(), {reinterpret_cast<const std::byte*>(&en), 4}, exec);
    copy_bytes(d_pos.span(), {reinterpret_cast<const std::byte*>(&pos), 4}, exec);
    copy_bytes(d_vc.span(), {reinterpret_cast<const std::byte*>(&vc), 4}, exec);
    copy_bytes(d_tr.span(), {reinterpret_cast<const std::byte*>(&tr), 4}, exec);

    MtpStepInput min{};
    min.token_ids         = Tensor(d_tid.span(), DType::I32, {1, 1});
    min.conditioning      = Tensor(d_cond.span(), DType::BF16, {H, 1});
    min.embedding_enabled = Tensor(d_en.span(), DType::I32, {1});
    min.positions         = Tensor(d_pos.span(), DType::I32, {1, 1});
    min.valid_columns     = Tensor(d_vc.span(), DType::I32, {1});
    min.table_rows        = Tensor(d_tr.span(), DType::I32, {1});
    min.mtp_kv            = st.ctx_layout.bind_paged_track(
        st.ctx_layout.mtp_kv_track_id, st.zone3_device_arena.span(), st.aux_pool);

    Tensor norm_out(d_out.span(), DType::BF16, {H, 1});
    auto scope = st.ws_arena.scope();
    st.mtp_exec->forward_batched(min, norm_out, nullptr, st.ws_arena, exec);
    st.dev_ctx.synchronize(StreamDomain::Compute);
    return download<std::uint16_t>(d_out.span(), exec);
}

void check_bf16_vectors_close(const std::vector<std::uint16_t>& got,
                              const std::vector<std::uint16_t>& ref, float abs_tol = 0.05F,
                              float rel_tol = 0.03F) {
    REQUIRE(got.size() == ref.size());
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float g = as_float(got[i]);
        const float r = as_float(ref[i]);
        REQUIRE(std::isfinite(g));
        REQUIRE(std::isfinite(r));
        CHECK(std::fabs(g - r) <= std::max(abs_tol, rel_tol * std::fabs(r)));
    }
}

} // namespace

TEST_CASE("Qwen3.5 packed CP matches CP=1 across PCP2 and DCP2 prefill, decode and MTP") {
    const SyntheticArtifact file{build_synthetic_qwen35(false, false)};

    auto make_opts = [&](bool parallel, std::uint32_t tp, std::uint32_t pcp, std::uint32_t dcp,
                         std::uint32_t rank) {
        auto opt                 = parallel ? parallel_options(file) : load_options(file);
        opt.kv_quant             = model::KvQuantKind::Bf16;
        opt.speculative          = model::SpeculativeKind::Mtp;
        opt.draft_tokens         = 2;
        opt.enable_graph         = false;
        opt.max_batch_size       = 2;
        opt.max_prefill_tokens   = 256;
        opt.max_context_tokens   = 512;
        opt.parallel.tp_size     = tp;
        opt.parallel.pcp_size    = pcp;
        opt.parallel.dcp_size    = dcp;
        opt.rank                 = rank;
        return opt;
    };

    // Baseline single-rank CP=1
    Qwen35InstanceState ref(make_opts(false, 1, 1, 1, 0));
    bind_cp_test_pages(ref, 2, 8);
    PinnedHostBuffer stg_ref(1U << 20);

    // Step 1: 140-token prefill (spans 3 KV blocks: blocks 0, 1, 2 -> both CP ranks hold live KV!)
    model::StepCommand cmd_p1{};
    cmd_p1.step_id = 1;
    cmd_p1.mode    = model::StepMode::Prefill;
    cmd_p1.work.push_back(prompt_row(0, 0, 140));
    run_cp_step(ref, cmd_p1, stg_ref);
    const auto ref_cont1 = read_continuation_vec(ref, 0);

    // Step 2: 1-token prefill (N=1 -> exercises non-split pure PCP peers=1 AllGather on PCP2!)
    model::StepCommand cmd_p2{};
    cmd_p2.step_id = 2;
    cmd_p2.mode    = model::StepMode::Prefill;
    auto w_p2      = prompt_row(0, 140, 1);
    w_p2.sample    = true;
    cmd_p2.work.push_back(std::move(w_p2));
    run_cp_step(ref, cmd_p2, stg_ref);
    const auto ref_cont2 = read_continuation_vec(ref, 0);

    // Step 3: Batched decode step (B=1, pos=141)
    model::StepCommand cmd_dec{};
    cmd_dec.step_id        = 3;
    cmd_dec.mode           = model::StepMode::Decode;
    cmd_dec.is_decode_step = true;
    auto w_dec             = prompt_row(0, 141, 1);
    w_dec.kind             = model::SequenceWorkKind::Decode;
    w_dec.sample           = true;
    cmd_dec.work.push_back(std::move(w_dec));
    run_cp_step(ref, cmd_dec, stg_ref);
    const auto ref_dec_h = download<std::uint16_t>(
        ref.step_executor->g_norm_h.const_memory_span().subspan(0, 512U * 2U),
        ref.dev_ctx.compute_view());

    // Step 4: Direct batched MTP forward with identical conditioning
    const auto ref_mtp_h = run_direct_mtp_batched(ref, 141, ref_cont2);

    // Verify both pure PCP=2 (TP=1, PCP=2, DCP=1) and pure DCP=2 (TP=2, PCP=1, DCP=2).
    struct CpMode {
        const char* name;
        std::uint32_t tp;
        std::uint32_t pcp;
        std::uint32_t dcp;
    };
    for (const auto& mode : {CpMode{"PCP2", 1, 2, 1}, CpMode{"DCP2", 2, 1, 2}}) {
        CAPTURE(mode.name);
        Qwen35InstanceState r0(make_opts(true, mode.tp, mode.pcp, mode.dcp, 0));
        Qwen35InstanceState r1(make_opts(true, mode.tp, mode.pcp, mode.dcp, 1));
        bind_cp_test_pages(r0, 2, 8);
        bind_cp_test_pages(r1, 2, 8);
        PinnedHostBuffer stg0(1U << 20), stg1(1U << 20);

        auto run_both = [&](const model::StepCommand& cmd) {
            auto f0 = std::async(std::launch::async, [&] { return run_cp_step(r0, cmd, stg0); });
            auto f1 = std::async(std::launch::async, [&] { return run_cp_step(r1, cmd, stg1); });
            (void)f0.get();
            return f1.get();
        };

        run_both(cmd_p1);
        check_bf16_vectors_close(read_continuation_vec(r0, 0), ref_cont1);

        run_both(cmd_p2);
        check_bf16_vectors_close(read_continuation_vec(r0, 0), ref_cont2);

        run_both(cmd_dec);
        const auto got_dec_h = download<std::uint16_t>(
            r0.step_executor->g_norm_h.const_memory_span().subspan(0, 512U * 2U),
            r0.dev_ctx.compute_view());
        check_bf16_vectors_close(got_dec_h, ref_dec_h);

        auto m0 = std::async(std::launch::async,
                             [&] { return run_direct_mtp_batched(r0, 141, ref_cont2); });
        auto m1 = std::async(std::launch::async,
                             [&] { return run_direct_mtp_batched(r1, 141, ref_cont2); });
        const auto got_mtp_h = m0.get();
        (void)m1.get();
        check_bf16_vectors_close(got_mtp_h, ref_mtp_h);

        // Also exercise full SpeculativeVerify (MTP propose + target verify W=3) end-to-end.
        model::StepCommand cmd_spec{};
        cmd_spec.step_id      = 4;
        cmd_spec.mode         = model::StepMode::SpeculativeVerify;
        cmd_spec.verify_width = 3U;
        auto w_spec           = prompt_row(0, 142, 1);
        w_spec.kind           = model::SequenceWorkKind::SpecVerify;
        w_spec.draft_budget   = 2U;
        w_spec.sample         = true;
        cmd_spec.work.push_back(std::move(w_spec));
        const auto spec_out = run_both(cmd_spec);
        REQUIRE(spec_out.size() == 1U);
        CHECK(spec_out[0].generated_tokens.size() >= 1U);
        CHECK(spec_out[0].generated_tokens.size() <= 3U);
    }
}

TEST_CASE("Qwen3.5 four-rank hybrid PCP2 x DCP2 packed merge matches CP=1") {
    ProcessRanks ranks("Qwen3.5 four-rank hybrid PCP2*");
    CAPTURE(ranks.rank);

    const SyntheticArtifact file{build_synthetic_qwen35(false, false)};

    auto make_opts = [&](bool parallel, std::uint32_t tp, std::uint32_t pcp, std::uint32_t dcp,
                         std::uint32_t rank) {
        auto opt                 = parallel ? parallel_options(file) : load_options(file);
        opt.kv_quant             = model::KvQuantKind::Bf16;
        opt.speculative          = model::SpeculativeKind::Mtp;
        opt.draft_tokens         = 2;
        opt.enable_graph         = false;
        opt.max_batch_size       = 2;
        opt.max_prefill_tokens   = 64;
        opt.max_context_tokens   = 512;
        opt.parallel.tp_size     = tp;
        opt.parallel.pcp_size    = pcp;
        opt.parallel.dcp_size    = dcp;
        opt.rank                 = rank;
        return opt;
    };

    Qwen35InstanceState state(make_opts(true, 2, 2, 2, static_cast<std::uint32_t>(ranks.rank)));
    bind_cp_test_pages(state, 2, 8);
    PinnedHostBuffer stg(1U << 20);

    // 7 chunks x 32 tokens = 224 tokens (spans 4 KV blocks: 0..3 -> ALL 4 kv_cp ranks own KV!)
    // Each chunk packed U8 payload is <= 64 KiB (comfortably below UNIX SOCK_SEQPACKET limit).
    std::uint64_t step_id = 1;
    for (int c = 0; c < 7; ++c) {
        model::StepCommand cmd{};
        cmd.step_id = step_id++;
        cmd.mode    = model::StepMode::Prefill;
        auto w      = prompt_row(0, c * 32, 32);
        w.sample    = (c == 6);
        cmd.work.push_back(std::move(w));
        run_cp_step(state, cmd, stg);
    }
    const auto got_cont = read_continuation_vec(state, 0);

    model::StepCommand cmd_dec{};
    cmd_dec.step_id        = step_id++;
    cmd_dec.mode           = model::StepMode::Decode;
    cmd_dec.is_decode_step = true;
    auto w_dec             = prompt_row(0, 224, 1);
    w_dec.kind             = model::SequenceWorkKind::Decode;
    w_dec.sample           = true;
    cmd_dec.work.push_back(std::move(w_dec));
    run_cp_step(state, cmd_dec, stg);
    const auto got_dec_h = download<std::uint16_t>(
        state.step_executor->g_norm_h.const_memory_span().subspan(0, 512U * 2U),
        state.dev_ctx.compute_view());

    const auto got_mtp_h = run_direct_mtp_batched(state, 224, got_cont);

    // Full SpeculativeVerify step under 2D PCP2 x DCP2
    model::StepCommand cmd_spec{};
    cmd_spec.step_id      = step_id++;
    cmd_spec.mode         = model::StepMode::SpeculativeVerify;
    cmd_spec.verify_width = 3U;
    auto w_spec           = prompt_row(0, 225, 1);
    w_spec.kind           = model::SequenceWorkKind::SpecVerify;
    w_spec.draft_budget   = 2U;
    w_spec.sample         = true;
    cmd_spec.work.push_back(std::move(w_spec));
    const auto spec_out = run_cp_step(state, cmd_spec, stg);
    REQUIRE(spec_out.size() == 1U);
    CHECK(spec_out[0].generated_tokens.size() >= 1U);
    CHECK(spec_out[0].generated_tokens.size() <= 3U);

    if (ranks.rank == 0) {
        Qwen35InstanceState ref(make_opts(false, 1, 1, 1, 0));
        bind_cp_test_pages(ref, 2, 8);
        PinnedHostBuffer stg_ref(1U << 20);
        std::uint64_t ref_step = 1;
        for (int c = 0; c < 7; ++c) {
            model::StepCommand cmd{};
            cmd.step_id = ref_step++;
            cmd.mode    = model::StepMode::Prefill;
            auto w      = prompt_row(0, c * 32, 32);
            w.sample    = (c == 6);
            cmd.work.push_back(std::move(w));
            run_cp_step(ref, cmd, stg_ref);
        }
        const auto ref_cont = read_continuation_vec(ref, 0);
        check_bf16_vectors_close(got_cont, ref_cont);

        cmd_dec.step_id = ref_step++;
        run_cp_step(ref, cmd_dec, stg_ref);
        const auto ref_dec_h = download<std::uint16_t>(
            ref.step_executor->g_norm_h.const_memory_span().subspan(0, 512U * 2U),
            ref.dev_ctx.compute_view());
        check_bf16_vectors_close(got_dec_h, ref_dec_h);

        const auto ref_mtp_h = run_direct_mtp_batched(ref, 224, got_cont);
        check_bf16_vectors_close(got_mtp_h, ref_mtp_h);
    }
}
