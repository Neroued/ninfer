#include "common/qwen/vision/media_cache.h"
#include <atomic>
#include <chrono>
#include <thread>
#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "common/coupled_vocab.h"
#include "common/dflash/executor.h"
#include "qwen3_5/config.h"
#include "qwen3_5/context_schema.h"
#include "qwen3_5/execution/dflash.h"
#include "qwen3_5/execution/mtp.h"
#include "qwen3_5/execution/text.h"
#include "qwen3_5/program/register.h"
#include "qwen3_5/weights.h"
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

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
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
    std::vector<Obj> objs;
    std::vector<std::pair<std::string, std::string>> bindings;
    std::vector<std::byte> payload;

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
        add_bf16(pref + "attention/query", {HqD, H});
        add_bf16(pref + "attention/key", {HkD, H});
        add_bf16(pref + "attention/gate", {HqD, H});
        add_bf16(pref + "attention/value", {HkD, H});
        add_bf16(pref + "attention/query_norm", {D}, 0.0F);
        add_bf16(pref + "attention/key_norm", {D}, 0.0F);
        add_bf16(pref + "attention/output", {H, HqD});
    }

    void add_dense_mlp(const std::string& pref, std::uint64_t H, std::uint64_t I) {
        add_bf16(pref + "mlp/gate", {I, H});
        add_bf16(pref + "mlp/up", {I, H});
        add_bf16(pref + "mlp/down", {H, I});
    }

    void add_moe_ffn(const std::string& pref, std::uint64_t H, std::uint64_t E, std::uint64_t Ir,
                     std::uint64_t Is) {
        add_bf16(pref + "moe/router", {E, H});
        add_bf16(pref + "moe/shared_score", {1, H});
        add_bf16(pref + "moe/shared/gate", {Is, H});
        add_bf16(pref + "moe/shared/up", {Is, H});
        add_bf16(pref + "moe/shared/down", {H, Is});
        for (std::uint64_t e = 0; e < E; ++e) {
            const std::string ep = pref + "moe/experts/" + std::to_string(e) + "/";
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
            json += R"(],"format":")" + o.format + R"(","layout":"contiguous_le_v1","offset":)" +
                    std::to_string(o.offset) + R"(,"bytes":)" + std::to_string(o.bytes) + "}";
        }
        json += "],";
        json += R"("components":{)" + components_json + "},";
        json += R"("bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) { json += ","; }
            json += R"(")" + bindings[i].first + R"(":{"object":")" + bindings[i].second + R"("})";
        }
        json += R"(},"uses":[],"metadata":{"name":"synthetic-qwen3_5"}})";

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
    std::uint32_t mask_id  = 256;
    std::string generation = R"({"eos_token_id":255})";
    std::string mtp_config = "{}";
    std::string axes       = "[11,11,10]";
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
    for (std::uint32_t layer = 2; layer < opt.layers; ++layer) {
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
    b.add_bf16(dfp + "/feature_projection", {H, captured * H}, opt.zero_context ? 0.F : 0.02F);
    b.add_bf16(dfp + "/context_norm", {H}, 1.0F);
    b.add_bf16(dfp + "/final_norm", {H}, 1.0F);
    for (std::uint32_t l = 0; l < df_layers; ++l) {
        const std::string lp = dfp + "/layers/" + std::to_string(l) + "/";
        b.add_bf16(lp + "input_norm", {H}, 1.0F);
        b.add_bf16(lp + "post_attention_norm", {H}, 1.0F);
        b.add_bf16(lp + "attention/query", {HqD, H});
        b.add_bf16(lp + "attention/key", {HkD, H});
        b.add_bf16(lp + "attention/value", {HkD, H});
        b.add_bf16(lp + "attention/query_norm", {D}, 1.0F);
        b.add_bf16(lp + "attention/key_norm", {D}, 1.0F);
        b.add_bf16(lp + "attention/output", {H, HqD});
        b.add_dense_mlp(lp, H, I);
        if (dflash_v2) {
            const std::uint64_t G = H / 16;
            b.add_bf16(lp + "attention_conv/base_kernel", {2, 2, H});
            b.add_bf16(lp + "attention_conv/kernel_projection", {4 * G, H});
            b.add_bf16(lp + "mlp_conv/base_kernel", {2, 2, H});
            b.add_bf16(lp + "mlp_conv/kernel_projection", {4 * G, H});
        }
    }
    if (dflash_v2) {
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
    if (opt.tied) { replace(text_cfg, "false", "true"); }
    replace(text_cfg, "[11,11,10]", opt.axes);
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
    std::string targets = "[0";
    for (std::uint32_t i = 1; i < captured; ++i) { targets += "," + std::to_string(i); }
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

model::ModelLoadOptions load_options(const SyntheticArtifact& file) {
    model::ModelLoadOptions opt{};
    opt.artifact_path          = file.path.string();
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
    REQUIRE(cursor <= desc.zone3_device_bytes);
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

void run_fullstack_exercise(bool is_moe, bool dflash_v2, KvQuantMode kv_mode) {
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
    REQUIRE(weights.proposal.indexed);

    ContextBuildOptions copts{};
    copts.kv_quant      = kv_mode;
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
    common::dflash::DFlashExecutor dflash_exec(bind_dflash(cfg, ctx_layout, weights, rid, comm));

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
        vocab_exec.sample_step(last_h, weights.output_head.weight, nullptr, Tensor{}, live1,
                               Tensor{}, Tensor{}, true, ops::kSamplePurposePrefill, out_tok,
                               Tensor{}, ws, exec);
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
        mtp_exec.propose_top1(mtp_norm, vocab_exec, d_fp, d_lv, model::ProposalHeadMode::Optimized,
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
        ops::SamplingConfig h_sc{};
        h_sc.temperature = 0.0F;
        DeviceBuffer d_sc(0, sizeof(ops::SamplingConfig));
        copy_bytes(d_sc.span(), ConstMemorySpan(reinterpret_cast<const std::byte*>(&h_sc), sizeof(h_sc), MemoryKind::Cpu), exec);
        const auto* d_sc_ptr = reinterpret_cast<const ops::SamplingConfig*>(d_sc.data());
        din.block_width      = W;
        din.proposal_head    = model::ProposalHeadMode::Optimized;
        din.sampling_configs = d_sc_ptr;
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
        vocab_exec.verify_and_accept(norm_wb, weights.output_head.weight, d_sc_ptr, drafts_kb, d_ext,
                                     d_fp, d_vc, d_lv, lic_tok, lic_cnt, ws, exec,
                                     dflash_v2 ? &cids : nullptr, dflash_v2 ? &pq : nullptr,
                                     !dflash_v2);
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

TEST_CASE("Synthetic Qwen3.5 Dense + FP8 KV + MTP + DFlash2 full-stack") {
    run_fullstack_exercise(/*is_moe=*/false, /*dflash_v2=*/true, KvQuantMode::Fp8G128);
}

TEST_CASE("Synthetic Qwen3.5 MoE + INT8 KV + MTP + DFlash1 full-stack") {
    run_fullstack_exercise(/*is_moe=*/true, /*dflash_v2=*/false, KvQuantMode::Int8G64);
}

TEST_CASE("Qwen3.5 rejects explicit non-Auto PLE placement fail-fast") {
    const SyntheticArtifact synth{build_synthetic_qwen35(/*is_moe=*/false, /*dflash_v2=*/false)};
    for (const auto placement :
         {model::PlePlacement::Device, model::PlePlacement::Host, model::PlePlacement::Disk}) {
        CAPTURE(placement);
        model::ModelLoadOptions opt{};
        opt.artifact_path = synth.path.string();
        opt.ple_placement = placement;
        CHECK_THROWS_AS((void)models::qwen3_5::create_qwen3_5_instance(opt), std::invalid_argument);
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
             Case{"MTP", {.drafts = false}, Kind::Mtp},
             Case{"DFlash", {.drafts = false}, Kind::DFlash},
             Case{"optimized", {.proposal = false}, Kind::Mtp},
             Case{"optimized", {.proposal = false}, Kind::DFlash},
             Case{"proposal ID", {.invalid_index = true}, Kind::Mtp},
             Case{"tokenizer", {.merge_id = 257}},
             Case{"tokenizer", {.merge_id = 512}},
             Case{"DFlash mask", {.mask_id = 257}, Kind::DFlash},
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
        CHECK_THROWS_WITH_AS(create_qwen3_5_instance(opt), doctest::Contains(test.rejected_field),
                             std::invalid_argument);
    }
}

TEST_CASE("Qwen3.5 rejects incompatible collectives and capture before attempting rendezvous") {
    const SyntheticArtifact file{build_synthetic_qwen35(true, false)};
    auto opt                   = load_options(file);
    opt.speculative            = model::SpeculativeKind::DFlash;
    opt.parallel.dp_size       = 2;
    opt.parallel.vocab_tp_size = 2;
    // Without the planning guards the next error would be a missing endpoint exchange.
    CHECK_THROWS_WITH_AS(create_qwen3_5_instance(opt), doctest::Contains("DFlash"),
                         std::invalid_argument);

    opt                            = load_options(file);
    opt.parallel.tp_size           = 2;
    opt.parallel.adp_size          = 2;
    opt.enable_graph               = true;
    opt.memory.expert_cache_budget = 4U << 20;
    CHECK_THROWS_WITH_AS(create_qwen3_5_instance(opt), doctest::Contains("ADP"),
                         std::invalid_argument);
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
            const auto read = [&](const Weight& weight) {
                std::vector<std::uint16_t> values(256 * 512);
                copy_bytes({reinterpret_cast<std::byte*>(values.data()), values.size() * 2,
                            MemoryKind::Cpu},
                           {static_cast<const std::byte*>(weight.qdata), values.size() * 2,
                            weight.memory_kind, weight.device_id},
                           exec);
                return values;
            };
            const auto rows = read(w);
            CHECK(rows == read(stem.token_embedding));
            CHECK(rows.front() != 0);
            if (draft) { CHECK(rows == read(head.mtp_token_embedding)); }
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
    StartupMemoryPlanner planner(device_memory_snapshot(0), MemoryPolicyConfig{});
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
    const auto layout = build_context_layout(cfg, topology, 1, ContextBuildOptions{});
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

        // Also exercise the separate full-domain optimized proposal head. The grammar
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
    opt.proposal_head = model::ProposalHeadMode::Full;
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
    const auto parse = [&](const std::string& config) {
        std::string components = R"("text":{"config":{}})";
        if (!config.empty()) { components += "," + config; }
        builder.write_to(file.path, components);
        return common::dflash::parse_dflash_config(artifact::Reader(file.path), 2, 512);
    };
    CHECK_FALSE(parse("").present);
    const std::string base =
        R"("dflash2":{"target":"text","config":{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","max_position_embeddings":4096,"num_hidden_layers":1,"intermediate_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":128,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000.0},"layer_types":["sliding_attention"],"sliding_window":64,"is_causal":true,"dflash_config":{"target_layer_ids":[1,0],"mask_token_id":511,"conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}}})";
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
    const auto matrix = [&](int n, int k, const auto& init, QType type = QType::BF16) {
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
        const WeightParent parent{g, MemoryKind::Device, 0, upload(data).data, {}};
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
    const auto embedding = matrix(rows, H, [](int i) { return i < H ? 1 : -1; });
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

    ops::SamplingConfig sampling{};
    sampling.temperature = 0.F;
    DFlashProposeInput in{};
    in.anchors   = scalar(begin);
    in.frontiers = scalar(0);
    in.live_rows = scalar(1);
    in.state     = {ring.span(), offsets, offsets, ring.size(), 1};
    in.sampling_configs =
        reinterpret_cast<const ops::SamplingConfig*>(upload(std::array{sampling}).data);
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
    CHECK(run(4, true, Optimized).front() == begin + 7);
    CHECK(run(4, false, Optimized).front() == begin + 3);
    CHECK(run(4, true, Full).front() == begin + 9);
    cfg.is_v2 = weights.is_v2 = true;
    for (const auto type : {QType::BF16, QType::Q8_G32_FP16}) {
        CAPTURE(type);
        // Predecessor 7 boosts successor 11 above the unary winner at the second step.
        const auto codebook = [&](int token) {
            const int code = type == QType::BF16 ? 1 : 2;
            return matrix(
                vocab_size, rank, [&](int i) { return i == token * rank ? code : 0; }, type);
        };
        weights.selector_pred_codebook = codebook(begin + 7);
        weights.selector_succ_codebook = codebook(begin + 11);
        const auto causal              = run(4, true, Optimized);
        const auto symmetric           = run(4, false, Optimized);
        CHECK(causal[0] == begin + 7);
        CHECK(causal[1] == begin + 11);
        CHECK(symmetric[0] == begin + 3);
        CHECK(symmetric[1] == begin + 3);
        CHECK(run(4, true, Full).front() == begin + 9);
        CHECK(run(18, true, Optimized)[1] == begin + 11);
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
