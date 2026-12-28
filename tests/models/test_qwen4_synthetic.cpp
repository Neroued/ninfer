#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "eplb_synthetic.h"

#include "common/dflash/executor.h"
#include "common/runtime_assembly.h"
#include "ninfer/ops/weight_preparer.h"
#include "ninfer/distributed/media_transfer.h"
#include "ninfer/core/task_pool.h"
#include <thread>
#include <curl/curl.h>
#include "ninfer/artifact/reader.h"
#include "ninfer/context/store.h"
#include "qwen4/program/internal.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/json/json.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "qwen4/config.h"
#include "qwen4/context_schema.h"
#include "qwen4/expert_priority.h"
#include "qwen4/ple/parameters.h"
#include "qwen4/sharding.h"
#include "qwen4/weights.h"
#include "common/target_hardware.h"

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

namespace ninfer::test {
extern thread_local std::vector<std::vector<std::byte>> sent_payloads;
}

namespace {

using namespace ninfer;
using namespace ninfer::models::qwen4;

void write_u64_le(std::byte* dst, std::uint64_t v) {
    for (int i = 0; i < 8; ++i) { dst[i] = static_cast<std::byte>((v >> (8 * i)) & 0xFFU); }
}

std::vector<std::byte> make_ple_controls(std::uint32_t total_rows) {
    std::vector<std::byte> buf(280, std::byte{0});
    auto put = [&](std::size_t idx, std::int64_t val) {
        write_u64_le(buf.data() + idx * 8U, static_cast<std::uint64_t>(val));
    };
    put(0, 1000003LL);
    put(1, 1000033LL);
    put(2, 1000037LL);
    const std::int64_t per_head = static_cast<std::int64_t>(total_rows / 16U);
    for (std::size_t h = 0; h < 16U; ++h) {
        put(3U + h, per_head);
        put(19U + h, static_cast<std::int64_t>(h) * per_head);
    }
    return buf;
}

struct TempArtifact {
    std::filesystem::path path;
    ~TempArtifact() {
        std::error_code ec;
        std::filesystem::remove(path, ec);
    }
};

struct Qwen4SynthBuilder {
    struct Obj {
        std::string id;
        std::string kind = "tensor";
        std::vector<std::uint64_t> shape;
        std::string format;
        std::string layout = "contiguous_le_v1";
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct PartRef {
        std::string obj;
        std::uint64_t begin = 0;
        std::uint64_t end   = 0;
    };
    struct Bind {
        std::string name;
        std::string single_obj;
        std::vector<PartRef> parts;
    };

    std::vector<Obj> objs;
    std::vector<Bind> bindings;
    std::vector<std::pair<std::string, std::string>> text_resources;
    std::vector<std::byte> payload;

    std::string add_tensor_obj(const std::vector<std::uint64_t>& shape, std::string format,
                               std::size_t elem_bytes) {
        const std::string id = "weight/" + std::to_string(objs.size());
        std::uint64_t elems  = 1;
        for (const auto d : shape) { elems *= d; }
        const std::uint64_t bytes = elems * elem_bytes;
        const std::uint64_t off   = artifact::align_up(payload.size(), 256, "off");
        payload.resize(static_cast<std::size_t>(off + bytes), std::byte{0});
        objs.push_back(Obj{id, "tensor", shape, std::move(format), "contiguous_le_v1", off, bytes});
        return id;
    }

    void bind_bf16(const std::string& name, const std::vector<std::uint64_t>& shape) {
        const auto id = add_tensor_obj(shape, "bf16", 2U);
        bindings.push_back(Bind{name, id, {}});
    }

    void bind_fp32(const std::string& name, const std::vector<std::uint64_t>& shape) {
        const auto id = add_tensor_obj(shape, "fp32", 4U);
        bindings.push_back(Bind{name, id, {}});
    }

    void add_resource(const std::string& role, std::span<const std::byte> data) {
        const std::string id    = "resource/text/" + role;
        const std::uint64_t off = artifact::align_up(payload.size(), 64, "res");
        payload.resize(static_cast<std::size_t>(off + data.size()), std::byte{0});
        if (!data.empty()) { std::memcpy(payload.data() + off, data.data(), data.size()); }
        objs.push_back(Obj{id, "resource", {}, "", "", off, data.size()});
        text_resources.emplace_back(role, id);
    }

    struct Use {
        std::string parameter, input;
        std::string policy = "A16Only";
        std::vector<std::pair<std::string, std::string>> auxiliaries{};
    };

    std::vector<Use> uses;

    Bind& binding(const std::string& name) {
        auto it = std::ranges::find(bindings, name, &Bind::name);
        if (it == bindings.end()) throw std::logic_error("missing synthetic binding " + name);
        return *it;
    }

    void alias(const std::string& name, const std::string& source) {
        auto b = binding(source);
        b.name = name;
        bindings.push_back(std::move(b));
    }

    void add_model_uses() {
        const auto add = [&](const std::string& prefix, const std::string& input,
                             std::initializer_list<const char*> names) {
            for (const auto* name : names) {
                const auto param = prefix + name;
                if (std::ranges::find(bindings, param, &Bind::name) != bindings.end())
                    uses.push_back({param, prefix + input});
            }
        };
        const auto hc = [&](const std::string& p) {
            add(p, "normalized_streams", {"down", "inject"});
            add(p, "lowrank_activation", {"up"});
        };
        for (const std::string component : {"text/", "mtp/"}) {
            add(component, "final_hidden", {"output_head"});
            hc(component + "final_hc/");
            for (int layer = 0; layer < 4; ++layer) {
                const auto p = component + "layers/" + std::to_string(layer) + "/";
                hc(p + "attention_hc/");
                hc(p + "ffn_hc/");
                hc(p + "moe_hc/");
                add(p, "attention_input",
                    {"gdn/query", "gdn/key", "gdn/value", "gdn/z", "gdn/a_projection",
                     "gdn/b_projection", "attention/query", "attention/key", "attention/value",
                     "attention/output_gate", "attention/index_query", "attention/index_key"});
                add(p, "gdn/gated_output", {"gdn/output"});
                add(p, "attention/gated_output", {"attention/output"});
                add(p, "ple/embedding", {"ple/key", "ple/value"});
                add(p, "ffn_input", {"ffn/gate", "ffn/up"});
                add(p, "ffn/product", {"ffn/down"});
                add(p, "moe_input",
                    {"moe/router", "moe/shared_score", "moe/shared/gate", "moe/shared/up",
                     "moe/experts/gate", "moe/experts/up"});
                add(p, "moe/shared/product", {"moe/shared/down"});
                add(p, "moe/experts/product", {"moe/experts/down"});
            }
        }
        add("mtp/", "normalized_embedding", {"fc_embedding"});
        add("mtp/", "normalized_hidden_streams", {"fc_hidden"});
        add("dflash2/", "target_features", {"feature_projection"});
        add("dflash2/", "final_hidden", {"output_head", "candidate_selector/hidden_projection"});
        add("dflash2/", "context_input",
            {"layers/0/attention/context_key", "layers/0/attention/context_value"});
        const std::string dp = "dflash2/layers/0/";
        add(dp, "query_projection_input", {"attention/query", "attention/key", "attention/value"});
        add(dp, "attention_output", {"attention/output"});
        add(dp, "mlp_input", {"mlp/gate", "mlp/up"});
        add(dp, "mlp_product", {"mlp/down"});
        add(dp, "attention_conv_input", {"attention_conv/kernel_projection"});
        add(dp, "mlp_conv_input", {"mlp_conv/kernel_projection"});
    }

    void write_to(const std::filesystem::path& path, const std::string& text_cfg_json,
                  const std::string& extra_components = "", bool include_text_proposal = false) {
        const std::uint64_t payload_total = artifact::align_up(payload.size(), 4096, "total");
        payload.resize(static_cast<std::size_t>(payload_total), std::byte{0});

        std::string json = "{";
        json += R"("files":[{"path":null,"payload_bytes":)" + std::to_string(payload_total) + "}],";
        json += R"("objects":[)";
        for (std::size_t i = 0; i < objs.size(); ++i) {
            if (i > 0) { json += ","; }
            const auto& o = objs[i];
            if (o.kind == "tensor") {
                json += R"({"id":")" + o.id + R"(","kind":"tensor","shape":[)";
                for (std::size_t j = 0; j < o.shape.size(); ++j) {
                    if (j > 0) { json += ","; }
                    json += std::to_string(o.shape[j]);
                }
                json += R"(],"format":")" + o.format + R"(","layout":")" + o.layout +
                        R"(","offset":)" + std::to_string(o.offset) + R"(,"bytes":)" +
                        std::to_string(o.bytes) + "}";
            } else {
                json += R"({"id":")" + o.id + R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)" +
                        std::to_string(o.offset) + R"(,"bytes":)" + std::to_string(o.bytes) + "}";
            }
        }
        json += "],";
        json += R"("components":{"text":{"config":)" + text_cfg_json + R"(,"resources":{)";
        for (std::size_t i = 0; i < text_resources.size(); ++i) {
            if (i > 0) { json += ","; }
            json += R"(")" + text_resources[i].first + R"(":")" + text_resources[i].second + R"(")";
        }
        json += "}";
        if (include_text_proposal) { json += R"(,"proposal":{"domain":"full"})"; }
        json += "}";
        if (!extra_components.empty()) { json += "," + extra_components; }
        json += "},";
        json += R"("bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) { json += ","; }
            const auto& b = bindings[i];
            if (!b.single_obj.empty()) {
                json += R"(")" + b.name + R"(":{"object":")" + b.single_obj + R"("})";
            } else {
                json += R"(")" + b.name + R"(":{"parts":[)";
                for (std::size_t j = 0; j < b.parts.size(); ++j) {
                    if (j > 0) { json += ","; }
                    json += R"({"object":")" + b.parts[j].obj + R"(","range":[)" +
                            std::to_string(b.parts[j].begin) + "," +
                            std::to_string(b.parts[j].end) + "]}";
                }
                json += "]}";
            }
        }
        json += R"(},"uses":[)";
        for (std::size_t i = 0; i < uses.size(); ++i) {
            const auto& u = uses[i];
            if (i) json += ",";
            json += R"({"parameter":")" + u.parameter + R"(","input":")" + u.input + "\"";
            if (!u.policy.empty()) json += R"(,"activation_policy":")" + u.policy + "\"";
            json += R"(,"auxiliaries":{)";
            for (std::size_t j = 0; j < u.auxiliaries.size(); ++j) {
                if (j) json += ",";
                const auto& [role, obj] = u.auxiliaries[j];
                json += "\"" + role + R"(":{"object":")" + obj + R"("})";
            }
            json += "}}";
        }
        json += R"(],"metadata":{"name":"synthetic-qwen4"}})";

        std::array<std::byte, 32> header{};
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        write_u64_le(header.data() + 8, json.size());
        const auto payload_start =
            artifact::align_up(32 + json.size(), artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total),
                                        std::byte{0});
        std::memcpy(file_buf.data(), header.data(), 32);
        std::memcpy(file_buf.data() + 32, json.data(), json.size());
        std::memcpy(file_buf.data() + payload_start, payload.data(), payload.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
    }
};

void populate_minimal_qwen4_artifact(const std::filesystem::path& path, bool is_moe,
                                     bool fused6_qsa) {
    constexpr std::uint64_t H   = 256;
    constexpr std::uint64_t W4H = 4 * H;
    constexpr std::uint64_t R   = 64;
    constexpr std::uint64_t V   = 512;
    constexpr std::uint64_t Hq  = 4;
    constexpr std::uint64_t Hk  = 2;
    constexpr std::uint64_t D   = 256;
    constexpr std::uint64_t IQ  = 4 * 128;
    constexpr std::uint64_t IK  = 1 * 128;
    constexpr std::uint64_t Kq  = 4 * 128;
    constexpr std::uint64_t Kv  = 8 * 128;
    constexpr std::uint64_t Cc  = 2 * Kq + Kv;
    constexpr std::uint64_t E   = 8;
    constexpr std::uint64_t Ir  = 128;
    constexpr std::uint64_t Is  = 128;
    constexpr std::uint64_t Id  = 512;
    constexpr std::uint64_t PleShards = 4;
    constexpr std::uint64_t PleRows   = 64;
    constexpr std::uint64_t PleWidth  = 16; // 16 heads * 16 = 256 == H

    Qwen4SynthBuilder b;
    b.bind_bf16("text/token_embedding", {V, H});
    b.bind_bf16("text/output_head", {V, H});
    b.bind_bf16("text/final_hc/norm", {W4H});
    b.bind_bf16("text/final_hc/down", {R, W4H});
    b.bind_bf16("text/final_hc/up", {W4H, R});
    b.bind_bf16("proposal/head", {V, H});

    auto add_hc = [&](const std::string& hp, bool fused_di) {
        b.bind_bf16(hp + "norm", {W4H});
        b.bind_bf16(hp + "up", {W4H, R});
        if (fused_di) {
            const auto oid = b.add_tensor_obj({R + 4, W4H}, "bf16", 2U);
            b.bindings.push_back({hp + "down", "", {{oid, 0, R * W4H}}});
            b.bindings.push_back({hp + "inject", "", {{oid, R * W4H, (R + 4) * W4H}}});
        } else {
            b.bind_bf16(hp + "down", {R, W4H});
            b.bind_bf16(hp + "inject", {4, W4H});
        }
    };

    auto add_ffn = [&](const std::string& p) {
        if (!is_moe) {
            b.bind_bf16(p + "ffn/gate", {Id, H});
            b.bind_bf16(p + "ffn/up", {Id, H});
            b.bind_bf16(p + "ffn/down", {H, Id});
        } else {
            b.bind_bf16(p + "moe/router", {E, H});
            b.bind_bf16(p + "moe/shared_score", {1, H});
            b.bind_bf16(p + "moe/shared/gate", {Is, H});
            b.bind_bf16(p + "moe/shared/up", {Is, H});
            b.bind_bf16(p + "moe/shared/down", {H, Is});
            const auto gu_oid = b.add_tensor_obj({E, 2 * Ir, H}, "bf16", 2U);
            std::vector<Qwen4SynthBuilder::PartRef> g_parts, u_parts;
            for (std::uint64_t e = 0; e < E; ++e) {
                const auto base = e * 2 * Ir * H;
                g_parts.push_back({gu_oid, base, base + Ir * H});
                u_parts.push_back({gu_oid, base + Ir * H, base + 2 * Ir * H});
            }
            b.bindings.push_back({p + "moe/experts/gate", "", std::move(g_parts)});
            b.bindings.push_back({p + "moe/experts/up", "", std::move(u_parts)});
            b.bind_bf16(p + "moe/experts/down", {E, H, Ir});
        }
    };

    auto add_qsa = [&](const std::string& p) {
        const std::uint64_t HqD = Hq * D;
        const std::uint64_t HkD = Hk * D;
        if (fused6_qsa) {
            const auto oid = b.add_tensor_obj({2 * HkD + IK + 2 * HqD + IQ, H}, "bf16", 2U);
            std::uint64_t cur = 0;
            auto next = [&](const std::string& k, std::uint64_t rows) {
                b.bindings.push_back({p + "attention/" + k, "", {{oid, cur, cur + rows * H}}});
                cur += rows * H;
            };
            next("key", HkD);
            next("value", HkD);
            next("index_key", IK);
            next("query", HqD);
            next("output_gate", HqD);
            next("index_query", IQ);
        } else {
            const auto oid0 = b.add_tensor_obj({2 * HqD, H}, "bf16", 2U);
            b.bindings.push_back({p + "attention/query", "", {{oid0, 0, HqD * H}}});
            b.bindings.push_back({p + "attention/output_gate", "", {{oid0, HqD * H, 2 * HqD * H}}});
            const auto oid1 = b.add_tensor_obj({2 * HkD + IQ + IK, H}, "bf16", 2U);
            std::uint64_t cur = 0;
            auto next = [&](const std::string& k, std::uint64_t rows) {
                b.bindings.push_back({p + "attention/" + k, "", {{oid1, cur, cur + rows * H}}});
                cur += rows * H;
            };
            next("key", HkD);
            next("value", HkD);
            next("index_query", IQ);
            next("index_key", IK);
        }
        b.bind_bf16(p + "attention/query_norm", {D});
        b.bind_bf16(p + "attention/key_norm", {D});
        b.bind_bf16(p + "attention/index_query_norm", {128});
        b.bind_bf16(p + "attention/index_key_norm", {128});
        b.bind_bf16(p + "attention/output", {H, HqD});
    };

    // Layer 0: GDN, Layer 1: QSA + PLE
    for (int l = 0; l < 2; ++l) {
        const std::string p = "text/layers/" + std::to_string(l) + "/";
        add_hc(p + "attention_hc/", !fused6_qsa);
        if (l == 0) {
            b.bind_bf16(p + "gdn/query", {Kq, H});
            b.bind_bf16(p + "gdn/key", {Kq, H});
            b.bind_bf16(p + "gdn/value", {Kv, H});
            b.bind_bf16(p + "gdn/z", {Kv, H});
            b.bind_bf16(p + "gdn/a_projection", {8, H});
            b.bind_bf16(p + "gdn/b_projection", {8, H});
            b.bind_fp32(p + "gdn/a_log", {8});
            b.bind_fp32(p + "gdn/dt_bias", {8});
            b.bind_bf16(p + "gdn/convolution", {4, Cc});
            b.bind_bf16(p + "gdn/norm", {128});
            b.bind_bf16(p + "gdn/output", {H, Kv});
        } else {
            add_qsa(p);
            const auto pkv_oid = b.add_tensor_obj({W4H + H, H}, "bf16", 2U);
            b.bindings.push_back({p + "ple/key", "", {{pkv_oid, 0, W4H * H}}});
            b.bindings.push_back({p + "ple/value", "", {{pkv_oid, W4H * H, (W4H + H) * H}}});
            b.bind_bf16(p + "ple/norm_key", {W4H});
            b.bind_bf16(p + "ple/norm_query", {W4H});
            b.bind_bf16(p + "ple/norm_conv", {W4H});
            b.bind_bf16(p + "ple/convolution", {4, W4H});
            std::vector<Qwen4SynthBuilder::PartRef> tparts;
            for (std::uint64_t s = 0; s < PleShards; ++s) {
                const auto sid = b.add_tensor_obj({PleRows, PleWidth}, "bf16", 2U);
                tparts.push_back({sid, 0, PleRows * PleWidth});
            }
            b.bindings.push_back({p + "ple/table", "", std::move(tparts)});
        }
        add_hc(p + (is_moe ? "moe_hc/" : "ffn_hc/"), !fused6_qsa);
        add_ffn(p);
    }

    const auto ctrl = make_ple_controls(static_cast<std::uint32_t>(PleShards * PleRows));
    b.add_resource("ple_hash_controls", ctrl);

    const std::string model_type = is_moe ? (fused6_qsa ? "qwen4_moe_text" : "qwen4_exp_text")
                                          : "qwen4_text";
    const std::string arch       = is_moe ? (fused6_qsa ? "Qwen4MoeForCausalLM" : "Qwen4ExpForCausalLM")
                                          : "Qwen4ForCausalLM";
    std::string cfg_json = R"({"model_type":")" + model_type + R"(","architectures":[")" + arch +
                           R"("],"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"mamba_ssm_dtype":"float32",)"
                           R"("hidden_size":256,"vocab_size":512,"num_hidden_layers":2,"max_position_embeddings":4096,"rms_norm_eps":1e-6,)"
                           R"("hc_count":4,"hc_lowrank":64,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":256,)"
                           R"("linear_num_key_heads":4,"linear_num_value_heads":8,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
                           R"("output_gate_type":"sigmoid","indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128,"indexer_compress_ratio":4,"indexer_budget":2048,)"
                           R"("rope_parameters":{"rope_type":"default","rope_theta":10000000,"partial_rotary_factor":0.25,"mrope_interleaved":true,"mrope_section":[11,11,10]},)"
                           R"("layer_types":["linear_attention","indexed_attention"],"eos_token_id":1,)"
                           R"("ple_layer_ids":[1],"split_ngram_parts":4,"ple_shard_shape":[64,16],"ple_embed_dim":256,"ngram_size":3,"heads_per_ngram":8,"ple_conv_kernel_size":4,"ple_conv_dilation":3,)";
    if (is_moe) {
        cfg_json += R"("norm_topk_prob":true,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":128,"shared_expert_intermediate_size":128})";
    } else {
        cfg_json += R"("intermediate_size":512})";
    }

    b.add_model_uses();
    b.write_to(path, cfg_json, "", true);
}

} // namespace

TEST_CASE("Qwen4 foundation parses Dense, MoE 6-way, and Exp 2+4 schemas and sharding cleanly") {
    for (const auto& [is_moe, fused6] :
         std::array<std::pair<bool, bool>, 3>{{{false, true}, {true, true}, {true, false}}}) {
        CAPTURE(is_moe);
        CAPTURE(fused6);
        const TempArtifact f{std::filesystem::temp_directory_path() /
                             ("synth_qwen4_fnd_" + std::to_string(is_moe) + "_" +
                              std::to_string(fused6) + "_" + std::to_string(::getpid()) + ".ninfer")};
        populate_minimal_qwen4_artifact(f.path, is_moe, fused6);

        artifact::Reader reader(f.path);
        REQUIRE(is_qwen4_artifact(reader));
        const auto cfg = parse_config(reader);
        CHECK(cfg.text.is_moe == is_moe);
        REQUIRE(cfg.text.ple.has_value());
        CHECK(cfg.text.ple->layer == 1U);
        CHECK(cfg.text.gdn.output_gate_kind == ops::NormGateKind::Sigmoid);

        const auto res        = load_embedded_resources(reader);
        const auto ple_params = ple::load_lookup_parameters(reader, cfg.text, res.ple_hash_controls);
        CHECK(ple_params.shards.size() == 4U);
        CHECK(ple_params.total_rows == 256U);
        CHECK(ple_params.row_width == 16U);

        // Multi-rank TP=2 topology: verify MixedSegmentSharded QSA (index heads replicated!) and
        // whole-shard Device PLE partitioning.
        model::ParallelConfig pcfg{};
        pcfg.tp_size = 2U;
        pcfg.ep_size = is_moe ? 2U : 1U;
        const auto topo = model::build_topology(pcfg);

        for (std::uint32_t r = 0; r < 2U; ++r) {
            const auto dev_assign =
                ple::compute_device_shard_assignment(cfg.text, topo, r, 4U);
            CHECK(dev_assign.owns_ple_layer);
            CHECK(dev_assign.group_size == 2U);
            CHECK(dev_assign.local_shard_count() == 2U);
            CHECK(dev_assign.shard_begin == r * 2U);

            Qwen4LoadOptions lopts{};
            lopts.load_vision       = false;
            lopts.load_mtp          = false;
            lopts.load_dflash       = false;
            lopts.load_device_ple   = true;
            lopts.ple_device_shards = dev_assign;
            lopts.ple_total_shards  = 4U;

            const auto splan = build_sharding_plan(reader, cfg, topo, lopts);
            CHECK(splan.ple_kv_fused);
            CHECK(splan.text_layer_layouts[1].qsa_packing ==
                  (fused6 ? QsaProjPacking::Fused6Way : QsaProjPacking::Split2And4));

            const auto rplan = model::plan_rank_weights(splan.device_specs, topo, r);
            CHECK(rplan.omitted_count == 0U); // Backbone plan excludes Device PLE table shards

            // Verify real artifact::build_rank_tensor_requests compiles every planned tensor cleanly!
            std::unordered_map<std::string, artifact::Shape> lshapes;
            for (const auto& sp : splan.device_specs) { lshapes.emplace(sp.name, sp.global_shape); }
            const auto tplan = artifact::build_rank_tensor_requests(
                reader, rplan, MemoryKind::Device, 0, artifact::HostAccess::CpuOnly,
                &splan.device_composites, &lshapes);
            CHECK(tplan.omitted_count == 0U);
            CHECK(tplan.requests.size() == splan.device_specs.size());

            // Verify separate Device PLE sharding plan omits exactly the 2 non-local shards!
            const auto ple_splan = build_ple_device_sharding_plan(reader, cfg, lopts);
            CHECK(ple_splan.device_specs.size() == 4U);
            const auto ple_rplan = model::plan_rank_weights(ple_splan.device_specs, topo, r);
            CHECK(ple_rplan.omitted_count == 2U);
            std::unordered_map<std::string, artifact::Shape> ple_lshapes;
            for (const auto& sp : ple_splan.device_specs) {
                ple_lshapes.emplace(sp.name, sp.global_shape);
            }
            const auto ple_tplan = artifact::build_rank_tensor_requests(
                reader, ple_rplan, MemoryKind::Device, 0, artifact::HostAccess::CpuOnly,
                &ple_splan.device_composites, &ple_lshapes);
            CHECK(ple_tplan.omitted_count == 2U);
            CHECK(ple_tplan.requests.size() == 2U);

            const auto ctx = build_context_layout(cfg, topo, r, ContextBuildOptions{});
            CHECK(ctx.main_kv_track_id == 0U);
            CHECK(ctx.main_qsa_index_track_id == 1U);
            CHECK(ctx.local_qsa_kv_heads == 1U);
            CHECK(ctx.gdn_recurrent_field_idx != UINT32_MAX);
            CHECK(ctx.main_qsa_raw_keys_field_idx != UINT32_MAX);
            CHECK(ctx.main_qsa_first_rope_field_idx != UINT32_MAX);
            CHECK(ctx.ple_conv_history_field_idx != UINT32_MAX);
            CHECK(ctx.ple_raw_tail_field_idx != UINT32_MAX);
            CHECK(ctx.sample_hidden_field_idx != UINT32_MAX);
            CHECK(ctx.pd_layout.tracks.size() == 2U);
            CHECK(ctx.pd_layout.state_fields.size() == 7U);
        }
    }
}

TEST_CASE("Qwen4 uses text EOS for PLE independently of generation stop tokens") {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_eos_" + std::to_string(::getpid()) + ".ninfer")};
    populate_minimal_qwen4_artifact(file.path, false, true);
    auto text = json::MutDoc::from(artifact::Reader(file.path).directory().component("text").config);
    const auto parse = [&](std::string_view generation) {
        Qwen4SynthBuilder builder;
        builder.bind_bf16("text/token_embedding", {1, 1});
        if (!generation.empty()) {
            builder.add_resource("generation_config.json", std::as_bytes(std::span(generation)));
        }
        builder.write_to(file.path, text.dump());
        return parse_config(artifact::Reader(file.path));
    };

    SUBCASE("generation overrides termination but leaves the PLE sentinel intact") {
        const auto cfg = parse(R"({"eos_token_id":[2,3]})");
        REQUIRE(cfg.text.ple.has_value());
        CHECK(cfg.text.ple->eos_token_id == 1);
        CHECK(cfg.eos_token_ids == std::vector<TokenId>{2, 3});
    }
    SUBCASE("PLE requires a text EOS even when generation specifies one") {
        text.obj_remove(text.root(), "eos_token_id");
        CHECK_THROWS_AS((void)parse(R"({"eos_token_id":2})"), artifact::ArtifactError);
    }
    SUBCASE("without PLE, a missing generation EOS falls back to the first text token") {
        text.obj_remove(text.root(), "ple_layer_ids");
        text.obj_put(text.root(), "eos_token_id", text.raw("[0,7]"));
        const auto cfg = parse("{}");
        CHECK_FALSE(cfg.text.ple.has_value());
        CHECK(cfg.eos_token_ids == std::vector<TokenId>{0});
    }
    SUBCASE("without PLE or configured EOS, the original default pair applies") {
        text.obj_remove(text.root(), "ple_layer_ids");
        text.obj_remove(text.root(), "eos_token_id");
        CHECK(parse("").eos_token_ids == std::vector<TokenId>{248046, 248044});
    }
}

TEST_CASE("Qwen4 PLE placement policy follows physical memory boundaries across UMA and discrete multi-GPU") {
    const TempArtifact f{std::filesystem::temp_directory_path() /
                         ("synth_qwen4_ple_pol_" + std::to_string(::getpid()) + ".ninfer")};
    populate_minimal_qwen4_artifact(f.path, /*is_moe=*/true, /*fused6_qsa=*/true);

    artifact::Reader reader(f.path);
    const auto cfg        = parse_config(reader);
    const auto res        = load_embedded_resources(reader);
    const auto ple_params = ple::load_lookup_parameters(reader, cfg.text, res.ple_hash_controls);

    // 8-GPU single-node discrete topology (e.g. 8x H200 with DP=2, TP=4)
    model::ParallelConfig pcfg{};
    pcfg.dp_size        = 2U;
    pcfg.tp_size        = 4U;
    pcfg.ranks_per_node = 8U;
    const auto topo     = model::build_topology(pcfg);
    const auto dev_sh   = ple::compute_device_shard_assignment(cfg.text, topo, 0, 4U);
    const auto node_sh  = ple::compute_node_sharing_info(cfg.text, topo, 0);

    // Under DP=2, TP=4: Device PLE shards across TP (size 4), while Host PLE shares 1x across all 8 ranks on node!
    CHECK(dev_sh.group_size == 4U);
    CHECK(node_sh.node_ple_ranks == 8U);
    CHECK(node_sh.is_node_ple_loader);

    // UMA rejects explicit Host fail-fast; Auto picks Device when headroom fits, else Disk.
    {
        ple::PlePlacementBudgetInput b{};
        b.requested                   = model::NgramPlacement::Host;
        b.shared_physical_memory      = true;
        b.device_available_for_ple    = 1ULL << 30;
        b.node_host_available_bytes   = 1ULL << 30;
        b.per_rank_host_staging_budget = 1ULL << 28;
        b.max_step_tokens             = 64;
        CHECK_THROWS_AS((void)ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b),
                        std::invalid_argument);

        b.requested                = model::NgramPlacement::Auto;
        b.device_available_for_ple = 0; // Force fallback on UMA -> Disk (never Host!)
        const auto d_uma           = ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b);
        CHECK(d_uma.placement == ple::ResolvedPlacement::Disk);
    }

    // Discrete 8-GPU node: Auto falls back Device -> Host (1x node-shared, valid on world_size > 1!) -> Disk.
    {
        ple::PlePlacementBudgetInput b{};
        b.requested                    = model::NgramPlacement::Auto;
        b.shared_physical_memory       = false;
        b.offload_moe_experts          = true; // MoE offloaded -> Auto skips Device PLE
        b.device_available_for_ple     = 1ULL << 28;
        b.node_host_available_bytes    = 1ULL << 30;
        b.per_rank_host_staging_budget = 1ULL << 27;
        b.max_step_tokens              = 64;
        const auto d_host = ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b);
        CHECK(d_host.placement == ple::ResolvedPlacement::Host);
        CHECK(d_host.node_shared_host_bytes == ple_params.total_table_bytes());

        // Insufficient node host RAM -> falls back cleanly to Disk
        b.node_host_available_bytes = 1024;
        const auto d_disk           = ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b);
        CHECK(d_disk.placement == ple::ResolvedPlacement::Disk);
    }
}

TEST_CASE("Flash Next calibrated expert priority table is available for 512E H=2560 48L") {
    TextConfig tc{};
    tc.is_moe                         = true;
    tc.hidden_size                    = 2560;
    tc.num_hidden_layers              = 48;
    tc.num_experts                    = 512;
    tc.num_experts_per_tok            = 10;
    tc.moe_intermediate_size          = 640;
    tc.shared_expert_intermediate_size = 640;
    const auto p0 = default_expert_priority(tc, 0);
    CHECK(p0.size() == 512U);
    CHECK(p0[0] == 90U);
    CHECK(default_expert_priority(tc, 48).empty());
    tc.num_experts = 256;
    CHECK(default_expert_priority(tc, 0).empty());
}

#include "ninfer/artifact/formats.h"
#include "ninfer/core/graph.h"
#include "ninfer/core/transfer.h"
#include "qwen4/ple/disk_table.h"
#include "qwen4/ple/host_table.h"
#include "qwen4/ple/pipeline.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <future>
#include <thread>

namespace {

struct PleEncoding {
    QType type;
    QuantLayout layout;
    std::uint32_t width;
};

constexpr PleEncoding kPleEncodings[]{
    {QType::BF16, QuantLayout::Contiguous, 160},
    {QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, 128},
    {QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, 96},
    {QType::Q8_G32_FP16, QuantLayout::RowSplit, 160},
};
constexpr TokenId kPleEos = 17;
constexpr std::array<ple::TokenTail, 4> kPleTails{{{-1, -1}, {-1, 83}, {74, kPleEos}, {3, 19}}};

void write_ple_table(const std::filesystem::path& path, PleEncoding encoding) {
    Qwen4SynthBuilder builder;
    Qwen4SynthBuilder::Bind binding{"text/layers/1/ple/table", "", {}};
    const auto [type, layout, width] = encoding;
    std::uint32_t total              = 0;
    for (const auto count : {151U, 173U, 268U}) {
        const artifact::Shape shape{count, width};
        const auto g    = weight_geometry(type, layout, shape);
        const auto name = "weight/table/" + std::to_string(total);
        const auto off  = artifact::align_up(builder.payload.size(), g.alignment, "PLE shard");
        builder.objs.push_back({name, "tensor", shape, std::string(artifact::format_name(type)),
                                std::string(artifact::layout_name(layout)), off, g.bytes});
        binding.parts.push_back({name, 0, g.elements});
        builder.payload.resize(off + g.bytes);
        auto* base = builder.payload.data() + off;
        if (type == QType::NF4_G16_E4M3FN) {
            const float divisor = 1.125F + total / 256.0F;
            std::memcpy(base + g.matrix_scale_offset, &divisor, sizeof(divisor));
        }
        for (std::uint32_t r = 0; r < count; ++r) {
            const auto row = total + r;
            auto* p =
                base + (g.rows_per_page ? weight_paged_row_offset(g, r) : r * g.code_bytes_per_row);
            if (type == QType::BF16) {
                for (std::uint32_t i = 0; i < width; ++i) {
                    const auto word = static_cast<std::uint16_t>(0x3200U + (row * 53 + i) % 4093);
                    std::memcpy(p + 2 * i, &word, 2);
                }
            } else if (type == QType::NF4_G16_E4M3FN) {
                for (std::uint32_t i = 0; i < width / 2; ++i)
                    p[i] = static_cast<std::byte>((row * 19 + i * 37) & 255U);
                for (std::uint32_t i = 0; i < width / 16; ++i)
                    p[width / 2 + i] = static_cast<std::byte>((row * 7 + i * 11) % 127U);
            } else {
                for (std::uint32_t i = 0; i < width; ++i)
                    p[i] = static_cast<std::byte>((row * 11 + i * 13) & 255U);
                for (std::uint32_t i = 0; i < width / 32; ++i) {
                    const auto scale =
                        static_cast<std::uint16_t>(i == 0 ? 1 : 0x3800U + (row + i) % 997);
                    std::memcpy(base + weight_scale_offset(g, r, i), &scale, 2);
                }
            }
        }
        total += count;
    }
    builder.bindings.push_back(std::move(binding));
    auto controls = make_ple_controls(total);
    write_u64_le(controls.data(), 0x9e3779b97f4a7c15ULL);
    write_u64_le(controls.data() + 8, 0xbf58476d1ce4e5b9ULL);
    write_u64_le(controls.data() + 16, 0x94d049bb133111ebULL);
    builder.add_resource("ple_hash_controls", controls);
    builder.write_to(path, "{}");
}

struct PleFixture {
    TempArtifact file{std::filesystem::temp_directory_path() /
                      ("synth_ple_" + std::to_string(::getpid()) + ".ninfer")};
    artifact::Reader reader;
    ple::LookupParameters params;

    explicit PleFixture(PleEncoding encoding)
        : reader((write_ple_table(file.path, encoding), file.path)) {
        TextConfig text;
        text.ple.emplace();
        text.ple->layer     = 1;
        text.ple->shards    = 3;
        text.ple->row_width = encoding.width;
        const auto controls = reader.read_object(reader.find("resource/text/ple_hash_controls"));
        params              = ple::load_lookup_parameters(reader, text, controls);
    }
};

struct DevicePleTable {
    std::vector<DeviceBuffer> storage;
    PleLayerWeights weights;
    ple::PleDeviceShardAssignment assignment;

    DevicePleTable(const DeviceContext& dev, const PleFixture& f) {
        const auto& params        = f.params;
        assignment.owns_ple_layer = true;
        assignment.shard_end      = static_cast<std::uint32_t>(params.shards.size());
        if (params.format == QType::NF4_G16_E4M3FN)
            weights.nf4_luts_dev =
                DeviceBuffer(dev.device_id(), params.shards.size() * sizeof(Nf4Bf16Lut));
        for (const auto& shard : params.shards) {
            const auto raw = f.reader.read_object(shard.object);
            auto& data     = storage.emplace_back(dev.device_id(), raw.size());
            data.copy_from_host(raw.data(), raw.size());
            Tensor lut;
            if (weights.nf4_luts_dev.size()) {
                const auto words  = make_nf4_bf16_lut(shard.divisor);
                const auto offset = weights.device_shards.size() * sizeof(words);
                weights.nf4_luts_dev.copy_from_host(&words, sizeof(words), offset);
                lut = Tensor(weights.nf4_luts_dev.span().subspan(offset, sizeof(words)),
                             DType::BF16, {16, 128});
            }
            weights.device_shards.push_back({params.format, params.layout, data.span(), lut,
                                             shard.row_begin, shard.rows, params.row_width});
        }
    }
};

template <class Predicate>
void wait_for_ple(ple::PleDriver& driver, Predicate complete) {
    const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    do {
        driver.progress();
        if (complete()) return;
        std::this_thread::yield();
    } while (std::chrono::steady_clock::now() < until);
    FAIL("PLE flight did not complete");
}

ple::DeviceEmbeddingView acquire_ple(ple::PleDriver& driver, std::uint32_t key) {
    std::optional<ple::DeviceEmbeddingView> view;
    wait_for_ple(driver, [&] {
        view = driver.try_consume(key);
        return view.has_value();
    });
    REQUIRE(view.has_value());
    REQUIRE(view->ready_event);
    REQUIRE(view->consumed_event);
    CHECK_FALSE(driver.is_retired(key));
    CHECK_FALSE(driver.try_consume(key).has_value());
    return *view;
}

void check_ple_embedding(DeviceContext& dev, ple::PleDriver& driver, const Tensor& reference,
                         std::uint32_t key, bool replay = false) {
    const auto view = acquire_ple(driver, key);
    REQUIRE(view.embedding.dtype == DType::BF16);
    for (int i = 0; i < 4; ++i) REQUIRE(view.embedding.ne[i] == reference.ne[i]);
    PinnedHostBuffer actual(reference.bytes()), expected(reference.bytes());
    const auto compute = dev.compute_view();
    ExecutionGraph graph;
    if (replay) {
        const auto fixed = driver.stage_for_compute(view, compute);
        graph.capture(compute,
                      [&] { copy_bytes_async(actual.span(), fixed.const_memory_span(), compute); });
        graph.launch(compute);
    } else {
        view.ready_event->wait(compute);
        copy_bytes_async(actual.span(), view.embedding.const_memory_span(), compute);
    }
    driver.mark_consumed(key, compute);
    wait_for_ple(driver, [&] { return driver.is_retired(key); });
    REQUIRE(view.consumed_event->ready());
    copy_bytes(expected.span(), reference.const_memory_span(), compute);
    const auto* gpu = reinterpret_cast<const std::uint16_t*>(expected.data());
    const auto* cpu = reinterpret_cast<const std::uint16_t*>(actual.data());
    float max_abs   = 0;
    const auto fp   = [](std::uint16_t word) {
        return std::bit_cast<float>(std::uint32_t{word} << 16);
    };
    for (std::int64_t i = 0; i < reference.numel(); ++i)
        max_abs = std::max(max_abs, std::abs(fp(gpu[i]) - fp(cpu[i])));
    CHECK(max_abs == 0.0F);
    CHECK(std::memcmp(actual.data(), expected.data(), reference.bytes()) == 0);
}

} // namespace

TEST_CASE(
    "Qwen4 PLE matches Device bits for cold and warm decode, device appends and packed prefill") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    DeviceContext dev;
    const auto compute = dev.compute_view();
    const std::array<TokenId, 16> ids{91, 17, 29,    11, 87, 3,  19, 12,
                                      73, 17, 70003, 95, 6,  14, 0,  22};
    const std::array<std::uint32_t, 4> valid{4, 3, 4, 0};
    const std::array<std::uint32_t, 5> offsets{0, 1, 7, 11, 16};
    const std::array<std::int64_t, 4> src{static_cast<std::int64_t>(context::kInvalidByteOffset), 8,
                                          16, 24};
    auto gpu_tails  = kPleTails;
    gpu_tails[1][0] = kPleEos;
    DeviceBuffer d_ids(dev.device_id(), sizeof(ids)), d_counts(dev.device_id(), sizeof(offsets)),
        d_tails(dev.device_id(), sizeof(gpu_tails)), d_src(dev.device_id(), sizeof(src));
    d_ids.copy_from_host(ids.data(), sizeof(ids));
    d_tails.copy_from_host(gpu_tails.data(), sizeof(gpu_tails));
    d_src.copy_from_host(src.data(), sizeof(src));
    const ops::PleTokenTailView before{
        {d_tails.span(), Tensor(d_src.span(), DType::I64, {4}), {}, 8, 4},
        {0, 8, 8, DType::I32, 1},
        0};
    ple::PleDriver disabled;
    CHECK_FALSE(disabled.requires_handoff());
    for (const auto encoding : kPleEncodings) {
        CAPTURE(artifact::layout_name(encoding.layout));
        const PleFixture f(encoding);
        const DevicePleTable table(dev, f);
        ple::PleDriver gpu(table.weights, f.params, kPleEos, table.assignment);
        CHECK_FALSE(gpu.requires_handoff());
        const ple::HostTable host_table(f.reader, f.params);
        ple::DiskTable disk_table(f.reader, f.params, {.cache_bytes = 8 * 4096, .io_depth = 3});
        ple::PleDriver host(dev, host_table, kPleEos, ids.size(), 3);
        ple::PleDriver disk(dev, disk_table, kPleEos, ids.size());
        const auto h = static_cast<int>(f.params.embedding_elements());
        DeviceBuffer result(dev.device_id(), ids.size() * f.params.embedding_bytes());
        for (const int t : {1, 4}) {
            CAPTURE(t);
            const std::array<std::uint32_t, 4> decode_lengths{1, 1, 1, 1};
            const auto& counts = t == 1 ? decode_lengths : valid;
            d_counts.copy_from_host(counts.data(), sizeof(counts));
            Tensor tokens(d_ids.span(), DType::I32, {t, 4});
            Tensor ref(result.span(), DType::BF16, {h, t, 4});
            gpu.run_device_lookup_batched(tokens, Tensor(d_counts.span(), DType::I32, {4}), before,
                                          ref, compute);
            for (auto* driver : {&host, &disk}) {
                REQUIRE(driver->requires_handoff());
                REQUIRE(driver->begin_batched(9, 4, t, kPleTails, std::span(ids).first(4 * t),
                                              false, counts));
                const std::array<TokenId, 4> first{ids[0], ids[4], ids[8], ids[12]};
                const std::span<const TokenId> prefix =
                    t == 1 ? std::span<const TokenId>{} : std::span<const TokenId>(first);
                REQUIRE(driver->begin_batched(23, 4, t, kPleTails, prefix, true, counts));
                CHECK_FALSE(driver->begin_batched(24, 4, t, kPleTails, prefix, true, counts));
                if (t == 1) {
                    driver->append_device_tokens(23, tokens.view({4}), 1, compute);
                } else {
                    driver->append_device_tokens(23, tokens.slice(0, 1, 1), 1, compute);
                    driver->progress();
                    CHECK_FALSE(driver->try_consume(23).has_value());
                    driver->append_device_tokens(23, tokens.slice(0, 2, 2), 2, compute);
                }
                check_ple_embedding(dev, *driver, ref, 23, true);
                check_ple_embedding(dev, *driver, ref, 9, true);
            }
        }
        d_counts.copy_from_host(offsets.data(), sizeof(offsets));
        const ops::RaggedBatchView packed{
            Tensor(d_counts.span(), DType::I32, {5}), {}, {}, 4, 16, 6};
        Tensor ref(result.span(), DType::BF16, {h, 16});
        gpu.run_device_lookup_ragged(Tensor(d_ids.span(), DType::I32, {16}), packed, before, ref,
                                     compute);
        for (auto* driver : {&host, &disk}) {
            REQUIRE(driver->begin_ragged(23, 16, offsets, kPleTails, ids));
            check_ple_embedding(dev, *driver, ref, 23, true);
        }
    }
}

TEST_CASE("Qwen4 PLE lookahead claims exact Host and Disk windows and retires stale flights") {
    DeviceContext dev;
    const PleFixture fixture(kPleEncodings[1]);
    const ple::HostTable table(fixture.reader, fixture.params);
    ple::DiskTable disk_table(fixture.reader, fixture.params, {.cache_bytes = 0});
    ple::PleDriver host(dev, table, kPleEos, 32);
    ple::PleDriver disk(dev, disk_table, kPleEos, 32);

    const model::NgramLookaheadRange hint{4, 6, {11, 19, 23, 29, 31, 37, 41, 43}};
    model::SequenceStepWork row{};
    row.token_offset  = 4;
    row.token_count   = 6;
    row.ngram_history_ids = {11, 19};
    row.input_tokens  = {23, 29, 31, 37, 41, 43};
    const std::array<ple::TokenTail, 1> tails{{{11, 19}}};
    const std::array<std::uint32_t, 2> offsets{0, row.token_count};
    std::vector<std::uint16_t> expected(row.token_count * fixture.params.embedding_elements());
    ple::RowDecoder(table, kPleEos, 1).decode({row.input_tokens, tails}, expected, false);
    DeviceBuffer reference(dev.device_id(), expected.size() * sizeof(std::uint16_t));
    reference.copy_from_host(expected.data(), reference.size());
    Tensor embedding(reference.span(), DType::BF16,
                     {static_cast<int>(fixture.params.embedding_elements()), 6});

    for (auto* driver : {&host, &disk}) {
        CAPTURE(driver->is_host_ram());
        // While the current reader owns a slot, the other can be claimed under
        // a different flight key. No progress call is needed to claim a pending job.
        REQUIRE(driver->begin_ragged(1, 6, offsets, tails, row.input_tokens));
        const auto current = acquire_ple(*driver, 1);
        current.ready_event->wait(dev.compute_view());
        const auto before = disk_table.page_reads();
        {
            auto copy = hint;
            REQUIRE(driver->prefetch(1, copy));
        }
        REQUIRE(driver->try_claim(2, row));
        CHECK_FALSE(driver->prefetch(2, hint));
        driver->mark_consumed(1, dev.compute_view());
        wait_for_ple(*driver, [&] { return driver->is_retired(1); });
        check_ple_embedding(dev, *driver, embedding, 2);
        const auto reads = disk_table.page_reads() - before;
        if (driver == &disk) REQUIRE(reads > 0);

        // Even when the origin slot is recycled, a prediction has no reader
        // until claimed. A completed disk lookup must not be issued twice.
        REQUIRE(driver->prefetch(1, hint));
        CHECK(driver->is_retired(1));
        const auto end_reads = before + 2 * reads;
        if (driver == &disk)
            wait_for_ple(*driver, [&] { return disk_table.page_reads() == end_reads; });
        REQUIRE(driver->try_claim(1, row));
        check_ple_embedding(dev, *driver, embedding, 1);
        CHECK(disk_table.page_reads() == end_reads);

        for (int change = 0; change < 6; ++change) {
            CAPTURE(change);
            auto other = row;
            REQUIRE(driver->prefetch(1, hint));
            switch (change) {
            case 0:
                ++other.token_offset;
                break;
            case 1:
                --other.token_count;
                other.input_tokens.pop_back();
                break;
            case 2:
                ++other.ngram_history_ids.front();
                break;
            case 3:
                ++other.ngram_history_ids.back();
                break;
            case 4:
                ++other.input_tokens.back();
                break;
            case 5:
                driver->cancel(1);
                break;
            }
            CHECK_FALSE(driver->try_claim(2, other));
            CHECK_FALSE(driver->try_claim(2, row));
            // A demand can start while cancellation drains. Both slots must
            // become available again without waiting on a nonexistent reader.
            REQUIRE(driver->begin_batched(2, 1, 6, tails, row.input_tokens, false));
            wait_for_ple(*driver, [&] {
                return driver->begin_batched(3, 1, 6, tails, row.input_tokens, false);
            });
            check_ple_embedding(dev, *driver, embedding, 2);
            driver->cancel(3);
            wait_for_ple(*driver, [&] { return driver->is_retired(3); });
        }
        REQUIRE(driver->prefetch(1, hint));
        REQUIRE(
            driver->begin_batched(2, 1, 6, tails, row.input_tokens, false, {}, dev.compute_view()));
        CHECK_FALSE(driver->try_claim(3, row));
        if (driver == &host) {
            auto view = driver->try_consume(2);
            REQUIRE(view.has_value());
            CHECK(view->ready_event == nullptr);
            const auto* fixed = view->embedding.data;
            driver->mark_consumed(2, dev.compute_view());
            wait_for_ple(*driver, [&] { return driver->is_retired(2); });
            for (auto key : {3U, 4U}) {
                REQUIRE(driver->begin_batched(key, 1, 6, tails, row.input_tokens, false, {},
                                              dev.compute_view()));
                const auto next = driver->try_consume(key);
                REQUIRE(next.has_value());
                CHECK(next->embedding.data == fixed);
                driver->mark_consumed(key, dev.compute_view());
                wait_for_ple(*driver, [&] { return driver->is_retired(key); });
            }
        }
        driver->drain();
        CHECK_FALSE(driver->unrecoverable_error());
    }
}

TEST_CASE("Qwen4 Host PLE shares one immutable node table and LUTs across rank lifetimes") {
    const PleFixture f(kPleEncodings[1]);
    model::ParallelConfig config{};
    config.tp_size = config.ranks_per_node = 2;
    const auto topology                    = model::build_topology(config);
    TextConfig text;
    text.num_hidden_layers = 2;
    text.ple.emplace();
    text.ple->layer   = 1;
    const auto loader = ple::compute_node_sharing_info(text, topology, 0);
    const auto peer   = ple::compute_node_sharing_info(text, topology, 1);
    REQUIRE(loader.is_node_ple_loader);
    REQUIRE(peer.node_ple_ranks == 2);
    const auto key     = "ple-sharing-" + std::to_string(::getpid());
    const auto timeout = std::chrono::seconds(5);
    for (int round = 0; round < 2; ++round) {
        artifact::Reader peer_reader(f.file.path);
        const auto before = f.reader.payload_read_bytes();
        auto remote       = std::async(std::launch::async, [&] {
            return std::make_unique<ple::HostTable>(peer_reader, f.params, peer, key, timeout);
        });
        auto owner  = std::make_unique<ple::HostTable>(f.reader, f.params, loader, key, timeout);
        auto shared = remote.get();
        CHECK(f.reader.payload_read_bytes() - before == f.params.total_table_bytes());
        CHECK(peer_reader.payload_read_bytes() == 0);
        std::vector<std::uint16_t> expected, actual(f.params.row_width);
        for (std::uint32_t row = 0; row < f.params.total_rows; ++row) {
            owner->decode_row(row, actual);
            expected.insert(expected.end(), actual.begin(), actual.end());
        }
        owner.reset();
        for (std::uint32_t row = 0; row < f.params.total_rows; ++row) {
            shared->decode_row(row, actual);
            REQUIRE(
                std::equal(actual.begin(), actual.end(), expected.begin() + row * actual.size()));
        }
        CHECK_THROWS_AS(shared->decode_row(f.params.total_rows, actual), std::out_of_range);
    }
    CHECK_THROWS_AS(
        (void)ple::HostTable(f.reader, f.params, loader, key, std::chrono::milliseconds(5)),
        std::runtime_error);
}

TEST_CASE("Qwen4 Disk PLE coalesces duplicate pages and reuses the persistent raw cache") {
    const PleFixture f(kPleEncodings[0]);
    const std::array<TokenId, 64> ids{};
    std::array<ple::TokenTail, 64> tails{};
    const ple::TokenBatch batch{ids, tails};
    std::atomic<bool> cancelled{false}, busy{false};
    std::vector<std::uint16_t> output(ids.size() * f.params.embedding_elements());
    ple::DiskTable uncached(f.reader, f.params,
                            {.cache_bytes = 0, .io_depth = 1, .host_offload_busy = &busy});
    uncached.decode(batch, kPleEos, output, cancelled);
    const auto cold_reads = uncached.page_reads();
    REQUIRE(cold_reads > 0);
    // Every sequence requests the same 16 rows. Even rows straddling 4 KiB
    // can account for at most two distinct pages per head.
    CHECK(cold_reads <= 2U * ple::kHeads);
    CHECK_FALSE(busy.load());
    ple::DiskTable cached(f.reader, f.params);
    cached.decode(batch, kPleEos, output, cancelled);
    CHECK(cached.page_reads() == cold_reads);
    const auto expected = output;
    std::ranges::fill(output, 0);
    cached.decode(batch, kPleEos, output, cancelled);
    CHECK(cached.page_reads() == cold_reads);
    CHECK(std::ranges::equal(expected, output));
    ple::DiskTable evicting(f.reader, f.params, {.cache_bytes = 4096, .io_depth = 2});
    evicting.decode(batch, kPleEos, output, cancelled);
    evicting.decode(batch, kPleEos, output, cancelled);
    CHECK(evicting.page_reads() > cold_reads);
    CHECK(std::ranges::equal(expected, output));
}

TEST_CASE(
    "Qwen4 PLE cancels and retires Host and Disk flights through worker, DMA and compute use") {
    DeviceContext dev;
    constexpr std::uint32_t tokens = 256;
    const PleFixture f(kPleEncodings[1]);
    const ple::HostTable host_table(f.reader, f.params);
    std::atomic<bool> busy{false};
    ple::DiskTable disk_table(f.reader, f.params,
                              {.cache_bytes = 0, .io_depth = 1, .host_offload_busy = &busy});
    const std::array<ple::TokenTail, 1> tail{{{-1, -1}}};
    std::array<TokenId, tokens> ids{};
    for (std::size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i + 3);
    DeviceBuffer source(dev.device_id(), sizeof(ids));
    source.copy_from_host(ids.data(), sizeof(ids));
    const Tensor device_ids(source.span(), DType::I32, {tokens, 1});
    DeviceBuffer sink(dev.device_id(), tokens * f.params.embedding_bytes());
    ple::PleDriver host(dev, host_table, kPleEos, tokens, 4);
    ple::PleDriver disk(dev, disk_table, kPleEos, tokens);
    for (auto* driver : {&host, &disk}) {
        const std::array<std::uint32_t, 2> bad_offsets{1, tokens};
        CHECK_THROWS_AS((void)driver->begin_ragged(5, tokens, bad_offsets, tail, ids),
                        std::invalid_argument);
        CHECK(driver->is_retired(5));
        for (std::uint32_t round = 0; round < 24; ++round) {
            const auto previous = disk_table.page_reads();
            REQUIRE(driver->begin_batched(5, 1, tokens, tail, ids, false));
            REQUIRE(driver->begin_batched(7, 1, tokens, tail, {}, true));
            driver->append_device_tokens(7, device_ids, tokens, dev.compute_view());
            driver->cancel(7);
            if (driver == &disk && round % 2 == 0)
                wait_for_ple(*driver, [&] { return disk_table.page_reads() > previous; });
            driver->cancel(5);
            CHECK_FALSE(driver->try_consume(5).has_value());
            wait_for_ple(*driver, [&] { return driver->is_retired(5) && driver->is_retired(7); });
            CHECK_FALSE(busy.load());
        }
        REQUIRE(driver->begin_batched(7, 1, tokens, tail, ids, false));
        const auto view = acquire_ple(*driver, 7);
        view.ready_event->wait(dev.compute_view());
        copy_bytes_async(sink.span(), view.embedding.const_memory_span(), dev.compute_view());
        driver->cancel(7);
        wait_for_ple(*driver, [&] { return driver->is_retired(7); });
        CHECK(view.consumed_event->ready());
        REQUIRE(driver->begin_batched(5, 1, tokens, tail, ids, false));
        REQUIRE(driver->begin_batched(7, 1, tokens, tail, {}, true));
        driver->append_device_tokens(7, device_ids, tokens, dev.compute_view());
        driver->drain();
        CHECK(driver->is_retired(5));
        CHECK(driver->is_retired(7));
        CHECK_FALSE(busy.load());
    }
}

#include "ninfer/core/device.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/transfer.h"
#include "qwen4/execution/ffn.h"
#include "qwen4/execution/text.h"

#include <algorithm>
#include <cmath>
#include <memory>

namespace {

constexpr int exec_h      = 256;
constexpr int exec_rows   = 2;
constexpr int exec_width  = 6;
constexpr int exec_tokens = exec_rows * exec_width;

float decode_bf16(std::uint16_t word) { return std::bit_cast<float>(std::uint32_t(word) << 16); }

// Extend the existing two-layer artifact with another GDN/QSA pair. Give the
// two QSA index-key projections distinct unit rows, so their raw records are
// independent witnesses of the exact attention HC feature and slot order.
void populate_text_execution(const std::filesystem::path& path, bool moe, bool fused6) {
    populate_minimal_qwen4_artifact(path, moe, fused6);
    Qwen4SynthBuilder b;
    std::string config;
    {
        artifact::Reader reader(path);
        const auto& dir = reader.directory();
        config          = dir.component("text").config.dump();
        for (const auto& obj : dir.objects) {
            if (auto* t = std::get_if<artifact::TensorObject>(&obj)) {
                REQUIRE(b.add_tensor_obj(t->shape, t->format, t->format == "bf16" ? 2 : 4) ==
                        t->id);
            }
        }
        for (const auto& [name, binding] : dir.bindings) {
            Qwen4SynthBuilder::Bind bind{name, {}, {}};
            if (binding.whole_object) {
                bind.single_obj = dir.tensor(binding.parts.front().object).id;
            } else {
                for (const auto& p : binding.parts)
                    bind.parts.push_back({dir.tensor(p.object).id, p.begin, p.end});
            }
            if (!fused6 && (name.ends_with("/ple/key") || name.ends_with("/ple/value"))) {
                b.bind_bf16(name, {binding.elements / exec_h, exec_h});
            } else
                b.bindings.push_back(bind);
            if (name.starts_with("text/layers/0/")) {
                if (name.ends_with("/query") || name.ends_with("/key") ||
                    name.ends_with("/value") || name.ends_with("/z") ||
                    name.ends_with("_projection"))
                    continue;
                bind.name = "text/layers/2/" + name.substr(14);
                b.bindings.push_back(bind);
            }
            if (name.starts_with("text/layers/1/") && name.find("/ple/") == std::string::npos) {
                bind.name = "text/layers/3/" + name.substr(14);
                if (name.find("/attention/") != std::string::npos && !name.ends_with("_norm") &&
                    !name.ends_with("/output")) {
                    b.bind_bf16(bind.name, {binding.elements / exec_h, exec_h});
                } else
                    b.bindings.push_back(bind);
            }
        }
    }
    auto pack = [&](std::initializer_list<std::pair<std::string, std::uint64_t>> parts) {
        std::uint64_t rows = 0;
        for (const auto& p : parts) rows += p.second;
        const auto oid    = b.add_tensor_obj({rows, exec_h}, "bf16", 2);
        std::uint64_t off = 0;
        for (const auto& [name, n] : parts) {
            b.bindings.push_back({"text/layers/2/gdn/" + name, "", {{oid, off, off + n * exec_h}}});
            off += n * exec_h;
        }
    };
    pack({{"query", 512}, {"key", 512}, {"value", 1024}, {"z", 1024}});
    pack({{"a_projection", 8}, {"b_projection", 8}});
    auto replace = [&](const std::string& from, const std::string& to) {
        const auto start = config.find(from);
        REQUIRE(start != std::string::npos);
        config.replace(start, from.size(), to);
    };
    replace("\"num_hidden_layers\":2", "\"num_hidden_layers\":4");
    replace(R"(["linear_attention","indexed_attention"])",
            R"(["linear_attention","indexed_attention","linear_attention","indexed_attention"])");
    if (!fused6) replace("\"sigmoid\"", "\"silu\"");
    std::uint32_t seed = 41;
    for (const auto& obj : b.objs) {
        if (obj.format != "bf16") continue;
        const bool embedding = obj.shape[0] == 512 || obj.shape.back() == 16;
        const float scale    = embedding ? 1.F / 512 : obj.shape[0] == 4 ? 1.F / 1024 : 1.F / 4096;
        for (std::size_t offset = obj.offset; offset < obj.offset + obj.bytes; offset += 2) {
            seed            = seed * 1664525U + 1013904223U;
            const float val = obj.shape.size() == 1 ? (obj.shape[0] == 128 ? 1.F : 0.F)
                                                    : float(int(seed >> 24) - 128) * scale;
            const auto word = std::uint16_t(std::bit_cast<std::uint32_t>(val) >> 16);
            std::memcpy(b.payload.data() + offset, &word, sizeof(word));
        }
    }
    for (const auto& bind : b.bindings) {
        const bool index = bind.name.ends_with("attention/index_key");
        if (!index && bind.name != "text/final_hc/down") continue;
        const auto& id = bind.single_obj.empty() ? bind.parts.front().obj : bind.single_obj;
        const auto& obj =
            *std::find_if(b.objs.begin(), b.objs.end(), [&](const auto& o) { return o.id == id; });
        auto* bytes = b.payload.data() + obj.offset +
                      (bind.single_obj.empty() ? 2 * bind.parts.front().begin : 0);
        std::memset(bytes, 0, index ? 128 * exec_h * 2 : obj.bytes);
        if (index) {
            const std::uint16_t one = 0x3f80;
            const int start         = bind.name.starts_with("text/layers/1/") ? 0 : 128;
            for (int i = 0; i < 128; ++i)
                std::memcpy(bytes + 2 * (i * exec_h + start + i), &one, 2);
        }
    }
    b.add_resource("ple_hash_controls", make_ple_controls(256));
    b.add_model_uses();
    b.write_to(path, config);
}

template <class T>
std::vector<T> download(ConstMemorySpan span, const ExecutionView& exec) {
    std::vector<T> data(span.bytes / sizeof(T));
    copy_bytes({reinterpret_cast<std::byte*>(data.data()), span.bytes, MemoryKind::Cpu}, span,
               exec);
    return data;
}

template <class T>
Tensor upload(WorkspaceArena& a, std::initializer_list<T> data, const ExecutionView& exec) {
    auto t = a.alloc_tensor(sizeof(T) == 8 ? DType::I64 : DType::I32, {int(data.size())});
    copy_bytes(t.memory_span(),
               {reinterpret_cast<const std::byte*>(data.begin()), t.bytes(), MemoryKind::Cpu},
               exec);
    return t;
}

struct Outputs {
    Tensor hidden, conditioning, features;

    Outputs(WorkspaceArena& a, int m)
        : hidden(a.alloc_tensor(DType::BF16, {exec_h, m})),
          conditioning(a.alloc_tensor(DType::BF16, {4 * exec_h, m})),
          features(a.alloc_tensor(DType::BF16, {2 * exec_h, m})) {}

    void compare(const Outputs& rhs, const ExecutionView& exec) const {
        for (const auto& [x, y] :
             {std::pair{hidden, rhs.hidden}, std::pair{conditioning, rhs.conditioning},
              std::pair{features, rhs.features}}) {
            const auto actual   = download<std::uint16_t>(x.const_memory_span(), exec);
            const auto expected = download<std::uint16_t>(y.const_memory_span(), exec);
            CHECK(actual == expected);
            CHECK(std::any_of(actual.begin(), actual.end(),
                              [](auto word) { return decode_bf16(word) != 0.F; }));
            CHECK(std::all_of(actual.begin(), actual.end(),
                              [](auto word) { return std::isfinite(decode_bf16(word)); }));
        }
    }

    // Zero terminal down weights imply sigmoid(0)=1/2. The final hidden must
    // be one eighth of the sum of separately normalized conditioning streams.
    void check_terminal(const ExecutionView& exec) const {
        const auto residual = download<std::uint16_t>(conditioning.const_memory_span(), exec);
        const auto result   = download<std::uint16_t>(hidden.const_memory_span(), exec);
        float max_error     = 0;
        for (int t = 0; t < hidden.ne[1]; ++t) {
            std::array<float, exec_h> expected{};
            for (int s = 0; s < 4; ++s) {
                const auto* r = residual.data() + (4 * t + s) * exec_h;
                float sum     = 0.F;
                for (int i = 0; i < exec_h; ++i) sum += decode_bf16(r[i]) * decode_bf16(r[i]);
                const float scale = 0.125F / std::sqrt(sum / exec_h + 1.e-6F);
                for (int i = 0; i < exec_h; ++i) expected[i] += decode_bf16(r[i]) * scale;
            }
            for (int i = 0; i < exec_h; ++i)
                max_error = std::max(max_error,
                                     std::abs(decode_bf16(result[t * exec_h + i]) - expected[i]));
        }
        CHECK(max_error < 0.012F);
    }
};

void compare_fold(const Qwen4ContextLayout& ctx, MemorySpan arena, std::size_t expected,
                  std::size_t actual, const ExecutionView& exec) {
    for (auto idx : {ctx.gdn_recurrent_field_idx, ctx.gdn_conv_field_idx,
                     ctx.main_qsa_raw_keys_field_idx, ctx.main_qsa_first_rope_field_idx,
                     ctx.ple_conv_history_field_idx, ctx.ple_raw_tail_field_idx}) {
        CAPTURE(idx);
        auto field = ctx.state_field(idx);
        for (std::uint32_t l = 0; l < field.layers; ++l) {
            CAPTURE(l);
            auto values = [&](std::size_t start) {
                return arena.subspan(start + field.offset_bytes + l * field.layer_stride_bytes,
                                     field.per_layer_bytes);
            };
            if (field.dtype == DType::I32) {
                CHECK(download<int>(values(actual), exec) == download<int>(values(expected), exec));
                continue;
            }
            auto decode = [&](std::size_t off) {
                if (field.dtype == DType::FP32) return download<float>(values(off), exec);
                const auto bf = download<std::uint16_t>(values(off), exec);
                std::vector<float> result(bf.size());
                std::transform(bf.begin(), bf.end(), result.begin(), decode_bf16);
                return result;
            };
            const auto x = decode(actual), ref = decode(expected);
            float error = 0, peak = 0;
            for (std::size_t i = 0; i < x.size(); ++i) {
                if (!std::isfinite(x[i]) || !std::isfinite(ref[i])) FAIL("nonfinite folded state");
                error = std::max(error, std::abs(x[i] - ref[i]));
                peak  = std::max(peak, std::abs(ref[i]));
            }
            CAPTURE(peak);
            CHECK(error <= 0.00001F + 0.016F * peak);
        }
    }
}

void exercise_text(bool moe, bool fused6, bool offload) {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("synth_qwen4_exec_" + std::to_string(::getpid()) + ".ninfer")};
    populate_text_execution(file.path, moe, fused6);
    artifact::Reader reader(file.path);
    auto cfg                    = parse_config(reader);
    cfg.dflash.present          = true;
    cfg.dflash.target_layer_ids = {2, 0};
    const auto params           = ple::load_lookup_parameters(
        reader, cfg.text, load_embedded_resources(reader).ple_hash_controls);
    const auto topo = model::build_topology({});
    DeviceContext device(0);
    auto exec = device.compute_view();
    Qwen4LoadOptions opts{};
    opts.load_dflash         = false;
    opts.offload_moe_experts = offload;
    opts.load_device_ple     = true;
    opts.ple_device_shards   = ple::compute_device_shard_assignment(cfg.text, topo, 0, 4);
    opts.ple_total_shards    = 4;
    const auto weights       = load_weights(reader, cfg, topo, 0, 0, exec, opts, &params);
    REQUIRE(weights.layers.size() == 4);
    REQUIRE(weights.layers[3].qsa.packing == QsaProjPacking::Individual);
    REQUIRE(weights.layers[2].gdn.single_parent);
    REQUIRE(weights.layers[2].gdn.ab_combined);

    ContextBuildOptions options{};
    if (!moe) options.kv_quant = model::KvQuantKind::Bf16;
    const auto ctx = build_context_layout(cfg, topo, 0, options);
    ParallelCommBindings groups{};
    groups.ple_hash = params.hash.to_ops();
    std::vector<ExpertBankSource> sources;
    std::unique_ptr<ExpertCache> cache;
    if (offload) {
        std::vector<ExpertKey> hot;
        for (const auto& l : weights.layers) {
            const auto p = "text/layers/" + std::to_string(l.global_layer_idx) + "/moe/experts/";
            const auto& host = l.moe.host_experts.value();
            sources.push_back({host.gate_up, host.down,
                               weights.host_expert_loader.host_transfer_view(p + "gate_up"),
                               weights.host_expert_loader.host_transfer_view(p + "down")});
            for (std::uint32_t e = 0; e < cfg.text.num_experts / 2; ++e)
                hot.push_back({ExpertBankId{l.global_layer_idx}, e});
        }
        const auto req = describe_expert_cache(sources, {.capacity_bytes = 4U << 20});
        cache = std::make_unique<ExpertCache>(sources, req, device, device.transfer_view());
        std::vector<ExpertPlacement> placements;
        std::size_t offset = 0;
        for (auto k : hot) {
            placements.push_back({k, offset});
            offset += req.banks.at(k.bank.index).entry_bytes;
        }
        cache->replace({0, req.config.capacity_bytes, 256}, placements);
        cache->prepare({hot, {}});
        while (!cache->progress().required_published) cache->wait_for_progress();
    }
    std::unique_ptr<comm::MoeBackend> backend;
    if (moe && fused6) {
        auto spec =
            make_qwen4_moe_topology_spec(cfg, weights.layers.front().moe, topo.rank(0), groups,
                                         exec_tokens, offload, &device, cache.get());
        auto plugin = comm::MoeBackendRegistry::instance().resolve(
            spec, offload ? "local_offload" : "local_resident");
        backend     = plugin->create(spec);
        backend->prepare(spec);
        groups.moe_backend = backend.get();
    }
    Qwen4TextExecutor model(cfg, ctx, weights, topo, 0, groups, exec_tokens, exec_rows);
    DeviceBuffer scratch(0, model.workspace_bytes(exec_tokens, exec_rows));
    WorkspaceArena ws(scratch.span());
    DeviceBuffer saved(0, ResidualContinuation::bytes(exec_h, exec_tokens));
    DeviceBuffer buffers(0, 1U << 20);
    WorkspaceArena io(buffers.span());
    FixedAuxPoolSpec spec{};
    spec.schema            = ctx.compiled;
    spec.max_active_seqs   = exec_rows;
    spec.max_logical_pages = 1;
    const auto plan        = plan_fixed_aux_pool(spec);
    DeviceBuffer aux(0, plan.device_bytes);
    FixedAuxPool pool(plan, aux.span());
    const auto stride = ctx.compiled.state_image->stride_bytes;
    const auto image  = ctx.compiled.state_image->image_bytes;
    std::size_t bytes = stride * 8 * exec_rows;
    for (const auto& track : ctx.compiled.paged_tracks) {
        for (int i = 0; i < exec_rows; ++i) {
            int page   = int(bytes / 256);
            auto table = pool.device_page_table_span(track.track_id);
            copy_bytes(table.subspan(i * 4, 4),
                       {reinterpret_cast<std::byte*>(&page), 4, MemoryKind::Cpu}, exec);
            bytes += track.stride_bytes;
        }
    }
    DeviceBuffer arena(0, bytes);
    arena.fill();
    auto kv      = ctx.bind_paged_track(ctx.main_kv_track_id, arena.span(), pool);
    auto index   = ctx.bind_paged_track(ctx.main_qsa_index_track_id, arena.span(), pool);
    auto rows    = upload(io, {0, 1}, exec);
    auto off     = [&](int slot, int row = 0) { return stride * (slot * exec_rows + row); };
    auto offsets = [&](int slot) {
        if (slot < 0) return upload<std::int64_t>(io, {-1, -1}, exec);
        return upload<std::int64_t>(io, {std::int64_t(off(slot)), std::int64_t(off(slot, 1))},
                                    exec);
    };
    auto state = [&](int src, int dst) {
        return ops::StateImageBatchView{arena.span(), offsets(src), offsets(dst), image, exec_rows};
    };
    auto snapshot = [&](int slot) {
        return download<std::byte>(arena.span().subspan(off(slot), stride * exec_rows), exec);
    };
    auto tail = [&](const auto& in) {
        return ops::PleTokenTailView{in.state, ctx.state_field(ctx.ple_raw_tail_field_idx)};
    };
    const auto& shards = weights.ple.device_shards;
    const auto& hash   = *groups.ple_hash;
    const int e        = int(cfg.text.ple->embedding);
    {
        INFO("ragged prefill");
        constexpr int n = 8;
        RaggedTextStepInput in{};
        in.token_ids = upload(io, {3, 9, 14, 20, 24, 1, 26, 28}, exec);
        in.batch     = {upload(io, {0, 3, 8}, exec),
                        rows,
                        upload(io, {0, 1, 2, 0, 1, 2, 3, 4}, exec),
                        exec_rows,
                        n,
                        5};
        in.positions = upload(io, {0, 1, 2,  0,  1, 2,  3,  4,  3,  4,  5,  7,
                                   8, 9, 10, 11, 9, 10, 11, 12, 13, 14, 15, 16},
                              exec)
                           .view({n, 3});
        in.main_kv        = kv;
        in.main_qsa_index = index;
        in.state          = state(-1, 0);
        Outputs full(io, n), split(io, n);
        in.mtp_conditioning_out = full.conditioning;
        in.dflash_features_out  = full.features;
        model.forward_ragged(in, full.hidden, ws, exec);
        in.state                = state(-1, 1);
        in.mtp_conditioning_out = split.conditioning;
        in.dflash_features_out  = split.features;
        auto emb                = io.alloc_tensor(DType::BF16, {e, n});
        ops::ngram_embedding_lookup(in.token_ids, in.batch, tail(in), hash,
                                    cfg.text.ple->eos_token_id, shards, emb, exec);
        WorkspaceArena slot(saved.span());
        auto continuation = ResidualContinuation::allocate(slot, exec_h, n);
        model.forward_ragged_prefix(in, continuation, ws, exec);
        fill_bytes_async(scratch.span(), 0xFF, exec);
        model.forward_ragged_suffix(in, continuation, emb, split.hidden, ws, exec);
        full.compare(split, exec);
        full.check_terminal(exec);
        CHECK(snapshot(0) == snapshot(1));
    }
    BatchedTextStepInput bat{};
    bat.main_kv        = kv;
    bat.main_qsa_index = index;
    bat.table_rows     = rows;
    {
        INFO("batched decode");
        bat.token_ids = upload(io, {33, 36}, exec).view({1, exec_rows});
        bat.positions = upload(io, {3, 5}, exec).view({1, exec_rows});
        bat.state     = state(0, 2);
        Outputs full(io, 2), split(io, 2);
        bat.mtp_conditioning_out = full.conditioning;
        bat.dflash_features_out  = full.features;
        model.forward_batched(bat, full.hidden, ws, exec);
        bat.state                = state(1, 3);
        bat.mtp_conditioning_out = split.conditioning;
        bat.dflash_features_out  = split.features;
        auto emb                 = io.alloc_tensor(DType::BF16, {e, 1, exec_rows});
        ops::ngram_embedding_lookup(bat.token_ids, upload(io, {1, 1}, exec), tail(bat), hash,
                                    cfg.text.ple->eos_token_id, shards, emb, exec);
        WorkspaceArena slot(saved.span());
        auto continuation = ResidualContinuation::allocate(slot, exec_h, exec_rows);
        model.forward_batched_prefix(bat, continuation, ws, exec);
        fill_bytes_async(scratch.span(), 0xFF, exec);
        model.forward_batched_suffix(bat, continuation, emb, split.hidden, ws, exec);
        full.compare(split, exec);
        full.check_terminal(exec);
        CHECK(snapshot(2) == snapshot(3));
    }
    INFO("verify and fold");
    const auto layout = plan_qwen4_replay_records(cfg.text, ctx, exec_width + 2, exec_rows + 1);
    DeviceBuffer storage(0, layout.total_bytes);
    storage.fill();
    const auto records = layout.bind(storage.span(), exec_width, exec_rows);
    bat.state          = state(2, 4);
    const auto before = snapshot(2), untouched = snapshot(4);
    bat.token_ids = upload(io, {40, 41, 42, 43, 44, 45, 50, 51, 52, 53, 54, 55}, exec)
                        .view({exec_width, exec_rows});
    bat.positions =
        upload(io, {4, 5, 6, 7, 8, 9, 6, 7, 8, 9, 10, 11}, exec).view({exec_width, exec_rows});
    bat.valid_columns  = upload(io, {6, 5}, exec);
    bat.replay_records = &records;
    Outputs verify(io, exec_tokens);
    bat.mtp_conditioning_out = verify.conditioning;
    bat.dflash_features_out  = verify.features;
    model.forward_batched(bat, verify.hidden, ws, exec);
    CHECK(snapshot(2) == before);
    CHECK(snapshot(4) == untouched);
    const auto features = download<std::uint16_t>(verify.features.const_memory_span(), exec);
    for (int l = 0; l < 2; ++l) {
        auto keys =
            download<std::uint16_t>(records.qsa_layer(l).raw_keys.const_memory_span(), exec);
        for (int i = 0; i < exec_tokens - 1; ++i) {
            const int start = i * exec_h * 2 + (1 - l) * exec_h + 128 * l;
            CHECK(std::equal(keys.begin() + i * 128, keys.begin() + (i + 1) * 128,
                             features.begin() + start));
        }
    }
    const auto cap      = upload(io, {3, 2}, exec);
    const auto accepted = upload(io, {6, 4}, exec);
    model.fold_speculative_state(records, state(2, 4), cap, exec);
    model.fold_speculative_state(records, state(2, 5), accepted, exec);
    CHECK(snapshot(2) == before);

    bat.replay_records       = nullptr;
    bat.mtp_conditioning_out = {};
    bat.dflash_features_out  = {};
    bat.valid_columns        = {};
    auto single              = io.alloc_tensor(DType::BF16, {exec_h, exec_rows});
    for (int t = 1; t <= exec_width; ++t) {
        CAPTURE(t);
        bat.state     = state(3, 3);
        bat.token_ids = upload(io, {39 + t, 49 + t}, exec).view({1, exec_rows});
        bat.positions = upload(io, {3 + t, 5 + t}, exec).view({1, exec_rows});
        model.forward_batched(bat, single, ws, exec);
        if (t == 3) compare_fold(ctx, arena.span(), off(3), off(4), exec);
        if (t == 2) compare_fold(ctx, arena.span(), off(3, 1), off(4, 1), exec);
        if (t == 6) compare_fold(ctx, arena.span(), off(3), off(5), exec);
        if (t == 4) compare_fold(ctx, arena.span(), off(3, 1), off(5, 1), exec);
    }
    const auto raw = ctx.state_field(ctx.ple_raw_tail_field_idx);
    CHECK(download<int>(arena.span().subspan(off(5) + raw.offset_bytes, 8), exec) ==
          std::vector<int>{44, 45});
    CHECK(download<int>(arena.span().subspan(off(5, 1) + raw.offset_bytes, 8), exec) ==
          std::vector<int>{52, 53});
    device.synchronize();
}
} // namespace

TEST_CASE(
    "Qwen4 text unifies Device and split PLE, captures HC features and folds speculative windows") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    struct Case {
        bool moe, fused6, offload;
    };

    for (auto [moe, fused6, offload] : std::array<Case, 4>{{{false, true, false},
                                                            {true, true, false},
                                                            {true, false, false},
                                                            {true, true, true}}}) {
        CAPTURE(moe);
        CAPTURE(fused6);
        CAPTURE(offload);
        exercise_text(moe, fused6, offload);
    }
}

#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/expert_cache.h"
#include "ninfer/core/transfer.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/ops/sequence.h"
#include "qwen4/execution/mtp.h"
#include "qwen4/program/step_meta.h"
#include "qwen4/program/vision.h"

#include <algorithm>
#include <cstdio>

namespace {

template <class T>
std::vector<T> q4_download(ConstMemorySpan source, const ExecutionView& exec) {
    std::vector<T> out(source.bytes / sizeof(T));
    copy_bytes({reinterpret_cast<std::byte*>(out.data()), source.bytes}, source, exec);
    return out;
}

template <class T>
void q4_upload(MemorySpan destination, const std::vector<T>& data, const ExecutionView& exec) {
    copy_bytes(destination,
               {reinterpret_cast<const std::byte*>(data.data()), data.size() * sizeof(T)}, exec);
}

constexpr std::uint16_t q4_bf16(float value) {
    return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(value) >> 16);
}

struct Q4Matrices {
    std::vector<DeviceBuffer> buffers;
    ExecutionView exec;

    Weight make(int rows, int cols, const auto& value,
                WeightUsage usage = WeightUsage::LinearMatrix) {
        const std::vector<std::uint64_t> shape{static_cast<std::uint64_t>(rows),
                                               static_cast<std::uint64_t>(cols)};
        const auto geom     = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
        const auto preparer = ops::make_weight_preparer();
        const artifact::WeightPrepRequest prep_req{geom, usage, 0U};
        const auto prep     = preparer ? preparer->plan_device_weight(prep_req)
                                       : artifact::WeightPrepPlan{geom.bytes, 0U, {}};
        const MemorySpan dst_span =
            buffers.emplace_back(
                exec.device_id(),
                std::max<std::size_t>(geom.bytes, static_cast<std::size_t>(prep.total_bytes)))
                .span();
        std::vector<std::uint16_t> words(rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) words[r * cols + c] = q4_bf16(value(r, c));
        q4_upload(dst_span.subspan(0, geom.bytes), words, exec);
        WeightParent parent{geom, MemoryKind::Device, exec.device_id(), dst_span.data, {}};
        if (preparer && prep.meta.storage_tag != 0U) {
            MemorySpan scratch_span{};
            if (prep.scratch_bytes > 0U) {
                scratch_span = buffers.emplace_back(
                    exec.device_id(), static_cast<std::size_t>(prep.scratch_bytes)).span();
            }
            preparer->prepare_device_weight(parent, prep_req, dst_span, scratch_span, exec);
            parent.prepared = prep.meta;
        }
        return native_weight({shape, {{&parent, 0, geom.elements}}});
    }
};

std::string q4_byte_tokenizer(bool chat = false) {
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
    json += R"("ab":256}},"added_tokens":[)";
    int id = 257;
    for (const auto marker :
         {"</think>", "<tool_call>", "</tool_call>", "<|image_pad|>", "<|video_pad|>"}) {
        if (id != 257) json += ",";
        json +=
            R"({"id":)" + std::to_string(id++) + R"(,"content":")" + marker +
            R"(","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false})";
    }
    if (chat) {
        for (auto marker :
             {"<|im_start|>", "<|im_end|>", "<think>", "<|vision_start|>", "<|vision_end|>"}) {
            json +=
                R"(,{"id":)" + std::to_string(id++) + R"(,"content":")" + marker +
                R"(","special":true,"single_word":false,"lstrip":false,"rstrip":false,"normalized":false})";
        }
    }
    return json + "]}";
}

TEST_CASE(
    "Qwen4 media expansion preserves segmented BPE, protocol markers and M-RoPE across chunks") {
    EmbeddedResources resources;
    resources.tokenizer_json = q4_byte_tokenizer();
    Qwen4Config cfg;
    cfg.text.vocab_size                      = 512;
    cfg.text.hidden_size                     = 256;
    auto& vision                             = cfg.vision.emplace();
    vision.depth                             = 1;
    vision.hidden_size                       = 64;
    vision.intermediate_size                 = 128;
    vision.num_heads                         = 1;
    vision.num_position_embeddings           = 16;
    vision.position_grid_side                = 4;
    vision.output_hidden_size                = 256;
    cfg.vision_preprocessor.image_min_pixels = 4096;
    cfg.vision_preprocessor.image_max_pixels = 4096;
    Qwen4ContextLayout layout;
    layout.compiled.block_tokens = 64;
    const std::array media{
        model::MediaInput{"image",
                          "data:image/"
                          "png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+"
                          "A8AAQUBAScY42YAAAAASUVORK5CYII=",
                          {9, 12}}};
    constexpr std::string_view prompt = "ab<|image_pad|>ab</think>";
    const auto end                    = prompt.find("ab", 2);
    const std::array<std::size_t, 2> cuts{1, end + 1};
    const std::array<std::size_t, 4> markers{end, 2, prompt.size(), end + 1};
    const model::MultimodalExpandInput input{prompt, media, {}, {}, markers, cuts};
    VisionItemStore store;
    for (const auto& [exp, native, visible] : std::array<std::array<bool, 3>, 3>{
             {{false, false, true}, {true, false, false}, {true, true, true}}}) {
        CAPTURE(exp);
        CAPTURE(native);
        cfg.text.is_exp_family          = exp;
        resources.tokenizer_config_json = native ? R"({"tokenizer_class":"Qwen4Tokenizer"})" : "{}";
        auto tok                        = make_qwen4_tokenizer(cfg, resources);
        for (auto id : {257, 258, 259}) CHECK(tok->is_special_token(id) == !visible);
        CHECK(tok->is_special_token(260));
        CHECK(tok->encode("ab") == std::vector<TokenId>{256});
        auto processor = make_qwen4_multimodal_preprocessor(cfg, layout, tok, store, 1 << 20, 4);
        auto result    = processor->expand(input);
        CHECK(result.expanded_tokens ==
              std::vector<TokenId>{97, 98, 260, 260, 260, 260, 97, 98, 257});
        CHECK(result.semantic_token_boundaries == std::vector<std::uint32_t>{6, 2, 9, 7});
        REQUIRE(result.slices.size() == 1U);
        CHECK(result.slices[0].token_count == 4);
        CHECK(result.slices[0].token_position == 2);
        CHECK(result.mrope.t_delta == -2);
        REQUIRE(store.find(result.slices[0].media_handle) != nullptr);
        REQUIRE(store.find(result.mrope.host_positions_handle) != nullptr);
        if (native) {
            DeviceContext dev(0);
            auto exec = dev.compute_view();
            Qwen4Weights w;
            Qwen4StepMeta meta(cfg, w, 8, 2, 4, 0);
            model::SequenceStepWork row{};
            row.token_offset = 4;
            row.input_tokens = {260, 260, 97};
            row.mrope        = result.mrope;
            auto step        = meta.stage_ragged({&row, 1}, exec, {.vision = &store});
            CHECK(q4_download<int>(step.previous_rope.const_memory_span(), exec) ==
                  std::vector<int>{2, 2, 3});
            CHECK(q4_download<int>(step.rope_positions.const_memory_span(), exec) ==
                  std::vector<int>{2, 2, 4, 3, 3, 4, 2, 3, 4});
            dev.synchronize(StreamDomain::Compute);

            // A constant merger bias makes the expected injected columns independent of the
            // input pixels, while still running the encoder and the paged pool.
            Q4Matrices matrices{{}, exec};
            auto& vit       = w.vision.emplace();
            const auto zero = [](int, int) { return 0.F; };
            auto bias       = [&](int n, float val = 0.F) {
                return as_dense(matrices.make(1, n, [&](int, int) { return val; },
                                              WeightUsage::DirectTensor)).view({n});
            };
            vit.patch_embedding      = matrices.make(64, vision.patch_width(), zero);
            vit.patch_embedding_bias = bias(64);
            vit.position_embedding   = as_dense(matrices.make(16, 64, zero,
                                                              WeightUsage::DirectTensor)).view({64, 16});
            auto& layer              = vit.layers.emplace_back();
            layer.norm1_weight = layer.norm2_weight = bias(64, 1.F);
            layer.norm1_bias = layer.norm2_bias = bias(64);
            layer.qkv                           = matrices.make(192, 64, zero);
            layer.qkv_bias                      = bias(192);
            layer.output                        = matrices.make(64, 64, zero);
            layer.output_bias                   = bias(64);
            layer.fc1                           = matrices.make(128, 64, zero);
            layer.fc1_bias                      = bias(128);
            layer.fc2                           = matrices.make(64, 128, zero);
            layer.fc2_bias                      = bias(64);
            vit.merger_norm_weight              = bias(64, 1.F);
            vit.merger_norm_bias                = bias(64);
            vit.merger_fc1 = vit.merger_fc2 = matrices.make(256, 256, zero);
            vit.merger_fc1_bias             = bias(256);
            vit.merger_fc2_bias             = bias(256, 1.F);
            DeviceBuffer backing(0, 4 * 256 * 2);
            models::vision::VisionOutputPool pool({256 * 2, 2, 2}, backing.span());
            models::qwen::vision::VisionStagingRing ring(dev, 4096);
            Qwen4VisionRunner runner(cfg, w, store, {}, &pool, &ring);
            DeviceBuffer storage(0, runner.workspace_bytes(4, 4)), embeddings(0, 4 * 256 * 2);
            WorkspaceArena ws(storage.span());
            PinnedHostBuffer staging(8 * sizeof(int));
            row.multimodal_slices = result.slices;
            row.input_tokens.assign(result.expanded_tokens.begin(),
                                    result.expanded_tokens.begin() + 4);
            row.token_offset                           = 0;
            row.multimodal_slices.front().media_handle = 0;
            CHECK_THROWS_AS((void)runner.prepare({&row, 1}, staging.span(), ws, exec), std::runtime_error);
            dev.synchronize(StreamDomain::Compute);
            ws.reset();
            CHECK(pool.stats().free_blocks == 2);
            row.multimodal_slices = result.slices;
            for (int chunk = 0; chunk < 2; ++chunk) {
                row.token_offset = 4 * chunk;
                row.input_tokens.assign(result.expanded_tokens.begin() + row.token_offset,
                                        result.expanded_tokens.begin() + row.token_offset + 4);
                auto output    = runner.prepare({&row, 1}, staging.span(), ws, exec);
                const int col  = chunk == 0 ? 2 : 0;
                const int pair = chunk == 0 ? 1 : 0;
                CHECK(q4_download<int>(output.main.columns.const_memory_span(), exec) ==
                      std::vector<int>{col, col + 1});
                CHECK(q4_download<int>(output.history.columns.const_memory_span(), exec) ==
                      std::vector<int>{pair, pair + 1});
                auto emb = Tensor(embeddings.span(), DType::BF16, {256, 4});
                zero_device_bytes_kernel_async(emb.memory_span(), exec);
                output.main.inject(emb, exec);
                std::vector<std::uint16_t> expected(4 * 256);
                std::fill_n(expected.begin() + 256 * col, 512, q4_bf16(1.F));
                CHECK(q4_download<std::uint16_t>(emb.const_memory_span(), exec) == expected);
                dev.synchronize(StreamDomain::Compute);
                ws.reset();
            }
            // PP2 MTP head has no encoder or embedding weights. Its causal columns must
            // match the producer, including a row that starts directly on an image pad.
            model::RankIdentity head{};
            head.pp = {1, 2};
            Qwen4VisionRunner receiver(cfg, {}, {}, head, nullptr, nullptr);
            row.token_offset = 0;
            row.input_tokens.assign(4, 260);
            row.multimodal_slices.front().token_position = 0;
            auto received = receiver.prepare({&row, 1}, staging.span(), ws, exec);
            CHECK_FALSE(received.main.features.data);
            REQUIRE(received.history.features.ne[1] == 3);
            CHECK(q4_download<int>(received.history.columns.const_memory_span(), exec) ==
                  std::vector<int>{0, 1, 2});
            dev.synchronize(StreamDomain::Compute);
            ws.reset();
            row.multimodal_slices = result.slices;
            CHECK(pool.stats().misses == 2);
            CHECK(pool.stats().hits == 1);
            CHECK(pool.stats().suffix_entries == 0);
            auto cached = make_qwen4_multimodal_preprocessor(cfg, layout, tok, store, 0, 4, &pool);
            CHECK_FALSE(processor->is_slice_ready(result.slices.front(), 0, 4));
            CHECK(cached->is_slice_ready(result.slices.front(), 0, 4));
            pool.reset_all();
            CHECK_FALSE(cached->is_slice_ready(result.slices.front(), 2, 2));

            // Reuse exactly the planned arena for a full visual chunk, without a cache.
            models::vision::VisionOutputPool empty({256 * 2, 2, 0}, {});
            Qwen4VisionRunner direct(cfg, w, store, {}, &empty, &ring);
            row.token_offset = 2;
            row.input_tokens.assign(4, 260);
            processor->materialize_slices(result.slices, [] { return false; });
            REQUIRE(processor->is_slice_ready(result.slices.front(), 0, 4));
            const auto output = direct.prepare({&row, 1}, staging.span(), ws, exec);
            CHECK_FALSE(processor->is_slice_ready(result.slices.front(), 0, 4));
            CHECK(q4_download<int>(output.main.columns.const_memory_span(), exec) ==
                  std::vector<int>{0, 1, 2, 3});
            CHECK(q4_download<std::uint16_t>(output.main.features.const_memory_span(), exec) ==
                  std::vector<std::uint16_t>(4 * 256, q4_bf16(1.F)));
            for (int fragment = 0; fragment < 2; ++fragment) {
                ws.reset();
                row.token_offset = 2 + 2 * fragment;
                row.input_tokens.assign(2, 260);
                (void)direct.prepare({&row, 1}, staging.span(), ws, exec);
                CHECK(processor->is_slice_ready(result.slices.front(), 2, 2) == (fragment == 0));
                dev.synchronize(StreamDomain::Compute);
            }
            dev.synchronize(StreamDomain::Compute);
        }
        result.host_guard.reset();
        CHECK_FALSE(store.find(result.slices[0].media_handle));
        CHECK_FALSE(store.find(result.mrope.host_positions_handle));
    }
}

TEST_CASE("Qwen4 step binding preserves all four page tables, twelve field ranges and padded "
          "verify metadata") {
    const TempArtifact artifact_file{std::filesystem::temp_directory_path() /
                                     ("q4_step_" + std::to_string(::getpid()) + ".ninfer")};
    populate_minimal_qwen4_artifact(artifact_file.path, false, true);
    artifact::Reader reader(artifact_file.path);
    auto cfg                       = parse_config(reader);
    cfg.mtp.present                = true;
    cfg.dflash.present             = true;
    cfg.dflash.layer_types         = {DraftLayerKind::SlidingAttention};
    cfg.dflash.num_hidden_layers   = 1;
    cfg.dflash.num_key_value_heads = 1;
    cfg.dflash.sliding_window      = 128;
    const auto topo                = model::build_topology({});
    const auto layout =
        build_context_layout(cfg, topo, 0, {.enable_mtp = true, .enable_dflash = true});
    DeviceContext dev(0);
    auto exec = dev.compute_view();
    auto plan = plan_fixed_aux_pool({layout.compiled, 4, 2, 1, {}, {}});
    DeviceBuffer aux_mem(0, plan.device_bytes), arena(0, 4 << 20);
    FixedAuxPool aux(plan, aux_mem.span());
    const auto views       = bind_qwen4_context(layout, arena.span(), aux);
    std::uint32_t track_id = 0;
    for (const auto* track :
         {&views.main_kv, &views.main_qsa_index, &views.mtp_kv, &views.mtp_qsa_index}) {
        CHECK(track->arena_base.data == arena.data());
        CHECK(track->page_table.data == aux.device_page_table_span(track_id).data);
        CHECK(track->record_bytes == layout.compiled.paged_tracks.at(track_id).record_bytes);
        CHECK(track->page_table.ne[0] == 2);
        CHECK(track->page_table.ne[1] == 4);
        ++track_id;
    }
    const auto& fields = layout.compiled.state_image->fields;
    REQUIRE(fields.size() == 12U);
    std::size_t field_id = 0;
    for (const auto* slice :
         {&views.gdn_recurrent, &views.gdn_conv, &views.main_qsa_raw_keys,
          &views.main_qsa_first_rope, &views.ple_conv_history, &views.ple_raw_tail,
          &views.sample_hidden, &views.mtp_conditioning, &views.mtp_qsa_raw_keys,
          &views.mtp_qsa_first_rope, &views.dflash_swa_k, &views.dflash_swa_v}) {
        const auto& field = fields.at(field_id++);
        CHECK(slice->offset_bytes == field.offset_bytes);
        CHECK(slice->per_layer_bytes == field.spec.per_layer_bytes);
        CHECK(slice->dtype == field.spec.dtype);
        CHECK(slice->layers == field.spec.layers);
        CHECK(slice->layer_stride_bytes == field.layer_stride_bytes);
    }
    CHECK(views.mtp_conditioning.per_layer_bytes == 4U * 256U * 2U);
    Qwen4Weights weights;
    weights.vocab_shard_begin = 64;
    weights.vocab_shard_rows  = 64;
    Qwen4StepMeta meta(cfg, weights, 16, 4, 4, 0);
    model::SequenceStepWork row{};
    row.kind             = model::SequenceWorkKind::SpecVerify;
    row.token_offset     = 9;
    row.input_tokens     = {67};
    row.draft_tokens     = {68, 69};
    row.draft_budget     = 2;
    row.ngram_history_ids    = {12, 13};
    row.table_row        = 3;
    row.src_state_offset = 2048;
    row.dst_state_offset = 4096;
    row.mrope            = {1, 2, 3, true, 0};
    row.sampling.seed    = 401;
    row.has_grammar_mask = true;
    row.grammar_mask.resize(3 * 16);
    row.grammar_mask[2] = 0x100U;
    const auto s        = meta.stage_batched({&row, 1}, 4, exec, {.padded_rows = 2});
    const auto read     = [&](const Tensor& t) {
        return q4_download<int>(t.const_memory_span(), exec);
    };
    CHECK(read(s.ple_prev_tails) == std::vector<int>{12, 13, -1, -1});
    CHECK(read(s.ple_token_ids) == std::vector<int>{67, 68, 69, 0, 0, 0, 0, 0});
    CHECK(read(s.live_rows) == std::vector<int>{1, 0});
    CHECK(read(s.valid_columns) == std::vector<int>{3, 0});
    CHECK(read(s.table_rows) == std::vector<int>{3, 0});
    CHECK(read(s.positions) == std::vector<int>{9, 10, 11, 11, 0, 0, 0, 0});
    CHECK(read(s.draft_positions) == std::vector<int>{8, 0, 9, 0, 10, 0});
    CHECK(read(s.draft_valid) == std::vector<int>{1, 0, 1, 0, 0, 0});
    CHECK(read(s.previous_rope) == std::vector<int>{9, 10, 11, 0, 0, 0});
    const auto state = s.state(views);
    CHECK(q4_download<std::int64_t>(state.src_offsets.const_memory_span(), exec) ==
          std::vector<std::int64_t>{2048, -1});
    CHECK(q4_download<std::int64_t>(state.dst_offsets.const_memory_span(), exec) ==
          std::vector<std::int64_t>{4096, -1});
    auto configs = q4_download<ops::SamplingRowDesc>(
        {reinterpret_cast<const std::byte*>(s.sampling.batch.rows_local_dev),
         sizeof(ops::SamplingRowDesc), MemoryKind::Device, 0},
        exec);
    CHECK(configs.front().seed == 401);
    CHECK(configs.front().mask_slot == 0);
    CHECK(s.sampling.batch.masks.vocab_origin == 64);
    CHECK(s.sampling.batch.masks.stride_words == 2);
    REQUIRE(s.sampling.batch.masks.words != nullptr);
    CHECK(q4_download<std::uint32_t>(
              {reinterpret_cast<const std::byte*>(s.sampling.batch.masks.words), 24,
               MemoryKind::Device, 0},
              exec) == std::vector<std::uint32_t>{0x100, 0, 0, 0, 0, 0});

    row.sampling.temperature = 1.F;
    model::DecisionBatch decisions{};
    auto& input       = decisions.inputs.emplace_back();
    input.seq_id      = row.seq_id;
    input.mask_active = true;
    for (const auto approved : {0U, 1U, 2U}) {
        input.approved_drafts.assign(row.draft_tokens.begin(), row.draft_tokens.begin() + approved);
        input.grammar_rejected_proposal = approved < row.draft_budget;
        input.grammar_mask.assign(16 * (1 + approved), 0xffffffffU);
        if (input.grammar_rejected_proposal)
            input.grammar_mask[16 * approved + 2] &= ~(1U << (row.draft_tokens[approved] % 32));
        meta.stage_decision({&row, 1}, s, {}, {&decisions, 1}, 0, exec);
        CHECK(read(s.extents) == std::vector<int>{static_cast<int>(approved), 0});
        CHECK(read(s.valid_columns) == std::vector<int>{static_cast<int>(approved) + 1, 0});
        const auto staged = q4_download<ops::SamplingRowDesc>(
            {reinterpret_cast<const std::byte*>(s.sampling.batch.rows_local_dev),
             2 * sizeof(ops::SamplingRowDesc), MemoryKind::Device, 0},
            exec);
        CHECK(bool(staged[0].flags & ops::SamplingRowDesc::kFlagRejectAtExtent) ==
              input.grammar_rejected_proposal);
        CHECK_FALSE(bool(staged[1].flags & ops::SamplingRowDesc::kFlagRejectAtExtent));
    }
    dev.synchronize(StreamDomain::Compute);
}
} // namespace

namespace {

// Run the production page-table patcher and MTP history stem against two forks of
// a real 64-token checkpoint. Identity K/V/index projections expose the stem signs.
void check_mtp_forks(const Qwen4Config& cfg, Qwen4Weights& weights, Q4Matrices& matrices,
                     const model::ExecutionTopology& topo, const DeviceContext& dev) {
    using namespace context;
    constexpr int H = 256, D = 4 * H;
    const auto exec = dev.compute_view();
    auto& proj      = weights.mtp.qsa.history_kv_proj.weight;
    proj            = matrices.make(proj.n, H, [](int r, int c) { return r % H == c ? 1.F : 0.F; });

    const auto layout = build_context_layout(
        cfg, topo, 0, {.kv_quant = model::KvQuantKind::Bf16, .enable_mtp = true});
    const auto& schema = layout.compiled;
    const auto kv = layout.mtp_kv_track_id, index = layout.mtp_qsa_index_track_id;
    constexpr std::size_t bytes = 64U << 20;
    ContextStore store(schema, {.device_arena_bytes = bytes, .max_active_seqs = 3});
    ArenaBacking arena(MemoryKind::Device, 0, bytes);
    zero_device_bytes_kernel_async(arena.span(), exec);
    const auto plan = plan_fixed_aux_pool({schema, 3, 2, 1, {}, {}});
    DeviceBuffer aux_mem(0, plan.device_bytes);
    FixedAuxPool aux(plan, aux_mem.span());
    const auto ctx = bind_qwen4_context(layout, arena.span(), aux);
    Qwen4MtpExecutor mtp(cfg, layout, weights, topo, 0, {.device_context = &dev}, 2);
    Qwen4StepMeta meta(cfg, weights, 64, 2, 4, 0);
    DeviceBuffer scratch(0, mtp.workspace_bytes(64, 2)), hidden(0, 64 * D * 2);
    WorkspaceArena ws(scratch.span());
    std::vector<std::uint16_t> conditioning(64 * D);
    for (int i = 0; i < 64; ++i) std::fill_n(conditioning.begin() + i * D, H, q4_bf16(2.F));
    q4_upload(hidden.span(), conditioning, exec);
    ContextPatchApplier applier(dev);
    ContextStepPatch patch;
    std::vector<ResolvedStateBinding> resolved;
    const auto apply = [&] {
        applier.apply(patch, 0, exec, arena, nullptr, aux, schema.device_state_bytes, resolved);
        dev.synchronize(StreamDomain::Compute);
        patch.clear();
    };
    const auto run = [&](std::span<const model::SequenceStepWork> rows) {
        const auto step = meta.stage_ragged(rows, exec);
        Tensor h(hidden.span(), DType::BF16, {D, step.tokens});
        mtp.materialize_history_ragged(step, ctx, {.conditioning = h}, ws, exec);
        dev.synchronize(StreamDomain::Compute);
    };
    const auto prepare = [&](SequenceId seq, model::SequenceStepWork& row, unsigned blocks) {
        const std::vector<std::uint32_t> target(schema.track_count(), blocks);
        REQUIRE(store.prepare_step(seq, target, StateStepAction::Normal, patch));
        row.table_row        = store.table_row(seq);
        row.src_state_offset = patch.state_bindings.back().src_byte_offset;
        row.dst_state_offset = patch.state_bindings.back().dst_byte_offset;
    };
    const auto page = [&](SequenceId seq, std::uint32_t track) {
        const auto slot = store.sequence_block(seq, track, 0).value();
        return q4_download<std::uint16_t>(arena.span().subspan(slot.byte_offset, slot.bytes), exec);
    };

    const auto seed = store.create_sequence();
    REQUIRE(store.attach_prefix(seed, {}, &patch));
    model::SequenceStepWork prefix{};
    prefix.input_tokens.assign(64, 64);
    // The last three raw index keys are +1/2, -1/4, -1/4, summing to zero.
    prefix.input_tokens[62] = prefix.input_tokens[63] = 65;
    prefix.zero_init_state                            = true;
    prepare(seed, prefix, 1);
    apply();
    run({&prefix, 1});
    store.commit_step(seed);
    const auto keys = store.compute_prefix_keys(0, prefix.input_tokens);
    const auto pub  = store.publish_full_block(seed, 0, keys.front(), {}, &patch);
    REQUIRE(store.publish_state_checkpoint(seed, pub.node_id));
    const auto before_kv = page(seed, kv), before_index = page(seed, index);

    for (const bool packed : {true, false}) {
        CAPTURE(packed);
        const auto match = store.match_prefix(keys);
        REQUIRE(match.matched_blocks == 1);
        const std::array seq{store.create_sequence(), store.create_sequence()};
        std::array<model::SequenceStepWork, 2> rows{};
        for (int i = 0; i < 2; ++i) {
            REQUIRE(store.attach_prefix(seq[i], match, &patch));
            rows[i].token_offset = 64;
            rows[i].input_tokens = {64 + i};
            prepare(seq[i], rows[i], 2);
        }
        apply();
        for (auto id : seq) {
            CHECK(page(id, kv) == before_kv);
            CHECK(page(id, index) == before_index);
        }
        if (packed) {
            run(rows);
        } else {
            run({&rows[0], 1});
            const auto first_kv = page(seq[0], kv), first_index = page(seq[0], index);
            run({&rows[1], 1});
            CHECK(page(seq[0], kv) == first_kv);
            CHECK(page(seq[0], index) == first_index);
        }
        for (int i = 0; i < 2; ++i) {
            const auto data = page(seq[i], kv), pooled = page(seq[i], index);
            const auto check_key = [&](const std::uint16_t* key, int width, int position) {
                // Each key starts with identical components. RMS normalization preserves
                // the sign, then partial RoPE rotates the first 32 pairs.
                for (int d = 0; d < width; ++d) {
                    const double angle =
                        position * std::pow(cfg.text.qsa.rope_theta, -(d % 32) / 32.);
                    const double rotated =
                        d < 64 ? std::cos(angle) + (d < 32 ? -1 : 1) * std::sin(angle) : 1.;
                    const float actual =
                        std::bit_cast<float>(static_cast<std::uint32_t>(key[d]) << 16);
                    CHECK(actual == doctest::Approx(i ? -rotated : rotated).epsilon(0.01));
                }
            };
            for (const auto& plane : schema.paged_tracks[kv].planes) {
                for (unsigned head = 0; head < layout.local_qsa_kv_heads; ++head) {
                    const auto base = plane.offset_bytes / 2 + head * 64 * H;
                    const auto last = base + 63 * H;
                    CHECK(std::equal(data.begin() + base, data.begin() + last,
                                     before_kv.begin() + base));
                    if (plane.spec.name == "v_data") {
                        // The unquantized format stores BF16 keys and FP16 values.
                        REQUIRE(plane.spec.dtype == DType::FP16);
                        for (int d = 0; d < H; ++d) {
                            const auto value =
                                static_cast<float>(std::bit_cast<_Float16>(data.at(last + d)));
                            CHECK(value == doctest::Approx(i ? -0.25F : 0.5F).epsilon(0.01));
                        }
                    } else {
                        check_key(data.data() + last, H, 63);
                    }
                }
            }
            CHECK(std::equal(pooled.begin(), pooled.begin() + 15 * 128, before_index.begin()));
            check_key(pooled.data() + 15 * 128, 128, 60);
            store.commit_step(seq[i]);
            store.release_sequence(seq[i]);
        }
        CHECK(page(seed, kv) == before_kv);
        CHECK(page(seed, index) == before_index);
    }
    store.release_sequence(seed);
}

TEST_CASE("Qwen4 MTP pairs carry exact index tails through ragged chunks, drafts and verify "
          "checkpoints") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    CHECK(mtp_history_frontier(-1) == 0);
    CHECK(mtp_history_frontier(0) == 0);
    CHECK(mtp_history_frontier(1) == 0);
    CHECK(mtp_history_frontier(4097) == 4096);
    DeviceContext dev(0);
    const auto exec = dev.compute_view();
    constexpr int H = 256, D = 4 * H, begin = 64;
    const auto topo = model::build_topology({});
    for (const auto& [is_moe, packing] : std::array{std::pair{false, QsaProjPacking::Fused6Way},
                                                    std::pair{false, QsaProjPacking::Split2And4},
                                                    std::pair{true, QsaProjPacking::Fused6Way},
                                                    std::pair{true, QsaProjPacking::Split2And4},
                                                    std::pair{false, QsaProjPacking::Individual},
                                                    std::pair{true, QsaProjPacking::Individual}}) {
        CAPTURE(is_moe);
        CAPTURE(packing);
        const TempArtifact file{std::filesystem::temp_directory_path() /
                                ("q4_mtp_" + std::to_string(::getpid()) + ".ninfer")};
        const bool fused = packing == QsaProjPacking::Fused6Way;
        populate_minimal_qwen4_artifact(file.path, is_moe, fused);
        artifact::Reader reader(file.path);
        auto cfg           = parse_config(reader);
        const bool offload = is_moe && packing == QsaProjPacking::Individual;
        auto weights =
            load_weights(reader, cfg, topo, 0, 0, exec, {.offload_moe_experts = offload});
        dev.synchronize(StreamDomain::Compute);
        cfg.mtp           = {true, is_moe};
        const auto layout = build_context_layout(cfg, topo, 0, {.enable_mtp = true});
        const auto plan   = plan_fixed_aux_pool({layout.compiled, 2, 1, 1, {}, {}});
        DeviceBuffer aux_mem(0, plan.device_bytes), arena(0, 8 << 20);
        FixedAuxPool aux(plan, aux_mem.span());
        const auto ctx = bind_qwen4_context(layout, arena.span(), aux);
        zero_device_bytes_kernel_async(arena.span(), exec);
        for (std::uint32_t i = 0; i < 4; ++i) {
            const int offset = i * (512 << 10) / 256;
            q4_upload(aux.device_page_table_span(i), std::vector<int>{offset, offset + 1024}, exec);
        }

        // Use the loaded layer's real HC, QSA and Dense/MoE geometry. With zero gates
        // and identity FCs, [2s,0,0,0] repeated over H has global RMS 1. A constant
        // embedding t in {-1,+1} gives sign streams [s,t,t,t] after HC normalization.
        // Thus every raw index feature is exactly (s+3t)/8 at the BF16 boundary.
        Q4Matrices matrices{{}, exec};
        auto& m                 = weights.mtp;
        const auto& layer       = weights.layers.at(1);
        m.loaded                = true;
        m.pre_fc_embedding_norm = layer.qsa.key_norm;
        m.pre_fc_hidden_norm    = layer.attention_hc.norm;
        m.fc_embedding.weight =
            matrices.make(H, H, [](int r, int c) { return r == c ? 1.F : 0.F; });
        m.fc_hidden    = m.fc_embedding;
        m.attention_hc = layer.attention_hc;
        m.ffn_hc       = layer.ffn_hc;
        m.dense        = layer.dense;
        m.moe          = layer.moe;
        m.final_hc     = weights.final_hc;
        auto& q        = m.qsa;
        q              = layer.qsa;
        REQUIRE(q.packing == (fused ? QsaProjPacking::Fused6Way : QsaProjPacking::Split2And4));
        const int kv = cfg.text.qsa.kv_width(), iq = cfg.text.qsa.index_query_width();
        const auto zero = [](int, int) { return 0.F; };
        if (packing == QsaProjPacking::Individual) {
            q.packing        = packing;
            q.q_proj.weight  = matrices.make(cfg.text.qsa.query_width(), H, zero);
            q.g_proj         = q.q_proj;
            q.k_proj.weight  = matrices.make(kv, H, zero);
            q.v_proj         = q.k_proj;
            q.iq_proj.weight = matrices.make(iq, H, zero);
            q.ik_proj.weight =
                matrices.make(128, H, [](int r, int c) { return r == c ? 1.F : 0.F; });
        } else {
            auto& full   = fused ? q.proj0 : q.proj1;
            const int ik = 2 * kv + (fused ? 0 : iq);
            full.weight  = matrices.make(
                full.weight.n, H, [&](int r, int c) { return r == ik + c && c < 128 ? 1.F : 0.F; });
            q.history_kv_proj.weight = full.weight;
            auto& history            = q.history_kv_proj.weight;
            history.n = history.shape[0] = history.padded_shape[0] = ik + 128;
            if (history.prepared.storage_tag != 0U && history.prepared.slice_rows > 0U) {
                const auto p = history.prepared.slice_rows;
                history.prepared.padded_rows =
                    static_cast<std::uint32_t>((static_cast<std::uint64_t>(history.n) + p - 1U) / p * p);
            }
        }
        weights.vocab_shard_begin = begin;
        weights.vocab_shard_rows  = 256;
        weights.draft_token_embedding =
            matrices.make(256, H, [](int r, int) { return r % 2 ? -1.F : 1.F; },
                          WeightUsage::LookupTable);
        const auto head = [&](int winner) {
            return matrices.make(256, H, [&](int r, int) {
                return r == winner ? 1.F : (r == winner + 1 ? -1.F : 0.F);
            });
        };
        weights.output_head.weight = head(3);
        m.output_head              = weights.output_head;
        m.proposal.loaded          = !offload;
        m.proposal.head.weight     = head(5);
        std::unique_ptr<ExpertCache> cache;
        std::vector<ExpertBankSource> banks;
        if (offload) {
            const auto add_bank = [&](int layer_id) {
                const auto& host = weights.layers.at(layer_id).moe.host_experts.value();
                const auto path  = "text/layers/" + std::to_string(layer_id) + "/moe/experts/";
                banks.push_back({host.gate_up, host.down,
                                 weights.host_expert_loader.host_transfer_view(path + "gate_up"),
                                 weights.host_expert_loader.host_transfer_view(path + "down")});
            };
            add_bank(0);
            add_bank(1);
            add_bank(1);
            auto req = describe_expert_cache(banks, {.capacity_bytes = 1 << 20});
            cache    = std::make_unique<ExpertCache>(banks, req, dev, dev.transfer_view());
        }
        Qwen4MtpExecutor mtp(cfg, layout, weights, topo, 0,
                             {.expert_cache = cache.get(), .device_context = &dev}, 2);
        const auto bytes                 = mtp.workspace_bytes(8, 2);
        cfg.text.max_position_embeddings = 1U << 20;
        CHECK(mtp.workspace_bytes(8, 2) == bytes);
        DeviceBuffer scratch(0, bytes), hidden(0, D * 8 * 2), drafts_mem(0, 6 * sizeof(int));
        WorkspaceArena ws(scratch.span());
        Qwen4StepMeta meta(cfg, weights, 8, 2, 4, 0);
        const auto make_hidden = [&](std::initializer_list<int> signs) {
            std::vector<std::uint16_t> data(signs.size() * D);
            int col = 0;
            for (auto sign : signs) {
                std::fill_n(data.begin() + D * col, H, q4_bf16(2.F * sign));
                ++col;
            }
            const auto mem = hidden.span().subspan(0, data.size() * 2);
            q4_upload(mem, data, exec);
            return Tensor(mem, DType::BF16, {D, col});
        };
        const auto check_state = [&](int slot, std::array<float, 3> raw, std::array<int, 3> rope,
                                     int sign) {
            CAPTURE(slot);
            const auto field = [&](const ops::StateFieldSlice& f) {
                return arena.span().subspan((slot << 20) + f.offset_bytes, f.per_layer_bytes);
            };
            const auto words = q4_download<std::uint16_t>(field(ctx.mtp_qsa_raw_keys), exec);
            REQUIRE(words.size() == 384);
            for (int i = 0; i < 3; ++i) {
                CAPTURE(i);
                CHECK(std::all_of(words.begin() + 128 * i, words.begin() + 128 * (i + 1),
                                  [&](auto word) { return word == q4_bf16(raw[i]); }));
            }
            CHECK(q4_download<int>(field(ctx.mtp_qsa_first_rope), exec) ==
                  std::vector<int>(rope.begin(), rope.end()));
            std::vector<std::uint16_t> expected(D);
            std::fill_n(expected.begin(), H, q4_bf16(2.F * sign));
            CHECK(q4_download<std::uint16_t>(field(ctx.mtp_conditioning), exec) == expected);
        };

        std::array<model::SequenceStepWork, 2> rows{};
        rows[0].input_tokens = {64, 65, 66};
        rows[1].input_tokens = {65};
        for (int i = 0; i < 2; ++i) {
            rows[i].table_row        = i;
            rows[i].zero_init_state  = true;
            rows[i].dst_state_offset = (2 + i) << 20;
            rows[i].mrope            = {7, 8, 9, true, 0};
        }
        const std::array prompt_caps{
            model::SpecCaptureTarget{.work_index = 0, .cap_cols = 2, .dst_state_offset = 4 << 20}};
        auto prompt = meta.stage_ragged(rows, exec, {.captures = prompt_caps});
        CHECK(q4_download<int>(prompt.cu_seqlens.const_memory_span(), exec) ==
              std::vector<int>{0, 3, 4});
        CHECK(q4_download<int>(prompt.pair_cu_seqlens.const_memory_span(), exec) ==
              std::vector<int>{0, 2, 2});
        mtp.materialize_history_ragged(prompt, ctx, {.conditioning = make_hidden({1, -1, 1, -1})},
                                       ws, exec);
        dev.synchronize(StreamDomain::Compute);
        check_state(2, {-0.25F, 0.25F, 0}, {7, 8, 9}, 1);
        check_state(3, {0, 0, 0}, {0, 0, 0}, -1);
        check_state(4, {-0.25F, 0, 0}, {7, 8, 9}, -1);

        for (int i = 0; i < 2; ++i) {
            rows[i].kind             = model::SequenceWorkKind::SpecVerify;
            rows[i].zero_init_state  = false;
            rows[i].src_state_offset = rows[i].dst_state_offset;
            rows[i].token_offset     = rows[i].input_tokens.size();
            rows[i].input_tokens     = {64 + i};
            rows[i].draft_budget     = i == 0 ? 3 : 1;
        }
        const std::array caps{
            model::SpecCaptureTarget{.work_index       = 0,
                                     .cap_cols         = 1,
                                     .src_state_offset = rows[0].src_state_offset,
                                     .dst_state_offset = 5 << 20},
            model::SpecCaptureTarget{.work_index       = 0,
                                     .cap_cols         = 2,
                                     .src_state_offset = rows[0].src_state_offset,
                                     .dst_state_offset = 6 << 20},
            model::SpecCaptureTarget{.work_index       = 1,
                                     .cap_cols         = 2,
                                     .src_state_offset = rows[1].src_state_offset,
                                     .dst_state_offset = 7 << 20}};
        auto verify = meta.stage_batched(rows, 4, exec, {.captures = caps});
        Tensor drafts(drafts_mem.span(), DType::I32, {3, 2});
        for (auto mode : {model::ProposalHeadMode::Dedicated, model::ProposalHeadMode::Main}) {
            CAPTURE(mode);
            if (offload && mode == model::ProposalHeadMode::Dedicated) {
                CHECK_THROWS_AS(
                    mtp.propose_chain(verify, ctx, verify.anchors, mode, drafts, ws, exec),
                    std::invalid_argument);
                continue;
            }
            mtp.propose_chain(verify, ctx, verify.anchors, mode, drafts, ws, exec);
            dev.synchronize(StreamDomain::Compute);
            const auto ids   = q4_download<int>(drafts.const_memory_span(), exec);
            const int winner = begin + (mode == model::ProposalHeadMode::Main ? 3 : 5);
            CHECK(ids[0] == winner);
            CHECK(ids[1] == winner + 1);
            CHECK(ids[2] == winner);
            CHECK(ids[3] == winner + 1);
            check_state(2, {-0.25F, 0.25F, 0}, {7, 8, 9}, 1);
        }
        ops::prepare_verify_ids(verify.anchors, drafts, verify.extents, verify.token_ids, exec);
        DeviceBuffer counts(0, 8), selectors(0, 8);
        q4_upload(counts.span(), std::vector<int>{3, 1}, exec);
        q4_upload(selectors.span(), std::vector<int>{2, 0}, exec);
        mtp.materialize_history_batched(
            verify, ctx,
            {.conditioning     = make_hidden({1, -1, 1, -1, 1, 1, 1, 1}),
             .accepted_columns = Tensor(counts.span(), DType::I32, {2}),
             .commit_columns   = Tensor(selectors.span(), DType::I32, {2})},
            ws, exec);
        dev.synchronize(StreamDomain::Compute);
        check_state(2, {0.25F, 0, 0}, {11, 12, 13}, 1);
        check_state(3, {-0.5F, 0, 0}, {7, 8, 9}, 1);
        check_state(5, {-0.25F, 0.25F, 0.5F}, {7, 8, 9}, 1);
        check_state(6, {0, 0, 0}, {0, 0, 0}, -1);
        // A singleton prompt has no causal pairs, yet must replace stale state in a reused slot.
        rows[0]                  = {};
        rows[0].table_row        = 0;
        rows[0].input_tokens     = {65};
        rows[0].dst_state_offset = 2 << 20;
        auto singleton           = meta.stage_ragged({rows.data(), 1}, exec);
        mtp.materialize_history_ragged(singleton, ctx, {.conditioning = make_hidden({-1})}, ws,
                                       exec);
        dev.synchronize(StreamDomain::Compute);
        check_state(2, {0, 0, 0}, {0, 0, 0}, -1);
        if (!is_moe && fused) check_mtp_forks(cfg, weights, matrices, topo, dev);
        CHECK(ws.used_bytes() == 0);
    }
}
} // namespace

#include "ninfer/model/registry.h"
#include "qwen4/program/register.h"

namespace {

void populate_full_qwen4_instance_artifact(
    const std::filesystem::path& path, bool is_moe, bool fused6_qsa, bool include_mtp,
    bool include_dflash2, const std::function<void(Qwen4SynthBuilder&)>& customize = {},
    bool dedicated = false, bool include_vision = false, unsigned experts_per_token = 2) {
    populate_text_execution(path, is_moe, fused6_qsa);
    Qwen4SynthBuilder b;
    std::string text_cfg;
    {
        artifact::Reader reader(path);
        const auto& dir = reader.directory();
        text_cfg        = dir.component("text").config.dump();
        for (const auto& obj : dir.objects) {
            if (auto* t = std::get_if<artifact::TensorObject>(&obj)) {
                const auto elem_sz = t->format == "bf16" ? 2U : 4U;
                REQUIRE(b.add_tensor_obj(t->shape, t->format, elem_sz) == t->id);
                reader.read_into(t->offset,
                                 std::span<std::byte>(b.payload.data() + b.objs.back().offset,
                                                      static_cast<std::size_t>(b.objs.back().bytes)));
            }
        }
        for (const auto& [name, binding] : dir.bindings) {
            Qwen4SynthBuilder::Bind bind{name, {}, {}};
            if (binding.whole_object) {
                bind.single_obj = dir.tensor(binding.parts.front().object).id;
            } else {
                for (const auto& p : binding.parts)
                    bind.parts.push_back({dir.tensor(p.object).id, p.begin, p.end});
            }
            b.bindings.push_back(std::move(bind));
        }
    }

    constexpr std::uint64_t H   = 256;
    constexpr std::uint64_t W4H = 4 * H;
    constexpr std::uint64_t R   = 64;
    constexpr std::uint64_t Hq  = 4;
    constexpr std::uint64_t Hk  = 2;
    constexpr std::uint64_t D   = 256;
    constexpr std::uint64_t IQ  = 512;
    constexpr std::uint64_t IK  = 128;
    constexpr std::uint64_t E   = 8;
    constexpr std::uint64_t Ir  = 128;
    constexpr std::uint64_t Is  = 128;
    constexpr std::uint64_t Id  = 512;
    constexpr std::uint64_t V   = 512;

    const std::size_t orig_objs = b.objs.size();

    auto add_hc = [&](const std::string& hp) {
        b.bind_bf16(hp + "norm", {W4H});
        b.bind_bf16(hp + "down", {R, W4H});
        b.bind_bf16(hp + "inject", {4, W4H});
        b.bind_bf16(hp + "up", {W4H, R});
    };

    if (include_mtp) {
        b.alias("mtp/output_head", "text/output_head");
        b.bind_bf16("mtp/pre_fc_embedding_norm", {H});
        b.bind_bf16("mtp/pre_fc_hidden_norm", {W4H});
        b.bind_bf16("mtp/fc_embedding", {H, H});
        b.bind_bf16("mtp/fc_hidden", {H, H});
        const std::string mp = "mtp/layers/0/";
        add_hc(mp + "attention_hc/");
        const std::uint64_t HqD = Hq * D;
        const std::uint64_t HkD = Hk * D;
        const auto oid          = b.add_tensor_obj({2 * HkD + IK + 2 * HqD + IQ, H}, "bf16", 2U);
        std::uint64_t cur       = 0;
        auto next               = [&](const std::string& k, std::uint64_t rows) {
            b.bindings.push_back({mp + "attention/" + k, "", {{oid, cur, cur + rows * H}}});
            cur += rows * H;
        };
        next("key", HkD);
        next("value", HkD);
        next("index_key", IK);
        next("query", HqD);
        next("output_gate", HqD);
        next("index_query", IQ);
        b.bind_bf16(mp + "attention/query_norm", {D});
        b.bind_bf16(mp + "attention/key_norm", {D});
        b.bind_bf16(mp + "attention/index_query_norm", {128});
        b.bind_bf16(mp + "attention/index_key_norm", {128});
        b.bind_bf16(mp + "attention/output", {H, HqD});
        add_hc(mp + (is_moe ? "moe_hc/" : "ffn_hc/"));
        if (!is_moe) {
            b.bind_bf16(mp + "ffn/gate", {Id, H});
            b.bind_bf16(mp + "ffn/up", {Id, H});
            b.bind_bf16(mp + "ffn/down", {H, Id});
        } else {
            b.bind_bf16(mp + "moe/router", {E, H});
            b.bind_bf16(mp + "moe/shared_score", {1, H});
            b.bind_bf16(mp + "moe/shared/gate", {Is, H});
            b.bind_bf16(mp + "moe/shared/up", {Is, H});
            b.bind_bf16(mp + "moe/shared/down", {H, Is});
            const auto gu_oid = b.add_tensor_obj({E, 2 * Ir, H}, "bf16", 2U);
            std::vector<Qwen4SynthBuilder::PartRef> g_parts, u_parts;
            for (std::uint64_t e = 0; e < E; ++e) {
                const auto base = e * 2 * Ir * H;
                g_parts.push_back({gu_oid, base, base + Ir * H});
                u_parts.push_back({gu_oid, base + Ir * H, base + 2 * Ir * H});
            }
            b.bindings.push_back({mp + "moe/experts/gate", "", std::move(g_parts)});
            b.bindings.push_back({mp + "moe/experts/up", "", std::move(u_parts)});
            b.bind_bf16(mp + "moe/experts/down", {E, H, Ir});
        }
        b.bind_bf16("mtp/final_hc/norm", {W4H});
        b.bind_bf16("mtp/final_hc/down", {R, W4H});
        b.bind_bf16("mtp/final_hc/up", {W4H, R});
    }

    if (include_dflash2) {
        const std::string dp = "dflash2/";
        b.alias(dp + "output_head", "text/output_head");
        b.bind_bf16(dp + "feature_projection", {H, 2 * H}); // 2 target layers: [0, 2] -> captures at [1, 3]
        b.bind_bf16(dp + "context_norm", {H});
        b.bind_bf16(dp + "final_norm", {H});
        const std::string lp     = dp + "layers/0/";
        const std::uint64_t dfHq = 4 * 64;
        const std::uint64_t dfHk = 2 * 64;
        b.bind_bf16(lp + "input_norm", {H});
        b.bind_bf16(lp + "post_attention_norm", {H});
        const auto qkv_oid = b.add_tensor_obj({dfHq + 2 * dfHk, H}, "bf16", 2U);
        b.bindings.push_back({lp + "attention/query", "", {{qkv_oid, 0, dfHq * H}}});
        b.bindings.push_back(
            {lp + "attention/key", "", {{qkv_oid, dfHq * H, (dfHq + dfHk) * H}}});
        b.bindings.push_back(
            {lp + "attention/value", "", {{qkv_oid, (dfHq + dfHk) * H, (dfHq + 2 * dfHk) * H}}});
        b.alias(lp + "attention/context_key", lp + "attention/key");
        b.alias(lp + "attention/context_value", lp + "attention/value");
        b.bind_bf16(lp + "attention/query_norm", {64});
        b.bind_bf16(lp + "attention/key_norm", {64});
        b.bind_bf16(lp + "attention/output", {H, dfHq});
        const auto mlp_oid = b.add_tensor_obj({2 * 256, H}, "bf16", 2U);
        b.bindings.push_back({lp + "mlp/gate", "", {{mlp_oid, 0, 256 * H}}});
        b.bindings.push_back({lp + "mlp/up", "", {{mlp_oid, 256 * H, 2 * 256 * H}}});
        b.bind_bf16(lp + "mlp/down", {H, 256});
        b.bind_bf16(lp + "attention_conv/base_kernel", {2, 2, H});
        b.bind_bf16(lp + "attention_conv/kernel_projection", {4 * (H / 16), H});
        b.bind_bf16(lp + "mlp_conv/base_kernel", {2, 2, H});
        b.bind_bf16(lp + "mlp_conv/kernel_projection", {4 * (H / 16), H});
        b.bind_bf16(dp + "candidate_selector/hidden_projection", {256, H});
        b.bind_bf16(dp + "candidate_selector/predecessor_codebook", {V, 256});
        b.bind_bf16(dp + "candidate_selector/successor_codebook", {V, 256});
    }

    // Fill newly added MTP/DFlash2 objects deterministically.
    std::uint32_t seed = 97;
    for (std::size_t oi = orig_objs; oi < b.objs.size(); ++oi) {
        const auto& obj = b.objs[oi];
        if (obj.format != "bf16") { continue; }
        for (std::size_t off = obj.offset; off < obj.offset + obj.bytes; off += 2U) {
            seed            = seed * 1664525U + 1013904223U;
            const float val = (obj.shape.size() == 1U) ? 0.0F : float(int(seed >> 24) - 128) / 4096.F;
            const auto word = std::uint16_t(std::bit_cast<std::uint32_t>(val) >> 16);
            std::memcpy(b.payload.data() + off, &word, sizeof(word));
        }
    }

    b.add_resource("ple_hash_controls", make_ple_controls(256));
    const std::string tok_str = q4_byte_tokenizer(include_vision);
    b.add_resource("tokenizer.json",
                   std::vector<std::byte>(reinterpret_cast<const std::byte*>(tok_str.data()),
                                          reinterpret_cast<const std::byte*>(tok_str.data()) +
                                              tok_str.size()));
    const std::string tcfg = is_moe && !fused6_qsa
                                 ? R"({"tokenizer_class":"Qwen2Tokenizer"})"
                                 : R"({"tokenizer_class":"Qwen4Tokenizer"})";
    b.add_resource("tokenizer_config.json",
                   std::vector<std::byte>(reinterpret_cast<const std::byte*>(tcfg.data()),
                                          reinterpret_cast<const std::byte*>(tcfg.data()) +
                                              tcfg.size()));

    // Write manifest including optional mtp & draft components via Qwen4SynthBuilder::write_to.
    std::string extra_components;
    if (include_mtp) {
        extra_components += R"("mtp":{"config":{"num_hidden_layers":1},"resources":{}})";
    }
    if (include_dflash2) {
        if (!extra_components.empty()) extra_components += ",";
        extra_components +=
            R"("dflash2":{"target":"text","config":{"num_hidden_layers":1,"intermediate_size":256,)"
            R"("architectures":["DFlash2DraftModel"],"model_type":"qwen3","max_position_embeddings":4096,)"
            R"("num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,)"
            R"("rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":10000000},)"
            R"("is_causal":true,"layer_types":["sliding_attention"],"sliding_window":64,)"
            R"("dflash_config":{"target_layer_ids":[0,2],"mask_token_id":0,)"
            R"("conv_kernel_size":2,"conv_group_size":16,"selector_rank":256,"selector_top_k":16}},)"
            R"("resources":{}})";
    }
    if (include_vision) {
        // A constant, nonzero merger output makes every image column observable.
        b.bind_bf16("vision/patch_embedding", {64, 1536});
        b.bind_bf16("vision/patch_embedding_bias", {64});
        b.bind_bf16("vision/position_embedding", {16, 64});
        const std::string layer = "vision/layers/0/";
        for (auto field : {"norm1_weight", "norm1_bias", "norm2_weight", "norm2_bias"})
            b.bind_bf16(layer + field, {64});
        auto packed       = b.add_tensor_obj({192, 64}, "bf16", 2);
        auto bias         = b.add_tensor_obj({192}, "bf16", 2);
        std::uint64_t off = 0;
        for (auto projection : {"query", "key", "value"}) {
            auto prefix = layer + "attention/" + projection;
            b.bindings.push_back({prefix, "", {{packed, off * 64, (off + 64) * 64}}});
            b.bindings.push_back({prefix + "_bias", "", {{bias, off, off + 64}}});
            off += 64;
        }
        b.bind_bf16(layer + "attention/output", {64, 64});
        b.bind_bf16(layer + "attention/output_bias", {64});
        b.bind_bf16(layer + "mlp/fc1", {128, 64});
        b.bind_bf16(layer + "mlp/fc1_bias", {128});
        b.bind_bf16(layer + "mlp/fc2", {64, 128});
        b.bind_bf16(layer + "mlp/fc2_bias", {64});
        b.bind_bf16("vision/merger/norm_weight", {64});
        b.bind_bf16("vision/merger/norm_bias", {64});
        b.bind_bf16("vision/merger/fc1", {256, 256});
        b.bind_bf16("vision/merger/fc1_bias", {256});
        b.bind_bf16("vision/merger/fc2", {256, 256});
        b.bind_bf16("vision/merger/fc2_bias", {256});
        for (int i = 0; i < 256; ++i) {
            const auto value = q4_bf16(i % 2 ? 1.F : -1.F);
            std::memcpy(b.payload.data() + b.objs.back().offset + 2 * i, &value, 2);
        }
        if (!extra_components.empty()) extra_components += ",";
        extra_components +=
            R"("vision":{"config":{"depth":1,"hidden_size":64,"intermediate_size":128,
            "num_heads":1,"patch_size":16,"temporal_patch_size":2,"spatial_merge_size":2,
            "num_position_embeddings":16},"resources":{}})";
    }
    b.add_model_uses();
    if (dedicated) {
        if (include_mtp) b.uses.push_back({"proposal/head", "mtp/final_hidden"});
        if (include_dflash2) b.uses.push_back({"proposal/head", "dflash2/final_hidden"});
    }
    if (is_moe && experts_per_token != 2) {
        const std::string key = R"("num_experts_per_tok":)";
        const auto pos = text_cfg.find(key);
        REQUIRE(pos != std::string::npos);
        text_cfg.replace(pos + key.size(), 1, std::to_string(experts_per_token));
    }
    if (customize) customize(b);
    b.write_to(path, text_cfg, extra_components, dedicated);
}

TEST_CASE("Qwen4 EP2 EPLB migrates experts during graph replay") {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("qwen4_eplb_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(
        file.path, true, true, true, false, [](Qwen4SynthBuilder& b) {
            for (const auto& bind : b.bindings) {
                if (!bind.name.ends_with("moe/router")) continue;
                const auto obj = std::ranges::find(b.objs, bind.single_obj, &Qwen4SynthBuilder::Obj::id);
                REQUIRE(obj != b.objs.end());
                std::memset(b.payload.data() + obj->offset, 0, obj->bytes);
            }
        }, false, false, 3);
    test::check_live_eplb(file.path, 256, 128);
}

TEST_CASE("Qwen4 draft configuration requires causal sliding layers and explicit RoPE geometry") {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_draft_config_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, false, true);
    std::string text_cfg, draft;
    {
        const artifact::Reader reader(file.path);
        text_cfg = reader.directory().component("text").config.dump();
        draft    = reader.directory().component("dflash2").config.dump();
    }
    Qwen4SynthBuilder builder;
    builder.bind_bf16("text/token_embedding", {1, 1});
    const auto parse = [&](const std::string& config) {
        builder.write_to(file.path, text_cfg,
                         R"("dflash2":{"target":"text","config":)" + config + "}");
        return parse_config(artifact::Reader(file.path));
    };
    REQUIRE(parse(draft).dflash.is_causal);
    for (const auto& [from, to] : std::array{
             std::pair{"DFlash2DraftModel", "UnknownDraft"}, std::pair{"rope_theta", "other"},
             std::pair{"rms_norm_eps", "other"}, std::pair{"max_position_embeddings", "other"},
             std::pair{"true", "false"}, std::pair{"sliding_attention", "full_attention"},
             std::pair{R"("conv_group_size":16)", R"("conv_group_size":15)"}}) {
        CAPTURE(from);
        auto invalid = draft;
        invalid.replace(invalid.find(from), std::strlen(from), to);
        CHECK_THROWS_AS((void)parse(invalid), artifact::ArtifactError);
    }
}

TEST_CASE("DFlash2 materializes only the committed tail of each cyclic window") {
    using namespace ninfer::models::common::dflash;
    constexpr int D = 128, capacity = 64, width = 160;
    constexpr std::size_t plane = capacity * D * 2, image = 2 * plane;
    DeviceContext dev;
    const auto exec = dev.compute_view();
    Q4Matrices matrices{{}, exec};
    const auto identity = matrices.make(D, D, [](int r, int c) { return r == c ? 1.F : 0.F; });
    DeviceBuffer gain(0, 2 * D);
    q4_upload(gain.span(), std::vector<std::uint16_t>(D, q4_bf16(1)), exec);
    DFlashConfig cfg{};
    cfg.present = cfg.is_v2 = cfg.is_causal = true;
    cfg.num_hidden_layers = cfg.num_key_value_heads = cfg.num_attention_heads = 1;
    cfg.intermediate_size = cfg.head_dim = D;
    cfg.sliding_window                   = capacity;
    cfg.layer_types                      = {DraftLayerKind::SlidingAttention};
    cfg.conv_group_size                  = 16;
    DFlashWeights weights{};
    weights.loaded = weights.is_v2    = true;
    weights.feature_projection.weight = identity;
    weights.context_norm              = Tensor(gain.span(), DType::BF16, {D});
    auto& layer                       = weights.layers.emplace_back();
    layer.context_k = layer.context_v = identity;
    layer.key_norm                    = weights.context_norm;
    const DFlashGeometry geometry{.hidden_size    = D,
                                  .vocab_size     = D,
                                  .swa_capacity   = capacity,
                                  .swa_padded_cap = capacity,
                                  .swa_k_field    = {0, plane, plane, DType::BF16, 1},
                                  .swa_v_field    = {plane, plane, plane, DType::FP16, 1},
                                  .has_swa_fields = true};
    const ProposalHeadView proposal{};
    const ProjWeight head{identity};
    DFlashBindings bindings{cfg, weights, proposal, identity, head, geometry};
    bindings.proposal_mode = model::ProposalHeadMode::Dedicated;
    CHECK_THROWS_AS((void)DFlashExecutor(bindings), std::invalid_argument);
    bindings.proposal_mode = model::ProposalHeadMode::Main;
    const DFlashExecutor executor(bindings);
    const auto sign = [](int column, int d) { return (column >> (d % 10)) & 1 ? -1.F : 1.F; };

    struct Case {
        bool prefix;
        std::vector<int> lengths;
        int base;
    };

    for (const auto& [prefix, lengths, base] :
         std::array{Case{false, {160}, 0}, Case{false, {9, 160, 65}, 13}, Case{true, {160}, 0},
                    Case{true, {139, 17, 0}, 27}}) {
        const int rows = static_cast<int>(lengths.size());
        CAPTURE(prefix);
        CAPTURE(rows);
        CAPTURE(base);
        std::vector<int> cu{0}, positions, table;
        std::vector<std::int64_t> dst;
        std::vector<std::uint16_t> features;
        for (int b = 0; b < rows; ++b) {
            dst.push_back(b * image);
            table.push_back(b);
            for (int i = 0; i < (prefix ? width : lengths[b]); ++i) {
                positions.push_back(base + b * 200 + i);
                for (int d = 0; d < D; ++d) features.push_back(q4_bf16(sign(b * width + i, d)));
            }
            cu.push_back(static_cast<int>(positions.size()));
        }
        const auto tokens = cu.back();
        DeviceBuffer ring(0, rows * image), metadata(0, 16384 + features.size() * 2);
        zero_device_bytes_kernel_async(ring.span(), exec);
        WorkspaceArena data(metadata.span());
        const auto tensor = [&](const auto& values, DType type) {
            auto t = data.alloc_tensor(type, {static_cast<int>(values.size())});
            q4_upload(t.memory_span(), values, exec);
            return t;
        };
        const ops::StateImageBatchView state{ring.span(), {}, tensor(dst, DType::I64), image, rows};
        const auto x   = tensor(features, DType::BF16).view({D, tokens});
        const auto pos = tensor(positions, DType::I32), tables = tensor(table, DType::I32);
        DeviceBuffer scratch(0, executor.workspace_bytes(tokens, rows, 1));
        WorkspaceArena ws(scratch.span());
        ExecutionGraph graph;
        if (prefix && rows > 1) {
            const auto counts = tensor(std::vector<int>(rows, 0), DType::I32);
            graph.capture(exec, [&] {
                executor.materialize_prefix(x, pos.view({width, rows}), counts, tables, 0, width,
                                            state, nullptr, ws, exec);
            });
            q4_upload(counts.memory_span(), lengths, exec);
            graph.launch(exec);
        } else if (prefix) {
            executor.materialize_prefix(x, pos.view({width, rows}), tensor(lengths, DType::I32),
                                        tables, width, width, state, nullptr, ws, exec);
        } else {
            const ops::RaggedBatchView batch{
                tensor(cu, DType::I32), tables, pos, rows, tokens, width};
            executor.materialize_ragged(x, batch, state, nullptr, ws, exec, cu);
        }
        const auto result = q4_download<std::uint16_t>(ring.span(), exec);
        // Identity projections and unit RMS give +/-1 after BF16 rounding.
        // Populate a reference in logical time, including the absolute RoPE phase.
        for (int b = 0; b < rows; ++b) {
            std::vector<std::uint16_t> v(capacity * D);
            std::vector<float> k(capacity * D);
            for (int i = std::max(0, lengths[b] - capacity); i < lengths[b]; ++i) {
                const int position = base + 200 * b + i;
                const int start    = (position % capacity) * D;
                for (int d = 0; d < D; ++d)
                    v[start + d] = sign(b * width + i, d) < 0 ? 0xbc00 : 0x3c00;
                for (int d = 0; d < D / 2; ++d) {
                    const float angle = position * std::pow(cfg.rope_theta, -2.F * d / D);
                    const float lo = sign(b * width + i, d), hi = sign(b * width + i, d + D / 2);
                    k[start + d]         = lo * std::cos(angle) - hi * std::sin(angle);
                    k[start + d + D / 2] = hi * std::cos(angle) + lo * std::sin(angle);
                }
            }
            auto* row = result.data() + b * image / 2;
            CHECK(std::equal(v.begin(), v.end(), row + plane / 2));
            CHECK(std::equal(k.begin(), k.end(), row, [](float ref, std::uint16_t word) {
                return std::abs(decode_bf16(word) - ref) < 0.009F;
            }));
        }
    }
}

std::vector<model::SequenceStepOutput> run_backend_step_blocking(
    model::ExecutionBackend& backend, const model::StepCommand& cmd,
    model::DecisionBatch* dec_to_send = nullptr);
model::ModelLoadOptions speculative_options(const TempArtifact& file);
model::StepCommand start_prompt(const model::ModelRuntimeDescriptor& desc, std::uint32_t rows);

TEST_CASE("Qwen4 rejects a tokenizer hole below the public vocabulary limit") {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_hole_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, true, false, [](auto& b) {
        const auto tok = q4_byte_tokenizer();
        const auto at  = tok.find(R"("id":261)");
        REQUIRE(at != std::string::npos);
        const auto obj =
            std::ranges::find(b.objs, "resource/text/tokenizer.json", &Qwen4SynthBuilder::Obj::id);
        REQUIRE(obj != b.objs.end());
        b.payload[obj->offset + at + 7] = std::byte{'2'}; // Move ID 261 to 262.
    });
    CHECK_THROWS_WITH_AS(Qwen4InstanceState{speculative_options(file)},
                         doctest::Contains("contiguous token domain"), std::invalid_argument);
}

TEST_CASE("Qwen4 binds exact projection inputs, scalar and logical expert calibrations") {
    if (!ops::common::target_capabilities().supports_moe_qtype(QType::NVFP4)) { return; }
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_uses_" + std::to_string(::getpid()) + ".ninfer")};
    DeviceContext dev;
    auto exec                = dev.compute_view();
    const auto topo          = model::build_topology({});
    const std::string bank   = "text/layers/0/moe/experts/";
    const std::string shared = "text/layers/0/moe/shared/";
    const std::vector<float> gu{8, 6, 4, 2, 7, 5, 3, 1}, dn{12, 9, 13, 11, 10, 16, 14, 15};
    const std::string mul = "activation_input_multiplier", div = "activation_input_divisor";
    using Builder  = Qwen4SynthBuilder;
    const auto use = [](Builder& b, const std::string& name) -> Builder::Use& {
        auto it = std::ranges::find(b.uses, name, &Builder::Use::parameter);
        if (it == b.uses.end()) throw std::logic_error("missing fixture use " + name);
        return *it;
    };
    const auto aux = [](Builder& b, const std::vector<float>& values) {
        auto id = b.add_tensor_obj(
            values.size() == 1 ? artifact::Shape{} : artifact::Shape{values.size()}, "fp32", 4);
        std::memcpy(b.payload.data() + b.objs.back().offset, values.data(), values.size() * 4);
        return id;
    };
    const auto calibrated = [&](Builder& b, QType routed_type = QType::NVFP4_MUL) {
        // Encode actual NVFP4_MUL or NVFP4 banks and NVFP4 shared matrices, including
        // matrix scales. Calibration is a separate activation-side resource.
        const auto encode = [&](const std::string& name, QType type) {
            auto& binding = b.binding(name);
            auto& obj     = *std::ranges::find(
                b.objs, binding.single_obj.empty() ? binding.parts.front().obj : binding.single_obj,
                &Builder::Obj::id);
            const auto layout   = obj.shape.size() == 3 ? QuantLayout::BatchedBlockScaleK16M128x4
                                                        : QuantLayout::BlockScaleK16M128x4;
            const auto geometry = weight_geometry(type, layout, obj.shape);
            REQUIRE(geometry.bytes <= obj.bytes);
            obj.layout = artifact::layout_name(layout);
            obj.format = artifact::format_name(type);
            obj.bytes  = geometry.bytes;
            auto* base = b.payload.data() + obj.offset;
            std::memset(base, 0, obj.bytes);
            const float one = 1;
            for (std::size_t i = 0; i < geometry.matrix_scale_count; ++i)
                std::memcpy(base + geometry.matrix_scale_offset + 4 * i, &one, 4);
        };
        encode(bank + "gate", routed_type); // gate and up share one object
        encode(bank + "down", routed_type);
        // Fused NVFP4 rows must share the same matrix scale source.
        const auto parent          = b.add_tensor_obj({256, 256}, "bf16", 2);
        b.binding(shared + "gate") = {shared + "gate", "", {{parent, 0, 128 * 256}}};
        b.binding(shared + "up")   = {shared + "up", "", {{parent, 128 * 256, 256 * 256}}};
        const auto sh_down         = b.add_tensor_obj({256, 128}, "bf16", 2);
        b.binding(shared + "down") = {shared + "down", sh_down, {}};
        encode(shared + "gate", QType::NVFP4);
        encode(shared + "down", QType::NVFP4);
        for (const auto* name : {"gate", "up", "down"}) {
            auto& routed  = use(b, bank + name);
            auto& dense   = use(b, shared + name);
            routed.policy = dense.policy = "AllowA4";
            const bool down              = std::string_view(name) == "down";
            const auto& role             = routed_type == QType::NVFP4_MUL ? mul : div;
            routed.auxiliaries           = {{role, aux(b, down ? dn : gu)}};
            dense.auxiliaries            = {{div, aux(b, {down ? 3.F : 2.F})}};
        }
        encode("text/output_head", QType::NVFP4);
        auto& mtp       = use(b, "mtp/output_head");
        mtp.policy      = "AllowA4";
        mtp.auxiliaries = {{div, aux(b, {4.F})}};
        auto& df        = use(b, "dflash2/output_head");
        df.policy       = "AllowA8";
        df.auxiliaries  = {{div, aux(b, {5.F})}};
        for (auto& u : b.uses) {
            if (u.parameter == "proposal/head" && u.input == "mtp/final_hidden")
                u.policy = "AllowA8";
        }
        // Encode layer-0 attention_hc down/up as FP8_E4M3FN_ROW_BF16 (AllowA8) while keeping
        // inject as BF16 (A16Only): bind_hc must preserve AllowA8 rather than downgrading to A16Only.
        const auto encode_fp8_row = [&](const std::string& name) {
            auto& binding = b.binding(name);
            auto& obj     = *std::ranges::find(
                b.objs, binding.single_obj.empty() ? binding.parts.front().obj : binding.single_obj,
                &Builder::Obj::id);
            const auto geometry =
                weight_geometry(QType::FP8_E4M3FN_ROW_BF16, QuantLayout::RowScale, obj.shape);
            REQUIRE(geometry.bytes <= obj.bytes);
            obj.layout = artifact::layout_name(QuantLayout::RowScale);
            obj.format = artifact::format_name(QType::FP8_E4M3FN_ROW_BF16);
            obj.bytes  = geometry.bytes;
            std::memset(b.payload.data() + obj.offset, 0, obj.bytes);
        };
        encode_fp8_row("text/layers/0/attention_hc/down");
        encode_fp8_row("text/layers/0/attention_hc/up");
        use(b, "text/layers/0/attention_hc/down").policy   = "AllowA8";
        use(b, "text/layers/0/attention_hc/up").policy     = "AllowA8";
        use(b, "text/layers/0/attention_hc/inject").policy = "A16Only";
    };
    const auto load = [&](bool dedicated, bool offload) {
        artifact::Reader reader(file.path);
        return load_weights(reader, parse_config(reader), topo, 0, 0, exec,
                            {.load_proposal = dedicated, .offload_moe_experts = offload});
    };
    populate_full_qwen4_instance_artifact(file.path, true, true, true, true, calibrated, true);
    for (bool offload : {false, true}) {
        CAPTURE(offload);
        const auto w    = load(false, offload);
        CHECK(w.layers[0].attention_hc.policy == ops::ActivationPolicy::AllowA8);
        CHECK(w.layers[0].attention_hc.mix.inject.qtype == QType::BF16);
        const auto& m   = w.layers[0].moe;
        const auto& cal = m.calibration;
        CHECK(m.host_experts.has_value() == offload);
        CHECK(m.shared_gate_up.weight.input_scale == 2.F);
        CHECK(m.shared_down.weight.input_scale == 3.F);
        CHECK(m.gate_up_policy == ops::ActivationPolicy::AllowA4);
        REQUIRE(cal.gate_up_count == gu.size());
        REQUIRE(cal.down_count == dn.size());
        const auto read = [&](const float* ptr) {
            return q4_download<float>(
                {reinterpret_cast<const std::byte*>(ptr), gu.size() * 4, MemoryKind::Device, 0},
                exec);
        };
        const auto inv = [](const std::vector<float>& values) {
            std::vector<float> out(values.size());
            for (std::size_t i = 0; i < values.size(); ++i) { out[i] = 1.0F / values[i]; }
            return out;
        };
        const auto gu_div = inv(gu);
        const auto dn_div = inv(dn);
        CHECK(read(cal.gate_up_scales) == gu_div);
        CHECK(read(cal.down_scales) == dn_div);
        CHECK(cal.gate_up_scalar == 0.F);
        CHECK(w.output_head.policy == ops::ActivationPolicy::A16Only);
        CHECK(w.mtp.output_head.policy == ops::ActivationPolicy::AllowA4);
        CHECK(w.dflash_output_head.policy == ops::ActivationPolicy::AllowA8);
        REQUIRE(w.output_head.weight.payload != nullptr);
        CHECK(w.mtp.output_head.weight.payload == w.output_head.weight.payload);
        CHECK(w.dflash_output_head.weight.payload == w.output_head.weight.payload);
        CHECK(w.mtp.output_head.weight.input_scale == 4.F);
        CHECK(w.dflash_output_head.weight.input_scale == 5.F);
    }
    {
        const auto w = load(true, false);
        CHECK(w.mtp.proposal.head.policy == ops::ActivationPolicy::AllowA8);
        CHECK(w.dflash_proposal.head.policy == ops::ActivationPolicy::A16Only);
        CHECK(w.dflash_proposal.head.weight.payload == w.mtp.proposal.head.weight.payload);
    }
    populate_full_qwen4_instance_artifact(file.path, true, true, true, true, [&](Builder& b) {
        calibrated(b);
        for (const auto* role : {"gate", "up", "down"})
            use(b, bank + role).auxiliaries = {{mul, aux(b, {7.F})}};
        use(b, bank + "up").policy = "AllowA8";
    });
    {
        const auto w  = load(false, false);
        const auto& m = w.layers.front().moe;
        CHECK(m.gate_up_policy == ops::ActivationPolicy::AllowA8);
        CHECK(m.calibration.gate_up_scalar == 1.0F / 7.F);
        CHECK(m.calibration.down_scalar == 1.0F / 7.F);
        CHECK(m.calibration.gate_up_scales == nullptr);
        CHECK(m.calibration.gate_up_count == 0);
    }
    for (bool uniform : {false, true}) {
        CAPTURE(uniform);
        const auto divisors = uniform ? std::vector<float>(gu.size(), 4.F) : gu;
        populate_full_qwen4_instance_artifact(file.path, true, true, true, true, [&](Builder& b) {
            calibrated(b, QType::NVFP4);
            for (const auto* role : {"gate", "up"})
                use(b, bank + role).auxiliaries = {{div, aux(b, divisors)}};
            if (uniform)
                use(b, bank + "down").auxiliaries = {
                    {div, aux(b, std::vector<float>(dn.size(), 3.F))}};
        });
        const auto w    = load(false, false);
        const auto& cal = w.layers.front().moe.calibration;
        CHECK(cal.gate_up_scalar == (uniform ? 4.F : 0.F));
        if (uniform) {
            CHECK(cal.down_scalar == 3.F);
            CHECK(cal.down_scales == nullptr);
            CHECK(cal.down_count == 0);
            CHECK(cal.gate_up_count == 0);
            CHECK(cal.gate_up_scales == nullptr);
        } else {
            REQUIRE(cal.gate_up_count == divisors.size());
            REQUIRE(cal.gate_up_scales != nullptr);
            CHECK(q4_download<float>({reinterpret_cast<const std::byte*>(cal.gate_up_scales),
                                      divisors.size() * sizeof(float), MemoryKind::Device, 0},
                                     exec) == divisors);
        }
        // Exercise the integrated L2 -> L1 per-logical-expert NVFP4 execution path end to end.
        auto inst_opt        = speculative_options(file);
        inst_opt.speculative = model::SpeculativeKind::None;
        inst_opt.enable_graph = false;
        Qwen4InstanceState program(inst_opt);
        const auto pre_out = run_backend_step_blocking(
            *program.gpu_backend, start_prompt(program.runtime_desc, 1));
        REQUIRE(pre_out.size() == 1);
        REQUIRE(pre_out[0].generated_tokens.size() == 1);
        CHECK(pre_out[0].generated_tokens[0] >= 0);
        CHECK(static_cast<std::uint32_t>(pre_out[0].generated_tokens[0]) <
              program.runtime_desc.model_spec.vocab_size);
    }
    for (const auto& fault :
         {"missing input", "missing policy", "missing calibration", "zero", "negative", "nan",
          "infinite", "size", "duplicate", "unknown", "operation", "routed", "shared", "head alias",
          "mtp input", "draft input", "part"}) {
        CAPTURE(fault);
        const std::string_view bad = fault;
        populate_full_qwen4_instance_artifact(file.path, true, true, true, true, [&](Builder& b) {
            calibrated(b);
            auto& u = use(b, bank + "up");
            if (bad == "missing input") u.input = "wrong/input";
            if (bad == "missing policy") u.policy.clear();
            if (bad == "missing calibration") u.auxiliaries.clear();
            if (bad == "duplicate") u.auxiliaries.emplace_back(div, aux(b, gu));
            if (bad == "unknown") u.auxiliaries.front().first = "mystery";
            if (bad == "operation") u.auxiliaries.front().first = div;
            if (bad == "routed") u.auxiliaries.front().second = aux(b, dn);
            if (bad == "shared") use(b, shared + "up").auxiliaries = {{div, aux(b, {9.F})}};
            if (bad == "head alias")
                b.binding("mtp/output_head").single_obj =
                    b.binding("text/token_embedding").single_obj;
            if (bad == "mtp input") use(b, "mtp/output_head").input = "text/final_hidden";
            if (bad == "draft input") use(b, "dflash2/output_head").input = "text/final_hidden";
            if (bad == "part") {
                auto& parts = b.binding(bank + "gate").parts;
                --parts[0].end;
                ++parts[1].end;
            }
            auto values = dn;
            if (bad == "zero") values.back() = 0;
            if (bad == "negative") values.back() = -1;
            if (bad == "nan") values.back() = std::numeric_limits<float>::quiet_NaN();
            if (bad == "infinite") values.back() = std::numeric_limits<float>::infinity();
            if (bad == "size") values.pop_back();
            use(b, bank + "down").auxiliaries = {{mul, aux(b, values)}};
        });
        if (bad == "part" || bad.ends_with("input")) {
            CHECK_THROWS_AS((void)load(false, false), artifact::ArtifactError);
        } else {
            CHECK_THROWS_AS((void)load(false, false), std::invalid_argument);
        }
    }
}

TEST_CASE("Qwen4 PLE reuses both upload slots after a disk table short read") {
    DeviceContext dev;
    const PleFixture fixture(kPleEncodings[0]);
    ple::DiskTable table(fixture.reader, fixture.params, {.cache_bytes = 0, .io_depth = 1});
    ple::PleDriver driver(dev, table, kPleEos, 4);
    const std::array<ple::TokenTail, 1> tail{{{-1, -1}}};
    const std::array<TokenId, 4> ids{5, 11, 7, 3};
    const auto begin = [&](std::uint32_t key) {
        REQUIRE(driver.begin_batched(key, 1, ids.size(), tail, ids, false));
    };
    const auto reuse_both = [&] {
        begin(1);
        begin(2);
        const auto first  = acquire_ple(driver, 1);
        const auto second = acquire_ple(driver, 2);
        CHECK(first.upload_slot != second.upload_slot);
        for (auto key : {1, 2}) {
            (key == 1 ? first : second).ready_event->wait(dev.compute_view());
            driver.mark_consumed(key, dev.compute_view());
        }
        wait_for_ple(driver, [&] { return driver.is_retired(1) && driver.is_retired(2); });
    };
    // Induce a real short read, then restore the same temporary inode.
    std::filesystem::resize_file(fixture.file.path, 0);
    begin(1);
    CHECK_THROWS_AS((void)acquire_ple(driver, 1), std::runtime_error);
    write_ple_table(fixture.file.path, kPleEncodings[0]);
    driver.cancel(1);
    reuse_both();
}

std::vector<model::SequenceStepOutput> run_backend_step_blocking(model::ExecutionBackend& backend,
                                                                 const model::StepCommand& cmd,
                                                                 model::DecisionBatch* dec_to_send) {
    model::CollectiveEnvelope env{};
    env.step_id     = cmd.step_id;
    env.flight_slot = cmd.flight_slot;
    env.replica_commands.push_back(cmd);
    backend.submit_envelope(env);

    std::vector<model::SequenceStepOutput> outputs;
    bool sent_dec = false;
    bool retired  = false;
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!retired) {
        if (dec_to_send != nullptr && !sent_dec) {
            const auto needs = backend.poll_decisions(0U);
            if (!needs.empty()) {
                backend.submit_decisions(*dec_to_send);
                sent_dec = true;
            }
        }
        for (auto& o : backend.poll_outcomes(0U)) {
            REQUIRE(o.ok());
            if (o.tokens_ready) { outputs = std::move(o.outputs); }
            if (o.device_retired) { retired = true; }
        }
        REQUIRE(std::chrono::steady_clock::now() < dl);
        std::this_thread::yield();
    }
    return outputs;
}

context::ContextStepPatch make_synth_slot_patch(const model::ModelRuntimeDescriptor& desc,
                                                std::uint32_t num_seqs, std::uint32_t num_pages) {
    const std::size_t st_stride =
        ((desc.model_spec.context_schema.device_state_bytes + 255U) / 256U) * 256U;
    std::size_t cur = ((num_seqs * st_stride + 255U) / 256U) * 256U;
    context::ContextStepPatch patch{};
    for (std::uint32_t tid = 0U; tid < desc.model_spec.context_schema.paged_tracks.size(); ++tid) {
        const auto rec = desc.model_spec.context_schema.paged_tracks[tid].record_bytes;
        if (rec == 0U) { continue; }
        for (std::uint32_t s = 0U; s < num_seqs; ++s) {
            for (std::uint32_t pg = 0U; pg < num_pages; ++pg) {
                patch.device_page_writes.push_back(context::PageTableWrite{
                    .track_id     = tid,
                    .table_row    = s,
                    .logical_page = pg,
                    .offset       = context::PageOffset256::from_bytes(cur),
                });
                cur = ((cur + rec + 255U) / 256U) * 256U;
            }
        }
    }
    return patch;
}

} // namespace

namespace {

model::ModelLoadOptions speculative_options(const TempArtifact& file) {
    model::ModelLoadOptions opt{};
    opt.artifact_path          = file.path.string();
    opt.model_id               = "qwen4-synth";
    opt.max_batch_size         = 2;
    opt.max_prefill_tokens     = 128;
    opt.max_context_tokens     = 256;
    opt.speculative            = model::SpeculativeKind::Mtp;
    opt.draft_tokens           = 3;
    opt.proposal_head          = model::ProposalHeadMode::Main;
    opt.enable_vision          = false;
    opt.ngram_placement          = model::NgramPlacement::Device;
    opt.memory.kv_cache_budget = std::size_t{64} << 20;
    return opt;
}

model::StepCommand start_prompt(const model::ModelRuntimeDescriptor& desc, std::uint32_t rows) {
    model::StepCommand cmd{};
    cmd.step_id       = 1;
    cmd.mode          = model::StepMode::Prefill;
    cmd.context_patch = make_synth_slot_patch(desc, rows, 4);
    for (std::uint32_t row = 0; row < rows; ++row) {
        auto& w      = cmd.work.emplace_back();
        w.request_id = w.seq_id = row + 1;
        w.kind                  = model::SequenceWorkKind::Prefill;
        w.table_row             = row;
        w.token_count           = 4;
        w.input_tokens          = {5, 7, 11, 19};
        w.ngram_history_ids         = {-1, -1};
        w.zero_init_state       = true;
        w.dst_state_offset = row * align_up(desc.model_spec.context_schema.device_state_bytes, 256);
        w.sample           = true;
    }
    return cmd;
}

model::StepCommand verify_after_prompt(model::SequenceStepWork row, TokenId anchor) {
    model::StepCommand cmd{};
    cmd.step_id              = 2;
    cmd.mode                 = model::StepMode::SpeculativeVerify;
    cmd.use_graph            = true;
    cmd.graph_bucket_rows    = 1;
    cmd.verify_width         = 4;
    row.kind                 = model::SequenceWorkKind::SpecVerify;
    row.token_offset         = row.token_count;
    row.token_count          = 1;
    row.input_tokens         = {anchor};
    row.ngram_history_ids        = {11, 19};
    row.zero_init_state      = false;
    row.src_state_offset     = row.dst_state_offset;
    row.draft_budget         = 3;
    row.sampling.temperature = 0.F;
    cmd.work.push_back(std::move(row));
    return cmd;
}

// Single-device fixture for the head stage of PP=2. The predecessor supplies
// zero residuals and the head is the root of both reverse broadcasts.
struct HeadStageGroup final : comm::CollectiveGroup {
    explicit HeadStageGroup(model::GroupId id) : id_(id) {}

    model::GroupId id_;

    std::string_view backend_name() const noexcept override { return "qwen4_synthetic_pp"; }

    model::GroupId group_id() const noexcept override { return id_; }

    std::uint32_t rank() const noexcept override { return 1; }

    std::uint32_t size() const noexcept override { return 2; }

    StreamDomain stream_domain() const noexcept override { return StreamDomain::Pipeline; }

    Locality locality() const noexcept override { return {}; }

    model::GroupFabricProfile fabric_profile() const noexcept override { return {}; }

    comm::SymmetricWindowHandle register_window(MemorySpan) override { return {}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    void enqueue(const comm::CollectiveCall& call, ConstMemorySpan source, MemorySpan destination,
                 const ExecutionView*, comm::CommExecutionHint) override {
        REQUIRE(call.operation == comm::Collective::Broadcast);
        REQUIRE(call.root == rank());
        REQUIRE(source.data == destination.data);
    }

    void exchange(std::span<const comm::PeerTransfer> transfers, const ExecutionView* exec,
                  comm::CommExecutionHint) override {
        for (const auto& transfer : transfers) {
            REQUIRE(transfer.peer == 0);
            REQUIRE(transfer.receive.bytes > 0);
            if (is_device_memory(transfer.receive.kind)) {
                zero_device_bytes_kernel_async(transfer.receive, *exec);
            } else {
                std::vector<std::byte> zeros(transfer.receive.bytes, std::byte{0});
                copy_bytes(transfer.receive, {zeros.data(), zeros.size(), MemoryKind::Cpu});
            }
        }
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {
        FAIL("unexpected PP all-to-all");
    }
};

struct HeadStagePlugin final : comm::CommBackendPlugin {
    std::string_view name() const noexcept override { return "qwen4_synthetic_pp"; }

    int priority(const comm::CommGroupCreateParams& params) const noexcept override {
        return params.policy.backend_name == name() && params.local_group_rank == 1 &&
                       params.description.members.size() == 2
                   ? 0
                   : -1;
    }

    std::unique_ptr<comm::CollectiveGroup>
    create_group(const comm::CommGroupCreateParams& params) const override {
        return std::make_unique<HeadStageGroup>(params.description.id);
    }
};

// The public step outputs expose the licensed prefix. Read its integer histogram
// from the program backing after retirement, including otherwise invisible padding.
void check_counts(const Qwen4InstanceState& program, std::uint32_t row,
                  const std::vector<TokenId>& history) {
    const auto stride = program.model_cfg.text.vocab_size;
    std::vector<std::uint16_t> expected(stride);
    for (auto id : history) {
        REQUIRE(id >= 0);
        REQUIRE(static_cast<std::uint32_t>(id) < program.runtime_desc.model_spec.vocab_size);
        ++expected[id];
    }
    const auto table  = program.penalties->view();
    const auto actual = q4_download<std::uint16_t>(
        {reinterpret_cast<const std::byte*>(table.output_counts + row * stride),
         stride * sizeof(std::uint16_t), MemoryKind::Device, table.device_id},
        program.dev_ctx.compute_view());
    CHECK(actual == expected);
}

constexpr auto kPng = "data:image/"
                      "png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+"
                      "A8AAQUBAScY42YAAAAASUVORK5CYII=";

void check_dp_http(model::ModelInstance& instance, distributed::DistributedExecutionDriver& driver,
                   distributed::MediaTransferHub& hub, const engine::EngineConfig& engine_config) {
    const auto& desc    = instance.descriptor();
    const auto& factory = frontend::FrontendRegistry::instance().get(desc.frontend_family);
    serve::ServingConfig config;
    config.http.bind_host  = "127.0.0.1";
    config.http.port       = 0;
    config.model_id        = desc.model_id;
    config.engine          = engine_config;
    config.multimodal_hook = [expand = runtime::build_multimodal_hook(instance)](
                                 const auto& request, auto& prompt, auto& spec) {
        spec.target_replica_id = 1;
        expand(request, prompt, spec);
    };
    serve::ServingRuntime server(
        config, driver,
        factory.create(runtime::build_frontend_config(desc, factory, desc.model_id, {})));
    server.start();
    const auto post = [&](const std::string& uri, long status) {
        std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> client(curl_easy_init(),
                                                                   curl_easy_cleanup);
        REQUIRE(client);
        auto url = "http://127.0.0.1:" + std::to_string(server.port()) + "/v1/chat/completions";
        auto body =
            R"({"model":")" + desc.model_id +
            R"(","max_tokens":1,"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":")" +
            uri + R"("}},{"type":"text","text":"describe"}]}]})";
        std::string response;
        auto* c = client.get();
        curl_easy_setopt(c, CURLOPT_URL, url.c_str());
        curl_easy_setopt(c, CURLOPT_NOPROXY, "*");
        curl_easy_setopt(c, CURLOPT_TIMEOUT, 10L);
        curl_easy_setopt(c, CURLOPT_POSTFIELDS, body.c_str());
        curl_easy_setopt(c, CURLOPT_WRITEDATA, &response);
        curl_easy_setopt(
            c, CURLOPT_WRITEFUNCTION, +[](char* data, size_t n, size_t count, void* dst) -> size_t {
                static_cast<std::string*>(dst)->append(data, n * count);
                return n * count;
            });
        REQUIRE(curl_easy_perform(c) == CURLE_OK);
        long actual = 0;
        REQUIRE(curl_easy_getinfo(c, CURLINFO_RESPONSE_CODE, &actual) == CURLE_OK);
        INFO(response);
        REQUIRE(actual == status);
        return response;
    };
    const auto error = post("data:image/jpeg;base64,/9j/4AAQSkZJRgABAQAAAQABAAD/", 400);
    CHECK(json::Doc::parse(error).ptr("/error/code").as_string() == "invalid_media");
    CHECK(hub.stats(1).registrations == 0);
    CHECK(hub.stats(1).payload_bytes == 0);
    CHECK(server.engine_stats().steps_submitted == 0);
    (void)post(kPng, 200);
    CHECK(hub.stats(1).registrations == 1);
    CHECK(hub.stats(1).payload_bytes > 0);
    server.stop();
}

TEST_CASE("Two-process vision runs coupled DP and PP with speculative history on one GPU") {
    using namespace std::chrono_literals;
    using namespace ninfer::distributed;
    using namespace ninfer::engine;
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("vision_pp_dp_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, true, false, {}, false, true);
    runtime::register_builtin_models();

    const bool is_uma = DeviceContext(0).properties().memory_profile.shared_physical_memory;

    enum Scenario { Coupled, Http, Pipeline, PipelineSplitPle };

    for (auto mode : {Coupled, Http, Pipeline, PipelineSplitPle}) {
        CAPTURE(mode);
        const bool pipeline = mode == Pipeline || mode == PipelineSplitPle;
        DistributedDriverConfig config;
        config.bootstrap_port      = 0;
        config.bootstrap_bind_host = "127.0.0.1";
        config.local_device_ids    = {0, 0};
        config.worker_binary       = MODEL_TEST_WORKER;
        config.connect_timeout_ms  = 15000;
        auto& opt                  = config.rank0_options;
        opt                        = speculative_options(file);
        opt.enable_warmup = opt.enable_graph = opt.enable_decode_overlap = false;
        opt.enable_vision                                                = true;
        opt.max_prefill_tokens                                           = 64;
        opt.memory.vision_memory_budget                                  = 32U << 20;
        opt.comm_backend                                                 = "synthetic_loopback";
        opt.parallel.rank_device_ids                                     = {0, 0};
        if (pipeline) {
            opt.parallel.pp_size = 2;
            if (mode == PipelineSplitPle) {
                // Place PLE on the head stage so its split host/disk handoff preserves history.
                opt.parallel.stage_layers = {{0, 1}, {1, 4}};
                opt.ngram_placement =
                    is_uma ? model::NgramPlacement::Disk : model::NgramPlacement::Host;
            }
        } else {
            opt.parallel.dp_size = opt.parallel.ep_size = 2;
            opt.max_context_tokens                      = 4096;
            opt.max_batch_size                          = 4;
            opt.memory.media_cache_bytes                = 8U << 20;
            opt.memory.kv_cache_budget                  = 24U << 20;
            opt.speculative                             = model::SpeculativeKind::None;
            opt.draft_tokens                            = 0;
        }
        normalize_qwen4_parallel_config(opt.artifact_path, opt.parallel);
        DistributedExecutionDriver driver(config, runtime::load_model_instance);
        auto& instance = *driver.local_instance();
        auto cfg       = runtime::build_engine_config(instance, {.min_pp_chunk_tokens = 64});
        auto* hub      = dynamic_cast<MediaTransferHub*>(driver.vision_transfer());
        REQUIRE((hub == nullptr) == pipeline);
        cfg.vision_transfer = hub;
        REQUIRE(cfg.model_spec.max_vision_unit_tokens >= 64);
        if (mode == Http) {
            check_dp_http(instance, driver, *hub, cfg);
            continue;
        }
        driver.on_execution_thread_start();
        TaskPool pool({2, 8, {}, {}});
        EngineCore core(cfg, driver);
        core.bind_media_pool(pool, [] {});
        auto submit = [&](bool repeat, unsigned pressure = 0) {
            frontend::PreparedPrompt prompt;
            prompt.rendered_prompt = "<|image_pad|>" + std::string(pressure ? 3880
                                                                   : repeat ? 100
                                                                            : 90,
                                                                   'a');
            prompt.media_refs.push_back({"image", kPng});
            RequestSpec spec;
            runtime::build_multimodal_hook(instance)({}, prompt, spec);
            REQUIRE(spec.multimodal_slices.size() == 1);
            REQUIRE(spec.multimodal_slices.front().token_count == 64);
            REQUIRE(bool(spec.vision_registration) == !pipeline);
            spec.prompt_tokens = std::move(prompt.token_ids);
            spec.mm_tags       = std::move(prompt.mm_tags);
            spec.namespace_id  = pressure;
            if (!pressure) spec.semantic_boundaries = {{128, true}};
            spec.max_output_tokens        = 8;
            spec.sampling.ignore_eos      = true;
            spec.sampling.temperature     = 0;
            spec.sampling.return_logprobs = true;
            if (!pipeline && !repeat) spec.target_replica_id = 1;
            return core.submit(std::move(spec));
        };
        auto steady_now_ns = [] {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch())
                .count();
        };
        auto finish = [&](model::RequestId id) {
            const auto limit = std::chrono::steady_clock::now() + 15s;
            unsigned tokens = 0, logprobs = 0;
            while (std::chrono::steady_clock::now() < limit) {
                (void)core.tick(steady_now_ns());
                for (const auto& event : core.poll_events()) {
                    if (event.request_id != id) continue;
                    INFO(event.error);
                    REQUIRE(event.error.empty());
                    tokens += event.new_tokens.size();
                    for (auto& lp : event.token_logprobs) {
                        ++logprobs;
                        CHECK(std::isfinite(lp.logprob));
                        CHECK(lp.logprob <= 0.F);
                    }
                    if (event.finished) {
                        REQUIRE(event.metrics);
                        CHECK(event.metrics->replica_id == unsigned(!pipeline));
                        CHECK(tokens == 8);
                        CHECK(logprobs == tokens);
                        if (pipeline) CHECK(event.metrics->drafted_tokens > 0);
                        return event.cached_prompt_tokens;
                    }
                }
                std::this_thread::yield();
            }
            throw std::runtime_error("vision request did not finish");
        };
        if (!pipeline) {
            auto cancel = submit(false);
            (void)core.tick(steady_now_ns());
            if (core.request_status(cancel)->phase == RequestPhase::Failed) {
                for (const auto& event : core.poll_events()) {
                    REQUIRE_MESSAGE(event.error.empty(), event.error);
                }
            }
            REQUIRE(core.request_status(cancel)->phase == RequestPhase::PreparingVision);
            REQUIRE(core.cancel(cancel));
            CHECK(core.request_status(cancel)->phase == RequestPhase::Cancelled);
        }
        ninfer::test::sent_payloads.clear();
        auto first = submit(false);
        if (!pipeline) {
            (void)core.tick(steady_now_ns());
            REQUIRE(core.request_status(first)->phase == RequestPhase::PreparingVision);
            core.pause_drain();
            core.refit_weights(1);
            core.resume();
        }
        CHECK(finish(first) == 0);
        if (pipeline) {
            // The first 8x8 image has 63 causal pairs. In the following
            // chunk the previous token is at (0,7,7), not a text coordinate.
            std::vector<std::uint16_t> history(63 * 256);
            for (std::size_t i = 0; i < history.size(); ++i)
                history[i] = q4_bf16(i % 2 ? 1.F : -1.F);
            const std::array<std::int32_t, 3> previous{0, 7, 7};
            bool saw_history = false, saw_previous = false;
            for (const auto& packet : ninfer::test::sent_payloads) {
                saw_history |= std::ranges::equal(packet, std::as_bytes(std::span(history)));
                const auto coords = std::as_bytes(std::span(previous));
                if (packet.size() >= coords.size())
                    saw_previous |=
                        std::ranges::equal(std::span(packet).last(coords.size()), coords);
            }
            CHECK(saw_history);
            CHECK(saw_previous);
        }
        auto before = hub ? hub->stats(1) : MediaTransferStats{};
        CHECK(finish(submit(true)) >= 128);
        if (hub) {
            CHECK(before.payload_bytes > 0);
            CHECK(before.windows > 0);
            auto after = hub->stats(1);
            CHECK(after.payload_bytes == before.payload_bytes);
            CHECK(after.registrations == before.registrations);
            CHECK(after.windows == before.windows);
            // The 24 MiB arena fits one state slab, one index slab and 63 KV pages.
            // A 62-page prompt leaves no room for three other live first pages.
            std::array<model::RequestId, 4> pressure{};
            unsigned ns = 0;
            for (auto& id : pressure) id = submit(false, ++ns);
            const auto deadline = std::chrono::steady_clock::now() + 20s;
            unsigned completed  = 0;
            while (completed < pressure.size() && std::chrono::steady_clock::now() < deadline) {
                (void)core.tick(steady_now_ns());
                for (const auto& ev : core.poll_events()) {
                    if (!ev.finished) continue;
                    INFO(ev.error);
                    REQUIRE(ev.error.empty());
                    REQUIRE(ev.metrics);
                    CHECK(ev.metrics->replica_id == 1);
                    ++completed;
                }
            }
            REQUIRE(completed == pressure.size());
            for (auto id : pressure) CHECK(core.request_status(id)->generated_tokens == 8);
            CHECK(core.stats().preemptions > 0);
            CHECK(hub->stats(1).registrations == after.registrations + pressure.size());
            CHECK(hub->stats(1).payload_bytes == after.payload_bytes);

            // Reordered multi-image request ([1, 0] tool-image permutation) must succeed on cold DP1.
            constexpr auto kPngRed =
                "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGO4"
                "IycHAALyARlzRAvLAAAAAElFTkSuQmCC";
            frontend::PreparedPrompt reordered_prompt;
            reordered_prompt.rendered_prompt    = "<|image_pad|>aa<|image_pad|>" + std::string(40, 'a');
            reordered_prompt.media_refs         = {{"image", kPng}, {"image", kPngRed}};
            reordered_prompt.media_placeholders = {
                {0U, 13U, 1U, false},
                {15U, 28U, 0U, false},
            };
            RequestSpec reordered_spec;
            runtime::build_multimodal_hook(instance)({}, reordered_prompt, reordered_spec);
            REQUIRE(reordered_spec.multimodal_slices.size() == 2U);
            REQUIRE(reordered_spec.vision_registration);
            REQUIRE(reordered_spec.vision_registration->items.size() == 2U);
            CHECK(reordered_spec.multimodal_slices[0].media_handle ==
                  reordered_spec.vision_registration->items[1].media_handle);
            CHECK(reordered_spec.multimodal_slices[1].media_handle ==
                  reordered_spec.vision_registration->items[0].media_handle);
            reordered_spec.prompt_tokens             = std::move(reordered_prompt.token_ids);
            reordered_spec.mm_tags                   = std::move(reordered_prompt.mm_tags);
            reordered_spec.namespace_id              = 99U;
            reordered_spec.max_output_tokens         = 8;
            reordered_spec.sampling.ignore_eos       = true;
            reordered_spec.sampling.temperature      = 0;
            reordered_spec.sampling.return_logprobs  = true;
            reordered_spec.target_replica_id         = 1;
            const auto regs_before                   = hub->stats(1).registrations;
            CHECK(finish(core.submit(std::move(reordered_spec))) == 0);
            CHECK(hub->stats(1).registrations == regs_before + 1U);
        }
        core.cancel_media_jobs();
    }
}

TEST_CASE("Qwen4 PP graph replay counts all licensed tokens only on counted commits") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_pp_counts_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, true, false, [](auto& b) {
        // Tied zero logits make the draft and target agree across multiple columns.
        const auto& id = b.binding("text/output_head").single_obj;
        auto head      = std::ranges::find(b.objs, id, &Qwen4SynthBuilder::Obj::id);
        REQUIRE(head != b.objs.end());
        std::memset(b.payload.data() + head->offset, 0, head->bytes);
    });
    auto plugin = std::make_shared<HeadStagePlugin>();
    comm::CommBackendRegistry::instance().register_plugin(plugin);
    auto opt              = speculative_options(file);
    opt.parallel.pp_size  = 2;
    opt.rank              = 1;
    opt.comm_backend      = plugin->name();
    opt.endpoint_exchange = [](auto, auto size, auto, auto payload, auto) {
        return std::vector<std::vector<std::byte>>(
            size, std::vector<std::byte>(payload.begin(), payload.end()));
    };
    normalize_qwen4_parallel_config(opt.artifact_path, opt.parallel);
    for (bool counted_first : {false, true}) {
        CAPTURE(counted_first);
        Qwen4InstanceState program(opt);
        auto& backend  = *program.gpu_backend;
        auto pre       = start_prompt(program.runtime_desc, 1);
        pre.pp_stage   = 1;
        const auto out = run_backend_step_blocking(backend, pre);
        REQUIRE(out.size() == 1);
        REQUIRE(out[0].generated_tokens.size() == 1);
        auto cmd     = verify_after_prompt(pre.work.front(), out[0].generated_tokens[0]);
        cmd.pp_stage = 1;
        auto& row    = cmd.work.front();
        std::vector<TokenId> history{row.input_tokens.front()}, expected;
        bool multiple = false;
        for (int round = 0; round < 6; ++round) {
            CAPTURE(round);
            const bool counted             = (round < 3) == counted_first;
            row.sampling.frequency_penalty = counted ? -0.25F : 0.F;
            row.reset_penalties            = counted && (round % 3 == 0);
            if (row.reset_penalties) {
                row.own_generated_tokens(history);
                expected = history;
            }
            const auto result = run_backend_step_blocking(backend, cmd);
            REQUIRE(result.size() == 1);
            const auto& licensed = result[0].generated_tokens;
            REQUIRE_FALSE(licensed.empty());
            REQUIRE(licensed.size() <= cmd.verify_width);
            if (counted && licensed.size() > 1) multiple = true;
            for (TokenId tok : licensed) {
                if (counted) expected.push_back(tok);
                history.push_back(tok);
                row.ngram_history_ids = {row.ngram_history_ids.back(), row.input_tokens.front()};
                row.input_tokens  = {tok};
                ++row.token_offset;
            }
            check_counts(program, 0, expected);
            ++cmd.step_id;
        }
        CHECK(multiple);
        CHECK(program.graph_suite.head_hits() > 0);
    }
}

TEST_CASE("Qwen4 replays one sampling graph for greedy and constrained stochastic rows") {
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_mixed_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, false, false);
    auto opt            = speculative_options(file);
    opt.speculative     = model::SpeculativeKind::None;
    const bool is_uma   = DeviceContext(0).properties().memory_profile.shared_physical_memory;
    opt.ngram_placement = is_uma ? model::NgramPlacement::Device : model::NgramPlacement::Host;
    Qwen4InstanceState program(opt);
    (void)program.warmup({});
    auto& backend         = *program.gpu_backend;
    auto cmd              = start_prompt(program.runtime_desc, 2);
    auto result           = run_backend_step_blocking(backend, cmd);
    cmd.context_patch     = {};
    cmd.mode              = model::StepMode::Decode;
    cmd.use_graph         = true;
    cmd.is_decode_step    = true;
    cmd.graph_bucket_rows = 2;
    auto& suite           = program.graph_suite;
    const auto cached     = suite.cached_entries();
    REQUIRE(suite.is_frozen());
    for (unsigned round = 0; round < 2; ++round) {
        ++cmd.step_id;
        REQUIRE(result.size() == 2);
        for (unsigned i = 0; i < 2; ++i) {
            auto& row = cmd.work[i];
            REQUIRE(result[i].generated_tokens.size() == 1);
            row.kind              = model::SequenceWorkKind::Decode;
            row.ngram_history_ids = round ? std::vector<TokenId>{19, row.input_tokens.front()}
                                          : std::vector<TokenId>{11, 19};
            row.input_tokens      = {result[i].generated_tokens.front()};
            row.token_offset      = 4 + round;
            row.token_count       = 1;
            row.zero_init_state   = false;
            row.src_state_offset  = row.dst_state_offset;
            row.reset_penalties   = true;
            row.sampling          = {};
            row.has_grammar_mask  = i == round;
            row.grammar_mask.clear();
            if (i != round) continue;
            row.sampling.temperature        = 0.7F;
            row.sampling.top_p              = 0.95F;
            row.sampling.presence_penalty   = 1.5F;
            row.sampling.frequency_penalty  = 0.25F;
            row.sampling.repetition_penalty = 1.1F;
            row.sampling.return_logprobs    = true;
            row.sampling.top_logprobs       = 3;
            row.own_generated_tokens({row.input_tokens.front()});
            const auto words = (program.runtime_desc.model_spec.vocab_size + 31U) / 32U;
            row.prompt_bitmap.assign(words, 0U);
            for (auto t : {5, 7, 11, 19}) row.prompt_bitmap[0] |= 1U << t;
            row.grammar_mask.assign(words, 0U);
            row.grammar_mask[0] = 1U << (7 + round);
        }
        const auto hits  = suite.body_hits();
        const auto heads = suite.head_hits();
        result           = run_backend_step_blocking(backend, cmd);
        REQUIRE(result.size() == 2);
        REQUIRE(result[round].generated_tokens.size() == 1);
        CHECK(result[round].generated_tokens.front() == static_cast<TokenId>(7 + round));
        REQUIRE(result[round].token_logprobs.size() == 1);
        CHECK(result[round].token_logprobs.front().logprob == doctest::Approx(0.0));
        CHECK(result[1 - round].token_logprobs.empty());
        CHECK(suite.body_hits() == hits + 1);
        CHECK(suite.head_hits() == heads + (is_uma ? 1 : 0));
        CHECK(suite.cached_entries() == cached);
        CHECK(suite.cold_eager_fallbacks() == 0);
    }
}

TEST_CASE("Qwen4 restores public token counts for paired rows and interleaved flights") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_rows_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, false, false);
    auto opt        = speculative_options(file);
    opt.speculative = model::SpeculativeKind::None;
    Qwen4InstanceState program(opt);
    const auto& desc = program.runtime_desc;
    const auto pad   = static_cast<TokenId>(desc.model_spec.vocab_size);
    const auto last  = pad - 1;
    REQUIRE(desc.model_spec.vocab_size < program.model_cfg.text.vocab_size);
    auto& backend     = *program.gpu_backend;
    auto cmd          = start_prompt(desc, 2);
    const auto prompt = run_backend_step_blocking(backend, cmd);
    REQUIRE(prompt.size() == 2);
    cmd.context_patch = {};
    cmd.step_id       = 2;
    cmd.mode          = model::StepMode::Decode;
    for (std::uint32_t row = 0; row < 2; ++row) {
        auto& w = cmd.work[row];
        REQUIRE(prompt[row].generated_tokens.size() == 1);
        w.kind                       = model::SequenceWorkKind::Decode;
        w.input_tokens               = {prompt[row].generated_tokens.front()};
        w.token_offset               = 4;
        w.token_count                = 1;
        w.ngram_history_ids              = {11, 19};
        w.zero_init_state            = false;
        w.src_state_offset           = w.dst_state_offset;
        w.reset_penalties            = true;
        w.sampling.frequency_penalty = 0.5F;
    }
    cmd.work[0].own_generated_tokens({last, -1, pad, last, 7, std::numeric_limits<TokenId>::max()});
    cmd.work[1].own_generated_tokens({0, 0, 9, pad + 1, -37});
    const auto pair = run_backend_step_blocking(backend, cmd);
    REQUIRE(pair.size() == 2);
    REQUIRE(pair[0].generated_tokens.size() == 1);
    REQUIRE(pair[1].generated_tokens.size() == 1);
    check_counts(program, 0, {last, last, 7, pair[0].generated_tokens.front()});
    check_counts(program, 1, {0, 0, 9, pair[1].generated_tokens.front()});

    // Rebuild the rows in reverse order without retiring the first submission.
    std::array<std::vector<TokenId>, 2> expected{{{21, 21, 12}, {last, 9, 9, 9}}};
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
        const auto row = 1 - slot;
        model::CollectiveEnvelope env{};
        auto& step   = env.replica_commands.emplace_back();
        step.step_id = env.step_id = 3 + slot;
        step.flight_slot = env.flight_slot = slot;
        step.mode                          = model::StepMode::Decode;
        auto& w                            = step.work.emplace_back(cmd.work[row]);
        w.ngram_history_ids                    = {19, w.input_tokens.front()};
        w.input_tokens                     = {pair[row].generated_tokens.front()};
        ++w.token_offset;
        w.own_generated_tokens(expected[row]);
        backend.submit_envelope(env);
    }
    program.dev_ctx.synchronize();
    const auto outcomes = backend.poll_outcomes(0);
    REQUIRE(outcomes.size() == 4);
    for (const auto& outcome : outcomes) {
        REQUIRE(outcome.ok());
        if (!outcome.tokens_ready) continue;
        REQUIRE(outcome.outputs.size() == 1);
        const auto& tokens = outcome.outputs.front().generated_tokens;
        REQUIRE(tokens.size() == 1);
        expected.at(1 - outcome.flight_slot).push_back(tokens.front());
    }
    for (std::uint32_t row = 0; row < 2; ++row) check_counts(program, row, expected[row]);
}

// Observe the cache at the public MoE handoff, then use the production offload backend.
struct CacheConsumer final : comm::MoeBackendPlugin {
    static constexpr std::size_t entry_bytes = 3 * 256 * 128 * sizeof(std::uint16_t);
    std::size_t budget                       = 0;
    mutable bool observed                    = false;

    std::string_view name() const noexcept override { return "qwen4_synthetic_offload"; }

    int priority(const comm::MoeTopologySpec& spec) const noexcept override {
        return spec.host_offload_enabled ? 0 : -1;
    }

    std::unique_ptr<comm::MoeBackend> create(const comm::MoeTopologySpec& spec) const override {
        REQUIRE(spec.expert_cache);
        REQUIRE(spec.device_context);
        auto& cache      = *spec.expert_cache;
        const auto usage = cache.usage();
        CHECK_FALSE(cache.has_pending_uploads());
        CHECK(usage.in_flight_bytes == 0);
        CHECK(usage.ready_cache_bytes == budget / entry_bytes * entry_bytes);
        CHECK(cache.uploaded_bytes() >= usage.ready_cache_bytes);
        std::vector<ExpertKey> all, ready;
        std::size_t banks = 0;
        for (std::uint32_t bank = 0; bank < usage.ready_experts_per_bank.size(); ++bank) {
            cache.ready_keys(ExpertBankId{bank}, ready);
            if (!ready.empty()) ++banks;
            all.insert(all.end(), ready.begin(), ready.end());
        }
        CHECK(all.size() * entry_bytes == usage.ready_cache_bytes);
        if (budget > entry_bytes) CHECK(banks > 1);
        const auto stream = spec.device_context->compute_view();
        const auto use    = cache.acquire(all, stream);
        REQUIRE(use.has_value());
        cache.release(*use, stream);
        spec.device_context->synchronize();
        observed = true;
        return comm::MoeBackendRegistry::instance().resolve(spec, "local_offload")->create(spec);
    }
};

TEST_CASE("Qwen4 explicit cache budgets admit complete, ready experts and support MTP inference") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("q4_warm_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, true, true, true, false);
    auto opt             = speculative_options(file);
    opt.enable_graph     = false;
    constexpr auto entry = CacheConsumer::entry_bytes;
    for (const auto insufficient : {std::size_t{1}, entry - 1}) {
        opt.memory.expert_cache_budget = insufficient;
        CHECK_THROWS_WITH_AS(static_cast<void>(create_qwen4_instance(opt)), doctest::Contains(std::to_string(entry)),
                             std::invalid_argument);
    }

    auto consumer = std::make_shared<CacheConsumer>();
    comm::MoeBackendRegistry::instance().register_plugin(consumer);
    opt.moe_backend = consumer->name();
    // Nine entries exceed a whole bank of eight, independent of the placement order.
    for (const auto budget : {entry, 9 * entry + 255}) {
        CAPTURE(budget);
        consumer->budget = opt.memory.expert_cache_budget = budget;
        consumer->observed                                = false;
        auto instance                                     = create_qwen4_instance(opt);
        REQUIRE(consumer->observed);
        auto& backend    = instance->execution_backend();
        const auto& desc = instance->descriptor();
        const auto pre   = start_prompt(desc, 1);
        const auto out   = run_backend_step_blocking(backend, pre);
        REQUIRE(out.size() == 1);
        REQUIRE(out.front().generated_tokens.size() == 1);
        const auto verify = verify_after_prompt(pre.work.front(), out.front().generated_tokens[0]);
        const auto result = run_backend_step_blocking(backend, verify);
        REQUIRE(result.size() == 1);
        CHECK(result.front().proposed_drafts == 3);
        REQUIRE_FALSE(result.front().generated_tokens.empty());
        CHECK(result.front().generated_tokens.size() <= verify.verify_width);
        for (auto id : result.front().generated_tokens) {
            CHECK(id >= 0);
            CHECK(static_cast<std::uint32_t>(id) < desc.model_spec.vocab_size);
        }
    }
}

} // namespace

TEST_CASE("Qwen4Instance runs Device/Host/Disk PLE parity, Overlap=1, SplitHead grammar, and teardown") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    register_qwen4_model();
    REQUIRE(model::ModelRegistry::instance().find("qwen4") != nullptr);

    const TempArtifact f{std::filesystem::temp_directory_path() /
                         ("synth_qwen4_inst_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(f.path, true, true, false, false);

    // Check PP=2 balancing excludes /ple/table so 4 layers balance evenly [0,2) and [2,4),
    // and invalid explicit stage_layers fail fast (P0-02).
    {
        model::ParallelConfig pp{};
        pp.pp_size = 2U;
        normalize_qwen4_parallel_config(f.path.string(), pp);
        REQUIRE(pp.stage_layers.size() == 2U);
        CHECK(pp.stage_layers[0].begin == 0U);
        CHECK(pp.stage_layers[0].end == 2U);
        CHECK(pp.stage_layers[1].begin == 2U);
        CHECK(pp.stage_layers[1].end == 4U);

        model::ParallelConfig bad_over{};
        bad_over.pp_size      = 2U;
        bad_over.stage_layers = {{0U, 2U}, {2U, 5U}};
        CHECK_THROWS_AS(normalize_qwen4_parallel_config(f.path.string(), bad_over),
                        std::invalid_argument);

        model::ParallelConfig bad_short{};
        bad_short.pp_size      = 2U;
        bad_short.stage_layers = {{0U, 2U}, {2U, 3U}};
        CHECK_THROWS_AS(normalize_qwen4_parallel_config(f.path.string(), bad_short),
                        std::invalid_argument);

        model::ParallelConfig bad_pp1{};
        bad_pp1.pp_size      = 1U;
        bad_pp1.stage_layers = {{0U, 3U}};
        CHECK_THROWS_AS(normalize_qwen4_parallel_config(f.path.string(), bad_pp1),
                        std::invalid_argument);
    }

    // Check explicit fail-fast contracts: missing MTP/DFlash (P1-08) and unsupported PCP (P0-03).
    {
        model::ModelLoadOptions bad{};
        bad.artifact_path          = f.path.string();
        bad.max_batch_size         = 2U;
        bad.max_prefill_tokens     = 64U;
        bad.max_context_tokens     = 128U;
        bad.memory.kv_cache_budget = std::size_t{64} << 20;

        bad.speculative = model::SpeculativeKind::Mtp;
        CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(bad)), std::invalid_argument);
        bad.speculative = model::SpeculativeKind::DFlash;
        CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(bad)), std::invalid_argument);

        bad.speculative          = model::SpeculativeKind::None;
        bad.parallel.pcp_size    = 2U;
        CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(bad)), std::invalid_argument);
        bad.parallel.pcp_size = 1U;
        bad.index_cache_quant = model::KvQuantKind::Fp8G128;
        CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(bad)), std::invalid_argument);
    }

    const bool is_uma = DeviceContext(0).properties().memory_profile.shared_physical_memory;
    std::vector<TokenId> ref_tokens;
    float ref_lp0 = 0.0F;
    const std::vector<TokenId> prompt{3, 17, 42, 7, 19, 101, 5, 88};

    for (const auto ple_mode :
         {model::NgramPlacement::Device, model::NgramPlacement::Host, model::NgramPlacement::Disk}) {
        CAPTURE(static_cast<int>(ple_mode));
        model::ModelLoadOptions opt{};
        opt.artifact_path          = f.path.string();
        opt.model_id               = "qwen4-synth";
        opt.max_batch_size         = 4U;
        opt.max_prefill_tokens     = 128U;
        opt.max_context_tokens     = 256U;
        opt.enable_graph           = true;
        opt.enable_decode_overlap  = true;
        opt.enable_vision          = false;
        opt.ngram_placement          = ple_mode;
        if (ple_mode == model::NgramPlacement::Disk) {
            opt.index_cache_quant = model::KvQuantKind::Bf16;
        }
        opt.memory.kv_cache_budget = std::size_t{64} << 20;

        if (is_uma && ple_mode == model::NgramPlacement::Host) {
            CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(opt)), std::invalid_argument);
            continue;
        }

        auto inst = create_qwen4_instance(opt);
        const auto& desc = inst->descriptor();
        CHECK(desc.architecture == "qwen4");
        CHECK(desc.frontend_family == "qwen");
        CHECK(desc.model_spec.ngram_history_tokens == 2);
        // P0-09: public vocab domain is tokenizer size (262), strictly smaller than physical 512!
        CHECK(desc.model_spec.vocab_size == 262U);
        CHECK(desc.pd_layout.tracks.size() == 2U);
        CHECK(desc.pd_layout.state_fields.size() == 7U);

        model::ModelWarmupOptions wopt{};
        wopt.vision      = false;
        wopt.speculative = false;
        const auto wrep  = inst->warmup(wopt);
        CHECK(wrep.graphs_captured > 0U);
        const auto& ledger = inst->descriptor().memory_report;
        CHECK(ledger.post_warmup_reconciled);
        CHECK(ledger.node_media_cache_bytes == 0U);
        CHECK((ledger.shared_node_host_bytes > 0U) == (ple_mode == model::NgramPlacement::Host));

        const std::size_t st_stride =
            ((desc.model_spec.context_schema.device_state_bytes + 255U) / 256U) * 256U;
        auto& backend = inst->execution_backend();
        std::vector<TokenId> seq_toks = prompt;

        // 1. Prefill two windows, passing the exact second window to Host/Disk.
        model::StepCommand pre{};
        pre.step_id       = 99U;
        pre.mode          = model::StepMode::Prefill;
        pre.context_patch = make_synth_slot_patch(desc, 2U, 4U);
        auto& chunk       = pre.work.emplace_back();
        chunk.request_id = chunk.seq_id = 1U;
        chunk.table_row                 = 0U;
        chunk.token_count               = 4U;
        chunk.input_tokens.assign(prompt.begin(), prompt.begin() + 4);
        chunk.ngram_history_ids    = {-1, -1};
        chunk.ngram_lookahead    = {4U, 4U, {prompt.begin() + 2, prompt.end()}};
        chunk.zero_init_state  = true;
        chunk.dst_state_offset = 0U;
        chunk.sample           = false;
        (void)run_backend_step_blocking(backend, pre);

        pre.step_id            = 100U;
        pre.context_patch      = {};
        chunk.zero_init_state  = false;
        chunk.src_state_offset = 0U;
        chunk.token_offset     = 4U;
        chunk.ngram_history_ids    = {prompt[2], prompt[3]};
        chunk.ngram_lookahead    = {};
        chunk.input_tokens.assign(prompt.begin() + 4, prompt.end());
        chunk.sample                   = true;
        chunk.sampling.return_logprobs = true;
        chunk.sampling.top_logprobs    = 4U;
        const auto pre_out = run_backend_step_blocking(backend, pre);
        REQUIRE(pre_out.size() == 1U);
        REQUIRE(pre_out[0].generated_tokens.size() == 1U);
        REQUIRE(pre_out[0].token_logprobs.size() == 1U);
        seq_toks.push_back(pre_out[0].generated_tokens[0]);

        // 2. Four greedy decode steps (alternating flight slots + CUDA Graph + Overlap=1 on step 3!).
        for (int step = 0; step < 4; ++step) {
            const std::uint32_t pos = static_cast<std::uint32_t>(seq_toks.size() - 1U);
            model::StepCommand dec{};
            dec.step_id           = 101U + static_cast<model::StepId>(step);
            dec.flight_slot       = static_cast<std::uint32_t>(step % 2);
            dec.mode              = model::StepMode::Decode;
            dec.use_graph         = true;
            dec.graph_bucket_rows = 1U;
            model::SequenceStepWork w{};
            w.request_id         = 1U;
            w.seq_id             = 1U;
            w.kind               = model::SequenceWorkKind::Decode;
            w.table_row          = 0U;
            w.token_offset       = pos;
            w.token_count        = 1U;
            w.use_gpu_prev_token = (step >= 1);
            if (!w.use_gpu_prev_token) { w.input_tokens = {seq_toks.back()}; }
            w.ngram_history_ids    = {seq_toks[pos - 2U], seq_toks[pos - 1U]};
            w.zero_init_state  = false;
            w.src_state_offset = 0U;
            w.dst_state_offset = 0U;
            w.sample           = true;
            dec.work.push_back(std::move(w));

            const auto dec_out = run_backend_step_blocking(backend, dec);
            REQUIRE(dec_out.size() == 1U);
            REQUIRE(dec_out[0].generated_tokens.size() == 1U);
            seq_toks.push_back(dec_out[0].generated_tokens[0]);
        }

        if (ple_mode == model::NgramPlacement::Device) {
            ref_tokens = seq_toks;
            ref_lp0    = pre_out[0].token_logprobs[0].logprob;
        } else {
            CHECK(seq_toks == ref_tokens);
            CHECK(std::fabs(pre_out[0].token_logprobs[0].logprob - ref_lp0) < 1e-4F);
        }

        // 3. SplitHead XGrammar decision handshake constraining output strictly to token 77.
        {
            const std::uint32_t pos = static_cast<std::uint32_t>(seq_toks.size() - 1U);
            model::StepCommand dec{};
            dec.step_id             = 200U;
            dec.flight_slot         = 0U;
            dec.mode                = model::StepMode::Decode;
            dec.use_graph           = true;
            dec.graph_bucket_rows   = 1U;
            dec.split_head_decision = true;
            model::SequenceStepWork w{};
            w.request_id       = 1U;
            w.seq_id           = 1U;
            w.kind             = model::SequenceWorkKind::Decode;
            w.table_row        = 0U;
            w.token_offset     = pos;
            w.token_count      = 1U;
            w.input_tokens     = {seq_toks.back()};
            w.ngram_history_ids    = {seq_toks[pos - 2U], seq_toks[pos - 1U]};
            w.src_state_offset = 0U;
            w.dst_state_offset = st_stride;
            w.sample           = true;
            w.has_grammar_mask = true;
            dec.work.push_back(std::move(w));

            model::DecisionBatch db{};
            db.step_id     = 200U;
            db.flight_slot = 0U;
            db.stage       = model::DecisionStage::HeadSampling;
            model::SequenceDecisionInput di{};
            di.request_id  = 1U;
            di.seq_id      = 1U;
            di.mask_active = true;
            di.grammar_mask.assign(16U, 0U); // 512 / 32 = 16 words
            di.grammar_mask[77U / 32U] = (1U << (77U % 32U));
            db.inputs.push_back(std::move(di));

            const auto hits = inst->graph_body_hits();
            const auto misses = inst->graph_body_misses();
            const auto gout = run_backend_step_blocking(backend, dec, &db);
            REQUIRE(gout.size() == 1U);
            REQUIRE(gout[0].generated_tokens.size() == 1U);
            CHECK(gout[0].generated_tokens[0] == 77);
            if (ple_mode == model::NgramPlacement::Host) {
                CHECK(inst->graph_body_hits() == hits + 1);
                dec.step_id = 201U;
                dec.split_head_decision = false;
                auto& row = dec.work.front();
                row.has_grammar_mask = false;
                row.sampling.return_logprobs = true;
                row.sampling.top_logprobs = 5U;
                const auto cold = run_backend_step_blocking(backend, dec);
                REQUIRE(cold.size() == 1U);
                REQUIRE(cold.front().token_logprobs.size() == 1U);
                CHECK(cold.front().token_logprobs.front().top_logprobs.size() == 5U);
                CHECK(inst->graph_body_hits() == hits + 2);
                CHECK(inst->graph_body_misses() == misses);
            }
        }

        // 4. Mid-flight InProgress cancel / teardown safety (for Host/Disk PLE).
        if (ple_mode != model::NgramPlacement::Device) {
            model::StepCommand dec{};
            dec.step_id     = 250U;
            dec.flight_slot = 1U;
            dec.mode        = model::StepMode::Decode;
            model::SequenceStepWork w{};
            w.request_id       = 1U;
            w.seq_id           = 1U;
            w.kind             = model::SequenceWorkKind::Decode;
            w.table_row        = 0U;
            w.token_offset     = static_cast<std::uint32_t>(seq_toks.size() - 1U);
            w.token_count      = 1U;
            w.input_tokens     = {seq_toks.back()};
            w.ngram_history_ids    = {seq_toks[seq_toks.size() - 3U], seq_toks[seq_toks.size() - 2U]};
            w.src_state_offset = 0U;
            w.dst_state_offset = 0U;
            w.sample           = true;
            dec.work.push_back(std::move(w));
            model::CollectiveEnvelope env{};
            env.step_id     = dec.step_id;
            env.flight_slot = dec.flight_slot;
            env.replica_commands.push_back(std::move(dec));
            backend.submit_envelope(env);
            // Immediately destroy inst without waiting for completion: must drain cleanly!
        }
    }
}

TEST_CASE("Qwen4Instance runs MTP and Causal DFlash2 speculative verify, checkpoints, and Dense/Exp variants") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    const TempArtifact f_spec{std::filesystem::temp_directory_path() /
                              ("synth_qwen4_spec_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(f_spec.path, true, true, true, true);

    const bool is_uma = DeviceContext(0).properties().memory_profile.shared_physical_memory;
    const std::array<model::NgramPlacement, 2> spec_ple_modes =
        is_uma ? std::array{model::NgramPlacement::Device, model::NgramPlacement::Disk}
               : std::array{model::NgramPlacement::Device, model::NgramPlacement::Host};

    // P1-08 / P2-05: Dedicated proposal_head fails fast when artifact declares no proposal/head.
    {
        model::ModelLoadOptions opt_bad{};
        opt_bad.artifact_path          = f_spec.path.string();
        opt_bad.max_batch_size         = 2U;
        opt_bad.max_prefill_tokens     = 128U;
        opt_bad.max_context_tokens     = 256U;
        opt_bad.speculative            = model::SpeculativeKind::Mtp;
        opt_bad.draft_tokens           = 3U;
        opt_bad.proposal_head          = model::ProposalHeadMode::Dedicated;
        opt_bad.memory.kv_cache_budget = std::size_t{64} << 20;
        CHECK_THROWS_AS(static_cast<void>(create_qwen4_instance(opt_bad)), std::invalid_argument);
    }

    for (const auto spec_kind : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
        for (const auto ple_mode : spec_ple_modes) {
            CAPTURE(static_cast<int>(spec_kind));
            CAPTURE(static_cast<int>(ple_mode));
            model::ModelLoadOptions opt{};
            opt.artifact_path          = f_spec.path.string();
            opt.model_id               = "qwen4-spec-synth";
            opt.max_batch_size         = 2U;
            opt.max_prefill_tokens     = 128U;
            opt.max_context_tokens     = 256U;
            opt.speculative            = spec_kind;
            opt.draft_tokens           = 3U;
            opt.proposal_head          = model::ProposalHeadMode::Main;
            opt.enable_graph           = true;
            opt.enable_vision          = false;
            opt.ngram_placement          = ple_mode;
            opt.memory.kv_cache_budget = std::size_t{64} << 20;

            auto inst        = create_qwen4_instance(opt);
            const auto& desc = inst->descriptor();
            CHECK(desc.speculative_enabled);
            CHECK(desc.draft_tokens == 3U);
            if (spec_kind == model::SpeculativeKind::Mtp) {
                CHECK(desc.pd_layout.tracks.size() == 4U);
                CHECK(desc.pd_layout.state_fields.size() == 10U);
            } else {
                CHECK(desc.pd_layout.tracks.size() == 2U);
                CHECK(desc.pd_layout.state_fields.size() == 9U);
            }

            model::ModelWarmupOptions wopt{};
            wopt.vision = false;
            const auto wrep = inst->warmup(wopt);
            CHECK(wrep.graphs_captured > 0U);

            const std::size_t st_stride =
                ((desc.model_spec.context_schema.device_state_bytes + 255U) / 256U) * 256U;
            auto& backend = inst->execution_backend();
            const std::vector<TokenId> prompt{9, 13, 21, 34, 55, 89, 11};

            // Prefill 7 tokens into state slot 0 (1 token before 4-token boundary at pos 8).
            model::StepCommand pre{};
            pre.step_id       = 10U;
            pre.flight_slot   = 0U;
            pre.mode          = model::StepMode::Prefill;
            pre.context_patch = make_synth_slot_patch(desc, 3U, 4U);
            {
                model::SequenceStepWork w{};
                w.request_id       = 1U;
                w.seq_id           = 1U;
                w.table_row        = 0U;
                w.token_offset     = 0U;
                w.token_count      = static_cast<std::uint32_t>(prompt.size());
                w.input_tokens     = prompt;
                w.ngram_history_ids    = {-1, -1};
                w.zero_init_state  = true;
                w.src_state_offset = context::kInvalidByteOffset;
                w.dst_state_offset = 0U;
                w.sample           = true;
                pre.work.push_back(std::move(w));
            }
            const auto pout = run_backend_step_blocking(backend, pre);
            REQUIRE(pout.size() == 1U);
            REQUIRE(pout[0].generated_tokens.size() == 1U);
            const TokenId t7 = pout[0].generated_tokens[0];

            // SpecVerify (W=4) crossing 4-token boundary (F0=7, cap_cols=1 -> pos 8) into
            // checkpoint slot 1 (`st_stride`) while writing live state into slot 2 (`2*st_stride`),
            // leaving slot 0 untouched for sequential ground-truth parity!
            model::StepCommand sv{};
            sv.step_id           = 11U;
            sv.flight_slot       = 0U;
            sv.mode              = model::StepMode::SpeculativeVerify;
            sv.use_graph         = true;
            sv.graph_bucket_rows = 1U;
            sv.verify_width      = 4U;
            {
                model::SequenceStepWork w{};
                w.request_id       = 1U;
                w.seq_id           = 1U;
                w.kind             = model::SequenceWorkKind::SpecVerify;
                w.table_row        = 0U;
                w.token_offset     = 7U;
                w.token_count      = 1U;
                w.input_tokens     = {t7};
                w.ngram_history_ids    = {prompt[5], prompt[6]};
                w.zero_init_state  = false;
                w.src_state_offset = 0U;
                w.dst_state_offset = 2U * st_stride;
                w.draft_budget     = 3U;
                w.sample           = true;
                sv.work.push_back(std::move(w));
            }
            sv.spec_capture_targets.push_back(model::SpecCaptureTarget{
                .work_index         = 0U,
                .cap_cols           = 1U,
                .src_state_offset   = 0U,
                .live_state_offset  = 2U * st_stride,
                .dst_state_offset   = st_stride,
                .target_block_index = 0U,
            });
            // The checkpoint appends at position 7. Its first seven K/V rows
            // must be byte copies of the prefix even with unrelated destination data.
            std::optional<DeviceContext> inspection;
            std::vector<std::pair<MemorySpan, std::vector<std::uint16_t>>> prefix;
            if (spec_kind == model::SpeculativeKind::DFlash) {
                inspection.emplace(opt.device_id);
                const auto exec    = inspection->compute_view();
                const auto arena   = inst->device_arena()->span();
                const auto& fields = desc.model_spec.context_schema.state_image.value().fields;
                for (const auto& field : fields) {
                    if (field.spec.name != "dflash_swa_k" && field.spec.name != "dflash_swa_v")
                        continue;
                    // First KV head, 64 components per row in this artifact.
                    const auto bytes = prompt.size() * 64 * sizeof(std::uint16_t);
                    const auto src   = arena.subspan(field.offset_bytes, bytes);
                    const auto dst   = arena.subspan(st_stride + field.offset_bytes, bytes);
                    auto words       = q4_download<std::uint16_t>(src, exec);
                    prefix.emplace_back(dst, words);
                    for (auto& word : words) word ^= 0xffffU;
                    q4_upload(dst, words, exec);
                }
                REQUIRE(prefix.size() == 2);
            }
            const auto sout = run_backend_step_blocking(backend, sv);
            for (const auto& [dst, words] : prefix) {
                CHECK(q4_download<std::uint16_t>(dst, inspection->compute_view()) == words);
            }
            REQUIRE(sout.size() == 1U);
            CHECK(sout[0].proposed_drafts == 3U);
            CHECK(sout[0].generated_tokens.size() >= 1U);
            CHECK(sout[0].generated_tokens.size() <= 4U);
            const TokenId t8 = sout[0].generated_tokens[0];

            // Verify checkpoint parity: decode t8 at pos 8 from checkpoint slot 1 (`st_stride`)
            // vs sequential 2-step decode (t7 at pos 7, t8 at pos 8) from untouched slot 0 on row 1!
            {
                // Copy row 0's KV/index pages? Even simpler: row 0 already has prompt[0..6] + t7 at pos 7 in KV!
                // Wait: sv wrote draft tokens at pos 8..10 on row 0; decoding at pos 8 overwrites pos 8 cleanly!
                model::StepCommand from_ckpt{};
                from_ckpt.step_id           = 110U;
                from_ckpt.flight_slot       = 1U;
                from_ckpt.mode              = model::StepMode::Decode;
                from_ckpt.use_graph         = false;
                {
                    model::SequenceStepWork w{};
                    w.request_id       = 2U;
                    w.seq_id           = 2U;
                    w.kind             = model::SequenceWorkKind::Decode;
                    w.table_row        = 0U;
                    w.token_offset     = 8U;
                    w.token_count      = 1U;
                    w.input_tokens     = {t8};
                    w.ngram_history_ids    = {prompt[6], t7};
                    w.zero_init_state  = false;
                    w.src_state_offset = st_stride;
                    w.dst_state_offset = st_stride;
                    w.sample           = true;
                    from_ckpt.work.push_back(std::move(w));
                }
                const auto ckpt_out = run_backend_step_blocking(backend, from_ckpt);
                REQUIRE(ckpt_out.size() == 1U);
                REQUIRE(ckpt_out[0].generated_tokens.size() == 1U);

                // Sequential reference starting from untouched slot 0 on row 0 (overwrites pos 7, then pos 8).
                model::StepCommand ref1{};
                ref1.step_id     = 111U;
                ref1.flight_slot = 0U;
                ref1.mode        = model::StepMode::Decode;
                ref1.use_graph   = false;
                {
                    model::SequenceStepWork w{};
                    w.request_id       = 3U;
                    w.seq_id           = 3U;
                    w.kind             = model::SequenceWorkKind::Decode;
                    w.table_row        = 0U;
                    w.token_offset     = 7U;
                    w.token_count      = 1U;
                    w.input_tokens     = {t7};
                    w.ngram_history_ids    = {prompt[5], prompt[6]};
                    w.zero_init_state  = false;
                    w.src_state_offset = 0U;
                    w.dst_state_offset = 0U;
                    w.sample           = true;
                    ref1.work.push_back(std::move(w));
                }
                const auto r1 = run_backend_step_blocking(backend, ref1);
                REQUIRE(r1.size() == 1U);
                CHECK(r1[0].generated_tokens[0] == t8);

                model::StepCommand ref2{};
                ref2.step_id     = 112U;
                ref2.flight_slot = 1U;
                ref2.mode        = model::StepMode::Decode;
                ref2.use_graph   = false;
                {
                    model::SequenceStepWork w{};
                    w.request_id       = 3U;
                    w.seq_id           = 3U;
                    w.kind             = model::SequenceWorkKind::Decode;
                    w.table_row        = 0U;
                    w.token_offset     = 8U;
                    w.token_count      = 1U;
                    w.input_tokens     = {t8};
                    w.ngram_history_ids    = {prompt[6], t7};
                    w.zero_init_state  = false;
                    w.src_state_offset = 0U;
                    w.dst_state_offset = 0U;
                    w.sample           = true;
                    ref2.work.push_back(std::move(w));
                }
                const auto r2 = run_backend_step_blocking(backend, ref2);
                REQUIRE(r2.size() == 1U);
                CHECK(ckpt_out[0].generated_tokens[0] == r2[0].generated_tokens[0]);
            }

            // Second SpecVerify step with XGrammar DraftProposal handshake forcing col 0 = token 123!
            model::StepCommand sv2{};
            sv2.step_id           = 12U;
            sv2.flight_slot       = 0U;
            sv2.mode              = model::StepMode::SpeculativeVerify;
            sv2.use_graph         = true;
            sv2.graph_bucket_rows = 1U;
            sv2.verify_width      = 4U;
            {
                model::SequenceStepWork w{};
                w.request_id       = 1U;
                w.seq_id           = 1U;
                w.kind             = model::SequenceWorkKind::SpecVerify;
                w.table_row        = 0U;
                w.token_offset     = 9U;
                w.token_count      = 1U;
                w.input_tokens     = {t8};
                w.ngram_history_ids    = {t7, t8};
                w.zero_init_state  = false;
                w.src_state_offset = 0U;
                w.dst_state_offset = 0U;
                w.draft_budget     = 3U;
                w.sample           = true;
                w.has_grammar_mask = true;
                sv2.work.push_back(std::move(w));
            }
            model::DecisionBatch db{};
            db.step_id     = 12U;
            db.flight_slot = 0U;
            db.stage       = model::DecisionStage::DraftProposal;
            model::SequenceDecisionInput di{};
            di.request_id  = 1U;
            di.seq_id      = 1U;
            di.mask_active = true;
            di.grammar_mask.assign(16U, 0U);
            di.grammar_mask[123U / 32U] = (1U << (123U % 32U));
            db.inputs.push_back(std::move(di));
            const auto sgout = run_backend_step_blocking(backend, sv2, &db);
            REQUIRE(sgout.size() == 1U);
            REQUIRE(sgout[0].generated_tokens.size() == 1U);
            CHECK(sgout[0].generated_tokens[0] == 123);
        }
    }

    // Smoke Dense (qwen4_text, SiLU) & Exp 2+4 (qwen4_exp_text, Sigmoid) full instance lifecycle.
    for (const auto& [is_moe, fused6] : std::array<std::pair<bool, bool>, 2>{{{false, false}, {true, false}}}) {
        CAPTURE(is_moe);
        CAPTURE(fused6);
        const TempArtifact fv{std::filesystem::temp_directory_path() /
                              ("synth_qwen4_var_" + std::to_string(is_moe) + "_" +
                               std::to_string(::getpid()) + ".ninfer")};
        populate_full_qwen4_instance_artifact(fv.path, is_moe, fused6, false, false);
        model::ModelLoadOptions opt{};
        opt.artifact_path          = fv.path.string();
        opt.max_batch_size         = 2U;
        opt.max_prefill_tokens     = 64U;
        opt.max_context_tokens     = 128U;
        opt.enable_graph           = true;
        opt.enable_vision          = false;
        opt.ngram_placement          = model::NgramPlacement::Device;
        opt.memory.kv_cache_budget = std::size_t{64} << 20;
        auto inst = create_qwen4_instance(opt);
        model::ModelWarmupOptions wopt{};
        wopt.vision      = false;
        wopt.speculative = false;
        CHECK(inst->warmup(wopt).graphs_captured > 0U);
    }
}

TEST_CASE("Qwen4 penalty rows rebuild from explicit generated_tokens without counting prompt tails") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }
    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("synth_qwen4_pen_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, false, true, false, false);
    model::ModelLoadOptions opt{};
    opt.artifact_path          = file.path.string();
    opt.max_batch_size         = 2U;
    opt.max_prefill_tokens     = 64U;
    opt.max_context_tokens     = 128U;
    opt.enable_graph           = false;
    opt.enable_vision          = false;
    opt.ngram_placement          = model::NgramPlacement::Device;
    opt.memory.kv_cache_budget = std::size_t{64} << 20;
    auto inst    = create_qwen4_instance(opt);
    auto& backend = inst->execution_backend();
    const auto& desc   = inst->descriptor();
    const auto& schema = desc.model_spec.context_schema;
    const auto mask = [&](TokenId a, TokenId b) {
        const auto domain = desc.model_spec.vocab_size;
        std::vector<std::uint32_t> words((domain + 31U) / 32U, 0U);
        words[static_cast<std::size_t>(a) / 32U] |= (1U << (static_cast<std::uint32_t>(a) % 32U));
        words[static_cast<std::size_t>(b) / 32U] |= (1U << (static_cast<std::uint32_t>(b) % 32U));
        return words;
    };

    // Map pages for row 0 and prefill initial 4 prompt tokens.
    model::StepCommand init_cmd{};
    init_cmd.step_id = 1U;
    init_cmd.mode    = model::StepMode::Prefill;
    {
        std::size_t cursor = 2U * schema.state_image.value().stride_bytes;
        const auto pages =
            (desc.effective_max_context_tokens + schema.block_tokens - 1U) / schema.block_tokens;
        for (const auto& track : schema.paged_tracks) {
            for (std::uint32_t pg = 0U; pg < pages; ++pg) {
                init_cmd.context_patch.device_page_writes.push_back({
                    .track_id     = track.track_id,
                    .table_row    = 0U,
                    .logical_page = pg,
                    .offset       = context::PageOffset256::from_bytes(cursor),
                });
                cursor += track.stride_bytes;
            }
        }
        model::SequenceStepWork w{};
        w.request_id       = 1U;
        w.seq_id           = 1U;
        w.kind             = model::SequenceWorkKind::Prefill;
        w.table_row        = 0U;
        w.token_offset     = 0U;
        w.token_count      = 4U;
        w.input_tokens     = {5, 6, 7, 8};
        w.ngram_history_ids    = {-1, -1};
        w.zero_init_state  = true;
        w.dst_state_offset = 0U;
        w.sample           = true;
        init_cmd.work.push_back(std::move(w));
    }
    REQUIRE(run_backend_step_blocking(backend, init_cmd).size() == 1U);

    auto make_tail = [&](model::StepId sid, TokenId tok, float pres, std::vector<TokenId> history) {
        model::StepCommand cmd{};
        cmd.step_id = sid;
        cmd.mode    = model::StepMode::Prefill;
        model::SequenceStepWork w{};
        w.request_id       = 1U;
        w.seq_id           = 1U;
        w.kind             = model::SequenceWorkKind::Prefill;
        w.table_row        = 0U;
        w.token_offset     = 4U;
        w.token_count      = 1U;
        w.input_tokens     = {tok};
        w.ngram_history_ids    = {7, 8};
        w.zero_init_state  = false;
        w.src_state_offset = 0U;
        w.dst_state_offset = 0U;
        w.reset_penalties  = true;
        w.has_grammar_mask = true;
        w.grammar_mask     = mask(10, 11);
        w.sampling.temperature      = 0.0F;
        w.sampling.presence_penalty = pres;
        if (!history.empty()) { w.own_generated_tokens(std::move(history)); }
        cmd.work.push_back(std::move(w));
        return cmd;
    };

    const auto base = run_backend_step_blocking(backend, make_tail(2U, 10, 0.0F, {}));
    REQUIRE(base.size() == 1U);
    REQUIRE(base[0].generated_tokens.size() == 1U);
    const TokenId winner = base[0].generated_tokens.front();
    const TokenId runner = (winner == 10) ? 11 : 10;
    REQUIRE((winner == 10 || winner == 11));

    // 1-token prompt tail with reset_penalties=true and empty generated_tokens clears only.
    const auto tail = run_backend_step_blocking(backend, make_tail(3U, winner, 50.0F, {}));
    REQUIRE(tail.size() == 1U);
    CHECK(tail[0].generated_tokens.front() == winner);

    auto make_decode = [&](model::StepId sid, TokenId tok, std::vector<TokenId> history) {
        model::StepCommand cmd{};
        cmd.step_id = sid;
        cmd.mode    = model::StepMode::Decode;
        model::SequenceStepWork w{};
        w.request_id       = 1U;
        w.seq_id           = 1U;
        w.kind             = model::SequenceWorkKind::Decode;
        w.table_row        = 0U;
        w.token_offset     = 5U;
        w.token_count      = 1U;
        w.input_tokens     = {tok};
        w.ngram_history_ids    = {8, tok};
        w.zero_init_state  = false;
        w.src_state_offset = 0U;
        w.dst_state_offset = 0U;
        w.reset_penalties  = true;
        w.has_grammar_mask = true;
        w.grammar_mask     = mask(10, 11);
        w.sampling.temperature       = 0.0F;
        w.sampling.frequency_penalty = 50.0F;
        w.own_generated_tokens(std::move(history));
        cmd.work.push_back(std::move(w));
        return cmd;
    };

    const auto rec_a =
        run_backend_step_blocking(backend, make_decode(4U, runner, {winner, winner, runner}));
    REQUIRE(rec_a.size() == 1U);
    CHECK(rec_a[0].generated_tokens.front() == runner);

    const auto rec_b =
        run_backend_step_blocking(backend, make_decode(5U, winner, {runner, runner, winner}));
    REQUIRE(rec_b.size() == 1U);
    CHECK(rec_b[0].generated_tokens.front() == winner);
}

TEST_CASE("Qwen4 companion multi-precision n-gram override: NF4/Q8/BF16, placements, validation, and PP non-owner isolation") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }

    // 1. Build a synthetic Qwen4 MoE base artifact with ple_embed_dim=512, ple_shard_shape=[64,32]
    //    so all three table precisions (NF4_G16, Q8_G32, BF16) are valid.
    const auto pid = std::to_string(::getpid());
    const TempArtifact raw_base{std::filesystem::temp_directory_path() /
                                ("q4_ovr_raw_" + pid + ".ninfer")};
    populate_full_qwen4_instance_artifact(raw_base.path, true, true, false, false);

    const TempArtifact base_file{std::filesystem::temp_directory_path() /
                                 ("q4_ovr_base_" + pid + ".ninfer")};
    std::vector<std::byte> base_controls;
    {
        artifact::Reader r(raw_base.path);
        const auto& dir = r.directory();
        Qwen4SynthBuilder b;
        std::string text_cfg = dir.component("text").config.dump();
        auto rep_str         = [&](const std::string& from, const std::string& to) {
            const auto pos = text_cfg.find(from);
            REQUIRE(pos != std::string::npos);
            text_cfg.replace(pos, from.size(), to);
        };
        rep_str(R"("ple_shard_shape":[64,16])", R"("ple_shard_shape":[64,32])");
        rep_str(R"("ple_embed_dim":256)", R"("ple_embed_dim":512)");

        std::unordered_set<std::string> skip_objs;
        const auto& kv_b = dir.bindings.at("text/layers/1/ple/key");
        for (const auto& p : kv_b.parts) { skip_objs.insert(dir.tensor(p.object).id); }
        const auto& tb_b = dir.bindings.at("text/layers/1/ple/table");
        for (const auto& p : tb_b.parts) { skip_objs.insert(dir.tensor(p.object).id); }

        for (const auto& obj : dir.objects) {
            if (auto* t = std::get_if<artifact::TensorObject>(&obj)) {
                if (skip_objs.contains(t->id)) { continue; }
                const auto elem_sz = t->format == "bf16" ? 2U : 4U;
                const auto off     = artifact::align_up(b.payload.size(), 256U, "copy obj");
                b.objs.push_back(
                    {t->id, "tensor", t->shape, t->format, t->layout, off, t->bytes});
                b.payload.resize(off + t->bytes);
                r.read_into(t->offset, std::span<std::byte>(b.payload.data() + off, t->bytes));
                (void)elem_sz;
            }
        }
        for (const auto& [name, binding] : dir.bindings) {
            if (name == "text/layers/1/ple/key" || name == "text/layers/1/ple/value" ||
                name == "text/layers/1/ple/table") {
                continue;
            }
            Qwen4SynthBuilder::Bind bind{name, {}, {}};
            if (binding.whole_object) {
                bind.single_obj = dir.tensor(binding.parts.front().object).id;
            } else {
                for (const auto& p : binding.parts) {
                    bind.parts.push_back({dir.tensor(p.object).id, p.begin, p.end});
                }
            }
            b.bindings.push_back(std::move(bind));
        }

        // Rebuild ple/key + ple/value with H_ple=512 (W4H=1024, H=256) and built-in BF16 table [64,32] x 4.
        constexpr std::uint64_t W4H = 1024;
        constexpr std::uint64_t H   = 256;
        auto add_named_bf16 = [&](const std::string& oid, std::vector<std::uint64_t> shape) {
            std::uint64_t elems = 1;
            for (auto d : shape) { elems *= d; }
            const auto bytes = elems * 2U;
            const auto off   = artifact::align_up(b.payload.size(), 256U, "wide ple");
            b.objs.push_back({oid, "tensor", std::move(shape), "bf16", "contiguous_le_v1", off,
                              bytes});
            b.payload.resize(off + bytes);
            return oid;
        };
        const auto pkv_oid = add_named_bf16("weight/ple_wide_kv", {W4H + H, 512});
        {
            const auto& obj = b.objs.back();
            std::uint32_t s = 12345U;
            for (std::size_t off = obj.offset; off < obj.offset + obj.bytes; off += 2U) {
                s               = s * 1664525U + 1013904223U;
                const float val = float(int(s >> 24) - 128) / 256.F;
                const auto w    = std::uint16_t(std::bit_cast<std::uint32_t>(val) >> 16);
                std::memcpy(b.payload.data() + off, &w, 2U);
            }
        }
        b.bindings.push_back({"text/layers/1/ple/key", "", {{pkv_oid, 0, W4H * 512}}});
        b.bindings.push_back(
            {"text/layers/1/ple/value", "", {{pkv_oid, W4H * 512, (W4H + H) * 512}}});

        std::vector<Qwen4SynthBuilder::PartRef> tparts;
        for (std::uint64_t s = 0; s < 4U; ++s) {
            const auto sid =
                add_named_bf16("weight/ple_wide_table/" + std::to_string(s), {64, 32});
            // Distinct built-in pattern (small positive values).
            const auto& obj = b.objs.back();
            for (std::size_t off = obj.offset; off < obj.offset + obj.bytes; off += 2U) {
                const std::uint16_t w = 0x3b00U; // ~0.002
                std::memcpy(b.payload.data() + off, &w, 2U);
            }
            tparts.push_back({sid, 0, 64 * 32});
        }
        b.bindings.push_back({"text/layers/1/ple/table", "", std::move(tparts)});

        for (const auto& [role, handle] : dir.component("text").resources) {
            auto bytes = r.read_object(handle);
            if (role == "ple_hash_controls") { base_controls = bytes; }
            b.add_resource(role, bytes);
        }
        b.add_model_uses();
        b.write_to(base_file.path, text_cfg);
    }

    auto write_companion = [&](const std::filesystem::path& path, QType qtype, QuantLayout layout,
                               const std::string& cfg_json,
                               const std::vector<std::byte>& controls,
                               bool include_controls = true, bool add_extra_binding = false) {
        Qwen4SynthBuilder b;
        Qwen4SynthBuilder::Bind bind{"text/layers/1/ple/table", "", {}};
        for (std::uint32_t s = 0; s < 4U; ++s) {
            const artifact::Shape shape{64, 32};
            const auto g    = weight_geometry(qtype, layout, shape);
            const auto name = "weight/ple_override/" + std::to_string(s);
            const auto off  = artifact::align_up(b.payload.size(), g.alignment, "override shard");
            b.objs.push_back({name, "tensor", shape, std::string(artifact::format_name(qtype)),
                              std::string(artifact::layout_name(layout)), off, g.bytes});
            bind.parts.push_back({name, 0, g.elements});
            b.payload.resize(off + g.bytes);
            auto* base = b.payload.data() + off;
            if (qtype == QType::NF4_G16_E4M3FN) {
                const float divisor = 1.0F;
                std::memcpy(base + g.matrix_scale_offset, &divisor, sizeof(divisor));
            }
            for (std::uint32_t r = 0; r < 64U; ++r) {
                const auto row = s * 64U + r;
                auto* p        = base + (g.rows_per_page ? weight_paged_row_offset(g, r)
                                                         : r * g.code_bytes_per_row);
                if (qtype == QType::BF16) {
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const float v = ((row + i) % 2U == 0U ? 1.0F : -1.0F) *
                                        (0.25F + static_cast<float>((row * 7U + i) % 13U) * 0.05F);
                        const auto w = std::uint16_t(std::bit_cast<std::uint32_t>(v) >> 16);
                        std::memcpy(p + 2U * i, &w, 2U);
                    }
                } else if (qtype == QType::NF4_G16_E4M3FN) {
                    for (std::uint32_t i = 0; i < 16U; ++i) {
                        p[i] = static_cast<std::byte>((row * 17U + i * 29U) & 0xffU);
                    }
                    for (std::uint32_t i = 0; i < 2U; ++i) {
                        p[16U + i] = static_cast<std::byte>(0x38U); // E4M3FN 1.0
                    }
                } else {
                    for (std::uint32_t i = 0; i < 32U; ++i) {
                        const auto code = static_cast<std::int8_t>(
                            static_cast<int>((row * 13U + i * 5U) % 201U) - 100);
                        p[i] = static_cast<std::byte>(code);
                    }
                    const std::uint16_t scale = 0x2c00U; // FP16 0.0625
                    std::memcpy(base + weight_scale_offset(g, r, 0), &scale, 2U);
                }
            }
        }
        b.bindings.push_back(std::move(bind));
        if (add_extra_binding) { b.bind_bf16("text/extra_tensor", {4, 4}); }
        if (include_controls) { b.add_resource("ple_hash_controls", controls); }
        b.write_to(path, cfg_json);
    };

    const std::string valid_cfg =
        R"({"architectures":["NInferTableOverride"],"model_type":"ninfer_table_override","override_kind":"ngram_table",)"
        R"("target_architecture":"Qwen4MoeForCausalLM","target_model_type":"qwen4_moe_text",)"
        R"("ple_layer_ids":[1],"ple_embed_dim":512,"ngram_size":3,"heads_per_ngram":8,)"
        R"("split_ngram_parts":4,"ple_shard_shape":[64,32]})";

    const TempArtifact q8_file{std::filesystem::temp_directory_path() /
                               ("q4_ovr_q8_" + pid + ".ninfer")};
    const TempArtifact bf16_file{std::filesystem::temp_directory_path() /
                                 ("q4_ovr_bf16_" + pid + ".ninfer")};
    const TempArtifact nf4_file{std::filesystem::temp_directory_path() /
                                ("q4_ovr_nf4_" + pid + ".ninfer")};
    write_companion(q8_file.path, QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, valid_cfg,
                    base_controls);
    write_companion(bf16_file.path, QType::BF16, QuantLayout::Contiguous, valid_cfg, base_controls);
    write_companion(nf4_file.path, QType::NF4_G16_E4M3FN, QuantLayout::RowPagedG16_4K, valid_cfg,
                    base_controls);

    // Companion override must NEVER be accepted as a base Qwen4 artifact.
    {
        artifact::Reader q8_reader(q8_file.path);
        CHECK_FALSE(is_qwen4_artifact(q8_reader));
    }

    auto run_probe_step = [](model::ModelInstance& inst) -> float {
        auto& backend      = inst.execution_backend();
        const auto& desc   = inst.descriptor();
        const auto& schema = desc.model_spec.context_schema;
        model::StepCommand cmd{};
        cmd.step_id = 1U;
        cmd.mode    = model::StepMode::Prefill;
        std::size_t cursor = 2U * schema.state_image.value().stride_bytes;
        const auto pages =
            (desc.effective_max_context_tokens + schema.block_tokens - 1U) / schema.block_tokens;
        for (const auto& track : schema.paged_tracks) {
            for (std::uint32_t pg = 0U; pg < pages; ++pg) {
                cmd.context_patch.device_page_writes.push_back({
                    .track_id     = track.track_id,
                    .table_row    = 0U,
                    .logical_page = pg,
                    .offset       = context::PageOffset256::from_bytes(cursor),
                });
                cursor += track.stride_bytes;
            }
        }
        model::SequenceStepWork w{};
        w.request_id              = 1U;
        w.seq_id                  = 1U;
        w.kind                    = model::SequenceWorkKind::Prefill;
        w.table_row               = 0U;
        w.token_offset            = 0U;
        w.token_count             = 6U;
        w.input_tokens            = {5, 19, 37, 53, 71, 89};
        w.ngram_history_ids       = {-1, -1};
        w.zero_init_state         = true;
        w.dst_state_offset        = 0U;
        w.sample                  = true;
        w.sampling.return_logprobs = true;
        w.sampling.top_logprobs    = 1U;
        cmd.work.push_back(std::move(w));
        const auto out = run_backend_step_blocking(backend, cmd);
        REQUIRE(out.size() == 1U);
        REQUIRE(out[0].token_logprobs.size() == 1U);
        CHECK(std::isfinite(out[0].token_logprobs[0].logprob));
        return out[0].token_logprobs[0].logprob;
    };

    const DeviceContext probe_dev(0);
    const bool is_uma = probe_dev.properties().memory_profile.shared_physical_memory;

    // 2. Verify Q8_G32_FP16, BF16, and NF4 companion overrides across Device, Host (discrete), Disk.
    struct FormatCase {
        const std::filesystem::path* path;
        const char* format_name;
    };
    const std::array<FormatCase, 3> fmt_cases{{
        {&q8_file.path, "q8_g32_fp16"},
        {&bf16_file.path, "bf16"},
        {&nf4_file.path, "nf4_g16_e4m3fn"},
    }};

    for (const auto& fc : fmt_cases) {
        CAPTURE(fc.format_name);
        float device_lp             = 0.0F;
        std::size_t device_w_bytes  = 0U;
        std::size_t disk_w_bytes    = 0U;
        for (const auto placement :
             {model::NgramPlacement::Device, model::NgramPlacement::Host,
              model::NgramPlacement::Disk}) {
            CAPTURE(placement);
            model::ModelLoadOptions opt{};
            opt.artifact_path          = base_file.path.string();
            opt.ngram_artifact_path    = fc.path->string();
            opt.ngram_placement        = placement;
            opt.max_batch_size         = 2U;
            opt.max_prefill_tokens     = 64U;
            opt.max_context_tokens     = 128U;
            opt.enable_graph           = false;
            opt.enable_vision          = false;
            opt.memory.kv_cache_budget = std::size_t{64} << 20;

            if (is_uma && placement == model::NgramPlacement::Host) {
                CHECK_THROWS_AS((void)create_qwen4_instance(opt), std::invalid_argument);
                continue;
            }
            auto inst        = create_qwen4_instance(opt);
            const auto& desc = inst->descriptor();
            CHECK(desc.ngram_format_name == fc.format_name);
            CHECK(desc.ngram_artifact_path == fc.path->string());
            CHECK(desc.ngram_table_bytes > 0U);
            CHECK(desc.ngram_placement_name == model::ngram_placement_name(placement));

            const float lp = run_probe_step(*inst);
            if (placement == model::NgramPlacement::Device) {
                device_lp      = lp;
                device_w_bytes = desc.weight_arena_bytes;
            } else {
                CHECK(lp == doctest::Approx(device_lp).epsilon(1e-3F));
                if (placement == model::NgramPlacement::Disk) {
                    disk_w_bytes = desc.weight_arena_bytes;
                }
            }
        }
        CHECK(device_w_bytes > disk_w_bytes);
    }

    // 3. Verify all manifest / controls rejection cases fail fast.
    auto expect_override_rejected = [&](const std::string& bad_cfg,
                                        const std::vector<std::byte>& bad_ctrl,
                                        bool inc_ctrl, bool extra_bind) {
        const TempArtifact bad{std::filesystem::temp_directory_path() /
                               ("q4_ovr_bad_" + pid + ".ninfer")};
        write_companion(bad.path, QType::Q8_G32_FP16, QuantLayout::RowPagedG32_4K, bad_cfg,
                        bad_ctrl, inc_ctrl, extra_bind);
        model::ModelLoadOptions opt{};
        opt.artifact_path          = base_file.path.string();
        opt.ngram_artifact_path    = bad.path.string();
        opt.ngram_placement        = model::NgramPlacement::Device;
        opt.max_batch_size         = 2U;
        opt.max_prefill_tokens     = 64U;
        opt.max_context_tokens     = 128U;
        opt.enable_graph           = false;
        opt.enable_vision          = false;
        opt.memory.kv_cache_budget = std::size_t{64} << 20;
        CHECK_THROWS_AS((void)create_qwen4_instance(opt), artifact::ArtifactError);
    };

    auto mutate_cfg = [&](const std::string& from, const std::string& to) {
        std::string out = valid_cfg;
        const auto pos  = out.find(from);
        REQUIRE(pos != std::string::npos);
        out.replace(pos, from.size(), to);
        return out;
    };

    // Wrong architecture / model_type / override_kind / target / shape / extra binding / controls.
    expect_override_rejected(mutate_cfg("NInferTableOverride", "WrongOverride"), base_controls, true, false);
    expect_override_rejected(mutate_cfg("ninfer_table_override", "wrong_type"), base_controls, true, false);
    expect_override_rejected(mutate_cfg("ngram_table", "other_table"), base_controls, true, false);
    expect_override_rejected(mutate_cfg("Qwen4MoeForCausalLM", "Qwen4ForCausalLM"), base_controls, true, false);
    expect_override_rejected(mutate_cfg("qwen4_moe_text", "qwen4_exp_text"), base_controls, true, false);
    expect_override_rejected(mutate_cfg("[64,32]", "[32,32]"), base_controls, true, false);
    expect_override_rejected(valid_cfg, base_controls, true, true);
    expect_override_rejected(valid_cfg, base_controls, false, false);
    auto tampered_controls = base_controls;
    tampered_controls[0] ^= std::byte{0x01};
    expect_override_rejected(valid_cfg, tampered_controls, true, false);

    // 4. Verify PP > 1 non-PLE-owner stage (stage 1) NEVER opens ngram_artifact_path.
    {
        auto plugin = std::make_shared<HeadStagePlugin>();
        comm::CommBackendRegistry::instance().register_plugin(plugin);
        model::ModelLoadOptions opt{};
        opt.artifact_path          = base_file.path.string();
        opt.ngram_artifact_path    = "/nonexistent/stage1-must-never-open.ninfer";
        opt.ngram_placement        = model::NgramPlacement::Device;
        opt.parallel.pp_size       = 2U;
        opt.rank                   = 1U;
        opt.comm_backend           = plugin->name();
        opt.max_batch_size         = 2U;
        opt.max_prefill_tokens     = 64U;
        opt.max_context_tokens     = 128U;
        opt.enable_graph           = false;
        opt.enable_vision          = false;
        opt.memory.kv_cache_budget = std::size_t{64} << 20;
        opt.endpoint_exchange      = [](auto, auto size, auto, auto payload, auto) {
            return std::vector<std::vector<std::byte>>(
                size, std::vector<std::byte>(payload.begin(), payload.end()));
        };
        normalize_qwen4_parallel_config(opt.artifact_path, opt.parallel);
        Qwen4InstanceState stage1(opt);
        CHECK_FALSE(stage1.weights.owns_ple_layer);
        CHECK(stage1.runtime_desc.ngram_format_name == "remote");
        CHECK(stage1.runtime_desc.ngram_placement_name == "device");
    }
}

TEST_CASE("Qwen4 PP2 cross-stage Causal DFlash2 relays features across Device and async split PLE") {
    using namespace std::chrono_literals;
    using namespace ninfer::distributed;
    using namespace ninfer::engine;

    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("qwen4_pp2_dflash2_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(file.path, /*is_moe=*/false, /*fused6_qsa=*/false,
                                          /*include_mtp=*/false, /*include_dflash2=*/true);
    runtime::register_builtin_models();

    const bool is_uma = DeviceContext(0).properties().memory_profile.shared_physical_memory;
    const auto split_placement =
        is_uma ? model::NgramPlacement::Disk : model::NgramPlacement::Host;

    struct RunResult {
        std::vector<TokenId> single_long;
        std::vector<TokenId> packed_short;
        std::vector<TokenId> packed_long;
    };

    auto run_engine = [&](bool pipeline, model::NgramPlacement ngram_placement) -> RunResult {
        auto make_opts = [&]() {
            auto opt                      = speculative_options(file);
            opt.speculative               = model::SpeculativeKind::DFlash;
            opt.draft_tokens              = 3U;
            opt.enable_warmup             = false;
            opt.enable_graph              = true;
            opt.enable_decode_overlap     = false;
            opt.enable_vision             = false;
            opt.max_batch_size            = 4U;
            opt.max_prefill_tokens        = 128U;
            opt.max_context_tokens        = 512U;
            opt.ngram_placement           = ngram_placement;
            opt.memory.kv_cache_budget    = 32U << 20;
            opt.kv_quant                  = model::KvQuantKind::Bf16;
            if (pipeline) {
                opt.comm_backend             = "synthetic_loopback";
                opt.parallel.pp_size         = 2U;
                opt.parallel.stage_layers    = {{0U, 2U}, {2U, 4U}};
                opt.parallel.rank_device_ids = {0, 0};
            }
            normalize_qwen4_parallel_config(opt.artifact_path, opt.parallel);
            return opt;
        };

        auto drive = [&](model::ModelInstance& instance, model::ExecutionBackend& backend) -> RunResult {
            auto cfg = runtime::build_engine_config(instance, {.min_pp_chunk_tokens = 128});
            EngineCore core(cfg, backend);

            auto make_req = [](int prompt_len, int seed_base) {
                RequestSpec spec{};
                spec.prompt_tokens.reserve(static_cast<std::size_t>(prompt_len));
                for (int i = 0; i < prompt_len; ++i) {
                    spec.prompt_tokens.push_back(static_cast<TokenId>((seed_base + i) % 120 + 1));
                }
                spec.max_output_tokens        = 10;
                spec.sampling.ignore_eos      = true;
                spec.sampling.temperature     = 0.0F;
                spec.sampling.return_logprobs = true;
                return spec;
            };

            auto steady_now_ns = [] {
                return std::chrono::duration_cast<std::chrono::nanoseconds>(
                           std::chrono::steady_clock::now().time_since_epoch())
                    .count();
            };

            auto drain_ids = [&](std::vector<model::RequestId> ids) {
                std::unordered_map<model::RequestId, std::vector<TokenId>> tokens;
                std::unordered_map<model::RequestId, bool> done;
                const auto limit = std::chrono::steady_clock::now() + 30s;
                while (std::chrono::steady_clock::now() < limit) {
                    (void)core.tick(steady_now_ns());
                    for (const auto& ev : core.poll_events()) {
                        INFO(ev.error);
                        REQUIRE(ev.error.empty());
                        for (auto tok : ev.new_tokens) { tokens[ev.request_id].push_back(tok); }
                        for (const auto& lp : ev.token_logprobs) {
                            CHECK(std::isfinite(lp.logprob));
                        }
                        if (ev.finished) { done[ev.request_id] = true; }
                    }
                    bool all_done = true;
                    for (auto id : ids) {
                        if (!done[id]) {
                            all_done = false;
                            break;
                        }
                    }
                    if (all_done) { break; }
                    std::this_thread::sleep_for(1ms);
                }
                for (auto id : ids) {
                    REQUIRE(done[id]);
                    REQUIRE(tokens[id].size() == 10U);
                }
                return tokens;
            };

            RunResult res{};
            // 1. Long single-seq prompt (80 > sliding_window=64 -> contiguous SWA tail clipping).
            const auto r_long = core.submit(make_req(80, 3));
            auto m1           = drain_ids({r_long});
            res.single_long   = std::move(m1[r_long]);

            // 2. Concurrent packed short (12) + long (76 > 64) prompts -> gather SWA clipping + B=2.
            const auto r_s = core.submit(make_req(12, 17));
            const auto r_l = core.submit(make_req(76, 41));
            auto m2        = drain_ids({r_s, r_l});
            res.packed_short = std::move(m2[r_s]);
            res.packed_long  = std::move(m2[r_l]);
            return res;
        };

        if (!pipeline) {
            auto instance = runtime::load_model_instance(make_opts());
            return drive(*instance, instance->execution_backend());
        }

        DistributedDriverConfig dcfg{};
        dcfg.bootstrap_port      = 0;
        dcfg.bootstrap_bind_host = "127.0.0.1";
        dcfg.local_device_ids    = {0, 0};
        dcfg.worker_binary       = MODEL_TEST_WORKER;
        dcfg.connect_timeout_ms  = 15000;
        dcfg.rank0_options       = make_opts();
        DistributedExecutionDriver driver(dcfg, runtime::load_model_instance);
        driver.on_execution_thread_start();
        return drive(*driver.local_instance(), driver);
    };

    const auto ref_dev  = run_engine(/*pipeline=*/false, model::NgramPlacement::Device);
    const auto pp_dev   = run_engine(/*pipeline=*/true, model::NgramPlacement::Device);
    const auto pp_split = run_engine(/*pipeline=*/true, split_placement);

    // PP=1 vs PP=2 execute identical layers and identical reduction order -> exact token parity.
    CHECK(pp_dev.single_long == ref_dev.single_long);
    CHECK(pp_dev.packed_short == ref_dev.packed_short);
    CHECK(pp_dev.packed_long == ref_dev.packed_long);

    CHECK(pp_split.single_long == ref_dev.single_long);
    CHECK(pp_split.packed_short == ref_dev.packed_short);
    CHECK(pp_split.packed_long == ref_dev.packed_long);
}

TEST_CASE("Qwen4 TP=2 shards DFlash2 feature_projection and matches TP=1 materialize and propose") {
    if (!ops::common::target_capabilities().has_hc_ple) { return; }

    struct TpPairExchange {
        struct Packet {
            comm::CollectiveCall call{};
            std::vector<std::byte> data;
        };
        std::promise<Packet> packets[2];
    };
    struct TpPairGroup final : comm::CollectiveGroup {
        comm::CommGroupCreateParams params;
        std::shared_ptr<std::mutex> mu;
        std::shared_ptr<std::unordered_map<model::GroupId, std::weak_ptr<TpPairExchange>>> waiting;

        TpPairGroup(
            const comm::CommGroupCreateParams& p, std::shared_ptr<std::mutex> m,
            std::shared_ptr<std::unordered_map<model::GroupId, std::weak_ptr<TpPairExchange>>> w)
            : params(p), mu(std::move(m)), waiting(std::move(w)) {}

        std::string_view backend_name() const noexcept override { return "qwen4_tp2_pair"; }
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
        void exchange(std::span<const comm::PeerTransfer>, const ExecutionView*,
                      comm::CommExecutionHint) override {
            throw std::logic_error("unexpected exchange");
        }
        void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                                 comm::CommExecutionHint) override {
            throw std::logic_error("unexpected variable all-to-all");
        }
        void enqueue(const comm::CollectiveCall& c, ConstMemorySpan src, MemorySpan dst,
                     const ExecutionView* exec, comm::CommExecutionHint) override {
            using Op         = comm::Collective;
            const auto local = (c.operation == Op::Broadcast && rank() != c.root)
                                   ? std::vector<std::byte>(src.bytes)
                                   : q4_download<std::byte>(src, *exec);
            std::shared_ptr<TpPairExchange> round;
            {
                std::lock_guard lock(*mu);
                round = (*waiting)[group_id()].lock();
                if (round) {
                    waiting->erase(group_id());
                } else {
                    round                  = std::make_shared<TpPairExchange>();
                    (*waiting)[group_id()] = round;
                }
            }
            auto peer = round->packets[1U - rank()].get_future();
            round->packets[rank()].set_value({c, local});
            if (peer.wait_for(std::chrono::seconds(15)) != std::future_status::ready) {
                throw std::runtime_error("qwen4_tp2_pair peer timeout");
            }
            const auto other = peer.get();
            if (other.call != c || local.size() != other.data.size()) {
                throw std::runtime_error("qwen4_tp2_pair collective mismatch");
            }
            std::array<std::vector<std::byte>, 2> packets{};
            packets[rank()]      = local;
            packets[1U - rank()] = other.data;

            std::vector<std::byte> out(dst.bytes);
            if (c.operation == Op::Broadcast) {
                out = packets[c.root];
            } else if (c.operation == Op::AllGather) {
                const std::size_t n = out.size() / 2U;
                std::memcpy(out.data(), packets[0].data(), n);
                std::memcpy(out.data() + n, packets[1].data(), n);
            } else if (c.operation == Op::AllReduce) {
                if (c.dtype == DType::BF16) {
                    for (std::size_t j = 0; j < out.size(); j += 2U) {
                        std::uint16_t w0 = 0, w1 = 0;
                        std::memcpy(&w0, packets[0].data() + j, 2U);
                        std::memcpy(&w1, packets[1].data() + j, 2U);
                        const auto sum = q4_bf16(decode_bf16(w0) + decode_bf16(w1));
                        std::memcpy(out.data() + j, &sum, 2U);
                    }
                } else if (c.dtype == DType::FP32) {
                    for (std::size_t j = 0; j < out.size(); j += 4U) {
                        float v0 = 0.F, v1 = 0.F;
                        std::memcpy(&v0, packets[0].data() + j, 4U);
                        std::memcpy(&v1, packets[1].data() + j, 4U);
                        const float sum = v0 + v1;
                        std::memcpy(out.data() + j, &sum, 4U);
                    }
                } else {
                    throw std::logic_error("qwen4_tp2_pair unsupported allreduce dtype");
                }
            } else {
                throw std::logic_error("qwen4_tp2_pair unsupported collective");
            }
            copy_bytes(dst, ConstMemorySpan{out.data(), out.size(), MemoryKind::Cpu}, *exec);
        }
    };
    struct TpPairPlugin final : comm::CommBackendPlugin {
        std::shared_ptr<std::mutex> mu = std::make_shared<std::mutex>();
        std::shared_ptr<std::unordered_map<model::GroupId, std::weak_ptr<TpPairExchange>>> waiting =
            std::make_shared<std::unordered_map<model::GroupId, std::weak_ptr<TpPairExchange>>>();
        std::string_view name() const noexcept override { return "qwen4_tp2_pair"; }
        int priority(const comm::CommGroupCreateParams& p) const noexcept override {
            return p.policy.backend_name == name() && p.description.members.size() == 2U ? 1 : -1;
        }
        std::unique_ptr<comm::CollectiveGroup>
        create_group(const comm::CommGroupCreateParams& p) const override {
            return std::make_unique<TpPairGroup>(p, mu, waiting);
        }
    };
    auto tp_plugin = std::make_shared<TpPairPlugin>();
    comm::CommBackendRegistry::instance().register_plugin(tp_plugin);

    const TempArtifact file{std::filesystem::temp_directory_path() /
                            ("qwen4_tp2_dflash2_" + std::to_string(::getpid()) + ".ninfer")};
    populate_full_qwen4_instance_artifact(
        file.path, /*is_moe=*/false, /*fused6_qsa=*/true, /*include_mtp=*/false,
        /*include_dflash2=*/true, [](Qwen4SynthBuilder& b) {
            auto set_norm_ones = [&](std::string_view name) {
                for (const auto& bd : b.bindings) {
                    if (bd.name != name) { continue; }
                    const std::string obj_id =
                        !bd.single_obj.empty() ? bd.single_obj
                                               : (bd.parts.empty() ? std::string{} : bd.parts[0].obj);
                    if (obj_id.empty()) { continue; }
                    for (const auto& obj : b.objs) {
                        if (obj.id != obj_id) { continue; }
                        const auto one_bf = q4_bf16(1.0F);
                        for (std::size_t off = obj.offset; off < obj.offset + obj.bytes; off += 2U) {
                            std::memcpy(b.payload.data() + off, &one_bf, sizeof(one_bf));
                        }
                    }
                }
            };
            set_norm_ones("dflash2/context_norm");
            set_norm_ones("dflash2/final_norm");
            set_norm_ones("dflash2/layers/0/attention/key_norm");
            set_norm_ones("dflash2/layers/0/attention/query_norm");
        });

    // 1. Sharding plan verification: TP=2 row-shards dflash2/feature_projection [256, 512] -> [128, 512].
    {
        artifact::Reader reader(file.path);
        const auto cfg = parse_config(reader);
        model::ParallelConfig pc{};
        pc.tp_size      = 2U;
        const auto topo = model::build_topology(pc);
        Qwen4LoadOptions lopts{};
        lopts.load_vision = false;
        lopts.load_mtp    = false;
        lopts.load_dflash = true;
        const auto splan  = build_sharding_plan(reader, cfg, topo, lopts);
        for (std::uint32_t r = 0; r < 2U; ++r) {
            const auto rplan = model::plan_rank_weights(splan.device_specs, topo, r);
            const auto it    = std::ranges::find_if(
                rplan.assignments,
                [](const auto& a) { return a.name == "dflash2/feature_projection"; });
            REQUIRE(it != rplan.assignments.end());
            CHECK(it->ownership == model::WeightOwnership::Sliced);
            CHECK(it->slice_axis == 0U);
            CHECK(it->local_shape == std::vector<std::uint64_t>{128U, 512U});
            REQUIRE(it->axis_slices.size() == 1U);
            CHECK(it->axis_slices[0].begin == r * 128U);
            CHECK(it->axis_slices[0].end == (r + 1U) * 128U);
        }
    }

    // 2. Runtime TP=2 vs TP=1 DFlash2 Prefill (materialize) + SpeculativeVerify (propose_block)
    //    agreement on BOTH ranks' materialized SWA K/V heads.
    auto make_opts = [&](std::uint32_t tp, std::uint32_t rank) {
        auto opt                   = speculative_options(file);
        opt.speculative            = model::SpeculativeKind::DFlash;
        opt.draft_tokens           = 3U;
        opt.enable_warmup          = false;
        opt.enable_graph           = false;
        opt.enable_decode_overlap  = false;
        opt.enable_vision          = false;
        opt.max_batch_size         = 2U;
        opt.max_prefill_tokens     = 128U;
        opt.max_context_tokens     = 256U;
        opt.ngram_placement        = model::NgramPlacement::Device;
        opt.memory.kv_cache_budget = 32U << 20;
        opt.kv_quant               = model::KvQuantKind::Bf16;
        if (tp > 1U) {
            opt.rank                     = rank;
            opt.comm_backend             = tp_plugin->name();
            opt.parallel.tp_size         = tp;
            opt.parallel.vocab_tp_size   = 1U;
            opt.parallel.rank_device_ids = {0, 0};
            opt.endpoint_exchange        = [](auto, auto sz, auto, auto payload, auto) {
                return std::vector<std::vector<std::byte>>(
                    sz, std::vector<std::byte>(payload.begin(), payload.end()));
            };
        }
        normalize_qwen4_parallel_config(opt.artifact_path, opt.parallel);
        return opt;
    };

    const std::vector<TokenId> prompt{9, 13, 21, 34, 55, 89, 11, 17, 29, 43};
    auto build_pre = [&](const model::ModelRuntimeDescriptor& desc) {
        model::StepCommand pre{};
        pre.step_id       = 1U;
        pre.flight_slot   = 0U;
        pre.mode          = model::StepMode::Prefill;
        pre.context_patch = make_synth_slot_patch(desc, 3U, 4U);
        model::SequenceStepWork w{};
        w.request_id        = 1U;
        w.seq_id            = 1U;
        w.table_row         = 0U;
        w.token_offset      = 0U;
        w.token_count       = static_cast<std::uint32_t>(prompt.size());
        w.input_tokens      = prompt;
        w.ngram_history_ids = {-1, -1};
        w.zero_init_state   = true;
        w.src_state_offset  = context::kInvalidByteOffset;
        w.dst_state_offset  = 0U;
        w.sample            = true;
        pre.work.push_back(std::move(w));
        return pre;
    };
    auto build_sv = [&](const model::ModelRuntimeDescriptor& desc, TokenId anchor) {
        const std::size_t st_stride =
            ((desc.model_spec.context_schema.device_state_bytes + 255U) / 256U) * 256U;
        model::StepCommand sv{};
        sv.step_id      = 2U;
        sv.flight_slot  = 0U;
        sv.mode         = model::StepMode::SpeculativeVerify;
        sv.verify_width = 4U;
        model::SequenceStepWork w{};
        w.request_id        = 1U;
        w.seq_id            = 1U;
        w.kind              = model::SequenceWorkKind::SpecVerify;
        w.table_row         = 0U;
        w.token_offset      = static_cast<std::uint32_t>(prompt.size());
        w.token_count       = 1U;
        w.input_tokens      = {anchor};
        w.ngram_history_ids = {prompt[prompt.size() - 2U], prompt.back()};
        w.zero_init_state   = false;
        w.src_state_offset  = 0U;
        w.dst_state_offset  = st_stride;
        w.draft_budget      = 3U;
        w.sample            = true;
        sv.work.push_back(std::move(w));
        return sv;
    };
    auto read_swa_field = [](Qwen4InstanceState& st, std::string_view name) {
        const auto exec  = st.dev_ctx.compute_view();
        const auto arena = st.zone3_device_arena.span();
        for (const auto& f : st.runtime_desc.model_spec.context_schema.state_image.value().fields) {
            if (f.spec.name == name) {
                return q4_download<std::uint16_t>(
                    arena.subspan(f.offset_bytes, f.spec.per_layer_bytes), exec);
            }
        }
        return std::vector<std::uint16_t>{};
    };

    // TP=1 reference
    Qwen4InstanceState ref(make_opts(1U, 0U));
    CHECK(ref.weights.dflash.feature_projection.weight.n == 256);
    const auto pre_ref = build_pre(ref.runtime_desc);
    const auto pr_out  = run_backend_step_blocking(*ref.gpu_backend, pre_ref);
    REQUIRE(pr_out.size() == 1U);
    REQUIRE(pr_out[0].generated_tokens.size() == 1U);
    const auto k_ref = read_swa_field(ref, "dflash_swa_k");
    const auto v_ref = read_swa_field(ref, "dflash_swa_v");
    REQUIRE(!k_ref.empty());
    REQUIRE(v_ref.size() == k_ref.size());
    const auto sv_ref = build_sv(ref.runtime_desc, pr_out[0].generated_tokens[0]);
    const auto sr_out = run_backend_step_blocking(*ref.gpu_backend, sv_ref);
    REQUIRE(sr_out.size() == 1U);
    CHECK(sr_out[0].proposed_drafts == 3U);

    // TP=2 in-process pair
    Qwen4InstanceState r0(make_opts(2U, 0U));
    Qwen4InstanceState r1(make_opts(2U, 1U));
    CHECK(r0.weights.dflash.feature_projection.weight.n == 128);
    CHECK(r1.weights.dflash.feature_projection.weight.n == 128);

    const auto pre_r0 = build_pre(r0.runtime_desc);
    const auto pre_r1 = build_pre(r1.runtime_desc);
    auto f_pre1 = std::async(std::launch::async, [&] {
        return run_backend_step_blocking(*r1.gpu_backend, pre_r1);
    });
    const auto p0_out = run_backend_step_blocking(*r0.gpu_backend, pre_r0);
    (void)f_pre1.get();
    REQUIRE(p0_out.size() == 1U);
    REQUIRE(p0_out[0].generated_tokens.size() == 1U);

    const std::size_t head_words   = k_ref.size() / 2U;
    const std::size_t active_words = prompt.size() * 64U;
    std::array<Qwen4InstanceState*, 2> ranks{&r0, &r1};
    double k_dot = 0, k1_sq = 0, k2_sq = 0, v_dot = 0, v1_sq = 0, v2_sq = 0;
    float max_k_err = 0.0F, max_v_err = 0.0F;
    for (std::size_t r = 0; r < 2U; ++r) {
        const auto kr = read_swa_field(*ranks[r], "dflash_swa_k");
        const auto vr = read_swa_field(*ranks[r], "dflash_swa_v");
        REQUIRE(kr.size() == head_words);
        REQUIRE(vr.size() == head_words);
        for (std::size_t i = 0; i < active_words; ++i) {
            const float k1 = decode_bf16(k_ref[r * head_words + i]);
            const float k2 = decode_bf16(kr[i]);
            const float v1 = static_cast<float>(std::bit_cast<_Float16>(v_ref[r * head_words + i]));
            const float v2 = static_cast<float>(std::bit_cast<_Float16>(vr[i]));
            CHECK(std::isfinite(k2));
            CHECK(std::isfinite(v2));
            k_dot += double(k1) * k2;
            k1_sq += double(k1) * k1;
            k2_sq += double(k2) * k2;
            v_dot += double(v1) * v2;
            v1_sq += double(v1) * v1;
            v2_sq += double(v2) * v2;
            max_k_err = std::max(max_k_err, std::abs(k1 - k2));
            max_v_err = std::max(max_v_err, std::abs(v1 - v2));
        }
    }
    const double k_cos = k_dot / std::sqrt(k1_sq * k2_sq + 1e-30);
    const double v_cos = v_dot / std::sqrt(v1_sq * v2_sq + 1e-30);
    CHECK(k_cos > 0.999);
    CHECK(v_cos > 0.999);
    CHECK(max_k_err < 6.0e-2F);
    CHECK(max_v_err < 6.0e-2F);

    const auto sv_r0 = build_sv(r0.runtime_desc, p0_out[0].generated_tokens[0]);
    const auto sv_r1 = build_sv(r1.runtime_desc, p0_out[0].generated_tokens[0]);
    auto f_sv1 = std::async(std::launch::async, [&] {
        return run_backend_step_blocking(*r1.gpu_backend, sv_r1);
    });
    const auto s0_out = run_backend_step_blocking(*r0.gpu_backend, sv_r0);
    (void)f_sv1.get();
    REQUIRE(s0_out.size() == 1U);
    CHECK(s0_out[0].proposed_drafts == 3U);
    CHECK(!s0_out[0].generated_tokens.empty());
}
