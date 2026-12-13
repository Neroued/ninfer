#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include <doctest.h>

#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/schema.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"
#include "qwen4/config.h"
#include "qwen4/context_schema.h"
#include "qwen4/expert_priority.h"
#include "qwen4/ple/parameters.h"
#include "qwen4/sharding.h"
#include "qwen4/weights.h"

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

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

    void write_to(const std::filesystem::path& path, const std::string& text_cfg_json,
                  const std::string& extra_components = "") {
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
        json += "}}";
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
        json += R"(},"uses":[],"metadata":{"name":"synthetic-qwen4"}})";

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

    b.write_to(path, cfg_json);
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
        CHECK(cfg.text.ple.has_value());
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
            CHECK(rplan.omitted_count == 2U); // Exactly 2 non-local PLE shards omitted!

            // Verify real artifact::build_rank_tensor_requests compiles every planned tensor cleanly!
            std::unordered_map<std::string, artifact::Shape> lshapes;
            for (const auto& sp : splan.device_specs) { lshapes.emplace(sp.name, sp.global_shape); }
            const auto tplan = artifact::build_rank_tensor_requests(
                reader, rplan, MemoryKind::Device, 0, artifact::HostAccess::CpuOnly,
                &splan.device_composites, &lshapes);
            CHECK(tplan.omitted_count == 2U);
            CHECK(tplan.requests.size() == splan.device_specs.size() - 2U);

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

TEST_CASE("Qwen4 PLE placement policy follows physical memory boundaries across UMA and discrete multi-GPU") {
    const TempArtifact f{std::filesystem::temp_directory_path() /
                         ("synth_qwen4_ple_pol_" + std::to_string(::getpid()) + ".ninfer")};
    populate_minimal_qwen4_artifact(f.path, /*is_moe=*/true, /*fused6_qsa=*/true);

    artifact::Reader reader(f.path);
    const auto cfg        = parse_config(reader);
    const auto res        = load_embedded_resources(reader);
    const auto ple_params = ple::load_lookup_parameters(reader, cfg.text, res.ple_hash_controls);

    // 8-GPU single-node discrete topology (e.g. 8x ivcore30 or 8x H200 with ADP=4, AttnTP=2)
    model::ParallelConfig pcfg{};
    pcfg.tp_size        = 8U;
    pcfg.adp_size       = 4U;
    pcfg.ranks_per_node = 8U;
    const auto topo     = model::build_topology(pcfg);
    const auto dev_sh   = ple::compute_device_shard_assignment(cfg.text, topo, 0, 4U);
    const auto node_sh  = ple::compute_node_sharing_info(cfg.text, topo, 0);

    // Under ADP=4, AttnTP=2: Device PLE shards across AttnTP (size 2), while Host PLE shares 1x across all 8 ranks on node!
    CHECK(dev_sh.group_size == 2U);
    CHECK(node_sh.node_ple_ranks == 8U);
    CHECK(node_sh.is_node_ple_loader);

    // UMA rejects explicit Host fail-fast; Auto picks Device when headroom fits, else Disk.
    {
        ple::PlePlacementBudgetInput b{};
        b.requested                   = model::PlePlacement::Host;
        b.shared_physical_memory      = true;
        b.device_available_for_ple    = 1ULL << 30;
        b.node_host_available_bytes   = 1ULL << 30;
        b.per_rank_host_staging_budget = 1ULL << 28;
        b.max_step_tokens             = 64;
        CHECK_THROWS_AS((void)ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b),
                        std::invalid_argument);

        b.requested                = model::PlePlacement::Auto;
        b.device_available_for_ple = 0; // Force fallback on UMA -> Disk (never Host!)
        const auto d_uma           = ple::resolve_ple_placement(ple_params, dev_sh, node_sh, b);
        CHECK(d_uma.placement == ple::ResolvedPlacement::Disk);
    }

    // Discrete 8-GPU node: Auto falls back Device -> Host (1x node-shared, valid on world_size > 1!) -> Disk.
    {
        ple::PlePlacementBudgetInput b{};
        b.requested                    = model::PlePlacement::Auto;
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
    const auto read = [&] {
        copy_bytes_async(actual.span(), view.embedding.const_memory_span(), compute);
    };
    if (replay) {
        graph.capture(compute, [&] {
            view.ready_event->wait_external(compute);
            read();
        });
        graph.launch(compute);
    } else {
        view.ready_event->wait(compute);
        read();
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
                check_ple_embedding(dev, *driver, ref, 23);
                check_ple_embedding(dev, *driver, ref, 9);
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
        auto plugin = offload ? comm::make_local_offload_moe_plugin()
                              : comm::make_local_resident_moe_plugin();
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
        ops::ngram_embedding_lookup(in.token_ids, in.batch, tail(in), hash, cfg.text.eos, shards,
                                    emb, exec);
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
                                    cfg.text.eos, shards, emb, exec);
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

    Weight make(int rows, int cols, const auto& value) {
        const std::vector<std::uint64_t> shape{static_cast<std::uint64_t>(rows),
                                               static_cast<std::uint64_t>(cols)};
        const auto geom = weight_geometry(QType::BF16, QuantLayout::Contiguous, shape);
        auto& mem       = buffers.emplace_back(exec.device_id(), geom.bytes);
        std::vector<std::uint16_t> words(rows * cols);
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) words[r * cols + c] = q4_bf16(value(r, c));
        q4_upload(mem.span(), words, exec);
        const WeightParent parent{geom, MemoryKind::Device, exec.device_id(), mem.data(), {}};
        return native_weight({shape, {{&parent, 0, geom.elements}}});
    }
};

std::string q4_byte_tokenizer() {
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
                return as_dense(matrices.make(1, n, [&](int, int) { return val; })).view({n});
            };
            vit.patch_embedding      = matrices.make(64, vision.patch_width(), zero);
            vit.patch_embedding_bias = bias(64);
            vit.position_embedding   = as_dense(matrices.make(16, 64, zero)).view({64, 16});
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
            Qwen4VisionRunner runner(cfg, w, store, {}, &pool);
            DeviceBuffer storage(0, runner.workspace_bytes(4, 4)), embeddings(0, 4 * 256 * 2);
            WorkspaceArena ws(storage.span());
            PinnedHostBuffer staging;
            row.multimodal_slices = result.slices;
            for (int chunk = 0; chunk < 2; ++chunk) {
                row.token_offset = 4 * chunk;
                row.input_tokens.assign(result.expanded_tokens.begin() + row.token_offset,
                                        result.expanded_tokens.begin() + row.token_offset + 4);
                auto output    = runner.prepare({&row, 1}, staging, ws, exec);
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
            CHECK(pool.stats().misses == 1);
            CHECK(pool.stats().hits == 1);
            CHECK(pool.stats().pinned_entries == 0);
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
    row.ple_token_ids    = {12, 13};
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
    auto configs =
        q4_download<ops::SamplingConfig>({reinterpret_cast<const std::byte*>(s.sampling_configs),
                                          sizeof(ops::SamplingConfig), MemoryKind::Device, 0},
                                         exec);
    CHECK(configs.front().seed == 401);
    CHECK(configs.front().mask.vocab_begin == 64);
    CHECK(configs.front().mask.stride == 2);
    REQUIRE(configs.front().mask.words != nullptr);
    CHECK(
        q4_download<std::uint32_t>({reinterpret_cast<const std::byte*>(configs.front().mask.words),
                                    24, MemoryKind::Device, 0},
                                   exec) == std::vector<std::uint32_t>{0x100, 0, 0, 0, 0, 0});
    dev.synchronize(StreamDomain::Compute);
}
} // namespace

namespace {

TEST_CASE("Qwen4 MTP pairs carry exact index tails through ragged chunks, drafts and verify "
          "checkpoints") {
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
        }
        weights.vocab_shard_begin = begin;
        weights.vocab_shard_rows  = 256;
        weights.draft_token_embedding =
            matrices.make(256, H, [](int r, int) { return r % 2 ? -1.F : 1.F; });
        const auto head = [&](int winner) {
            return matrices.make(256, H, [&](int r, int) {
                return r == winner ? 1.F : (r == winner + 1 ? -1.F : 0.F);
            });
        };
        weights.output_head.weight = head(3);
        REQUIRE(weights.proposal.loaded);
        CHECK_FALSE(weights.proposal.indexed);
        weights.proposal.head.weight = head(5);
        if (offload) weights.proposal.loaded = false;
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
            rows[i].src_state_offset = rows[i].dst_state_offset;
            rows[i].token_offset     = rows[i].input_tokens.size();
            rows[i].input_tokens     = {64 + i};
            rows[i].draft_budget     = i == 0 ? 3 : 1;
        }
        const std::array caps{
            model::SpecCaptureTarget{.work_index = 0, .cap_cols = 1, .dst_state_offset = 5 << 20},
            model::SpecCaptureTarget{.work_index = 0, .cap_cols = 2, .dst_state_offset = 6 << 20},
            model::SpecCaptureTarget{.work_index = 1, .cap_cols = 2, .dst_state_offset = 7 << 20}};
        auto verify = meta.stage_batched(rows, 4, exec, {.captures = caps});
        Tensor drafts(drafts_mem.span(), DType::I32, {3, 2});
        for (auto mode : {model::ProposalHeadMode::Optimized, model::ProposalHeadMode::Full}) {
            CAPTURE(mode);
            mtp.propose_chain(verify, ctx, verify.anchors, mode, drafts, ws, exec);
            dev.synchronize(StreamDomain::Compute);
            const auto ids   = q4_download<int>(drafts.const_memory_span(), exec);
            const int winner = begin + (mode == model::ProposalHeadMode::Full || offload ? 3 : 5);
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
        CHECK(ws.used_bytes() == 0);
    }
}
} // namespace
