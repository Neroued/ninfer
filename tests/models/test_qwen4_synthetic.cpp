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
