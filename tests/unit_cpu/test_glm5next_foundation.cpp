#include <doctest.h>

#include "common/step_meta.h"
#include "common/memory_setup.h"
#include "glm5next/config.h"
#include "glm5next/context_schema.h"
#include "glm5next/sharding.h"
#include "qwen3_5/sharding.h"
#include "qwen4/sharding.h"
#include "ninfer/artifact/binder.h"
#include "ninfer/artifact/formats.h"
#include "ninfer/artifact/framing.h"
#include "ninfer/artifact/materializer.h"
#include "ninfer/artifact/reader.h"
#include "ninfer/artifact/sharding_adapter.h"
#include "ninfer/core/device.h"
#include "ninfer/core/weight_view.h"
#include "ninfer/model/remap.h"
#include "ninfer/model/sharding.h"
#include "ninfer/model/topology.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::models::glm5next;

void write_u64_le(std::byte* dst, std::uint64_t v) {
    for (unsigned i = 0; i < 8U; ++i) {
        dst[i] = static_cast<std::byte>((v >> (8U * i)) & 0xFFU);
    }
}

void write_f32_le(std::byte* dst, float v) {
    const auto u = std::bit_cast<std::uint32_t>(v);
    for (unsigned i = 0; i < 4U; ++i) {
        dst[i] = static_cast<std::byte>((u >> (8U * i)) & 0xFFU);
    }
}

void write_u16_le(std::byte* dst, std::uint16_t v) {
    dst[0] = static_cast<std::byte>(v & 0xFFU);
    dst[1] = static_cast<std::byte>((v >> 8U) & 0xFFU);
}

std::uint16_t read_u16_le(const std::byte* src) {
    return static_cast<std::uint16_t>(std::to_integer<std::uint16_t>(src[0]) |
                                      (std::to_integer<std::uint16_t>(src[1]) << 8U));
}

enum class RecipeKind {
    RecipeA_Fused5Way_Nvfp4Batched, // Mirrors glm5_3_flash.ninfer
    RecipeB_Split23_41_Csf32_Mxfp8, // Mirrors glm5_3_flash_fp4_local.ninfer
    RecipeC_Individual5Way,         // All 5 MLA prepare weights in separate objects
};

struct ArtifactOptions {
    std::uint32_t routed_experts = 4;
    RecipeKind recipe             = RecipeKind::RecipeA_Fused5Way_Nvfp4Batched;
    bool include_mtp              = true;
    bool include_dflash2          = true;
    bool include_vision           = true;
    bool include_proposal         = true;
    bool proposal_indexed         = false;
    bool include_dflash1_instead  = false;
    bool vision_patch_mismatch    = false;
    std::string text_eos_json     = "15";       // scalar or array JSON literal
    std::string gen_eos_json      = "[15, 20]"; // empty = omit generation_config.json
    std::string text_override_key{};
    std::string text_override_val{};
    std::string mtp_override_key{};
    std::string mtp_override_val{};
    bool transpose_kda_conv         = false;
    bool dflash2_feature_proj_nvfp4 = false;
};

struct ArtifactBuilder {
    struct TensorEntry {
        std::string id;
        std::vector<std::uint64_t> shape;
        QType format;
        QuantLayout layout;
        std::optional<std::uint64_t> exception_count;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct ResourceEntry {
        std::string id;
        std::uint64_t offset = 0;
        std::uint64_t bytes  = 0;
    };
    struct BindingPart {
        std::string object;
        std::uint64_t begin = 0;
        std::uint64_t end   = 0;
    };
    struct BindingEntry {
        std::string name;
        std::string whole_object;
        std::vector<BindingPart> parts;
    };
    struct UseEntry {
        std::string param;
        std::string input;
        std::string policy;
        std::string aux_role;
        std::string aux_object;
    };

    std::vector<std::byte> payload;
    std::vector<TensorEntry> tensors;
    std::vector<ResourceEntry> resources;
    std::vector<BindingEntry> bindings;
    std::vector<UseEntry> uses;

    std::uint64_t reserve_bytes(std::uint64_t n, std::uint64_t align = 256U) {
        const std::uint64_t off = artifact::align_up(payload.size(), align, "payload align");
        payload.resize(static_cast<std::size_t>(off + n), std::byte{0});
        return off;
    }

    std::string add_tensor(std::string id, std::vector<std::uint64_t> shape, QType format,
                           QuantLayout layout, std::optional<std::uint64_t> exc = std::nullopt,
                           const std::vector<std::byte>* custom_bytes = nullptr) {
        const auto geom = weight_geometry(format, layout, shape, {exc});
        const auto off  = reserve_bytes(geom.bytes, std::max<std::uint64_t>(256U, geom.alignment));
        if (custom_bytes != nullptr) {
            if (custom_bytes->size() != geom.bytes) {
                throw std::logic_error("custom_bytes size mismatch for " + id);
            }
            std::memcpy(payload.data() + off, custom_bytes->data(), custom_bytes->size());
        } else {
            // Initialize matrix_scales (for NVFP4 / CSF32) to valid positive 1.0F.
            if (geom.matrix_scale_count > 0U) {
                for (std::uint64_t m = 0; m < geom.matrix_scale_count; ++m) {
                    write_f32_le(payload.data() + off + geom.matrix_scale_offset + 4U * m, 1.0F);
                }
            }
        }
        tensors.push_back(TensorEntry{id, std::move(shape), format, layout, exc, off, geom.bytes});
        return id;
    }

    std::string add_f32_scales(std::string id, const std::vector<float>& vals) {
        std::vector<std::byte> raw(vals.size() * 4U);
        for (std::size_t i = 0; i < vals.size(); ++i) { write_f32_le(raw.data() + 4U * i, vals[i]); }
        return add_tensor(std::move(id), {vals.size()}, QType::FP32, QuantLayout::Contiguous,
                          std::nullopt, &raw);
    }

    std::string add_resource(std::string id, std::string_view text) {
        const auto off = reserve_bytes(text.size(), 256U);
        if (!text.empty()) { std::memcpy(payload.data() + off, text.data(), text.size()); }
        resources.push_back(ResourceEntry{id, off, text.size()});
        return id;
    }

    void bind_whole(std::string name, std::string obj) {
        bindings.push_back(BindingEntry{std::move(name), std::move(obj), {}});
    }

    void bind_part(std::string name, std::string obj, std::uint64_t begin, std::uint64_t end) {
        bindings.push_back(BindingEntry{std::move(name), {}, {{std::move(obj), begin, end}}});
    }

    void bind_parts(std::string name, std::vector<BindingPart> parts) {
        bindings.push_back(BindingEntry{std::move(name), {}, std::move(parts)});
    }

    void add_use(std::string param, std::string input, std::string policy = "A16Only",
                 std::string aux_role = {}, std::string aux_obj = {}) {
        uses.push_back(UseEntry{std::move(param), std::move(input), std::move(policy),
                                std::move(aux_role), std::move(aux_obj)});
    }

    void write_to(const std::filesystem::path& path, const std::string& components_json) {
        const std::uint64_t payload_total =
            artifact::align_up(std::max<std::size_t>(payload.size(), 256U), 4096U, "payload total");
        payload.resize(static_cast<std::size_t>(payload_total), std::byte{0});

        std::ostringstream js;
        js << R"({"files":[{"path":null,"payload_bytes":)" << payload_total << R"(}],"objects":[)";
        bool first = true;
        auto emit_sep = [&]() {
            if (!first) { js << ','; }
            first = false;
        };
        // Emit objects strictly sorted by offset (schema requirement).
        struct ObjRef {
            bool is_tensor;
            std::size_t idx;
            std::uint64_t offset;
        };
        std::vector<ObjRef> order;
        order.reserve(tensors.size() + resources.size());
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            order.push_back({true, i, tensors[i].offset});
        }
        for (std::size_t i = 0; i < resources.size(); ++i) {
            order.push_back({false, i, resources[i].offset});
        }
        std::sort(order.begin(), order.end(),
                  [](const ObjRef& a, const ObjRef& b) { return a.offset < b.offset; });

        for (const auto& o : order) {
            emit_sep();
            if (o.is_tensor) {
                const auto& t = tensors[o.idx];
                js << R"({"id":")" << t.id << R"(","kind":"tensor","shape":[)";
                for (std::size_t d = 0; d < t.shape.size(); ++d) {
                    if (d > 0) { js << ','; }
                    js << t.shape[d];
                }
                js << R"(],"format":")" << artifact::format_name(t.format) << R"(","layout":")"
                   << artifact::layout_name(t.layout) << R"(","offset":)" << t.offset
                   << R"(,"bytes":)" << t.bytes;
                if (t.exception_count.has_value()) {
                    js << R"(,"layout_parameters":{"exception_count":)" << *t.exception_count
                       << "}";
                }
                js << "}";
            } else {
                const auto& r = resources[o.idx];
                js << R"({"id":")" << r.id
                   << R"(","kind":"resource","encoding":"raw_bytes_v1","offset":)" << r.offset
                   << R"(,"bytes":)" << r.bytes << "}";
            }
        }
        js << R"(],"components":)" << components_json << R"(,"bindings":{)";
        for (std::size_t i = 0; i < bindings.size(); ++i) {
            if (i > 0) { js << ','; }
            const auto& b = bindings[i];
            js << '"' << b.name << R"(":)";
            if (!b.whole_object.empty()) {
                js << R"({"object":")" << b.whole_object << R"("})";
            } else {
                js << R"({"parts":[)";
                for (std::size_t j = 0; j < b.parts.size(); ++j) {
                    if (j > 0) { js << ','; }
                    js << R"({"object":")" << b.parts[j].object << R"(","range":[)"
                       << b.parts[j].begin << ',' << b.parts[j].end << "]}";
                }
                js << "]}";
            }
        }
        js << R"(},"uses":[)";
        for (std::size_t i = 0; i < uses.size(); ++i) {
            if (i > 0) { js << ','; }
            const auto& u = uses[i];
            js << R"({"parameter":")" << u.param << R"(","input":")" << u.input
               << R"(","activation_policy":")" << u.policy << '"';
            if (!u.aux_role.empty()) {
                js << R"(,"auxiliaries":{")" << u.aux_role << R"(":{"object":")" << u.aux_object
                   << R"("}})";
            }
            js << "}";
        }
        js << R"(],"metadata":{"name":"glm5next-synthetic"}})";

        const std::string json_str = js.str();
        std::array<std::byte, 32> header{};
        std::copy(artifact::kEntryMagic.begin(), artifact::kEntryMagic.end(), header.begin());
        write_u64_le(header.data() + 8, json_str.size());
        for (std::size_t i = 0; i < 16U; ++i) {
            header[16U + i] = static_cast<std::byte>(0x50U + i);
        }

        const auto payload_start = artifact::align_up(32U + json_str.size(),
                                                      artifact::kPayloadAlignment, "ps");
        std::vector<std::byte> file_buf(static_cast<std::size_t>(payload_start + payload_total),
                                        std::byte{0});
        std::memcpy(file_buf.data(), header.data(), header.size());
        std::memcpy(file_buf.data() + 32U, json_str.data(), json_str.size());
        std::memcpy(file_buf.data() + payload_start, payload.data(), payload.size());

        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(file_buf.data()),
                  static_cast<std::streamsize>(file_buf.size()));
    }
};

struct SyntheticGlm5NextArtifact {
    std::filesystem::path dir;
    std::filesystem::path entry;

    // Small self-consistent GLM5Next dimensions (divisible by 128 and parallel sizes up to 4).
    static constexpr std::uint32_t kH           = 256;
    static constexpr std::uint32_t kV           = 512;
    static constexpr std::uint32_t kDenseI      = 256;
    static constexpr std::uint32_t kStreams     = 4;
    static constexpr std::uint32_t kKdaHeads    = 4;
    static constexpr std::uint32_t kKdaHeadDim  = 128;
    static constexpr std::uint32_t kKdaConvW    = 4;
    static constexpr std::uint32_t kKdaLowrank  = 64;
    static constexpr std::uint32_t kMlaHeads    = 4;
    static constexpr std::uint32_t kMlaDq       = 128;
    static constexpr std::uint32_t kMlaDv       = 128;
    static constexpr std::uint32_t kMlaRq       = 256;
    static constexpr std::uint32_t kMlaDc       = 256;
    static constexpr std::uint32_t kMlaHi       = 4;
    static constexpr std::uint32_t kMlaDi       = 128;
    static constexpr std::uint32_t kMlaPool     = 4;
    static constexpr std::uint32_t kMlaTopk     = 32;
    static constexpr std::uint32_t kMoeTopK     = 2;
    static constexpr std::uint32_t kMoeIr       = 128;
    static constexpr std::uint32_t kMoeShared   = 1;
    static constexpr std::uint32_t kMoeGroups   = 2;
    static constexpr std::uint32_t kMoeTopkGrp  = 1;
    static constexpr std::uint32_t kDfLayers    = 2;
    static constexpr std::uint32_t kDfHq        = 8;
    static constexpr std::uint32_t kDfHk        = 4;
    static constexpr std::uint32_t kDfD         = 64;
    static constexpr std::uint32_t kDfI         = 128;
    static constexpr std::uint32_t kDfWindow    = 256;
    static constexpr std::uint32_t kDfConvG     = 32;
    static constexpr std::uint32_t kDfSelRank   = 32;
    static constexpr std::uint32_t kDfSelTopK   = 8;
    static constexpr std::uint32_t kVisDepth    = 2;
    static constexpr std::uint32_t kVisH        = 128;
    static constexpr std::uint32_t kVisHeads    = 4;
    static constexpr std::uint32_t kVisI        = 256;
    static constexpr std::uint32_t kVisPatch    = 14;
    static constexpr std::uint32_t kVisTPatch   = 2;
    static constexpr std::uint32_t kVisMerge    = 2;
    static constexpr std::uint32_t kVisMergerI  = 128;

    static std::uint64_t next_id() {
        static std::uint64_t counter = 0;
        return ++counter;
    }

    explicit SyntheticGlm5NextArtifact(const ArtifactOptions& opt = {}) {
        dir = std::filesystem::temp_directory_path() /
              ("ninfer_glm5next_test_" + std::to_string(static_cast<long>(::getpid())) + "_" +
               std::to_string(next_id()));
        std::filesystem::create_directories(dir);
        entry = dir / "glm5next.ninfer";

        const auto kMoeE = opt.routed_experts;
        ArtifactBuilder b;

        auto bind_bf16 = [&](const std::string& name, std::vector<std::uint64_t> shape,
                             const std::vector<std::byte>* custom = nullptr) {
            const auto obj = b.add_tensor("obj/" + name, std::move(shape), QType::BF16,
                                          QuantLayout::Contiguous, std::nullopt, custom);
            b.bind_whole(name, obj);
        };
        auto bind_fp32 = [&](const std::string& name, std::vector<std::uint64_t> shape) {
            const auto obj = b.add_tensor("obj/" + name, std::move(shape), QType::FP32,
                                          QuantLayout::Contiguous);
            b.bind_whole(name, obj);
        };

        // 1. Embeddings, final norm, output head, proposal head
        bind_bf16("text/token_embedding", {kV, kH});
        bind_bf16("text/final_norm", {kH});
        bind_bf16("text/output_head", {kV, kH});
        b.add_use("text/output_head", "text/final_hidden", "A16Only");

        if (opt.include_proposal) {
            const auto p_obj = b.add_tensor("obj/proposal/head", {kV, kH}, QType::Q4_G64_FP16,
                                            QuantLayout::RowSplit);
            b.bind_whole("proposal/head", p_obj);
            if (opt.include_mtp) { b.add_use("proposal/head", "mtp/final_hidden", "A16Only"); }
            if (opt.include_dflash2) {
                b.add_use("proposal/head", "dflash2/final_hidden", "A16Only");
            }
        }

        auto add_mhc = [&](const std::string& p) {
            const std::uint64_t cw = kStreams * (kStreams + 2U);
            const std::uint64_t rw = kStreams * kH;
            bind_bf16(p + "projection", {cw, rw});
            bind_fp32(p + "base", {cw});
            bind_fp32(p + "scale", {3U});
        };

        auto add_kda = [&](const std::string& prefix) {
            const std::string k     = prefix + "kda/";
            const std::uint64_t W   = kKdaHeads * kKdaHeadDim;
            const std::uint64_t Cc  = 3U * W;
            const std::string in    = prefix + "attention_input";

            // Packed qkv in one BF16 object
            const auto qkv_obj =
                b.add_tensor("obj/" + k + "qkv", {3U * W, kH}, QType::BF16, QuantLayout::Contiguous);
            b.bind_part(k + "query", qkv_obj, 0U, W * kH);
            b.bind_part(k + "key", qkv_obj, W * kH, 2U * W * kH);
            b.bind_part(k + "value", qkv_obj, 2U * W * kH, 3U * W * kH);
            b.add_use(k + "query", in, "A16Only");
            b.add_use(k + "key", in, "A16Only");
            b.add_use(k + "value", in, "A16Only");

            if (opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched) {
                // Fused control {beta, forget_a, gate_a}
                const auto ctrl_obj = b.add_tensor("obj/" + k + "ctrl",
                                                   {kKdaHeads + 2U * kKdaLowrank, kH}, QType::BF16,
                                                   QuantLayout::Contiguous);
                const std::uint64_t e0 = kKdaHeads * kH;
                const std::uint64_t e1 = e0 + kKdaLowrank * kH;
                const std::uint64_t e2 = e1 + kKdaLowrank * kH;
                b.bind_part(k + "beta", ctrl_obj, 0U, e0);
                b.bind_part(k + "forget_a", ctrl_obj, e0, e1);
                b.bind_part(k + "gate_a", ctrl_obj, e1, e2);
            } else {
                // Independent control objects (different formats: beta BF16, forget_a/gate_a MXFP8)
                bind_bf16(k + "beta", {kKdaHeads, kH});
                const auto fa_obj = b.add_tensor("obj/" + k + "forget_a", {kKdaLowrank, kH},
                                                 QType::MXFP8, QuantLayout::RowGroupScale);
                const auto ga_obj = b.add_tensor("obj/" + k + "gate_a", {kKdaLowrank, kH},
                                                 QType::MXFP8, QuantLayout::RowGroupScale);
                b.bind_whole(k + "forget_a", fa_obj);
                b.bind_whole(k + "gate_a", ga_obj);
            }
            b.add_use(k + "beta", in, "A16Only");
            b.add_use(k + "forget_a", in,
                      opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched ? "A16Only"
                                                                               : "AllowA8");
            b.add_use(k + "gate_a", in,
                      opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched ? "A16Only"
                                                                               : "AllowA8");

            bind_bf16(k + "forget_b", {W, kKdaLowrank});
            bind_bf16(k + "gate_b", {W, kKdaLowrank});
            b.add_use(k + "forget_b", k + "forget_lowrank", "A16Only");
            b.add_use(k + "gate_b", k + "gate_lowrank", "A16Only");

            // Deterministic sentinel values in kda/convolution [conv_width, 3*W] so TP slicing can be checked bit-for-bit!
            std::vector<std::byte> conv_bytes(kKdaConvW * Cc * 2U);
            for (std::uint64_t r = 0; r < kKdaConvW; ++r) {
                for (std::uint64_t c = 0; c < Cc; ++c) {
                    const std::uint16_t val =
                        static_cast<std::uint16_t>((r << 12U) | (c & 0x0FFFU));
                    write_u16_le(conv_bytes.data() + (r * Cc + c) * 2U, val);
                }
            }
            if (opt.transpose_kda_conv) {
                bind_bf16(k + "convolution", {Cc, kKdaConvW}, &conv_bytes);
            } else {
                bind_bf16(k + "convolution", {kKdaConvW, Cc}, &conv_bytes);
            }

            bind_fp32(k + "a_log", {kKdaHeads});
            bind_fp32(k + "dt_bias", {W});
            bind_bf16(k + "norm", {kKdaHeadDim});
            bind_bf16(k + "output", {kH, W});
            b.add_use(k + "output", k + "gated_output", "A16Only");
        };

        auto add_mla = [&](const std::string& prefix, bool is_mtp) {
            const std::string a  = prefix + "attention/";
            const std::string in = prefix + "attention_input";

            if (opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched) {
                // Fused5Way BF16 object: [latent, index_key, pool_gate, query_a, index_weight]
                const std::uint64_t tot = kMlaDc + kMlaDi + kMlaDi + kMlaRq + kMlaHi;
                const auto p_obj        = b.add_tensor("obj/" + a + "prep5", {tot, kH}, QType::BF16,
                                                       QuantLayout::Contiguous);
                std::uint64_t cur       = 0U;
                auto sub = [&](const std::string& sfx, std::uint64_t rows) {
                    b.bind_part(a + sfx, p_obj, cur * kH, (cur + rows) * kH);
                    b.add_use(a + sfx, in, "A16Only");
                    cur += rows;
                };
                sub("latent", kMlaDc);
                sub("index_key", kMlaDi);
                sub("pool_gate", kMlaDi);
                sub("query_a", kMlaRq);
                sub("index_weight", kMlaHi);
            } else if (opt.recipe == RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8) {
                if (!is_mtp) {
                    // Split2And3: {latent, query_a} FP8_BLOCK128_FP32 + {index_key, pool_gate, index_weight} BF16
                    const auto g0 = b.add_tensor("obj/" + a + "prep_g0", {kMlaDc + kMlaRq, kH},
                                                 QType::FP8_E4M3FN_BLOCK128X128_FP32,
                                                 QuantLayout::BlockScaleM128K128);
                    b.bind_part(a + "latent", g0, 0U, kMlaDc * kH);
                    b.bind_part(a + "query_a", g0, kMlaDc * kH, (kMlaDc + kMlaRq) * kH);
                    b.add_use(a + "latent", in, "AllowA8");
                    b.add_use(a + "query_a", in, "AllowA8");

                    const auto g1 =
                        b.add_tensor("obj/" + a + "prep_g1", {kMlaDi + kMlaDi + kMlaHi, kH},
                                     QType::BF16, QuantLayout::Contiguous);
                    b.bind_part(a + "index_key", g1, 0U, kMlaDi * kH);
                    b.bind_part(a + "pool_gate", g1, kMlaDi * kH, 2U * kMlaDi * kH);
                    b.bind_part(a + "index_weight", g1, 2U * kMlaDi * kH,
                                (2U * kMlaDi + kMlaHi) * kH);
                    b.add_use(a + "index_key", in, "A16Only");
                    b.add_use(a + "pool_gate", in, "A16Only");
                    b.add_use(a + "index_weight", in, "A16Only");
                } else {
                    // Split4And1 (MTP fp4_local): {latent, index_key, query_a, index_weight} MXFP8 + pool_gate BF16
                    const auto g0 = b.add_tensor(
                        "obj/" + a + "prep_mtp4", {kMlaDc + kMlaDi + kMlaRq + kMlaHi, kH},
                        QType::MXFP8, QuantLayout::RowGroupScale);
                    std::uint64_t cur = 0U;
                    auto sub = [&](const std::string& sfx, std::uint64_t rows) {
                        b.bind_part(a + sfx, g0, cur * kH, (cur + rows) * kH);
                        b.add_use(a + sfx, in, "AllowA8");
                        cur += rows;
                    };
                    sub("latent", kMlaDc);
                    sub("index_key", kMlaDi);
                    sub("query_a", kMlaRq);
                    sub("index_weight", kMlaHi);

                    bind_bf16(a + "pool_gate", {kMlaDi, kH});
                    b.add_use(a + "pool_gate", in, "A16Only");
                }
            } else {
                // Individual 5 separate objects
                bind_bf16(a + "latent", {kMlaDc, kH});
                bind_bf16(a + "index_key", {kMlaDi, kH});
                bind_bf16(a + "pool_gate", {kMlaDi, kH});
                bind_bf16(a + "query_a", {kMlaRq, kH});
                bind_bf16(a + "index_weight", {kMlaHi, kH});
                for (const char* sfx :
                     {"latent", "index_key", "pool_gate", "query_a", "index_weight"}) {
                    b.add_use(a + sfx, in, "A16Only");
                }
            }

            // query_b + index_query
            const std::uint64_t HqD  = kMlaHeads * kMlaDq;
            const std::uint64_t HiDi = kMlaHi * kMlaDi;
            if (opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched) {
                const auto qi_obj = b.add_tensor("obj/" + a + "qi", {HqD + HiDi, kMlaRq},
                                                 QType::Q8_G32_FP16, QuantLayout::RowSplit);
                b.bind_part(a + "query_b", qi_obj, 0U, HqD * kMlaRq);
                b.bind_part(a + "index_query", qi_obj, HqD * kMlaRq, (HqD + HiDi) * kMlaRq);
                b.add_use(a + "query_b", a + "query_lowrank", "A16Only");
                b.add_use(a + "index_query", a + "query_lowrank", "A16Only");
            } else {
                const auto qb_obj = b.add_tensor("obj/" + a + "query_b", {HqD, kMlaRq},
                                                 QType::MXFP8, QuantLayout::RowGroupScale);
                const auto iq_obj = b.add_tensor("obj/" + a + "index_query", {HiDi, kMlaRq},
                                                 QType::MXFP8, QuantLayout::RowGroupScale);
                b.bind_whole(a + "query_b", qb_obj);
                b.bind_whole(a + "index_query", iq_obj);
                b.add_use(a + "query_b", a + "query_lowrank", "AllowA8");
                b.add_use(a + "index_query", a + "query_lowrank", "AllowA8");
            }

            // key_up / value_up
            if (opt.recipe == RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8) {
                const auto ku = b.add_tensor("obj/" + a + "key_up", {kMlaHeads, kMlaDq, kMlaDc},
                                             QType::MXFP8, QuantLayout::RowGroupScale);
                const auto vu = b.add_tensor("obj/" + a + "value_up", {kMlaHeads, kMlaDv, kMlaDc},
                                             QType::MXFP8, QuantLayout::RowGroupScale);
                b.bind_whole(a + "key_up", ku);
                b.bind_whole(a + "value_up", vu);
            } else {
                bind_bf16(a + "key_up", {kMlaHeads, kMlaDq, kMlaDc});
                bind_bf16(a + "value_up", {kMlaHeads, kMlaDv, kMlaDc});
            }

            bind_bf16(a + "output", {kH, kMlaHeads * kMlaDv});
            b.add_use(a + "output", a + "output_heads", "A16Only");
            bind_bf16(a + "query_norm", {kMlaRq});
            bind_bf16(a + "latent_norm", {kMlaDc});
            bind_bf16(a + "index_norm", {kMlaDi});
            bind_bf16(a + "index_bias", {kMlaDi});
            bind_bf16(a + "pool_ape", {kMlaPool, kMlaDi});
        };

        auto add_dense_mlp = [&](const std::string& prefix) {
            const std::string m = prefix + "mlp/";
            bind_bf16(m + "gate", {kDenseI, kH});
            bind_bf16(m + "up", {kDenseI, kH});
            bind_bf16(m + "down", {kH, kDenseI});
            b.add_use(m + "gate", prefix + "mlp_input", "A16Only");
            b.add_use(m + "up", prefix + "mlp_input", "A16Only");
            b.add_use(m + "down", m + "product", "A16Only");
        };

        auto add_moe = [&](const std::string& prefix, bool is_mtp) {
            const std::string m  = prefix + "moe/";
            const std::string in = prefix + "moe_input";
            const std::uint64_t Is = kMoeShared * kMoeIr;

            bind_bf16(m + "router", {kMoeE, kH});
            b.add_use(m + "router", in, "A16Only");
            bind_fp32(m + "correction_bias", {kMoeE});

            bind_bf16(m + "shared/gate", {Is, kH});
            bind_bf16(m + "shared/up", {Is, kH});
            bind_bf16(m + "shared/down", {kH, Is});
            b.add_use(m + "shared/gate", in, "A16Only");
            b.add_use(m + "shared/up", in, "A16Only");
            b.add_use(m + "shared/down", m + "shared/product", "A16Only");

            QType qt       = QType::NVFP4;
            QuantLayout ql = QuantLayout::BatchedBlockScaleK16M128x4;
            std::optional<std::uint64_t> exc;
            std::string pol      = "AllowA4";
            std::string aux_role = "activation_input_divisor";

            if (opt.recipe == RecipeKind::RecipeA_Fused5Way_Nvfp4Batched && is_mtp) {
                qt       = QType::FP8_E4M3FN_BLOCK128X128_BF16;
                ql       = QuantLayout::BlockScaleM128K128;
                pol      = "AllowA8";
                aux_role = {};
            } else if (opt.recipe == RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8) {
                qt       = QType::NVFP4_MUL;
                ql       = is_mtp ? QuantLayout::BatchedBlockScaleK16M128x4 : QuantLayout::Csf32;
                if (!is_mtp) { exc = 0U; }
                pol      = "AllowA4";
                aux_role = "activation_input_multiplier";
            }

            const auto gu_obj =
                b.add_tensor("obj/" + m + "experts/gu", {kMoeE, 2U * kMoeIr, kH}, qt, ql, exc);
            const auto dn_obj =
                b.add_tensor("obj/" + m + "experts/dn", {kMoeE, kH, kMoeIr}, qt, ql, exc);
            std::vector<ArtifactBuilder::BindingPart> g_parts, u_parts;
            const std::uint64_t pe = kMoeIr * kH;
            for (std::uint64_t e = 0; e < kMoeE; ++e) {
                g_parts.push_back({gu_obj, (2U * e) * pe, (2U * e + 1U) * pe});
                u_parts.push_back({gu_obj, (2U * e + 1U) * pe, (2U * e + 2U) * pe});
            }
            b.bind_parts(m + "experts/gate", std::move(g_parts));
            b.bind_parts(m + "experts/up", std::move(u_parts));
            b.bind_whole(m + "experts/down", dn_obj);

            if (!aux_role.empty()) {
                const auto gu_sc =
                    b.add_f32_scales("obj/" + m + "cal_gu", {0.25F, 0.5F, 0.75F, 1.0F});
                const auto dn_sc = b.add_f32_scales("obj/" + m + "cal_dn", {0.5F});
                b.add_use(m + "experts/gate", in, pol, aux_role, gu_sc);
                b.add_use(m + "experts/up", in, pol, aux_role, gu_sc);
                b.add_use(m + "experts/down", m + "experts/product", pol, aux_role, dn_sc);
            } else {
                b.add_use(m + "experts/gate", in, pol);
                b.add_use(m + "experts/up", in, pol);
                b.add_use(m + "experts/down", m + "experts/product", pol);
            }
        };

        // 4 text layers: 0=Kda/Dense, 1=Mla/Dense, 2=Kda/Moe, 3=Mla/Moe
        for (std::uint32_t l = 0; l < 4U; ++l) {
            const std::string p = "text/layers/" + std::to_string(l) + "/";
            bind_bf16(p + "input_norm", {kH});
            bind_bf16(p + "post_attention_norm", {kH});
            add_mhc(p + "attention_hc/");
            add_mhc(p + "mlp_hc/");
            if ((l % 2U) == 0U) { add_kda(p); } else { add_mla(p, false); }
            if (l < 2U) { add_dense_mlp(p); } else { add_moe(p, false); }
        }

        // Optional MTP
        if (opt.include_mtp) {
            b.bind_whole("mtp/token_embedding", "obj/text/token_embedding");
            b.bind_whole("mtp/output_head", "obj/text/output_head");
            b.add_use("mtp/output_head", "mtp/final_hidden", "A16Only");
            bind_bf16("mtp/pre_fc_embedding_norm", {kH});
            bind_bf16("mtp/pre_fc_hidden_norm", {kH});
            bind_bf16("mtp/fc", {kH, 2U * kH});
            b.add_use("mtp/fc", "mtp/normalized_input", "A16Only");
            bind_bf16("mtp/final_norm", {kH});
            const std::string mp = "mtp/layers/0/";
            bind_bf16(mp + "input_norm", {kH});
            bind_bf16(mp + "post_attention_norm", {kH});
            add_mla(mp, true);
            add_moe(mp, true);
        }

        // Optional DFlash2 with physical (key, value, query) order and sentinel rows!
        if (opt.include_dflash2) {
            const std::string pref = opt.include_dflash1_instead ? "dflash" : "dflash2";
            b.bind_whole(pref + "/token_embedding", "obj/text/token_embedding");
            b.bind_whole(pref + "/output_head", "obj/text/output_head");
            b.add_use(pref + "/output_head", pref + "/final_hidden", "A16Only");
            if (opt.dflash2_feature_proj_nvfp4) {
                const auto fp_obj = b.add_tensor("obj/" + pref + "/feature_projection",
                                                 {kH, 2U * kH}, QType::NVFP4,
                                                 QuantLayout::BlockScaleK16M128x4);
                const auto fp_sc  = b.add_f32_scales("obj/" + pref + "/feature_proj_sc", {0.5F});
                b.bind_whole(pref + "/feature_projection", fp_obj);
                b.add_use(pref + "/feature_projection", pref + "/target_features", "AllowA4",
                          "activation_input_divisor", fp_sc);
            } else {
                bind_bf16(pref + "/feature_projection", {kH, 2U * kH});
                b.add_use(pref + "/feature_projection", pref + "/target_features", "A16Only");
            }
            bind_bf16(pref + "/context_norm", {kH});
            bind_bf16(pref + "/final_norm", {kH});

            const std::uint64_t HqD = kDfHq * kDfD;
            const std::uint64_t HkD = kDfHk * kDfD;
            const std::uint64_t tot = HqD + 2U * HkD;
            for (std::uint32_t l = 0; l < kDfLayers; ++l) {
                const std::string lp = pref + "/layers/" + std::to_string(l) + "/";
                bind_bf16(lp + "input_norm", {kH});
                bind_bf16(lp + "post_attention_norm", {kH});

                // Physical storage order: [K (0..HkD), V (HkD..2*HkD), Q (2*HkD..2*HkD+HqD)]!
                // Tag every row r with sentinel: K=0x1000+r, V=0x2000+r, Q=0x3000+r!
                std::vector<std::byte> kvq_bytes(tot * kH * 2U);
                for (std::uint64_t r = 0; r < HkD; ++r) {
                    const std::uint16_t k_tag = static_cast<std::uint16_t>(0x1000U + r);
                    const std::uint16_t v_tag = static_cast<std::uint16_t>(0x2000U + r);
                    for (std::uint64_t c = 0; c < kH; ++c) {
                        write_u16_le(kvq_bytes.data() + (r * kH + c) * 2U, k_tag);
                        write_u16_le(kvq_bytes.data() + ((HkD + r) * kH + c) * 2U, v_tag);
                    }
                }
                for (std::uint64_t r = 0; r < HqD; ++r) {
                    const std::uint16_t q_tag = static_cast<std::uint16_t>(0x3000U + r);
                    for (std::uint64_t c = 0; c < kH; ++c) {
                        write_u16_le(kvq_bytes.data() + ((2U * HkD + r) * kH + c) * 2U, q_tag);
                    }
                }
                const auto kvq_obj = b.add_tensor("obj/" + lp + "kvq", {tot, kH}, QType::BF16,
                                                  QuantLayout::Contiguous, std::nullopt, &kvq_bytes);
                b.bind_part(lp + "attention/key", kvq_obj, 0U, HkD * kH);
                b.bind_part(lp + "attention/value", kvq_obj, HkD * kH, 2U * HkD * kH);
                b.bind_part(lp + "attention/query", kvq_obj, 2U * HkD * kH, tot * kH);
                b.bind_part(lp + "attention/context_key", kvq_obj, 0U, HkD * kH);
                b.bind_part(lp + "attention/context_value", kvq_obj, HkD * kH, 2U * HkD * kH);
                b.add_use(lp + "attention/query", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/key", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/value", lp + "query_projection_input", "A16Only");
                b.add_use(lp + "attention/context_key", pref + "/context_input", "A16Only");
                b.add_use(lp + "attention/context_value", pref + "/context_input", "A16Only");

                bind_bf16(lp + "attention/query_norm", {kDfD});
                bind_bf16(lp + "attention/key_norm", {kDfD});
                bind_bf16(lp + "attention/output", {kH, HqD});
                b.add_use(lp + "attention/output", lp + "attention_output", "A16Only");
                bind_bf16(lp + "mlp/gate", {kDfI, kH});
                bind_bf16(lp + "mlp/up", {kDfI, kH});
                bind_bf16(lp + "mlp/down", {kH, kDfI});
                b.add_use(lp + "mlp/gate", lp + "mlp_input", "A16Only");
                b.add_use(lp + "mlp/up", lp + "mlp_input", "A16Only");
                b.add_use(lp + "mlp/down", lp + "mlp_product", "A16Only");

                if (!opt.include_dflash1_instead) {
                    const std::uint64_t G = kH / kDfConvG;
                    bind_bf16(lp + "attention_conv/base_kernel", {2U, 2U, kH});
                    bind_bf16(lp + "attention_conv/kernel_projection", {4U * G, kH});
                    b.add_use(lp + "attention_conv/kernel_projection", lp + "attention_conv_input",
                              "A16Only");
                    bind_bf16(lp + "mlp_conv/base_kernel", {2U, 2U, kH});
                    bind_bf16(lp + "mlp_conv/kernel_projection", {4U * G, kH});
                    b.add_use(lp + "mlp_conv/kernel_projection", lp + "mlp_conv_input", "A16Only");
                }
            }
            if (!opt.include_dflash1_instead) {
                bind_bf16(pref + "/candidate_selector/hidden_projection", {kDfSelRank, kH});
                b.add_use(pref + "/candidate_selector/hidden_projection", pref + "/final_hidden",
                          "A16Only");
                bind_bf16(pref + "/candidate_selector/predecessor_codebook", {kV, kDfSelRank});
                bind_bf16(pref + "/candidate_selector/successor_codebook", {kV, kDfSelRank});
            }
        }

        // Optional Vision
        std::string proc_res_id;
        if (opt.include_vision) {
            const std::uint64_t PW = 3ULL * kVisTPatch * kVisPatch * kVisPatch;
            const std::uint64_t MW = std::uint64_t{kVisMerge} * kVisMerge * kVisH;
            bind_bf16("vision/patch_embedding", {kVisH, PW});
            b.add_use("vision/patch_embedding", "vision/patch_input", "A16Only");
            bind_bf16("vision/patch_embedding_bias", {kVisH});
            bind_bf16("vision/post_norm", {kVisH});

            for (std::uint32_t l = 0; l < kVisDepth; ++l) {
                const std::string vp = "vision/layers/" + std::to_string(l) + "/";
                bind_bf16(vp + "input_norm", {kVisH});
                bind_bf16(vp + "post_attention_norm", {kVisH});
                if (opt.recipe == RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8) {
                    const auto qkv_obj =
                        b.add_tensor("obj/" + vp + "qkv", {3U * kVisH, kVisH}, QType::NVFP4_MUL,
                                     QuantLayout::BlockScaleK16M128x4);
                    const auto sc = b.add_f32_scales("obj/" + vp + "qkv_sc", {0.5F});
                    b.bind_part(vp + "attention/query", qkv_obj, 0U, kVisH * kVisH);
                    b.bind_part(vp + "attention/key", qkv_obj, kVisH * kVisH, 2U * kVisH * kVisH);
                    b.bind_part(vp + "attention/value", qkv_obj, 2U * kVisH * kVisH,
                                3U * kVisH * kVisH);
                    b.add_use(vp + "attention/query", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                    b.add_use(vp + "attention/key", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                    b.add_use(vp + "attention/value", vp + "attention_input", "AllowA4",
                              "activation_input_multiplier", sc);
                    // Separate 1D bias objects (exercises multi-part {3, H} / {2, I} binding).
                    bind_bf16(vp + "attention/query_bias", {kVisH});
                    bind_bf16(vp + "attention/key_bias", {kVisH});
                    bind_bf16(vp + "attention/value_bias", {kVisH});
                } else {
                    bind_bf16(vp + "attention/query", {kVisH, kVisH});
                    bind_bf16(vp + "attention/key", {kVisH, kVisH});
                    bind_bf16(vp + "attention/value", {kVisH, kVisH});
                    b.add_use(vp + "attention/query", vp + "attention_input", "A16Only");
                    b.add_use(vp + "attention/key", vp + "attention_input", "A16Only");
                    b.add_use(vp + "attention/value", vp + "attention_input", "A16Only");
                    // Coalesced packed 1D bias object (exercises whole_object {3*H}).
                    const auto qkvb_obj = b.add_tensor("obj/" + vp + "qkv_bias", {3U * kVisH},
                                                       QType::BF16, QuantLayout::Contiguous);
                    b.bind_part(vp + "attention/query_bias", qkvb_obj, 0U, kVisH);
                    b.bind_part(vp + "attention/key_bias", qkvb_obj, kVisH, 2U * kVisH);
                    b.bind_part(vp + "attention/value_bias", qkvb_obj, 2U * kVisH, 3U * kVisH);
                }
                bind_bf16(vp + "attention/query_norm", {kVisH / kVisHeads});
                bind_bf16(vp + "attention/key_norm", {kVisH / kVisHeads});
                bind_bf16(vp + "attention/output", {kVisH, kVisH});
                b.add_use(vp + "attention/output", vp + "attention_output", "A16Only");
                bind_bf16(vp + "attention/output_bias", {kVisH});
                bind_bf16(vp + "mlp/gate", {kVisI, kVisH});
                bind_bf16(vp + "mlp/up", {kVisI, kVisH});
                bind_bf16(vp + "mlp/down", {kVisH, kVisI});
                b.add_use(vp + "mlp/gate", vp + "mlp_input", "A16Only");
                b.add_use(vp + "mlp/up", vp + "mlp_input", "A16Only");
                b.add_use(vp + "mlp/down", vp + "mlp/product", "A16Only");
                if (opt.recipe == RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8) {
                    bind_bf16(vp + "mlp/gate_bias", {kVisI});
                    bind_bf16(vp + "mlp/up_bias", {kVisI});
                } else {
                    const auto gub_obj = b.add_tensor("obj/" + vp + "gate_up_bias", {2U * kVisI},
                                                      QType::BF16, QuantLayout::Contiguous);
                    b.bind_part(vp + "mlp/gate_bias", gub_obj, 0U, kVisI);
                    b.bind_part(vp + "mlp/up_bias", gub_obj, kVisI, 2U * kVisI);
                }
                bind_bf16(vp + "mlp/down_bias", {kVisH});
            }
            bind_bf16("vision/downsample", {kH, MW});
            b.add_use("vision/downsample", "vision/downsample_input", "A16Only");
            bind_bf16("vision/downsample_bias", {kH});
            bind_bf16("vision/merger/projection", {kH, kH});
            b.add_use("vision/merger/projection", "vision/merger/input", "A16Only");
            bind_bf16("vision/merger/norm_weight", {kH});
            bind_bf16("vision/merger/norm_bias", {kH});
            bind_bf16("vision/merger/gate", {kVisMergerI, kH});
            bind_bf16("vision/merger/up", {kVisMergerI, kH});
            bind_bf16("vision/merger/down", {kH, kVisMergerI});
            b.add_use("vision/merger/gate", "vision/merger/activation", "A16Only");
            b.add_use("vision/merger/up", "vision/merger/activation", "A16Only");
            b.add_use("vision/merger/down", "vision/merger/product", "A16Only");

            const std::uint32_t ps = opt.vision_patch_mismatch ? 16U : kVisPatch;
            const std::string proc_json =
                R"({"image_processor":{"patch_size":)" + std::to_string(ps) +
                R"(,"temporal_patch_size":2,"merge_size":2},"video_processor":{"patch_size":)" +
                std::to_string(ps) + R"(,"temporal_patch_size":2,"merge_size":2}})";
            proc_res_id = b.add_resource("res/vision/processor_config.json", proc_json);
        }

        std::string gen_res_id;
        if (!opt.gen_eos_json.empty()) {
            gen_res_id = b.add_resource("res/text/generation_config.json",
                                        R"({"eos_token_id":)" + opt.gen_eos_json + "}");
        }

        // Build components JSON
        auto kv = [&](const std::string& k, const std::string& def_val,
                      const std::string& ov_k, const std::string& ov_v) -> std::string {
            return "\"" + k + "\":" + (ov_k == k ? ov_v : def_val);
        };
        std::ostringstream tc;
        tc << "{"
           << kv("architectures", R"(["Glm5NextForCausalLM"])", opt.text_override_key, opt.text_override_val) << ","
           << kv("model_type", R"("glm5next_text")", opt.text_override_key, opt.text_override_val) << ","
           << kv("hidden_act", R"("silu")", opt.text_override_key, opt.text_override_val) << ","
           << kv("tie_word_embeddings", "false", opt.text_override_key, opt.text_override_val) << ","
           << kv("attention_bias", "false", opt.text_override_key, opt.text_override_val) << ","
           << kv("mhc", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("mla_use_nope", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("qk_rope_head_dim", "0", opt.text_override_key, opt.text_override_val) << ","
           << kv("scoring_func", R"("sigmoid")", opt.text_override_key, opt.text_override_val) << ","
           << kv("topk_method", R"("noaux_tc")", opt.text_override_key, opt.text_override_val) << ","
           << kv("moe_router_dtype", R"("float32")", opt.text_override_key, opt.text_override_val) << ","
           << kv("norm_topk_prob", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("index_kpool_compress", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("index_kpool_always_select_tail", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("hidden_size", std::to_string(kH), opt.text_override_key, opt.text_override_val) << ","
           << kv("vocab_size", std::to_string(kV), opt.text_override_key, opt.text_override_val) << ","
           << kv("max_position_embeddings", "65536", opt.text_override_key, opt.text_override_val) << ","
           << kv("intermediate_size", std::to_string(kDenseI), opt.text_override_key, opt.text_override_val) << ","
           << kv("rms_norm_eps", "1e-5", opt.text_override_key, opt.text_override_val) << ","
           << kv("swiglu_limit", "7.0", opt.text_override_key, opt.text_override_val) << ","
           << kv("hc_mult", std::to_string(kStreams), opt.text_override_key, opt.text_override_val) << ","
           << kv("hc_sinkhorn_iters", "20", opt.text_override_key, opt.text_override_val) << ","
           << kv("hc_eps", "1e-6", opt.text_override_key, opt.text_override_val) << ","
           << kv("linear_num_heads", std::to_string(kKdaHeads), opt.text_override_key, opt.text_override_val) << ","
           << kv("linear_head_dim", std::to_string(kKdaHeadDim), opt.text_override_key, opt.text_override_val) << ","
           << kv("linear_conv_kernel_dim", std::to_string(kKdaConvW), opt.text_override_key, opt.text_override_val) << ","
           << kv("linear_gate_lowrank", std::to_string(kKdaLowrank), opt.text_override_key, opt.text_override_val) << ","
           << kv("linear_lower_bound", "-5.0", opt.text_override_key, opt.text_override_val) << ","
           << kv("num_attention_heads", std::to_string(kMlaHeads), opt.text_override_key, opt.text_override_val) << ","
           << kv("num_key_value_heads", std::to_string(kMlaHeads), opt.text_override_key, opt.text_override_val) << ","
           << kv("qk_head_dim", std::to_string(kMlaDq), opt.text_override_key, opt.text_override_val) << ","
           << kv("qk_nope_head_dim", std::to_string(kMlaDq), opt.text_override_key, opt.text_override_val) << ","
           << kv("v_head_dim", std::to_string(kMlaDv), opt.text_override_key, opt.text_override_val) << ","
           << kv("q_lora_rank", std::to_string(kMlaRq), opt.text_override_key, opt.text_override_val) << ","
           << kv("kv_lora_rank", std::to_string(kMlaDc), opt.text_override_key, opt.text_override_val) << ","
           << kv("index_n_heads", std::to_string(kMlaHi), opt.text_override_key, opt.text_override_val) << ","
           << kv("index_head_dim", std::to_string(kMlaDi), opt.text_override_key, opt.text_override_val) << ","
           << kv("index_kpool", std::to_string(kMlaPool), opt.text_override_key, opt.text_override_val) << ","
           << kv("index_topk", std::to_string(kMlaTopk), opt.text_override_key, opt.text_override_val) << ","
           << kv("index_share_for_mtp_iteration", "true", opt.text_override_key, opt.text_override_val) << ","
           << kv("n_routed_experts", std::to_string(kMoeE), opt.text_override_key, opt.text_override_val) << ","
           << kv("num_experts_per_tok", std::to_string(kMoeTopK), opt.text_override_key, opt.text_override_val) << ","
           << kv("moe_intermediate_size", std::to_string(kMoeIr), opt.text_override_key, opt.text_override_val) << ","
           << kv("n_shared_experts", std::to_string(kMoeShared), opt.text_override_key, opt.text_override_val) << ","
           << kv("n_group", std::to_string(kMoeGroups), opt.text_override_key, opt.text_override_val) << ","
           << kv("topk_group", std::to_string(kMoeTopkGrp), opt.text_override_key, opt.text_override_val) << ","
           << kv("routed_scaling_factor", "2.5", opt.text_override_key, opt.text_override_val) << ","
           << kv("num_hidden_layers", "4", opt.text_override_key, opt.text_override_val) << ","
           << kv("num_nextn_predict_layers", "1", opt.text_override_key, opt.text_override_val) << ","
           << kv("layer_types",
                 R"(["linear_attention","deepseek_sparse_attention","linear_attention","deepseek_sparse_attention"])",
                 opt.text_override_key, opt.text_override_val) << ","
           << kv("mlp_layer_types", R"(["dense","dense","sparse","sparse"])", opt.text_override_key,
                 opt.text_override_val) << ","
           << kv("indexer_types", R"(["full","full","full","full"])", opt.text_override_key,
                 opt.text_override_val);
        if (!opt.text_eos_json.empty()) { tc << R"(,"eos_token_id":)" << opt.text_eos_json; }
        tc << "}";

        std::ostringstream comps;
        comps << R"({"text":{"config":)" << tc.str();
        if (!gen_res_id.empty()) {
            comps << R"(,"resources":{"generation_config.json":")" << gen_res_id << R"("})";
        }
        if (opt.include_proposal) {
            if (opt.proposal_indexed) {
                comps << R"(,"proposal":{"domain":"indexed","rows":64})";
            } else {
                comps << R"(,"proposal":{"domain":"full"})";
            }
        }
        comps << "}";

        if (opt.include_mtp) {
            comps << R"(,"mtp":{"target":"text","config":{)"
                  << kv("architectures", R"(["Glm5NextMTP"])", opt.mtp_override_key, opt.mtp_override_val) << ","
                  << kv("model_type", R"("glm5next_mtp")", opt.mtp_override_key, opt.mtp_override_val) << ","
                  << kv("num_hidden_layers", "1", opt.mtp_override_key, opt.mtp_override_val) << ","
                  << kv("layer_types", R"(["deepseek_sparse_attention"])", opt.mtp_override_key, opt.mtp_override_val)
                  << "}}";
        }

        if (opt.include_dflash2) {
            if (opt.include_dflash1_instead) {
                comps << R"(,"dflash":{"target":"text","config":{"architectures":["DFlashDraftModel"],"model_type":"qwen3","max_position_embeddings":65536,"num_hidden_layers":)"
                      << kDfLayers << R"(,"intermediate_size":)" << kDfI
                      << R"(,"num_attention_heads":)" << kDfHq << R"(,"num_key_value_heads":)"
                      << kDfHk << R"(,"head_dim":)" << kDfD << R"(,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":1000000.0},"layer_types":["sliding_attention","sliding_attention"],"sliding_window":)"
                      << kDfWindow << R"(,"dflash_config":{"target_layer_ids":[0,2],"mask_token_id":10}}})";
            } else {
                comps << R"(,"dflash2":{"target":"text","config":{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","max_position_embeddings":65536,"num_hidden_layers":)"
                      << kDfLayers << R"(,"intermediate_size":)" << kDfI
                      << R"(,"num_attention_heads":)" << kDfHq << R"(,"num_key_value_heads":)"
                      << kDfHk << R"(,"head_dim":)" << kDfD << R"(,"rms_norm_eps":1e-6,"rope_parameters":{"rope_theta":1000000.0},"layer_types":["sliding_attention","sliding_attention"],"sliding_window":)"
                      << kDfWindow << R"(,"dflash_config":{"target_layer_ids":[0,2],"mask_token_id":10,"conv_kernel_size":2,"conv_group_size":)"
                      << kDfConvG << R"(,"selector_rank":)" << kDfSelRank
                      << R"(,"selector_top_k":)" << kDfSelTopK << "}}}";
            }
        }

        if (opt.include_vision) {
            comps << R"(,"vision":{"target":"text","config":{"model_type":"glm5next_vision","hidden_act":"silu","attention_bias":true,"depth":)"
                  << kVisDepth << R"(,"hidden_size":)" << kVisH << R"(,"num_heads":)" << kVisHeads
                  << R"(,"intermediate_size":)" << kVisI << R"(,"in_channels":3,"patch_size":)"
                  << kVisPatch << R"(,"temporal_patch_size":)" << kVisTPatch
                  << R"(,"spatial_merge_size":)" << kVisMerge << R"(,"out_hidden_size":)" << kH
                  << R"(,"projection_intermediate_size":)" << kVisMergerI
                  << R"(,"rms_norm_eps":1e-5,"swiglu_limit":7.0},"resources":{"processor_config.json":")"
                  << proc_res_id << R"("}})";
        }
        comps << "}";

        b.write_to(entry, comps.str());
    }

    ~SyntheticGlm5NextArtifact() {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

// Full-scale GLM-5.3-Flash config (45 layers: 34 KDA + 11 MLA, 3 Dense + 42 MoE, MTP, DFlash2).
Glm5NextConfig make_full_scale_glm5next_config() {
    Glm5NextConfig cfg{};
    auto& t                   = cfg.text;
    t.hidden_size             = 4096;
    t.vocab_size              = 154880;
    t.max_position_embeddings = 1048576;
    t.dense_intermediate      = 12288;
    t.norm_epsilon            = 1e-5F;
    t.swiglu_limit            = 7.0F;
    t.mhc                     = {4, 20, 1e-6F};
    t.kda                     = {64, 128, 4, 256, -5.0F};
    t.mla                     = {64, 256, 256, 1536, 512, 32, 128, 4, 512, true};
    t.moe                     = {288, 8, 2048, 1, 8, 4, 2.5F};
    t.has_proposal_head       = true;

    // 45 layers: layers 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43 => 11 MLA; remaining 34 => KDA.
    // Layers 0..2 => Dense; layers 3..44 => 42 MoE.
    for (std::uint32_t l = 0; l < 45U; ++l) {
        const bool is_mla = (l % 4U == 3U);
        const bool is_moe = (l >= 3U);
        LayerConfig lc{};
        lc.mixer           = is_mla ? MixerKind::Mla : MixerKind::Kda;
        lc.ffn             = is_moe ? FfnKind::Moe : FfnKind::Dense;
        lc.mixer_state_idx = is_mla ? t.mla_layers++ : t.kda_layers++;
        lc.moe_layer_idx   = is_moe ? t.moe_layers++ : UINT32_MAX;
        t.layers.push_back(lc);
    }

    cfg.mtp.present = true;

    cfg.dflash.present             = true;
    cfg.dflash.is_v2               = true;
    cfg.dflash.is_causal           = false;
    cfg.dflash.binding_prefix      = "dflash2";
    cfg.dflash.num_hidden_layers   = 5;
    cfg.dflash.intermediate_size   = 12288;
    cfg.dflash.num_attention_heads = 32;
    cfg.dflash.num_key_value_heads = 8;
    cfg.dflash.head_dim            = 128;
    cfg.dflash.sliding_window      = 2048;
    cfg.dflash.layer_types         = {5, DraftLayerKind::SlidingAttention};
    cfg.dflash.target_layer_ids    = {5, 14, 24, 33, 42};
    cfg.dflash.conv_kernel_size    = 2;
    cfg.dflash.conv_group_size     = 64;
    cfg.dflash.selector_rank       = 128;
    cfg.dflash.selector_top_k      = 128;
    return cfg;
}

model::PdInstanceLayout build_pd_instance(const Glm5NextConfig& cfg, const model::ParallelConfig& pc,
                                          const ContextBuildOptions& opts) {
    const auto topo = model::build_topology(pc);
    model::PdInstanceLayout inst{};
    inst.topology     = topo;
    inst.block_tokens = opts.block_tokens;
    inst.rank_layouts.reserve(topo.world_size());
    for (model::RankId r = 0; r < topo.world_size(); ++r) {
        const auto lay = build_context_layout(cfg, topo, r, opts);
        if (r == 0) {
            inst.logical_abi_hash = lay.pd_layout.logical_abi_hash;
            inst.draft_abi_hash   = lay.pd_layout.draft_abi_hash;
        } else {
            CHECK(lay.pd_layout.logical_abi_hash == inst.logical_abi_hash);
            CHECK(lay.pd_layout.draft_abi_hash == inst.draft_abi_hash);
        }
        inst.rank_layouts.push_back(lay.pd_layout);
    }
    return inst;
}

} // namespace

TEST_CASE("GLM5Next parse_config validates both recipes and rejects all semantic violations") {
    // Recipe A happy path (scalar text EOS + array generation_config EOS deduplicated)
    {
        SyntheticGlm5NextArtifact art({.recipe = RecipeKind::RecipeA_Fused5Way_Nvfp4Batched});
        artifact::Reader reader(art.entry);
        CHECK(is_glm5next_artifact(reader));
        const auto cfg = parse_config(reader);
        CHECK(cfg.text.hidden_size == 256);
        CHECK(cfg.text.vocab_size == 512);
        CHECK(cfg.text.num_hidden_layers() == 4);
        CHECK(cfg.text.kda_layers == 2);
        CHECK(cfg.text.mla_layers == 2);
        CHECK(cfg.text.moe_layers == 2);
        CHECK(cfg.text.mhc.coefficient_width() == 24);
        CHECK(cfg.text.residual_width() == 1024);
        CHECK(cfg.text.has_proposal_head);
        CHECK(cfg.mtp.present);
        CHECK(cfg.dflash.present);
        CHECK(cfg.dflash.is_v2);
        REQUIRE(cfg.vision.has_value());
        CHECK(cfg.vision->patch_width() == 1176);
        CHECK(cfg.vision_processor.image.features_per_patch() == 1176);
        CHECK(cfg.eos_token_ids == std::vector<TokenId>{15, 20});
    }

    // Recipe B happy path (array text EOS with duplicates, no generation_config.json)
    {
        ArtifactOptions opt{};
        opt.recipe        = RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8;
        opt.text_eos_json = "[42, 7, 42, 99]";
        opt.gen_eos_json  = "";
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        const auto cfg = parse_config(reader);
        CHECK(cfg.eos_token_ids == std::vector<TokenId>{42, 7, 99});
        CHECK(cfg.text.has_proposal_head);
        CHECK(cfg.mtp.present);
        CHECK(cfg.dflash.present);
        CHECK(cfg.vision.has_value());
    }

    // All 14 invariant flags + geometry fail-fast rejections
    const std::vector<std::pair<std::string, std::string>> bad_text_cases = {
        {"architectures", R"(["WrongArch"])"},
        {"model_type", R"("wrong_type")"},
        {"hidden_act", R"("gelu")"},
        {"tie_word_embeddings", "true"},
        {"attention_bias", "true"},
        {"mhc", "false"},
        {"mla_use_nope", "false"},
        {"qk_rope_head_dim", "64"},
        {"scoring_func", R"("softmax")"},
        {"topk_method", R"("greedy")"},
        {"moe_router_dtype", R"("bfloat16")"},
        {"norm_topk_prob", "false"},
        {"index_kpool_compress", "false"},
        {"index_kpool_always_select_tail", "false"},
        {"linear_lower_bound", "0.0"},
        {"index_topk", "30"}, // not divisible by pool_size=4
        {"qk_nope_head_dim", "64"},
        {"num_key_value_heads", "2"},
        {"topk_group", "3"}, // > n_group=2
        {"indexer_types", R"(["full","shared","full","full"])"},
        {"layer_types", R"(["full_attention","deepseek_sparse_attention","linear_attention","deepseek_sparse_attention"])"},
        {"mlp_layer_types", R"(["dense","dense","moe","sparse"])"},
        {"num_nextn_predict_layers", "2"},
    };
    for (const auto& [k, v] : bad_text_cases) {
        ArtifactOptions opt{};
        opt.text_override_key = k;
        opt.text_override_val = v;
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }

    // Indexed proposal head rejected
    {
        ArtifactOptions opt{};
        opt.proposal_indexed = true;
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }

    // Invalid MTP config rejected
    {
        ArtifactOptions opt{};
        opt.mtp_override_key = "num_hidden_layers";
        opt.mtp_override_val = "2";
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }

    // DFlash1 (non-v2) rejected
    {
        ArtifactOptions opt{};
        opt.include_dflash1_instead = true;
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }

    // Vision / processor_config.json patch mismatch rejected
    {
        ArtifactOptions opt{};
        opt.vision_patch_mismatch = true;
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }

    // Out-of-vocab EOS token rejected
    {
        ArtifactOptions opt{};
        opt.text_eos_json = "512"; // == vocab_size
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        CHECK_THROWS_AS((void)parse_config(reader), artifact::ArtifactError);
    }
}

TEST_CASE("GLM5Next dual-recipe sharding, materialization, DFlash2 [K,V,Q]->[Q,K,V] and KDA conv") {
    // 1. Recipe A (Fused5Way + Q8_G32 Fused2Way query_index + KDA fused control + NVFP4 Batched + FP8 MTP)
    {
        SyntheticGlm5NextArtifact art({.recipe = RecipeKind::RecipeA_Fused5Way_Nvfp4Batched});
        artifact::Reader reader(art.entry);
        const auto cfg = parse_config(reader);

        // Reject host MoE offload
        {
            const auto topo = model::build_topology(model::ParallelConfig{});
            Glm5NextLoadOptions bad_opts{};
            bad_opts.offload_moe_experts = true;
            CHECK_THROWS_AS((void)build_sharding_plan(reader, cfg, topo, bad_opts),
                            std::invalid_argument);
        }

        // Verify TP=2 + DCP=2 + SP=2
        model::ParallelConfig pc{};
        pc.tp_size       = 2;
        pc.dcp_size      = 2;
        pc.sp_size       = 2;
        pc.vocab_tp_size = 2;
        const auto topo  = model::build_topology(pc);
        const auto plan  = build_sharding_plan(reader, cfg, topo);

        // Check MLA Fused5Way detected on both text MLA (layer 1, 3) and MTP
        CHECK(plan.text_layer_layouts[1].mla.prepare_groups.size() == 1U);
        CHECK(plan.text_layer_layouts[1].mla.prepare_groups[0].members.size() == 5U);
        CHECK(plan.text_layer_layouts[1].mla.query_index_fused);
        CHECK(plan.mtp_mla_layout.prepare_groups.size() == 1U);
        CHECK(plan.text_layer_layouts[0].kda_control_fused);

        for (model::RankId r = 0; r < topo.world_size(); ++r) {
            const auto rp = model::plan_rank_weights(plan.device_specs, topo, r);
            std::unordered_map<std::string, artifact::Shape> lshapes;
            for (const auto& s : plan.device_specs) { lshapes.emplace(s.name, s.global_shape); }
            const auto req = artifact::build_rank_tensor_requests(
                reader, rp, MemoryKind::Cpu, -1, artifact::HostAccess::CpuOnly,
                &plan.device_composites, &lshapes);
            auto mp        = artifact::plan_materialization(reader, req.requests);
            const auto ids = mp.requests;
            auto mat       = artifact::materialize(reader, std::move(mp));

            auto find_asg = [&](std::string_view name) -> const model::RankWeightAssignment& {
                for (const auto& a : rp.assignments) {
                    if (a.name == name) { return a; }
                }
                throw std::logic_error("missing assignment " + std::string(name));
            };
            auto get_parent = [&](std::string_view name) -> const WeightParent& {
                for (std::size_t i = 0; i < rp.assignments.size(); ++i) {
                    if (rp.assignments[i].name == name) {
                        const auto req_idx = req.assignment_request_index[i].value();
                        return mat.parent(ids[req_idx], MemoryKind::Cpu, -1);
                    }
                }
                throw std::logic_error("missing materialized parent " + std::string(name));
            };

            // key_up / value_up retain ALL 4 heads when dcp == tp (mla_head_tp == 1)
            CHECK(find_asg("text/layers/1/attention/key_up").ownership ==
                  model::WeightOwnership::Whole);
            CHECK(find_asg("text/layers/1/attention/key_up").local_shape ==
                  std::vector<std::uint64_t>{4, 128, 256});
            CHECK(find_asg("text/layers/1/attention/value_up").ownership ==
                  model::WeightOwnership::Whole);

            // query_index MixedSegmentSharded: query_b sliced [0..256) / [256..512), index_query replicated [512..1024)
            const auto& qi_asg = find_asg("text/layers/1/attention/query_index");
            CHECK(qi_asg.ownership == model::WeightOwnership::Sliced);
            CHECK(qi_asg.local_shape == std::vector<std::uint64_t>{256 + 512, 256});

            // Only projection rows are split across the vocabulary group.
            CHECK(find_asg("text/token_embedding").ownership == model::WeightOwnership::Whole);
            CHECK(find_asg("text/token_embedding").local_shape == std::vector<std::uint64_t>{512, 256});
            CHECK(find_asg("text/output_head").local_shape == std::vector<std::uint64_t>{256, 256});
            CHECK(find_asg("proposal/head").local_shape == std::vector<std::uint64_t>{256, 256});

            // Vision Producer-only: Whole on rank 0 (pp=0,tp=0,pcp=0), Omitted on rank 1 (tp=1)
            if (r == 0) {
                CHECK(find_asg("vision/patch_embedding").ownership == model::WeightOwnership::Whole);
            } else {
                CHECK(find_asg("vision/patch_embedding").ownership == model::WeightOwnership::Omitted);
            }

            // KDA convolution 3-seg TP slicing bit-exact verification!
            const auto& conv_p = get_parent("text/layers/0/kda/convolution");
            REQUIRE(conv_p.geometry.shape == std::vector<std::uint64_t>{4, 3 * 256});
            const std::uint64_t l_w = 256U;
            const std::uint64_t W   = 512U;
            for (std::uint64_t tap = 0; tap < 4U; ++tap) {
                for (std::uint64_t seg = 0; seg < 3U; ++seg) {
                    const std::uint64_t local_c  = seg * l_w;
                    const std::uint64_t global_c = seg * W + r * l_w;
                    const std::uint16_t got =
                        read_u16_le(conv_p.data + (tap * (3U * l_w) + local_c) * 2U);
                    const std::uint16_t exp =
                        static_cast<std::uint16_t>((tap << 12U) | (global_c & 0x0FFFU));
                    CHECK(got == exp);
                }
            }

            // DFlash2 feature_projection is TP-row-sharded [H/tp, 2*H] when alignment permits.
            const auto& fp_asg = find_asg("dflash2/feature_projection");
            CHECK(fp_asg.ownership == model::WeightOwnership::Sliced);
            CHECK(fp_asg.slice_axis == 0U);
            CHECK(fp_asg.local_shape == std::vector<std::uint64_t>{128, 512});
            REQUIRE(fp_asg.axis_slices.size() == 1U);
            CHECK(fp_asg.axis_slices[0].begin == r * 128U);
            CHECK(fp_asg.axis_slices[0].end == (r + 1U) * 128U);

            // DFlash2 physical [K, V, Q] -> logical [Q, K, V] TP-sharded bit-exact verification!
            const auto& qkv_p = get_parent("dflash2/layers/0/attention/qkv");
            const std::uint64_t l_hq =
                (SyntheticGlm5NextArtifact::kDfHq / 2U) * SyntheticGlm5NextArtifact::kDfD;
            const std::uint64_t l_hk =
                (SyntheticGlm5NextArtifact::kDfHk / 2U) * SyntheticGlm5NextArtifact::kDfD;
            REQUIRE(qkv_p.geometry.shape == std::vector<std::uint64_t>{l_hq + 2U * l_hk, 256});
            // First segment: Q rows [r*l_hq .. (r+1)*l_hq) tagged 0x3000 + row
            CHECK(read_u16_le(qkv_p.data + 0U) == static_cast<std::uint16_t>(0x3000U + r * l_hq));
            CHECK(read_u16_le(qkv_p.data + ((l_hq - 1U) * 256U) * 2U) ==
                  static_cast<std::uint16_t>(0x3000U + r * l_hq + l_hq - 1U));
            // Second segment: K rows [r*l_hk .. (r+1)*l_hk) tagged 0x1000 + row
            CHECK(read_u16_le(qkv_p.data + (l_hq * 256U) * 2U) ==
                  static_cast<std::uint16_t>(0x1000U + r * l_hk));
            // Third segment: V rows [r*l_hk .. (r+1)*l_hk) tagged 0x2000 + row
            CHECK(read_u16_le(qkv_p.data + ((l_hq + l_hk) * 256U) * 2U) ==
                  static_cast<std::uint16_t>(0x2000U + r * l_hk));
        }

        // 1b. NVFP4 BlockScaleK16M128x4 feature_projection (N=256): TP=2 (shard=128) shards,
        // TP=4 (shard=64 < 128) falls back cleanly to Replicated (Whole).
        {
            SyntheticGlm5NextArtifact nvfp4_art({.dflash2_feature_proj_nvfp4 = true});
            artifact::Reader nvfp4_reader(nvfp4_art.entry);
            const auto nvfp4_cfg = parse_config(nvfp4_reader);
            for (const std::uint32_t tp : {2U, 4U}) {
                model::ParallelConfig pc{};
                pc.tp_size       = tp;
                pc.ep_size       = tp;
                pc.vocab_tp_size = tp;
                const auto topo  = model::build_topology(pc);
                const auto plan  = build_sharding_plan(nvfp4_reader, nvfp4_cfg, topo);
                std::unordered_map<std::string, artifact::Shape> lshapes;
                for (const auto& s : plan.device_specs) { lshapes.emplace(s.name, s.global_shape); }

                for (model::RankId r = 0; r < topo.world_size(); ++r) {
                    const auto rp  = model::plan_rank_weights(plan.device_specs, topo, r);
                    const auto req = artifact::build_rank_tensor_requests(
                        nvfp4_reader, rp, MemoryKind::Cpu, -1, artifact::HostAccess::CpuOnly,
                        &plan.device_composites, &lshapes);
                    auto mp  = artifact::plan_materialization(nvfp4_reader, req.requests);
                    auto mat = artifact::materialize(nvfp4_reader, std::move(mp));
                    CHECK(mat.stats().host_capacity_bytes > 0U);

                    auto it = std::find_if(
                        rp.assignments.begin(), rp.assignments.end(),
                        [](const auto& a) { return a.name == "dflash2/feature_projection"; });
                    REQUIRE(it != rp.assignments.end());
                    if (tp == 2U) {
                        CHECK(it->ownership == model::WeightOwnership::Sliced);
                        CHECK(it->slice_axis == 0U);
                        CHECK(it->local_shape == std::vector<std::uint64_t>{128U, 512U});
                    } else {
                        CHECK(it->ownership == model::WeightOwnership::Whole);
                        CHECK(it->local_shape == std::vector<std::uint64_t>{256U, 512U});
                    }
                }
            }
        }
    }

    // 2. Recipe B (Split2And3 Text + Split4And1 MTP + NVFP4_MUL Csf32 + MXFP8 + separate KDA ctrl)
    {
        SyntheticGlm5NextArtifact art({.recipe = RecipeKind::RecipeB_Split23_41_Csf32_Mxfp8});
        artifact::Reader reader(art.entry);
        const auto cfg = parse_config(reader);

        // Verify all 8-axis topology combinations materialize cleanly on CPU!
        const std::vector<model::ParallelConfig> topos = {
            // TP=1
            model::ParallelConfig{},
            // DP=2 + EP=2
            [] {
                model::ParallelConfig p{};
                p.dp_size = 2;
                p.ep_size = 2;
                return p;
            }(),
            // TP=2 + EP=2 + DCP=2
            [] {
                model::ParallelConfig p{};
                p.tp_size       = 2;
                p.ep_size       = 2;
                p.dcp_size      = 2;
                p.vocab_tp_size = 2;
                return p;
            }(),
            // PCP=2 + EP=2
            [] {
                model::ParallelConfig p{};
                p.pcp_size = 2;
                p.ep_size  = 2;
                return p;
            }(),
            // PCP=2 x DCP=2 (TP=2, EP=2)
            [] {
                model::ParallelConfig p{};
                p.pcp_size      = 2;
                p.tp_size       = 2;
                p.dcp_size      = 2;
                p.ep_size       = 2;
                p.vocab_tp_size = 2;
                return p;
            }(),
            // General 1 < dcp < tp: TP=4, DCP=2 => mla_head_tp = 2
            [] {
                model::ParallelConfig p{};
                p.tp_size       = 4;
                p.dcp_size      = 2;
                p.ep_size       = 2;
                p.vocab_tp_size = 4;
                return p;
            }(),
        };

        for (const auto& pc : topos) {
            const auto topo = model::build_topology(pc);
            const auto plan = build_sharding_plan(reader, cfg, topo);

            // Verify Split2And3 on text MLA, Split4And1 on MTP MLA, independent KDA control & query_b/index_query
            REQUIRE(plan.text_layer_layouts[1].mla.prepare_groups.size() == 2U);
            CHECK(plan.text_layer_layouts[1].mla.prepare_groups[0].members.size() == 2U);
            CHECK(plan.text_layer_layouts[1].mla.prepare_groups[1].members.size() == 3U);
            CHECK_FALSE(plan.text_layer_layouts[1].mla.query_index_fused);
            REQUIRE(plan.mtp_mla_layout.prepare_groups.size() == 2U);
            CHECK(plan.mtp_mla_layout.prepare_groups[0].members.size() == 4U);
            CHECK(plan.mtp_mla_layout.prepare_groups[1].members.size() == 1U);
            CHECK_FALSE(plan.text_layer_layouts[0].kda_control_fused);

            std::unordered_map<std::string, artifact::Shape> lshapes;
            for (const auto& s : plan.device_specs) { lshapes.emplace(s.name, s.global_shape); }

            for (model::RankId r = 0; r < topo.world_size(); ++r) {
                const auto rp  = model::plan_rank_weights(plan.device_specs, topo, r);
                const auto req = artifact::build_rank_tensor_requests(
                    reader, rp, MemoryKind::Cpu, -1, artifact::HostAccess::CpuOnly,
                    &plan.device_composites, &lshapes);
                auto mp  = artifact::plan_materialization(reader, req.requests);
                auto mat = artifact::materialize(reader, std::move(mp));
                CHECK(mat.stats().host_capacity_bytes > 0U);

                const auto& rid = topo.rank(r);
                for (const auto& a : rp.assignments) {
                    if (a.name == "vision/patch_embedding") {
                        const bool is_vis_owner =
                            (rid.pp.rank == 0U && rid.tp.rank == 0U && rid.pcp.rank == 0U);
                        CHECK((a.ownership == model::WeightOwnership::Whole) == is_vis_owner);
                        CHECK((a.ownership == model::WeightOwnership::Omitted) == !is_vis_owner);
                    }
                    if (a.name == "dflash2/feature_projection") {
                        if (pc.tp_size > 1U) {
                            CHECK(a.ownership == model::WeightOwnership::Sliced);
                            CHECK(a.slice_axis == 0U);
                            CHECK(a.local_shape ==
                                  std::vector<std::uint64_t>{256U / pc.tp_size, 512U});
                        } else {
                            CHECK(a.ownership == model::WeightOwnership::Whole);
                        }
                    }
                    if (a.name == "text/layers/1/attention/key_up") {
                        const std::uint32_t mla_head_tp = pc.tp_size / std::max(1U, pc.dcp_size);
                        if (mla_head_tp == 1U) {
                            CHECK(a.ownership == model::WeightOwnership::Whole);
                            CHECK(a.local_shape[0] == 4U);
                        } else {
                            CHECK(a.ownership == model::WeightOwnership::Sliced);
                            CHECK(a.local_shape[0] == 4U / mla_head_tp);
                            const std::uint32_t lane = rid.tp.rank / std::max(1U, pc.dcp_size);
                            CHECK(a.axis_slices[0].begin == lane * (4U / mla_head_tp));
                        }
                    }
                }
            }
        }
    }

    // 3. Recipe C: Individual 5-way prepare
    {
        SyntheticGlm5NextArtifact art({.recipe = RecipeKind::RecipeC_Individual5Way});
        artifact::Reader reader(art.entry);
        const auto cfg  = parse_config(reader);
        const auto topo = model::build_topology(model::ParallelConfig{});
        const auto plan = build_sharding_plan(reader, cfg, topo);
        CHECK(plan.text_layer_layouts[1].mla.prepare_groups.size() == 5U);
        CHECK(plan.mtp_mla_layout.prepare_groups.size() == 5U);
    }

    // 4. Transposed kda/convolution geometry rejected fail-fast
    {
        ArtifactOptions opt{};
        opt.transpose_kda_conv = true;
        SyntheticGlm5NextArtifact art(opt);
        artifact::Reader reader(art.entry);
        const auto cfg  = parse_config(reader);
        const auto topo = model::build_topology(model::ParallelConfig{});
        CHECK_THROWS_AS((void)build_sharding_plan(reader, cfg, topo), artifact::ArtifactError);
    }
}

TEST_CASE("GLM5Next PP=2 compute-balanced stage planning and draft/token_embedding ownership") {
    SyntheticGlm5NextArtifact art({.recipe = RecipeKind::RecipeA_Fused5Way_Nvfp4Batched});
    model::ParallelConfig pc{};
    pc.pp_size = 2;
    normalize_glm5next_parallel_config(art.entry.string(), pc);
    REQUIRE(pc.stage_layers.size() == 2U);
    CHECK(pc.stage_layers[0].begin == 0U);
    CHECK(pc.stage_layers[1].end == 4U);
    CHECK(pc.stage_layers[0].end == pc.stage_layers[1].begin);
    CHECK(pc.stage_layers[0].end == 2U);

    artifact::Reader reader(art.entry);
    const auto cfg  = parse_config(reader);
    const auto topo = model::build_topology(pc);
    const auto plan = build_sharding_plan(reader, cfg, topo);
    CHECK(plan.has_draft_token_embedding);

    const auto rp0 = model::plan_rank_weights(plan.device_specs, topo, 0);
    const auto rp1 = model::plan_rank_weights(plan.device_specs, topo, 1);

    auto own_of = [](const model::RankWeightPlan& rp, std::string_view name) {
        for (const auto& a : rp.assignments) {
            if (a.name == name) { return a.ownership; }
        }
        throw std::logic_error("missing param " + std::string(name));
    };

    // Stage 0 owns text/token_embedding, vision, layers 0..1; omits draft/token_embedding, head, layers 2..3, MTP, DFlash2
    CHECK(own_of(rp0, "text/token_embedding") == model::WeightOwnership::Whole);
    CHECK(own_of(rp0, "vision/patch_embedding") == model::WeightOwnership::Whole);
    CHECK(own_of(rp0, "text/layers/1/input_norm") == model::WeightOwnership::Whole);
    CHECK(own_of(rp0, "text/layers/2/input_norm") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp0, "draft/token_embedding") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp0, "text/output_head") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp0, "text/layers/3/input_norm") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp0, "mtp/fc") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp0, "dflash2/feature_projection") == model::WeightOwnership::Omitted);

    // Stage 1 owns draft/token_embedding, head, proposal, layers 2..3, MTP, DFlash2; omits text/token_embedding, vision, layers 0..1
    CHECK(own_of(rp1, "text/token_embedding") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp1, "vision/patch_embedding") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp1, "text/layers/1/input_norm") == model::WeightOwnership::Omitted);
    CHECK(own_of(rp1, "text/layers/2/input_norm") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "draft/token_embedding") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "text/output_head") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "proposal/head") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "text/layers/3/input_norm") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "mtp/fc") == model::WeightOwnership::Whole);
    CHECK(own_of(rp1, "dflash2/feature_projection") == model::WeightOwnership::Whole);
}

TEST_CASE("GLM5Next ContextSchema exact bytes, fail-fast quants, replay records, and PD remap") {
    const auto cfg  = make_full_scale_glm5next_config();
    const auto topo = model::build_topology(model::ParallelConfig{});

    // Fail-fast on unsupported kv_quant / index_cache_quant
    {
        ContextBuildOptions bad{};
        bad.kv_quant = model::KvQuantKind::Int8G64;
        CHECK_THROWS_AS((void)build_context_layout(cfg, topo, 0, bad), std::invalid_argument);
    }
    {
        ContextBuildOptions bad{};
        bad.index_cache_quant = model::KvQuantKind::Int8G64;
        CHECK_THROWS_AS((void)build_context_layout(cfg, topo, 0, bad), std::invalid_argument);
    }

    // 1. Default FP8 + FP8 (11 MLA layers, 34 KDA layers, FP32 KDA state)
    {
        ContextBuildOptions opts{};
        const auto lay = build_context_layout(cfg, topo, 0, opts);
        CHECK(lay.local_mla_layers == 11U);
        CHECK(lay.local_kda_layers == 34U);
        CHECK(lay.kv_format.latent_quant == context::KvQuantFormat::Fp8Group128Ue8m0);
        CHECK(lay.kv_format.index_quant == context::KvQuantFormat::Fp8Group128Ue8m0);
        CHECK(lay.kv_format.index_hadamard);

        const auto& tr_lat = lay.compiled.paged_tracks.at(lay.main_latent_track_id);
        const auto& tr_idx = lay.compiled.paged_tracks.at(lay.main_index_track_id);
        CHECK(tr_lat.planes.size() == 2U);
        CHECK(tr_lat.record_bytes == 363264U); // 11 * (32768 + 256)
        CHECK(tr_lat.stride_bytes == 363264U);
        CHECK(tr_idx.planes.size() == 2U);
        CHECK(tr_idx.record_bytes == 22704U); // 11 * (2048 + 16)
        CHECK(tr_idx.stride_bytes == 22784U); // align256(22704)
        CHECK(tr_lat.stride_bytes + tr_idx.stride_bytes == 386048U); // 377.0 KiB/page

        const auto kda_rec = lay.state_field(lay.kda_recurrent_field_idx);
        const auto kda_cnv = lay.state_field(lay.kda_conv_field_idx);
        const auto raw_k   = lay.state_field(lay.main_kpool_raw_keys_field_idx);
        const auto raw_g   = lay.state_field(lay.main_kpool_raw_gates_field_idx);
        const auto sh      = lay.state_field(lay.sample_hidden_field_idx);
        CHECK(kda_rec.dtype == DType::FP32);
        CHECK(kda_rec.layers * kda_rec.layer_stride_bytes == 34ULL * 128U * 128U * 64U * 4U); // 136 MiB
        CHECK(kda_cnv.layers * kda_cnv.layer_stride_bytes == 34ULL * 24576U * 3U * 2U);
        CHECK(raw_k.per_layer_bytes == 768U);
        CHECK(raw_g.per_layer_bytes == 768U);
        CHECK(sh.per_layer_bytes == 8192U);
    }

    // 2. BF16 + BF16 + BF16 KDA state
    {
        ContextBuildOptions opts{};
        opts.kv_quant           = model::KvQuantKind::Bf16;
        opts.index_cache_quant  = model::KvQuantKind::Bf16;
        opts.linear_state_dtype = DType::BF16;
        const auto lay          = build_context_layout(cfg, topo, 0, opts);
        CHECK_FALSE(lay.kv_format.index_hadamard);
        CHECK(lay.compiled.paged_tracks.at(lay.main_latent_track_id).record_bytes == 720896U);
        CHECK(lay.compiled.paged_tracks.at(lay.main_index_track_id).record_bytes == 45056U);
        const auto kda_rec = lay.state_field(lay.kda_recurrent_field_idx);
        CHECK(kda_rec.dtype == DType::BF16);
        CHECK(kda_rec.layers * kda_rec.layer_stride_bytes == 34ULL * 128U * 128U * 64U * 2U); // 68 MiB
    }

    // 3. Mixed FP8 latent + BF16 index + MTP + DFlash2 (adjacent SWA COW check!)
    {
        ContextBuildOptions opts{};
        opts.kv_quant          = model::KvQuantKind::Fp8G128;
        opts.index_cache_quant = model::KvQuantKind::Bf16;
        opts.enable_mtp        = true;
        opts.enable_dflash     = true;
        const auto lay         = build_context_layout(cfg, topo, 0, opts);
        CHECK(lay.kv_format.latent_quant == context::KvQuantFormat::Fp8Group128Ue8m0);
        CHECK(lay.kv_format.index_quant == context::KvQuantFormat::None);
        CHECK_FALSE(lay.kv_format.index_hadamard);
        CHECK(lay.compiled.paged_tracks.at(lay.mtp_latent_track_id).spec.frontier_lag_tokens == 1U);
        CHECK(lay.compiled.paged_tracks.at(lay.mtp_index_track_id).spec.frontier_lag_tokens == 1U);
        CHECK(lay.state_field(lay.mtp_conditioning_field_idx).per_layer_bytes == 8192U);
        CHECK(lay.state_field(lay.mtp_kpool_raw_keys_field_idx).per_layer_bytes == 768U);
        CHECK(lay.state_field(lay.mtp_kpool_raw_gates_field_idx).per_layer_bytes == 768U);

        // DFlash2 SWA K (BF16) and V (FP16) must be strictly adjacent for single-copy COW!
        const auto swa_k = lay.state_field(lay.dflash_swa_k_field_idx);
        const auto swa_v = lay.state_field(lay.dflash_swa_v_field_idx);
        CHECK(swa_k.dtype == DType::BF16);
        CHECK(swa_v.dtype == DType::FP16);
        CHECK(swa_k.layers == 5U);
        CHECK(swa_v.layers == 5U);
        CHECK(lay.dflash_swa_capacity == 2048U);
        CHECK(lay.dflash_swa_padded_cap == 2048U);
        CHECK(swa_v.offset_bytes == swa_k.offset_bytes + swa_k.layers * swa_k.layer_stride_bytes);

        // Replay record layout planning + binding + compact width verification
        const auto rlay = plan_glm5next_replay_records(cfg.text, lay, /*max_width=*/8, /*max_batch=*/4);
        CHECK(rlay.total_bytes > 0U);
        CHECK((rlay.total_bytes % 256U) == 0U);
        alignas(256) std::vector<std::byte> storage(rlay.total_bytes + 256U);
        const auto base_addr = reinterpret_cast<std::uintptr_t>(storage.data());
        const auto aligned_off = (256U - (base_addr & 255U)) & 255U;
        MemorySpan span{storage.data() + aligned_off, rlay.total_bytes, MemoryKind::Cpu, -1};
        const auto bound = rlay.bind(span, /*width=*/4, /*batch=*/2);
        CHECK(bound.kda.spec.kind == ops::LinearReplayKind::Kda);
        CHECK(bound.kda.spec.layers == 34);
        CHECK(bound.kda.spec.width == 4);
        CHECK(bound.kpool_raw_keys.ne[0] == 128);
        CHECK(bound.kpool_raw_keys.ne[1] == 4);
        CHECK(bound.kpool_raw_keys.ne[2] == 2);
        CHECK(bound.kpool_raw_keys.ne[3] == 11);
        const auto kpool_w = bound.kpool_layer(3);
        CHECK(kpool_w.raw_keys.ne[0] == 128);
        CHECK(kpool_w.raw_keys.ne[3] == 1);
        const auto kpool_r = bound.kpool_read_view();
        CHECK(kpool_r.raw_keys.ne[3] == 11);
        CHECK(kpool_r.base_positions.ne[0] == 2);
        CHECK(kpool_r.valid_columns.ne[0] == 2);
    }

    // 4. Heterogeneous PD remap verification across 4 P->D topology pairs
    ContextBuildOptions pd_opts{};
    pd_opts.enable_mtp    = true;
    pd_opts.enable_dflash = true;

    model::ParallelConfig p_pp2{};
    p_pp2.pp_size      = 2;
    p_pp2.stage_layers = {{0, 25}, {25, 45}};

    model::ParallelConfig p_pcp2_ep2{};
    p_pcp2_ep2.pcp_size = 2;
    p_pcp2_ep2.ep_size  = 2;

    model::ParallelConfig p_tp2_dcp2{};
    p_tp2_dcp2.tp_size  = 2;
    p_tp2_dcp2.dcp_size = 2;

    model::ParallelConfig p_tp2{};
    p_tp2.tp_size = 2;

    model::ParallelConfig d_dp2_ep2{};
    d_dp2_ep2.dp_size = 2;
    d_dp2_ep2.ep_size = 2;

    model::ParallelConfig d_tp1{};

    const auto inst_pp2      = build_pd_instance(cfg, p_pp2, pd_opts);
    const auto inst_pcp2_ep2 = build_pd_instance(cfg, p_pcp2_ep2, pd_opts);
    const auto inst_tp2_dcp2 = build_pd_instance(cfg, p_tp2_dcp2, pd_opts);
    const auto inst_tp2      = build_pd_instance(cfg, p_tp2, pd_opts);
    const auto inst_dp2_ep2  = build_pd_instance(cfg, d_dp2_ep2, pd_opts);
    const auto inst_tp1      = build_pd_instance(cfg, d_tp1, pd_opts);

    // Pair 1: P(PP2) -> D(TP2+DCP2) (with draft context included!)
    {
        const auto plan =
            model::compile_pd_remap(inst_pp2, inst_tp2_dcp2, {.include_draft = true});
        CHECK(plan.cp_period == 2U);
        CHECK(plan.dst_ranks.size() == 2U);
        CHECK(plan.includes_draft);
        CHECK_FALSE(plan.paged_ops_for(0, 0).empty());
        CHECK_FALSE(plan.paged_ops_for(1, 1).empty());
        CHECK_FALSE(plan.state_ops_for(0).empty());
        CHECK_FALSE(plan.state_ops_for(1).empty());
    }

    // Pair 2: P(PCP2+EP2) -> D(DP2+EP2) (both DP replicas)
    {
        for (std::uint32_t rep = 0; rep < 2U; ++rep) {
            const auto plan = model::compile_pd_remap(
                inst_pcp2_ep2, inst_dp2_ep2, {.dst_replica_id = rep, .include_draft = true});
            CHECK(plan.cp_period == 2U);
            CHECK(plan.dst_ranks.size() == 1U);
            CHECK_FALSE(plan.paged_ops_for(0, 0).empty());
            CHECK_FALSE(plan.paged_ops_for(0, 1).empty());
            CHECK_FALSE(plan.state_ops_for(0).empty());
        }
    }

    // Pair 3: P(TP2) -> D(TP1)
    {
        const auto plan = model::compile_pd_remap(inst_tp2, inst_tp1, {.include_draft = true});
        CHECK(plan.cp_period == 1U);
        CHECK(plan.dst_ranks.size() == 1U);
        CHECK_FALSE(plan.paged_ops_for(0, 0).empty());
        CHECK_FALSE(plan.state_ops_for(0).empty());
    }

    // Pair 4: P(TP2+DCP2) -> D(TP1)
    {
        const auto plan = model::compile_pd_remap(inst_tp2_dcp2, inst_tp1, {.include_draft = true});
        CHECK(plan.cp_period == 2U);
        CHECK(plan.dst_ranks.size() == 1U);
        CHECK_FALSE(plan.paged_ops_for(0, 0).empty());
        CHECK_FALSE(plan.paged_ops_for(0, 1).empty());
        const auto sops = plan.state_ops_for(0);
        CHECK_FALSE(sops.empty());
        bool from_r0 = false;
        bool from_r1 = false;
        for (const auto& op : sops) {
            if (op.src_rank == 0U) { from_r0 = true; }
            if (op.src_rank == 1U) { from_r1 = true; }
        }
        CHECK(from_r0);
        CHECK(from_r1);
    }
}

TEST_CASE("GLM5Next accounts for inline decision graphs in each speculative bucket") {
    using namespace ninfer::models::common;
    model::ModelLoadOptions cfg{};
    cfg.parallel.tp_size  = 2;
    cfg.parallel.dcp_size = 2;
    const auto topo       = model::build_topology(cfg.parallel);

    DeviceProperties device{};
    device.max_graph_executables      = 104;
    device.prefer_eager_light_heads   = true;
    device.min_graph_executable_bytes = 4U << 20;
    for (const auto& [batch, spec, drafts, graphs] : {
             std::tuple{64U, model::SpeculativeKind::None, 0U, 18U},
             std::tuple{40U, model::SpeculativeKind::Mtp, 4U, 60U},
             std::tuple{64U, model::SpeculativeKind::DFlash, 7U, 72U},
             std::tuple{256U, model::SpeculativeKind::DFlash, 7U, 88U},
         }) {
        CAPTURE(batch);
        cfg.max_batch_size = batch;
        cfg.speculative    = spec;
        cfg.draft_tokens   = drafts;
        const GraphCapturePolicy policy{.zero_source_vtp_proposal = true,
                                        .inline_spec_decision        = drafts != 0U};
        const auto buckets = select_graph_buckets(cfg, topo, 45, device, policy);
        CHECK(buckets == make_fine_graph_buckets(batch));
        const auto plan = plan_batched_graphs({cfg, topo, 45, true, buckets, device}, policy);
        CHECK(total_planned_graphs(plan.memory) == graphs);
        CHECK(plan.memory.min_graph_executable_bytes == device.min_graph_executable_bytes);
    }
}

TEST_CASE("Vocabulary peers preserve rank order and share one penalty slot per replica row") {
    using namespace ninfer::models::common;
    model::ParallelConfig pc;
    pc.dp_size       = 8;
    pc.tp_size       = 2;
    pc.vocab_tp_size = 8;
    auto topo        = model::build_topology(pc);
    for (auto rank : {8U, 9U}) {
        const auto peers = resolve_vtp_peer_replicas(topo, rank);
        CHECK(peers.peer_dp_ranks == std::vector<unsigned>{4, 4, 5, 5, 6, 6, 7, 7});
        CHECK(peers.distinct_dp_ranks == std::vector<unsigned>{4, 5, 6, 7});
        CHECK(peers.peer_replica_ordinal == std::vector<unsigned>{0, 0, 1, 1, 2, 2, 3, 3});
        CHECK(peers.is_replica_token_authority == (rank == 8U));
    }
    pc.tp_size  = 1;
    pc.pcp_size = 2;
    topo        = model::build_topology(pc);
    CHECK_FALSE(resolve_vtp_peer_replicas(topo, 1).is_replica_token_authority);
    pc.pcp_size   = 1;
    topo          = model::build_topology(pc);
    const auto dp = resolve_vtp_peer_replicas(topo, 5);
    CHECK(dp.distinct_dp_ranks == std::vector<unsigned>{0, 1, 2, 3, 4, 5, 6, 7});
    CHECK(dp.peer_replica_ordinal == dp.distinct_dp_ranks);
    CHECK(dp.is_replica_token_authority);

    pc.vocab_tp_size = 1;
    const auto local = resolve_vtp_peer_replicas(model::build_topology(pc), 5);
    CHECK(local.peer_dp_ranks == std::vector<unsigned>{5});
    CHECK(local.distinct_dp_ranks == local.peer_dp_ranks);
    CHECK(local.peer_replica_ordinal == std::vector<unsigned>{0});
    // 65 tokens occupy three words per plane. Four replicas, each with 17 slots.
    CHECK(ShardedPenaltyState::device_bytes(17, 4, 65) == 68 * (24 + 130));
    CHECK(ShardedPenaltyState::device_bytes(17, 4, 65, false) == 68 * 24);
}

TEST_CASE("Decision sets distinguish peer grammar waits from local requests and split heads") {
    using namespace ninfer::models::common;
    constexpr std::array served{2U, 3U, 4U, 5U};
    model::CollectiveEnvelope env;
    for (auto id : {5U, 4U, 3U, 2U, 1U}) {
        auto& cmd      = env.replica_commands.emplace_back();
        cmd.replica_id = id;
        cmd.mode       = model::StepMode::SpeculativeVerify;
        if (id == 4) {
            cmd.mode = model::StepMode::ZeroSource;
        } else {
            auto& row            = cmd.work.emplace_back();
            row.kind             = model::SequenceWorkKind::SpecVerify;
            row.has_grammar_mask = id != 3;
        }
    }
    CHECK_FALSE(env.replica_commands[2].needs_local_decision());
    CHECK(vtp_expected_decision_replicas(env, served, false) == std::vector<unsigned>{2, 5});
    CHECK(vtp_expected_decision_replicas(env, served, true).empty());
    for (auto& cmd : env.replica_commands) {
        if (!cmd.work.empty()) cmd.mode = model::StepMode::Decode;
        cmd.split_head_decision = true;
    }
    CHECK(vtp_expected_decision_replicas(env, served, true) == std::vector<unsigned>{2, 3, 4, 5});
    env.replica_commands[1].mode = model::StepMode::Idle;
    CHECK(vtp_expected_decision_replicas(env, served, true) == std::vector<unsigned>{2, 3, 5});
}

TEST_CASE("Sampling descriptors preserve unclipped and wide support and isolate penalty flags") {
    using ninfer::models::common::build_sampling_row_desc;
    using Row = ops::SamplingRowDesc;
    model::SequenceStepWork w;
    auto& s           = w.sampling;
    const auto greedy = build_sampling_row_desc(w, -1, -1);
    CHECK(greedy.is_pure_greedy_fast());
    CHECK(greedy.flags == 0);
    CHECK(greedy.penalty_slot == -1);
    s.temperature = 0.8F;
    s.top_k       = -1;
    s.top_p       = 1.2F;
    s.min_p       = -1;
    CHECK(build_sampling_row_desc(w, -1, -1).is_unclipped_stochastic());

    s.top_k              = 1000;
    s.top_p              = 0.8F;
    s.min_p              = 0.1F;
    s.seed               = 0x123456789abcdef0ULL;
    s.repetition_penalty = 1.3F;
    CHECK(build_sampling_row_desc(w, 7, -1).flags == Row::kFlagHasRepPen);
    s.presence_penalty = -0.5F;
    CHECK(build_sampling_row_desc(w, 7, -1).flags ==
          (Row::kFlagHasRepPen | Row::kFlagHasOutputPen));
    s.presence_penalty     = 0;
    s.frequency_penalty    = 0.25F;
    s.return_logprobs      = true;
    s.top_logprobs         = 100;
    s.stop_token_ids       = {-1, 7, 9, 9, 20, 21, 22, 23, 24, 25};
    w.min_tokens_remaining = 3;
    constexpr std::array<TokenId, 2> eos{7, 10};
    const auto desc = build_sampling_row_desc(w, 17, 0, true, true, eos);
    CHECK(desc.temperature == s.temperature);
    CHECK(desc.top_k == 1000);
    CHECK(desc.top_p == s.top_p);
    CHECK(desc.min_p == s.min_p);
    CHECK(desc.seed == s.seed);
    CHECK(desc.repetition_penalty == s.repetition_penalty);
    CHECK(desc.frequency_penalty == s.frequency_penalty);
    CHECK(desc.penalty_slot == 17);
    CHECK(desc.mask_slot == 0);
    CHECK(desc.logprob_top_k == ops::kMaxTopLogprobs);
    CHECK(desc.min_tokens_remaining == 3);
    CHECK(desc.flags ==
          (Row::kFlagHasFreqPen | Row::kFlagHasOutputPen | Row::kFlagHasRepPen | Row::kFlagHasMask |
           Row::kFlagWantLogprobs | Row::kFlagTop1Prob | Row::kFlagRejectAtExtent));
    REQUIRE(desc.num_banned_tokens == Row::kMaxBannedTokens);
    CHECK(std::ranges::equal(desc.banned_tokens, std::array{7, 10, 9, 20, 21, 22, 23, 24}));
    s.ignore_eos = true;
    CHECK(build_sampling_row_desc(w, 17, -1).num_banned_tokens == 0);
}

TEST_CASE("Coupled decode plans and dispatch agree on every captured width and batch") {
    using namespace ninfer::models::common;
    model::ModelLoadOptions cfg{};
    cfg.draft_tokens = 5;
    for (const auto [dp, vtp] : {std::array{8U, 8U}, std::array{16U, 8U}, std::array{16U, 16U}}) {
        for (auto kind : {model::SpeculativeKind::Mtp, model::SpeculativeKind::DFlash}) {
            cfg.speculative      = kind;
            cfg.parallel.dp_size = cfg.parallel.ep_size = dp;
            cfg.parallel.vocab_tp_size                  = vtp;
            const auto topology                         = model::build_topology(cfg.parallel);
            for (bool limited : {false, true}) {
                DeviceProperties device{};
                device.max_graph_executables    = limited ? 104U : 0U;
                device.prefer_eager_light_heads = limited;
                const GraphCapturePolicy policy{.zero_source_vtp_proposal = true,
                                                .inline_spec_decision        = limited};
                for (auto batch : {1U, 12U, 20U, 24U, 36U, 40U, 48U, 64U, 65U}) {
                    CAPTURE(dp);
                    CAPTURE(vtp);
                    CAPTURE(limited);
                    CAPTURE(batch);
                    cfg.max_batch_size = batch;
                    auto expected      = make_fine_graph_buckets(batch);
                    if (limited && batch == 40U) {
                        expected = {1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40};
                    } else if (limited && batch == 48U) {
                        expected = {1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 32, 40, 48};
                    } else if (limited && (batch == 64U || batch == 65U)) {
                        expected = {1, 2, 3, 4, 6, 8, 12, 16, 20, 24, 32, 40, 48, batch};
                    }
                    const auto buckets = select_graph_buckets(cfg, topology, 45, device, policy);
                    REQUIRE(buckets == expected);
                    const auto plan =
                        plan_batched_graphs({cfg, topology, 45, true, buckets, device}, policy);
                    std::size_t shapes = 0;
                    for (auto b : buckets) {
                        const bool mid = !limited && b <= 4;
                        const auto widths =
                            mid ? std::vector<unsigned>{3, 6} : std::vector<unsigned>{6};
                        CHECK(planned_spec_verify_widths(b, 5, device) == widths);
                        for (unsigned w = 1; w <= 6; ++w) {
                            const auto chosen = select_graph_verify_width(w, b, 5, device);
                            CHECK(chosen == (w == 1 ? 1U : mid && w <= 3 ? 3U : 6U));
                        }
                        shapes += 1 + widths.size();
                    }
                    CHECK(plan.batches.size() == 2 * shapes);
                    const auto full = limited ? 3U * buckets.size() : shapes;
                    CHECK(plan.memory.full_trunk_graphs == full);
                    CHECK(plan.memory.zero_source_trunk_graphs == shapes);
                    const auto graphs = total_planned_graphs(plan.memory);
                    CHECK(graphs == (limited ? 7U * buckets.size() : 5U * shapes - buckets.size()));
                    if (limited) {
                        CHECK(graphs <= device.max_graph_executables);
                        for (const auto& entry : plan.batches) {
                            CHECK((entry.verify_width == 1U || entry.verify_width == 6U));
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("Pipeline partition distributes unweighted residual layers to the first stages") {
    const std::vector<double> unweighted(45);
    for (const auto& split :
         {std::vector<unsigned>{12, 11, 11, 11}, std::vector<unsigned>{6, 6, 6, 6, 6, 5, 5, 5}}) {
        const auto stages = model::plan_balanced_stage_layers(
            unweighted, 0, 0, static_cast<std::uint32_t>(split.size()));
        REQUIRE(stages.size() == split.size());
        for (std::size_t i = 0; i < split.size(); ++i) {
            CHECK(stages[i].end - stages[i].begin == split[i]);
        }
    }
}

TEST_CASE("plan_glm5next_stage_layers ignores optional speculative/vision bytes and balances MoE layers") {
    SyntheticGlm5NextArtifact art_full(ArtifactOptions{});
    ArtifactOptions opt_plain{};
    opt_plain.include_mtp      = false;
    opt_plain.include_dflash2  = false;
    opt_plain.include_vision   = false;
    opt_plain.include_proposal = false;
    SyntheticGlm5NextArtifact art_plain(opt_plain);

    artifact::Reader r_full(art_full.entry);
    artifact::Reader r_plain(art_plain.entry);
    const auto cfg_full  = parse_config(r_full);
    const auto cfg_plain = parse_config(r_plain);

    const auto full_pp2  = plan_glm5next_stage_layers(r_full, cfg_full, 2U);
    const auto plain_pp2 = plan_glm5next_stage_layers(r_plain, cfg_plain, 2U);
    REQUIRE(full_pp2.size() == 2U);
    CHECK(full_pp2[0].begin == plain_pp2[0].begin);
    CHECK(full_pp2[0].end == plain_pp2[0].end);
    CHECK(full_pp2[1].begin == plain_pp2[1].begin);
    CHECK(full_pp2[1].end == plain_pp2[1].end);

    // Full GLM-5.3-Flash byte profile: 3 Dense (0.303 GB) + 42 MoE (4.045 GB) + 0.25 * 0.654 GB head.
    // Must split into exact 21 vs 21 MoE layers: [0, 24) and [24, 45) for PP=2.
    std::vector<double> costs(45, 4.045e9);
    costs[0] = costs[1] = costs[2] = 0.303e9;
    const auto pp2 = model::plan_balanced_stage_layers(costs, 0.0, 0.654e9 * 0.25, 2U);
    REQUIRE(pp2.size() == 2U);
    CHECK(pp2[0].begin == 0U);
    CHECK(pp2[0].end == 24U);
    CHECK(pp2[1].begin == 24U);
    CHECK(pp2[1].end == 45U);

    const auto pp4 = model::plan_balanced_stage_layers(costs, 0.0, 0.654e9 * 0.25, 4U);
    REQUIRE(pp4.size() == 4U);
    CHECK(pp4[0].end == 13U); // 3 Dense + 10 MoE
    CHECK(pp4[1].end == 24U); // 11 MoE
    CHECK(pp4[2].end == 35U); // 11 MoE
    CHECK(pp4[3].end == 45U); // 10 MoE + head

    // Preserve the original active-compute partition, including minimax tie breaks.
    Glm5NextConfig full45 = cfg_plain;
    full45.text.dense_intermediate   = 12288;
    full45.text.moe.top_k            = 8;
    full45.text.moe.shared_experts   = 1;
    full45.text.moe.intermediate     = 1536;
    full45.text.layers.assign(45U, LayerConfig{});
    for (std::uint32_t l = 0U; l < 45U; ++l) {
        full45.text.layers[l].ffn = (l < 3U) ? FfnKind::Dense : FfnKind::Moe;
    }
    using Ranges = std::vector<model::StageLayerRange>;
    CHECK(plan_glm5next_stage_layers(r_plain, full45, 1U) == Ranges{{0, 45}});
    CHECK(plan_glm5next_stage_layers(r_plain, full45, 2U) == Ranges{{0, 23}, {23, 45}});
    CHECK(plan_glm5next_stage_layers(r_plain, full45, 4U) ==
          Ranges{{0, 12}, {12, 23}, {23, 34}, {34, 45}});
    CHECK(plan_glm5next_stage_layers(r_plain, full45, 8U) ==
          Ranges{{0, 6}, {6, 11}, {11, 16}, {16, 22}, {22, 28}, {28, 34}, {34, 40}, {40, 45}});
}

TEST_CASE("VocabTP replicates the input table and partitions only output rows") {
    SyntheticGlm5NextArtifact art({.routed_experts = 8});
    artifact::Reader reader(art.entry);
    const auto glm = parse_config(reader);
    REQUIRE(glm.dflash.is_v2);
    REQUIRE(glm.mtp.present);
    const auto v = glm.text.vocab_size;
    const auto h = glm.text.hidden_size;
    models::qwen4::Qwen4Config q4{};
    q4.text.vocab_size        = v;
    q4.text.hidden_size       = h;
    q4.text.has_proposal_head = true;
    q4.dflash                 = glm.dflash;
    models::qwen3_5::Qwen35Config q35{};
    q35.text.vocab_size    = v;
    q35.text.hidden_size   = h;
    q35.text.proposal_rows = v;
    q35.dflash             = glm.dflash;

    model::ParallelConfig pc{};
    pc.dp_size = pc.ep_size = pc.vocab_tp_size = 8;
    const auto topo                            = model::build_topology(pc);
    const auto check_plan                      = [&](const auto& plan) {
        for (model::RankId r = 0; r < topo.world_size(); ++r) {
            const auto rp = model::plan_rank_weights(plan.device_specs, topo, r);
            int tables = 0, heads = 0;
            for (const auto& a : rp.assignments) {
                if (a.name.ends_with("/token_embedding")) {
                    ++tables;
                    CHECK(a.ownership == model::WeightOwnership::Whole);
                    CHECK(a.local_shape == artifact::Shape{v, h});
                    CHECK(a.axis_slices.empty());
                }
                if (a.name == "text/output_head" || a.name == "proposal/head") {
                    ++heads;
                    CHECK(a.ownership == model::WeightOwnership::Sliced);
                    CHECK(a.local_shape == artifact::Shape{v / 8, h});
                    CHECK(a.axis_slices ==
                          std::vector<model::SliceRange>{{r * v / 8, (r + 1) * v / 8}});
                }
            }
            CHECK(tables == 1);
            CHECK(heads == 2);
        }
    };
    check_plan(build_sharding_plan(reader, glm, topo));
    check_plan(models::qwen4::build_sharding_plan(reader, q4, topo));
    check_plan(models::qwen3_5::build_sharding_plan(reader, q35, topo));

    pc.pp_size             = 2;
    pc.stage_layers        = {{0, 2}, {2, 4}};
    const auto pipe        = model::build_topology(pc);
    const auto check_draft = [&](const auto& plan) {
        for (model::RankId r = 0; r < pipe.world_size(); ++r) {
            const auto rp    = model::plan_rank_weights(plan.device_specs, pipe, r);
            const bool first = pipe.rank(r).pp.rank == 0;
            int tables       = 0;
            for (const auto& a : rp.assignments) {
                if (!a.name.ends_with("/token_embedding")) continue;
                ++tables;
                const bool local =
                    a.name == (first ? "text/token_embedding" : "draft/token_embedding");
                CHECK(a.ownership ==
                      (local ? model::WeightOwnership::Whole : model::WeightOwnership::Omitted));
                if (local) CHECK(a.local_shape == artifact::Shape{v, h});
            }
            CHECK(tables == 2);
        }
    };
    check_draft(build_sharding_plan(reader, glm, pipe));
    check_draft(models::qwen4::build_sharding_plan(reader, q4, pipe));
}

TEST_CASE("Qwen3.5 tied output plans explicit LinearMatrix head and deduplicates when unprepared") {
    SyntheticGlm5NextArtifact art;
    artifact::Reader reader(art.entry);
    models::qwen3_5::Qwen35Config cfg{};
    cfg.text.tie_word_embeddings = true;
    cfg.text.vocab_size          = SyntheticGlm5NextArtifact::kV;
    cfg.text.hidden_size         = SyntheticGlm5NextArtifact::kH;
    const auto v = cfg.text.vocab_size, h = cfg.text.hidden_size;
    for (auto pp : {1U, 2U}) {
        for (auto degree : {1U, 4U, 8U}) {
            CAPTURE(pp);
            CAPTURE(degree);
            model::ParallelConfig pc{};
            pc.dp_size = pc.vocab_tp_size = degree;
            pc.pp_size                    = pp;
            const auto topo               = model::build_topology(pc);
            const auto plan               = models::qwen3_5::build_sharding_plan(reader, cfg, topo);
            REQUIRE(plan.device_specs.size() == 3U); // table, final norm, and output_head
            CHECK(plan.device_specs[0].usage == WeightUsage::LookupTable);
            CHECK(plan.device_specs[2].name == "text/output_head");
            CHECK(plan.device_specs[2].usage == WeightUsage::LinearMatrix);
            for (model::RankId r = 0; r < topo.world_size(); ++r) {
                const auto rp     = model::plan_rank_weights(plan.device_specs, topo, r);
                const auto& table = rp.assignments.front();
                const auto& head  = rp.assignments.back();
                REQUIRE(table.name == "text/token_embedding");
                REQUIRE(head.name == "text/output_head");
                CHECK(table.ownership ==
                      (topo.rank(r).pp.rank == 0U ? model::WeightOwnership::Whole
                                                  : model::WeightOwnership::Omitted));
                if (topo.rank(r).pp.rank + 1 != pp) {
                    CHECK(head.ownership == model::WeightOwnership::Omitted);
                    continue;
                }
                const auto req = artifact::build_rank_tensor_requests(
                    reader, rp, MemoryKind::Cpu, -1, artifact::HostAccess::CpuOnly,
                    &plan.device_composites);
                auto mp        = artifact::plan_materialization(reader, req.requests);
                const auto hid = mp.requests.at(req.assignment_request_index.back().value());
                if (pp == 1U && degree == 1U) {
                    // When unprepared on PP=1 VTP=1, tied embedding and output_head share storage.
                    const auto tid = mp.requests.at(req.assignment_request_index.front().value());
                    CHECK(tid == hid);
                }
                auto mat           = artifact::materialize(reader, std::move(mp));
                const auto& parent = mat.parent(hid, MemoryKind::Cpu, -1);
                const auto rows    = v / degree;
                CHECK(parent.geometry.shape == std::vector<std::uint64_t>{rows, h});
            }
        }
    }
}
