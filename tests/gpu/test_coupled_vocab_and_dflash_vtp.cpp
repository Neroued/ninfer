#include <doctest.h>

#include "common/coupled_vocab.h"
#include "common/dflash/executor.h"
#include "ninfer/ops/weight_preparer.h"
#include "ninfer/core/context_bridge.h"
#include "ninfer/core/device.h"
#include "ninfer/core/graph.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/elementwise.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::models::common;
using namespace ninfer::models::common::dflash;
using comm::Collective;
using comm::CollectiveCall;

// Advance every virtual rank to the next collective, snapshot its actual send buffer,
// then replay the prefix using peer snapshots. All rank computations and copies use
// one device stream. The final pass captures and launches each full forward graph.
class SimulatedVtp final : public comm::CollectiveGroup {
    struct Pending {};

    std::uint32_t ranks_, rank_ = 0;
    std::size_t cursor_ = 0;

public:
    struct Round {
        CollectiveCall call;
        std::vector<DeviceBuffer> sends;
    };

    std::vector<Round> rounds;

    explicit SimulatedVtp(std::uint32_t ranks) : ranks_(ranks) {}

    std::string_view backend_name() const noexcept override { return "simulated"; }

    model::GroupId group_id() const noexcept override { return 0; }

    std::uint32_t rank() const noexcept override { return rank_; }

    std::uint32_t size() const noexcept override { return ranks_; }

    StreamDomain stream_domain() const noexcept override { return StreamDomain::Compute; }

    Locality locality() const noexcept override { return {}; }

    model::GroupFabricProfile fabric_profile() const noexcept override {
        return model::GroupFabricProfile::Unknown;
    }

    comm::SymmetricWindowHandle register_window(MemorySpan) override { return {}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    void exchange(std::span<const comm::PeerTransfer>, const ExecutionView*,
                  comm::CommExecutionHint) override {
        throw std::logic_error("unexpected exchange");
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {
        throw std::logic_error("unexpected variable all-to-all");
    }

    void enqueue(const CollectiveCall& call, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView* exec, comm::CommExecutionHint) override {
        const bool gather = call.operation == Collective::AllGather;
        const bool reduce = call.operation == Collective::ReduceScatter;
        const auto chunk  = call.count * dtype_size(call.dtype);
        if ((!gather && !reduce && call.operation != Collective::AllToAll) ||
            src.bytes != chunk * (gather ? 1 : ranks_) ||
            dst.bytes != chunk * (reduce ? 1 : ranks_)) {
            throw std::logic_error("unexpected collective or byte count");
        }
        if (cursor_ == rounds.size()) rounds.push_back({call, {}});
        auto& round = rounds.at(cursor_++);
        if (call != round.call) throw std::logic_error("rank collective mismatch");
        if (round.sends.size() < ranks_) {
            auto& snapshot = round.sends.emplace_back(0, src.bytes);
            copy_bytes_async(snapshot.span(), src, *exec);
            throw Pending{};
        }
        for (unsigned r = 0; r < ranks_; ++r) {
            auto from = r == rank_ ? src : ConstMemorySpan(round.sends[r].span());
            from      = from.subspan(gather ? 0 : rank_ * chunk, chunk);
            if (reduce && r > 0) {
                if (call.dtype != DType::BF16 || call.reduction != comm::Reduction::Sum)
                    throw std::logic_error("unexpected reduction");
                const auto n = static_cast<int>(call.count);
                Tensor x(dst, DType::BF16, {n});
                Tensor y(const_cast<std::byte*>(from.data), from.kind, from.device_id, DType::BF16,
                         {n});
                ops::residual_add(y, x, *exec);
            } else {
                copy_bytes_async(dst.subspan(r * chunk, chunk), from, *exec);
            }
        }
    }

    void run(const ExecutionView& exec, const auto& forward) {
        for (;;) {
            unsigned pending = 0;
            for (rank_ = 0; rank_ < ranks_; ++rank_) {
                cursor_ = 0;
                try {
                    forward(rank_);
                } catch (Pending&) { ++pending; }
            }
            REQUIRE((pending == 0 || pending == ranks_));
            if (!pending) break;
        }
        for (rank_ = 0; rank_ < ranks_; ++rank_) {
            cursor_ = 0;
            ExecutionGraph graph;
            graph.capture(exec, [&] { forward(rank_); });
            REQUIRE(cursor_ == rounds.size());
            graph.launch(exec);
        }
    }
};

std::uint16_t bf16(float x) {
    const auto bits = std::bit_cast<std::uint32_t>(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

struct Fixture {
    DeviceContext device{0};
    ExecutionView exec = device.compute_view();
    std::vector<DeviceBuffer> buffers;

    MemorySpan allocate(std::size_t bytes) { return buffers.emplace_back(0, bytes).span(); }

    MemorySpan upload(const auto& values) {
        auto span = allocate(values.size() * sizeof(values[0]));
        copy_bytes(span, {reinterpret_cast<const std::byte*>(values.data()), span.bytes}, exec);
        return span;
    }

    template <class T>
    std::vector<T> read(ConstMemorySpan span) {
        std::vector<T> result(span.bytes / sizeof(T));
        copy_bytes({reinterpret_cast<std::byte*>(result.data()), span.bytes}, span, exec);
        return result;
    }

    Tensor output(DType type, std::initializer_list<int> shape) {
        return Tensor(allocate(Tensor::metadata(type, shape).bytes()), type, shape);
    }

    Weight matrix(int n, int k, const auto& value, bool fp8 = false) {
        const auto type   = fp8 ? QType::FP8_E4M3FN_ROW_BF16 : QType::BF16;
        const auto layout = fp8 ? QuantLayout::RowScale : QuantLayout::Contiguous;
        const auto g =
            weight_geometry(type, layout, std::array{std::uint64_t(n), std::uint64_t(k)});
        std::vector<std::byte> data(g.bytes);
        auto* words = reinterpret_cast<std::uint16_t*>(data.data());
        for (int i = 0; i < n * k; ++i) {
            const float x = value(i / k, i % k);
            if (fp8) {
                // One signed unit code per nonzero row; magnitude is the BF16 scale.
                data[i] = std::byte(x > 0 ? 0x38 : x < 0 ? 0xb8 : 0);
                if (x != 0) words[g.scale_offset / 2 + i / k] = bf16(std::abs(x));
            } else {
                words[i] = bf16(x);
            }
        }
        const auto preparer = ops::make_weight_preparer();
        const artifact::WeightPrepRequest prep_req{g, WeightUsage::LinearMatrix, 0U};
        const auto prep = preparer ? preparer->plan_device_weight(prep_req)
                                   : artifact::WeightPrepPlan{g.bytes, 0U, {}};
        auto dst = allocate(std::max<std::size_t>(g.bytes, static_cast<std::size_t>(prep.total_bytes)));
        copy_bytes(dst.subspan(0, g.bytes),
                   {reinterpret_cast<const std::byte*>(data.data()), g.bytes}, exec);
        WeightParent parent{g, MemoryKind::Device, 0, dst.data, {}};
        if (preparer && prep.meta.storage_tag != 0U) {
            MemorySpan scratch_span{};
            if (prep.scratch_bytes > 0U) {
                scratch_span = allocate(static_cast<std::size_t>(prep.scratch_bytes));
            }
            preparer->prepare_device_weight(parent, prep_req, dst, scratch_span, exec);
            parent.prepared = prep.meta;
        }
        return native_weight({g.shape, {{&parent, 0, g.elements}}});
    }
};

TEST_CASE("Cross-replica VTP exchanges one list of keys per column for all sampling formats") {
    constexpr int B = 3, H = 256, rows = 12288, K = ops::kSamplerCandidateCap;
    using enum ops::CandidateFormat;
    for (const auto ranks : {2U, 4U}) {
        Fixture f;
        const int domain = rows * static_cast<int>(ranks);
        const auto score = [](int token, int channel) {
            // Each input selects one coordinate, making packed score bits exact. The
            // top keys interleave shards and differ across owners and batch columns.
            const int v = token % rows;
            return v < K + 1 ? 8.F - (v * 4 + (token / rows + channel) % 4) / 16.F : -20.F;
        };
        auto full = f.matrix(domain, H, score);
        std::vector<Weight> heads;
        for (unsigned r = 0; r < ranks; ++r) {
            heads.push_back(f.matrix(
                rows, H, [&](int v, int h) { return score(v + static_cast<int>(r) * rows, h); }));
        }
        std::vector<std::uint16_t> inputs(H * B * ranks);
        std::vector<ops::SamplingConfig> configs(B * ranks);
        for (int i = 0; i < static_cast<int>(configs.size()); ++i) {
            inputs[i * H + i]        = bf16(1);
            auto& cfg                = configs[i];
            cfg.temperature          = 0.6F;
            cfg.top_p                = 0.95F;
            cfg.top_k                = 40;
            cfg.seed                 = 121U + i;
            cfg.min_tokens_remaining = 1;
            cfg.num_banned_tokens    = 1;
            cfg.banned_tokens[0]     = (i % static_cast<int>(ranks)) * rows;
        }
        Tensor hidden(f.upload(inputs), DType::BF16, {H, B * static_cast<int>(ranks)});
        auto* dev_cfg = reinterpret_cast<const ops::SamplingConfig*>(f.upload(configs).data);
        Tensor pos(f.upload(std::array{11, 13, 17}), DType::I32, {B});
        Tensor valid(f.upload(std::array{1, 1, 1}), DType::I32, {B});
        Tensor drafts(f.upload(std::array{7, 8, 9}), DType::I32, {B});
        for (auto format : {Keys, KeysWithLse, KeysWithLogprobLse}) {
            CAPTURE(ranks);
            CAPTURE(static_cast<int>(format));
            SimulatedVtp group(ranks);
            const int width = K + (format == Keys ? 0 : 1);
            const CoupledVocabConfig base{.vocab_size   = domain,
                                          .shard_rows   = rows,
                                          .vtp_size     = ranks,
                                          .vtp_replicas = ranks,
                                          .hidden_size  = H,
                                          .max_batch    = B,
                                          .vtp_group    = &group};
            const CoupledVocabConfig single{
                .vocab_size = domain, .shard_rows = domain, .hidden_size = H, .max_batch = B};
            WorkspaceArena ws(f.allocate(CoupledVocabExecutor::workspace_bytes(base)));
            WorkspaceArena ref_ws(f.allocate(CoupledVocabExecutor::workspace_bytes(single)));
            auto ids       = f.output(DType::I32, {B, static_cast<int>(ranks)});
            auto probs     = f.output(DType::FP32, {B, static_cast<int>(ranks)});
            auto ref_ids   = f.output(DType::I32, {B});
            auto ref_probs = f.output(DType::FP32, {B});
            const auto run = [&](unsigned rank, bool reference) {
                auto cfg = reference ? single : base;
                if (!reference) {
                    cfg.shard_begin = static_cast<int>(rank) * rows;
                    cfg.vtp_rank    = rank;
                }
                Tensor out = reference ? ref_ids : ids.slice(1, rank, 1);
                Tensor p   = reference ? ref_probs : probs.slice(1, rank, 1);
                ops::LogprobOutputs lp{.sampled_logprobs = p};
                CoupledVocabExecutor(cfg).sample_step(
                    hidden.slice(1, rank * B, B), reference ? full : heads[rank],
                    dev_cfg + rank * B, pos, {}, valid, drafts, false, ops::SamplePurpose::Decode,
                    out, format == KeysWithLse ? p : Tensor{}, reference ? ref_ws : ws, f.exec,
                    format == KeysWithLogprobLse ? &lp : nullptr, SamplingConfigScope::Portable);
            };
            group.run(f.exec, [&](unsigned rank) { run(rank, false); });
            REQUIRE(group.rounds.size() == 5);
            CHECK(group.rounds[0].call ==
                  CollectiveCall{Collective::AllGather, DType::BF16, H * B});
            CHECK(group.rounds[1].call == CollectiveCall{Collective::AllGather, DType::U8,
                                                         B * sizeof(ops::SamplingConfig)});
            for (int i : {2, 3})
                CHECK(group.rounds[i].call == CollectiveCall{Collective::AllGather, DType::I32, B});
            const auto& last = group.rounds.back();
            REQUIRE(last.call == CollectiveCall{Collective::AllToAll, DType::I64,
                                                static_cast<std::size_t>(width * B)});
            CHECK(rows * B * sizeof(std::uint16_t) > 100 * last.call.count * sizeof(std::uint64_t));
            for (unsigned r = 0; r < ranks; ++r) {
                const auto wire = f.read<std::uint64_t>(last.sends[r].span());
                for (int col = 0; col < static_cast<int>(configs.size()); ++col) {
                    const int offset = static_cast<int>(r) * rows;
                    const int skip   = configs[col].banned_tokens[0] == offset ? 1 : 0;
                    for (int j = 0; j < K; ++j) {
                        const int v = offset + j + skip;
                        CHECK(wire[col * width + j] ==
                              ops::pack_candidate_order_key(score(v, col), v));
                    }
                }
                run(r, true);
                CHECK(f.read<int>(ids.slice(1, r, 1).const_memory_span()) ==
                      f.read<int>(ref_ids.const_memory_span()));
                if (format != Keys) {
                    const auto got = f.read<float>(probs.slice(1, r, 1).const_memory_span());
                    const auto ref = f.read<float>(ref_probs.const_memory_span());
                    for (int i = 0; i < B; ++i) CHECK(std::abs(got[i] - ref[i]) < 1.e-5F);
                }
            }
        }
    }
}

TEST_CASE("DFlash2 exchanges masked embeddings and distributed BF16 or FP8 row proposal keys") {
    constexpr int H = 256, Q = 512, KV = 256, I = 512, vocab = 512, rows = vocab / 2;
    constexpr int window = 64, W = 4, steps = W - 1, K = 16;
    constexpr std::size_t ring_bytes = KV * window * 2;
    Fixture f;
    const auto zero = [](int, int) { return 0.F; };
    const auto ones = [&](int n) {
        return Tensor(f.upload(std::vector<std::uint16_t>(n, bf16(1))), DType::BF16, {n});
    };
    const auto scalar = [&](int x) { return Tensor(f.upload(std::array{x}), DType::I32, {1}); };
    DFlashConfig cfg{};
    cfg.present = cfg.is_v2 = true;
    cfg.num_hidden_layers   = 1;
    cfg.intermediate_size   = I;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.sliding_window      = window;
    cfg.layer_types         = {DraftLayerKind::SlidingAttention};
    cfg.mask_token_id       = 1;
    cfg.conv_kernel_size    = 2;
    cfg.conv_group_size     = 16;
    cfg.selector_rank       = H;
    cfg.selector_top_k      = K;
    DFlashWeights weights{};
    weights.loaded = weights.is_v2 = true;
    weights.context_norm = weights.final_norm = ones(H);
    weights.feature_projection.weight         = f.matrix(H, H, zero);
    auto& layer                               = weights.layers.emplace_back();
    layer.input_norm = layer.post_attention_norm = ones(H);
    layer.query_norm = layer.key_norm = ones(128);
    layer.qkv.weight = f.matrix(Q + 2 * KV, H, [](int v, int h) { return v == Q + KV && h == 0; });
    layer.context_k = layer.context_v = f.matrix(KV, H, zero);
    layer.output.weight      = f.matrix(H, Q, [](int v, int h) { return !v && !h ? -1.5F : 0.F; });
    layer.mlp.gate_up.weight = f.matrix(2 * I, H, zero);
    layer.mlp.down.weight    = f.matrix(H, I, zero);
    std::vector<std::uint16_t> taps(4 * H);
    for (int i = 0; i < 4 * H; ++i) taps[i] = bf16((i / H) % 2 == 0 ? 1 : 0);
    layer.attn_conv_base = layer.mlp_conv_base = Tensor(f.upload(taps), DType::BF16, {H, 2, 2});
    layer.attn_conv_proj.weight = layer.mlp_conv_proj.weight = f.matrix(4 * H / 16, H, zero);
    weights.selector_hidden_proj.weight = f.matrix(H, H, [](int v, int h) { return !v && !h; });
    weights.selector_pred_codebook      = weights.selector_succ_codebook =
        f.matrix(vocab, H, [](int v, int h) { return h == 0 ? (v % 3) * 0.25F : 0.F; });
    auto ring = f.allocate(2 * ring_bytes);
    zero_device_bytes_kernel_async(ring, f.exec);
    const Tensor offsets(f.upload(std::array<std::int64_t, 1>{0}), DType::I64, {1});
    const auto sampling =
        f.upload(std::array{ops::SamplingConfig{.temperature = 0.6F, .seed = 19}});
    std::array<DFlashProposeInput, 2> inputs;
    for (int r = 0; r < 2; ++r) {
        auto& in            = inputs[r];
        in.anchors          = scalar(r * rows);
        in.frontiers        = scalar(0);
        in.valid_columns    = scalar(W);
        in.live_rows        = scalar(1);
        in.state            = {ring, offsets, offsets, ring.bytes, 1};
        in.block_width      = W;
        in.sampling_configs = reinterpret_cast<const ops::SamplingConfig*>(sampling.data);
    }
    const auto outputs = [&] {
        return DFlashProposeOutputs{
            f.output(DType::I32, {steps, 1}), f.output(DType::I32, {K, steps, 1}),
            f.output(DType::FP32, {K, steps, 1}), f.output(DType::FP32, {steps, 1})};
    };

    for (bool dedicated : {false, true}) {
        CAPTURE(dedicated);
        const auto mode =
            dedicated ? model::ProposalHeadMode::Dedicated : model::ProposalHeadMode::Main;
        std::array<Weight, 3> embeddings;
        std::array<ProjWeight, 3> heads;
        std::array<ProposalHeadView, 3> proposals;
        const auto full_embedding = f.matrix(vocab, H, [](int v, int) { return v == 0 ? 1 : -1; });
        for (int i = 0; i < 3; ++i) {
            const int begin = i == 1 ? rows : 0;
            const int n     = i == 2 ? vocab : rows;
            embeddings[i]   = full_embedding;
            // Opposite signs on the two shards. Uniform attention mixes distinct anchors
            // into each tail, so using another owner's hidden would change its support.
            const auto score = [begin](int v, int h) {
                if (h || v % rows >= K) return 0.F;
                return (v + begin < rows ? 1.F : -1.F) * (K - v % rows) * 0.25F;
            };
            heads[i].weight          = f.matrix(n, H, score);
            proposals[i].loaded      = true;
            proposals[i].head.weight = f.matrix(n, H, score, true);
        }
        for (bool idle : {false, true}) {
            CAPTURE(idle);
            SimulatedVtp group(2);
            auto out = std::array{outputs(), outputs()};
            auto ref = std::array{outputs(), outputs()};
            std::vector<DFlashExecutor> executors;
            std::vector<WorkspaceArena> arenas;
            for (unsigned i = 0; i < 3; ++i) {
                const auto peers = i == 2 ? 1U : 2U;
                const DFlashGeometry geom{
                    .hidden_size       = H,
                    .vocab_size        = vocab,
                    .vocab_shard_begin = i == 1 ? rows : 0,
                    .swa_capacity      = window,
                    .swa_padded_cap    = window,
                    .swa_k_field       = {0, ring_bytes, ring_bytes, DType::BF16, 1},
                    .swa_v_field       = {ring_bytes, ring_bytes, ring_bytes, DType::FP16, 1},
                    .has_swa_fields    = true,
                    .vtp_replicas      = peers};
                executors.emplace_back(DFlashBindings{cfg,
                                                      weights,
                                                      proposals[i],
                                                      embeddings[i],
                                                      heads[i],
                                                      geom,
                                                      1,
                                                      peers,
                                                      nullptr,
                                                      peers > 1 ? &group : nullptr,
                                                      {},
                                                      mode});
                arenas.emplace_back(f.allocate(executors.back().workspace_bytes(W, 1, W)));
            }
            const CoupledVocabExecutor v(
                {.vocab_size = vocab, .shard_rows = vocab, .hidden_size = H});
            for (auto& in : inputs) in.proposal_head = mode;
            group.run(f.exec, [&](unsigned r) {
                if (idle && r == 1) {
                    executors[r].propose_zero_source(1, W, mode, arenas[r], f.exec);
                } else {
                    executors[r].propose_block(inputs[r], v, out[r], arenas[r], f.exec);
                }
            });
            REQUIRE(group.rounds.size() == 2);
            CHECK(group.rounds[0].call ==
                  CollectiveCall{Collective::AllGather, DType::BF16, H * steps});
            CHECK(group.rounds[1].call ==
                  CollectiveCall{Collective::AllToAll, DType::I64, K * steps});
            for (unsigned r = 0; r < (idle ? 1U : 2U); ++r) {
                executors[2].propose_block(inputs[r], v, ref[r], arenas[2], f.exec);
                const auto ids      = f.read<int>(out[r].candidate_ids.const_memory_span());
                const auto ref_ids  = f.read<int>(ref[r].candidate_ids.const_memory_span());
                const auto tokens   = f.read<int>(out[r].drafts.const_memory_span());
                const auto q        = f.read<float>(out[r].proposal_q.const_memory_span());
                const auto expected = f.read<float>(ref[r].proposal_q.const_memory_span());
                const auto conf     = f.read<float>(out[r].confidence.const_memory_span());
                const auto ref_conf = f.read<float>(ref[r].confidence.const_memory_span());
                for (int t = 0; t < steps; ++t) {
                    const auto start = ref_ids.begin() + t * K;
                    CHECK(std::count(start, start + K, tokens[t]) == 1);
                    CHECK(std::abs(conf[t] - ref_conf[t]) < 1.e-4F);
                    float sum = 0;
                    for (int j = t * K; j < (t + 1) * K; ++j) {
                        const auto it = std::find(start, start + K, ids[j]);
                        REQUIRE(it != start + K);
                        CHECK(std::abs(q[j] - expected[it - ref_ids.begin()]) < 1.e-4F);
                        sum += q[j];
                    }
                    CHECK(std::abs(sum - 1.F) < 1.e-4F);
                }
            }
        }
    }
}

TEST_CASE(
    "VTP keeps pointer-bearing rows on the owner and exchanges portable verification columns") {
    constexpr int B = 3, H = 256, rows = 256, W = 3;
    Fixture f;
    const auto input = f.upload(std::vector<std::uint16_t>(B * W * H, bf16(1)));
    const Tensor hidden(input, DType::BF16, {H, W * B});
    const std::array heads{f.matrix(rows, H, [](int v, int h) { return v == 1 && !h ? 4 : 0; }),
                           f.matrix(rows, H, [](int v, int h) { return v == 2 && !h ? 8 : 0; })};
    const Tensor pos(f.upload(std::array{0, 8, 4}), DType::I32, {B});
    const Tensor ext(f.upload(std::array{2, 1, 0}), DType::I32, {B});
    const Tensor valid(f.upload(std::array{3, 2, 1}), DType::I32, {B});
    const auto draft = f.upload(std::vector<int>((W - 1) * B, rows + 2));
    const Tensor drafts(draft, DType::I32, {W - 1, B});
    Tensor tokens = f.output(DType::I32, {W, B, 2});
    Tensor counts = f.output(DType::I32, {B, 2});
    Tensor prob   = f.output(DType::FP32, {B, 2});
    enum class Mode { Verify, RawTop1, Grammar };
    for (auto mode : {Mode::Verify, Mode::RawTop1, Mode::Grammar}) {
        CAPTURE(static_cast<int>(mode));
        const bool verify = mode == Mode::Verify;
        const bool raw    = mode == Mode::RawTop1;
        SimulatedVtp group(2);
        CoupledVocabConfig cfg{.vocab_size   = 2 * rows,
                               .shard_rows   = rows,
                               .vtp_size     = 2,
                               .vtp_replicas = 2,
                               .hidden_size  = H,
                               .max_batch    = B,
                               .max_width    = W,
                               .vtp_group    = &group};
        WorkspaceArena ws(f.allocate(CoupledVocabExecutor::workspace_bytes(cfg)));
        std::array<ops::SamplingConfig, B * 2> params{};
        if (mode == Mode::Grammar) {
            // Only the first replica has a grammar mask. All peers must keep configs local.
            std::vector<std::uint32_t> mask(2 * rows / 32);
            mask[0]     = 2;
            auto* words = reinterpret_cast<const std::uint32_t*>(f.upload(mask).data);
            for (int i = 0; i < B; ++i) params[i].mask = {words, 2 * rows / 32, 0};
        }
        const auto* configs = reinterpret_cast<const ops::SamplingConfig*>(f.upload(params).data);
        group.run(f.exec, [&](unsigned r) {
            cfg.shard_begin = r * rows;
            cfg.vtp_rank    = r;
            CoupledVocabExecutor executor(cfg);
            Tensor out = tokens.slice(2, r, 1);
            if (verify) {
                Tensor n = counts.slice(1, r, 1);
                executor.verify_and_accept(hidden, heads[r], configs + B * r, drafts, ext, pos,
                                           valid, {}, out, n, ws, f.exec, nullptr, nullptr, false,
                                           nullptr, SamplingConfigScope::Portable);
            } else {
                out = out.view({W * B}).slice(0, 0, B);
                executor.sample_step(hidden.slice(1, 0, B), heads[r],
                                     raw ? nullptr : configs + B * r, pos, {}, {}, {}, false,
                                     ops::SamplePurpose::Decode, out,
                                     raw ? prob.slice(1, r, 1) : Tensor{}, ws, f.exec);
            }
        });
        if (verify) {
            REQUIRE(group.rounds.size() == 5);
            CHECK(group.rounds[3].call.count == (W - 1) * B);
            CHECK(group.rounds.back().call == CollectiveCall{Collective::AllToAll, DType::I64,
                                                             ops::kSamplerCandidateCap * W * B});
            CHECK(f.read<int>(counts.const_memory_span()) == std::vector<int>{3, 2, 1, 3, 2, 1});
        } else if (raw) {
            REQUIRE(group.rounds.size() == 2);
            CHECK(group.rounds.back().call ==
                  CollectiveCall{Collective::AllToAll, DType::I64, 2 * B});
        } else {
            for (const auto& round : group.rounds) CHECK(round.call.dtype == DType::BF16);
        }
        const auto ids = f.read<int>(tokens.const_memory_span());
        for (int r = 0; r < 2; ++r) {
            for (int i = 0; i < B; ++i) {
                const int expected = mode == Mode::Grammar && !r ? 1 : rows + 2;
                CHECK(ids[r * W * B + i * (verify ? W : 1)] == expected);
            }
        }
    }
}

} // namespace
