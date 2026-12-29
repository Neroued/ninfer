#include <doctest.h>

#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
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

TEST_CASE("One frozen sampling graph replays mixed penalties, grammar, temperature and logprobs") {
    constexpr int B = 3, H = 256, V = 256;
    Fixture f;
    const auto head = f.matrix(V, H, [](int token, int channel) {
        if (channel != 0) return 0.F;
        if (token == 23) return 10.F;
        if (token == 5) return 8.F;
        if (token == 11) return 5.F;
        return token == 17 ? 3.F : 0.F;
    });
    std::vector<std::uint16_t> inputs(H * B);
    std::array<model::SequenceStepWork, B> work{};
    for (int i = 0; i < B; ++i) {
        inputs[i * H]     = bf16(1);
        work[i].kind      = model::SequenceWorkKind::Decode;
        work[i].table_row = i;
    }
    const CoupledVocabConfig config{
        .vocab_size = V, .shard_rows = V, .hidden_size = H, .max_batch = B};
    CoupledVocabExecutor executor(config);
    WorkspaceArena ws(f.allocate(
        std::max(CoupledVocabExecutor::workspace_bytes(config), ShardedPenaltyState::kChunkBytes)));
    ShardedPenaltyState penalties(f.device, B, 1, 0, V);
    penalties.clear(f.exec);
    const auto layout = StepMetaLayout::build(B, 1, V, 0, V);
    PinnedHostBuffer pin(layout.total_bytes);
    auto meta = f.allocate(layout.total_bytes);
    Tensor hidden(f.upload(inputs), DType::BF16, {H, B});
    Tensor slots(f.upload(std::array{0, 1, 2}), DType::I32, {B});
    auto tokens = f.output(DType::I32, {B});
    auto last   = f.output(DType::I32, {B});
    const ops::LogprobOutputs lp{.sampled_logprobs = f.output(DType::FP32, {B})};
    DecodeGraphSuite suite;
    auto run = [&] {
        std::fill_n(pin.data(), layout.header_bytes, std::byte{});
        const auto staged = pack_sampling_rows(layout, pin.data(), meta, work, B, 1,
                                               {.penalties = penalties.view()}, {});
        const auto bytes  = layout.header_bytes + staged.mask_bytes;
        copy_bytes(meta.subspan(0, bytes), pin.span().subspan(0, bytes), f.exec);
        penalties.prepare_penalty_slots(work, ws, f.exec);
        return suite.run_phase({B, 1, GraphPhaseKind::SplitHead}, f.exec, [&] {
            executor.sample_step(hidden, head, staged.batch, ops::SamplePurpose::Decode, tokens, {},
                                 ws, f.exec, &lp);
            executor.commit_and_sync_penalties(tokens, {}, slots, staged.batch, true, last, {}, {},
                                               ws, f.exec);
        });
    };
    REQUIRE(run());
    suite.freeze();
    REQUIRE(f.read<int>(last.const_memory_span()) == std::vector<int>{23, 23, 23});

    auto& row                       = work[1];
    row.sampling.temperature        = 0.5F;
    row.sampling.top_p              = 0.4F;
    row.sampling.presence_penalty   = 1.5F;
    row.sampling.frequency_penalty  = 0.5F;
    row.sampling.repetition_penalty = 2.F;
    row.sampling.return_logprobs    = true;
    row.reset_penalties             = true;
    row.own_generated_tokens({5, 5});
    row.prompt_bitmap.assign(V / 32, 0U);
    row.prompt_bitmap[0] = 1U << 11;
    for (auto& w : std::span(work).subspan(1)) {
        w.has_grammar_mask = true;
        w.grammar_mask.assign(V / 32, 0U);
    }
    row.grammar_mask[0]              = (1U << 5) | (1U << 11) | (1U << 17);
    work[2].grammar_mask[0]          = 1U << 11;
    work[2].sampling.return_logprobs = true;
    REQUIRE_FALSE(run());
    CHECK(suite.cached_entries() == 1);
    CHECK(suite.head_hits() == 1);
    CHECK(suite.cold_eager_fallbacks() == 0);
    CHECK(f.read<int>(last.const_memory_span()) == std::vector<int>{23, 17, 11});
    const auto probs = f.read<float>(lp.sampled_logprobs.const_memory_span());
    // The legal logits after penalties are 1.5, 2.5, 3. Top-p licenses only the last one.
    CHECK(probs[1] == doctest::Approx(-std::log(1 + std::exp(-1.5) + std::exp(-0.5))));
    CHECK(probs[2] == doctest::Approx(0.0));
}

TEST_CASE("Cross-replica VTP exchanges one summary per column for every sampling output") {
    constexpr int B = 3, H = 256, rows = 12288, K = ops::kUnifiedShardSummaryCap;
    using Row = ops::SamplingRowDesc;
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
        std::vector<Row> configs(B * ranks);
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
        const int eff = B * static_cast<int>(ranks);
        std::vector<int> positions(eff);
        for (int i = 0; i < eff; ++i) positions[i] = 11 + i;
        Tensor pos(f.upload(positions), DType::I32, {eff});
        Tensor valid(f.upload(std::vector<int>(eff, 1)), DType::I32, {eff});
        for (auto flags : {0U, Row::kFlagTop1Prob, Row::kFlagWantLogprobs}) {
            CAPTURE(ranks);
            CAPTURE(flags);
            for (auto& row : configs) row.flags = flags;
            const auto* dev_cfg = reinterpret_cast<const Row*>(f.upload(configs).data);
            SimulatedVtp group(ranks);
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
                SamplingBatchView batch;
                batch.rows_local_dev    = dev_cfg + rank * B;
                batch.positions_local   = pos.slice(0, rank * B, B);
                batch.rows_all_dev      = reference ? batch.rows_local_dev : dev_cfg;
                batch.positions_all     = reference ? batch.positions_local : pos;
                batch.valid_columns_all = reference ? valid.slice(0, rank * B, B) : valid;
                CoupledVocabExecutor(cfg).sample_step(
                    hidden.slice(1, rank * B, B), reference ? full : heads[rank], batch,
                    ops::SamplePurpose::Decode, out, flags == Row::kFlagTop1Prob ? p : Tensor{},
                    reference ? ref_ws : ws, f.exec,
                    flags == Row::kFlagWantLogprobs ? &lp : nullptr);
            };
            group.run(f.exec, [&](unsigned rank) { run(rank, false); });
            REQUIRE(group.rounds.size() == 2);
            CHECK(group.rounds[0].call ==
                  CollectiveCall{Collective::AllGather, DType::BF16, H * B});
            const auto& last = group.rounds.back();
            constexpr int width = ops::kShardSummaryI64Words;
            REQUIRE(last.call == CollectiveCall{Collective::AllToAll, DType::I64, width * B});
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
                if (flags != 0) {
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
        f.upload(std::array{ops::SamplingRowDesc{.temperature = 0.6F, .seed = 19}});
    std::array<DFlashProposeInput, 2> inputs;
    for (int r = 0; r < 2; ++r) {
        auto& in            = inputs[r];
        in.anchors          = scalar(r * rows);
        in.frontiers        = scalar(0);
        in.valid_columns    = scalar(W);
        in.live_rows        = scalar(1);
        in.state            = {ring, offsets, offsets, ring.bytes, 1};
        in.block_width      = W;
        in.sampling_rows    = reinterpret_cast<const ops::SamplingRowDesc*>(sampling.data);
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

TEST_CASE("Sharded penalties restore distinct peer histories and both prompt bitmap encodings") {
    Fixture f;
    constexpr int rows = 64, slots = 2;
    ShardedPenaltyState state(f.device, 1, slots, 64, rows);
    const auto table = state.view();
    WorkspaceArena ws(f.allocate(ShardedPenaltyState::kChunkBytes));
    constexpr std::array served{3U, 5U};
    model::CollectiveEnvelope env;
    for (auto replica : {5U, 3U, 1U}) {
        auto& cmd                     = env.replica_commands.emplace_back();
        cmd.replica_id                = replica;
        cmd.mode                      = model::StepMode::Prefill;
        auto& w                       = cmd.work.emplace_back();
        w.reset_penalties             = true;
        w.table_row                   = 0;
        w.sampling.frequency_penalty  = 0.25F;
        w.sampling.repetition_penalty = 1.2F;
        if (replica == 3) {
            w.prompt_bitmap = {7, 8, 0x80000001U, 3, 4};
            std::vector<TokenId> tokens(66000, 95);
            tokens.insert(tokens.end(), {19, 64, 127, 128});
            w.own_generated_tokens(std::move(tokens));
        } else {
            w.prompt_bitmap_word_begin = 2;
            w.prompt_bitmap            = {42, 43};
            w.own_generated_tokens({7, 65, 65, 129});
        }
    }
    const auto bits = [&](std::uint32_t* plane) {
        return f.read<std::uint32_t>({reinterpret_cast<const std::byte*>(plane),
                                      slots * 2 * sizeof(std::uint32_t), MemoryKind::Device, 0});
    };
    const auto counts = [&] {
        return f.read<std::uint16_t>({reinterpret_cast<const std::byte*>(table.output_counts),
                                      slots * rows * sizeof(std::uint16_t), MemoryKind::Device, 0});
    };
    state.prepare_penalty_slots(env, served, ws, f.exec);
    CHECK(ws.used_bytes() == 0);
    CHECK(bits(table.prompt_bits) == std::vector<std::uint32_t>{0x80000001U, 3, 42, 43});
    CHECK(bits(table.output_bits) == std::vector<std::uint32_t>{0x80000001U, 0x80000000U, 2, 0});
    std::vector<std::uint16_t> expected(slots * rows);
    expected[0] = expected[63] = 1;
    expected[31]               = 65535;
    expected[rows + 1]         = 2;
    CHECK(counts() == expected);

    auto& reused = env.replica_commands.front().work.front();
    reused.own_generated_tokens({});
    reused.prompt_bitmap                            = {11};
    env.replica_commands[1].work[0].reset_penalties = false;
    state.prepare_penalty_slots(env, served, ws, f.exec);
    CHECK(bits(table.prompt_bits) == std::vector<std::uint32_t>{0x80000001U, 3, 11, 0});
    CHECK(bits(table.output_bits) == std::vector<std::uint32_t>{0x80000001U, 0x80000000U, 0, 0});
    expected[rows + 1] = 0;
    CHECK(counts() == expected);
}

TEST_CASE("Sharded penalties support non-32-aligned VTP shard offsets") {
    Fixture f;
    constexpr int begin = 48, rows = 48, words = (rows + 31) / 32; // 2 words, 16-bit tail
    static_assert(words == 2);
    ShardedPenaltyState state(f.device, 1, 2, begin, rows);
    const auto table = state.view();
    WorkspaceArena ws(f.allocate(ShardedPenaltyState::kChunkBytes));
    constexpr std::array served{1U, 2U};
    // Global words covering tokens [0, 128):
    //   word 1 (32..63): set tokens 47 (out), 48 (local 0), 63 (local 15)
    //   word 2 (64..95): set tokens 64 (local 16), 80 (local 32), 95 (local 47)
    //   word 3 (96..127): set token 96 (out)
    const std::vector<std::uint32_t> full_prompt{
        0U,
        (1U << 15) | (1U << 16) | (1U << 31),
        (1U << 0) | (1U << 16) | (1U << 31),
        1U,
    };
    model::CollectiveEnvelope env;
    for (auto replica : served) {
        auto& cmd                     = env.replica_commands.emplace_back();
        cmd.replica_id                = replica;
        cmd.mode                      = model::StepMode::Prefill;
        auto& w                       = cmd.work.emplace_back();
        w.reset_penalties             = true;
        w.table_row                   = 0;
        w.sampling.frequency_penalty  = 0.5F;
        w.sampling.repetition_penalty = 1.2F;
        if (replica == 1U) {
            w.prompt_bitmap = full_prompt;
            w.own_generated_tokens({47, 48, 95, 95, 96});
        } else {
            w.prompt_bitmap_word_begin = 1U;
            w.prompt_bitmap            = {full_prompt[1], full_prompt[2]};
            w.own_generated_tokens({64});
        }
    }
    state.prepare_penalty_slots(env, served, ws, f.exec);
    const auto prompt_bits = f.read<std::uint32_t>(
        {reinterpret_cast<const std::byte*>(table.prompt_bits), 4 * sizeof(std::uint32_t),
         MemoryKind::Device, 0});
    const auto output_bits = f.read<std::uint32_t>(
        {reinterpret_cast<const std::byte*>(table.output_bits), 4 * sizeof(std::uint32_t),
         MemoryKind::Device, 0});
    const auto counts = f.read<std::uint16_t>(
        {reinterpret_cast<const std::byte*>(table.output_counts),
         2 * rows * sizeof(std::uint16_t), MemoryKind::Device, 0});
    const std::uint32_t exp_w0 = (1U << 0) | (1U << 15) | (1U << 16);
    const std::uint32_t exp_w1 = (1U << 0) | (1U << 15);
    CHECK(prompt_bits == std::vector<std::uint32_t>{exp_w0, exp_w1, exp_w0, exp_w1});
    CHECK(output_bits == std::vector<std::uint32_t>{1U, (1U << 15), (1U << 16), 0U});
    CHECK(counts[0] == 1);
    CHECK(counts[47] == 2);
    CHECK(counts[rows + 16] == 1);
}

TEST_CASE("Only one authority per replica publishes penalty slots for replicated commits") {
    Fixture f;
    constexpr int rows = 64, ranks = 4, width = 3;
    SimulatedVtp group(ranks);
    CoupledVocabConfig cfg{.vocab_size   = rows * ranks,
                           .shard_rows   = rows,
                           .vtp_size     = ranks,
                           .vtp_replicas = 2,
                           .hidden_size  = 256,
                           .max_batch    = 1,
                           .max_width    = width,
                           .vtp_group    = &group};
    WorkspaceArena ws(f.allocate(CoupledVocabExecutor::workspace_bytes(cfg)));
    const Tensor licensed(f.upload(std::array{2, 2, 65, 130, 195, 195}), DType::I32, {width, 2});
    const Tensor counts(f.upload(std::array{3}), DType::I32, {1});
    const Tensor indices(f.upload(std::array{0}), DType::I32, {1});
    std::array<ops::SamplingRowDesc, 2> descs;
    for (int i = 0; i < 2; ++i) {
        descs[i].flags =
            ops::SamplingRowDesc::kFlagHasFreqPen | ops::SamplingRowDesc::kFlagHasOutputPen;
        descs[i].frequency_penalty = 0.25F;
        descs[i].penalty_slot      = i;
    }
    const auto* device_rows = reinterpret_cast<const ops::SamplingRowDesc*>(f.upload(descs).data);
    std::vector<ShardedPenaltyState> states;
    for (int i = 0; i < ranks; ++i) states.emplace_back(f.device, 1, 2, i * rows, rows);
    auto last = f.output(DType::I32, {1, ranks});
    group.run(f.exec, [&](unsigned r) {
        // The simulator runs each prefix repeatedly before the captured replay.
        states[r].clear(f.exec);
        cfg.vtp_rank    = r;
        cfg.shard_begin = r * rows;
        SamplingBatchView batch;
        batch.rows_local_dev = device_rows + r / 2;
        batch.penalties      = states[r].view();
        Tensor last_token    = last.slice(1, r, 1);
        CoupledVocabExecutor(cfg).commit_and_sync_penalties(licensed.slice(1, r / 2, 1), counts,
                                                            indices, batch, r % 2 == 0, last_token,
                                                            {}, {}, ws, f.exec);
    });
    REQUIRE(group.rounds.size() == 1);
    CHECK(group.rounds.front().call ==
          CollectiveCall{Collective::AllGather, DType::I32, width + 2});
    CHECK(f.read<int>(last.const_memory_span()) == std::vector<int>{65, 65, 195, 195});
    for (int r = 0; r < ranks; ++r) {
        const auto* data = states[r].view().output_counts;
        const auto actual =
            f.read<std::uint16_t>({reinterpret_cast<const std::byte*>(data),
                                   2 * rows * sizeof(std::uint16_t), MemoryKind::Device, 0});
        std::vector<std::uint16_t> expected(2 * rows);
        constexpr std::array offsets{2, 1, rows + 2, rows + 3};
        constexpr std::array occurrences{2, 1, 1, 2};
        expected[offsets[r]] = occurrences[r];
        CHECK(actual == expected);
    }
}

TEST_CASE("Peer grammar shards and strided drafts use the same VTP summary exchange") {
    constexpr int B = 3, H = 256, rows = 256, W = 3;
    Fixture f;
    const auto input = f.upload(std::vector<std::uint16_t>(B * W * H, bf16(1)));
    const Tensor hidden(input, DType::BF16, {H, W * B});
    const std::array heads{f.matrix(rows, H, [](int v, int h) { return v == 1 && !h ? 4 : 0; }),
                           f.matrix(rows, H, [](int v, int h) { return v == 2 && !h ? 8 : 0; })};
    const Tensor pos(f.upload(std::array{0, 8, 4, 5, 2, 9}), DType::I32, {2 * B});
    const Tensor ext(f.upload(std::array{2, 1, 0}), DType::I32, {B});
    const Tensor valid(f.upload(std::array{3, 2, 1, 3, 2, 1}), DType::I32, {2 * B});
    constexpr int target = rows + 2;
    const auto draft =
        f.upload(std::array{target, target, -1, target, target, -1, target, target, -1});
    const Tensor drafts = Tensor(draft, DType::I32, {W, B}).slice(0, 0, W - 1);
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
        std::array<ops::SamplingRowDesc, B * 2> params{};
        std::array<ops::ShardedGrammarMaskTable, 2> masks{};
        if (mode == Mode::Grammar) {
            // The first replica allows only token 1. The second has no grammar.
            for (int r = 0; r < 2; ++r) {
                std::vector<std::uint32_t> mask(rows / 32);
                if (r == 0) mask[0] = 2;
                masks[r] = {reinterpret_cast<const std::uint32_t*>(f.upload(mask).data), rows / 32,
                            r * rows, 1, 0};
            }
            for (int i = 0; i < B; ++i) {
                params[i].flags     = ops::SamplingRowDesc::kFlagHasMask;
                params[i].mask_slot = 0;
            }
        } else if (raw) {
            for (auto& row : params) row.flags = ops::SamplingRowDesc::kFlagTop1Prob;
        }
        const auto* descs = reinterpret_cast<const ops::SamplingRowDesc*>(f.upload(params).data);
        group.run(f.exec, [&](unsigned r) {
            cfg.shard_begin = r * rows;
            cfg.vtp_rank    = r;
            CoupledVocabExecutor executor(cfg);
            SamplingBatchView batch;
            batch.rows_all_dev    = descs;
            batch.rows_local_dev  = descs + B * r;
            batch.positions_all   = pos;
            batch.positions_local = pos.slice(0, r * B, B);
            batch.masks           = masks[r];
            Tensor out = tokens.slice(2, r, 1);
            if (verify) {
                batch.valid_columns_all = valid;
                Tensor n = counts.slice(1, r, 1);
                executor.verify_and_accept(hidden, heads[r], batch, drafts, ext, out, n, ws,
                                           f.exec);
            } else {
                out = out.view({W * B}).slice(0, 0, B);
                executor.sample_step(hidden.slice(1, 0, B), heads[r], batch,
                                     ops::SamplePurpose::Decode, out,
                                     raw ? prob.slice(1, r, 1) : Tensor{}, ws, f.exec);
            }
        });
        REQUIRE(group.rounds.size() == (verify ? 3U : 2U));
        const auto width = verify ? W : 1;
        CHECK(group.rounds.back().call ==
              CollectiveCall{Collective::AllToAll, DType::I64,
                             sizeof(ops::ShardSummary) / sizeof(std::uint64_t) * width * B});
        if (verify) {
            CHECK(group.rounds[1].call ==
                  CollectiveCall{Collective::AllGather, DType::I32, (W - 1) * B});
            CHECK(f.read<int>(counts.const_memory_span()) == std::vector<int>{3, 2, 1, 3, 2, 1});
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

TEST_CASE("VTP propose_markov_block uses AllToAll keys, step drafts and local outputs") {
    constexpr int B = 3, H = 256, rank_dim = 256, rows = 256;
    constexpr int K = CoupledVocabExecutor::kMarkovSteps;
    constexpr int cap = ops::kMarkovProposalCandidates;
    using Row = ops::SamplingRowDesc;

    struct TopologyCase {
        unsigned ranks;
        unsigned replicas;
    };
    const std::array cases{TopologyCase{2U, 1U}, TopologyCase{2U, 2U}, TopologyCase{4U, 2U}};

    for (const auto tc : cases) {
        CAPTURE(tc.ranks);
        CAPTURE(tc.replicas);
        Fixture f;
        const bool cross = tc.replicas > 1U;
        const int domain = rows * static_cast<int>(tc.ranks);
        const int peers  = cross ? static_cast<int>(tc.ranks) : 1;
        const int eff    = B * peers;

        auto bf16_table = [&](int n, int k, const auto& value) {
            const auto g = weight_geometry(QType::BF16, QuantLayout::Contiguous,
                                           std::array{std::uint64_t(n), std::uint64_t(k)});
            std::vector<std::uint16_t> words(static_cast<std::size_t>(n) * k, 0U);
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < k; ++c) { words[static_cast<std::size_t>(r) * k + c] = bf16(value(r, c)); }
            }
            auto dst = f.allocate(g.bytes);
            copy_bytes(dst, {reinterpret_cast<const std::byte*>(words.data()), g.bytes}, f.exec);
            WeightParent parent{g, MemoryKind::Device, 0, dst.data, {}};
            return native_weight({g.shape, {{&parent, 0, g.elements}}});
        };

        // Dyadic base logits & Markov transition weights -> exact parity across VTP sharding.
        const auto head_score = [](int token, int ch) {
            if (ch >= 4) return 0.F;
            const int v = token % rows;
            if (v >= 24) return -8.F;
            return 4.F - 0.125F * static_cast<float>(v) +
                   0.25F * static_cast<float>((token / rows + ch) % 3);
        };
        const auto m_embed_val = [](int token, int ch) {
            if (ch >= 4) return 0.F;
            return ((token + ch) % 4 == 0) ? 1.F : ((token + ch) % 4 == 1 ? -0.5F : 0.25F);
        };
        const auto m_head_val = [](int token, int ch) {
            if (ch >= 4) return 0.F;
            const int v = token % rows;
            if (v >= 24) return 0.F;
            return (((v + ch) % 2 == 0) ? 0.5F : -0.25F) * (1.F + 0.125F * static_cast<float>(token / rows));
        };

        auto full_head   = f.matrix(domain, H, head_score);
        auto markov_emb  = bf16_table(domain, rank_dim, m_embed_val);
        auto full_mhead  = bf16_table(domain, rank_dim, m_head_val);
        std::vector<Weight> shard_heads, shard_mheads;
        for (unsigned r = 0; r < tc.ranks; ++r) {
            const int begin = static_cast<int>(r) * rows;
            shard_heads.push_back(
                f.matrix(rows, H, [&](int v, int c) { return head_score(begin + v, c); }));
            shard_mheads.push_back(
                bf16_table(rows, rank_dim, [&](int v, int c) { return m_head_val(begin + v, c); }));
        }

        // Hidden [H, K=5, B] per peer (for hybrid TPxDP, peers in the same replica share hidden).
        std::vector<std::vector<std::uint16_t>> peer_h(tc.ranks);
        std::vector<std::vector<int>> peer_anc(tc.ranks);
        std::vector<Row> cfgs_all(eff);
        std::vector<int> pos_all(eff), live_all(eff, 1);
        std::vector<std::uint64_t> nonces_all(eff);

        const int mask_words = rows / 32;
        std::vector<std::vector<std::uint32_t>> shard_masks(
            tc.ranks, std::vector<std::uint32_t>(static_cast<std::size_t>(mask_words) * K, 0xFFFFFFFFU));
        // Ban token 0 on shard 0 at step 0..4 to verify sharded grammar masks in proposal.
        for (int s = 0; s < K; ++s) { shard_masks[0][s * mask_words] &= ~1U; }
        std::vector<ops::ShardedGrammarMaskTable> mask_tables(tc.ranks);
        for (unsigned r = 0; r < tc.ranks; ++r) {
            mask_tables[r] = {
                reinterpret_cast<const std::uint32_t*>(f.upload(shard_masks[r]).data), mask_words,
                static_cast<int>(r) * rows, K, 0};
        }
        // Full-vocab grammar mask for single-shard reference.
        const int full_mask_words = domain / 32;
        std::vector<std::uint32_t> full_mask(static_cast<std::size_t>(full_mask_words) * K, 0xFFFFFFFFU);
        for (int s = 0; s < K; ++s) { full_mask[s * full_mask_words] &= ~1U; }
        const ops::ShardedGrammarMaskTable full_mask_tbl{
            reinterpret_cast<const std::uint32_t*>(f.upload(full_mask).data), full_mask_words, 0, K,
            0};

        const unsigned tp_per_rep = tc.ranks / tc.replicas;
        for (unsigned r = 0; r < tc.ranks; ++r) {
            const unsigned rep = cross ? (r / tp_per_rep) : 0U;
            peer_h[r].assign(static_cast<std::size_t>(H) * K * B, 0U);
            peer_anc[r].resize(B);
            for (int b = 0; b < B; ++b) {
                peer_anc[r][b] = static_cast<int>((rep * 13U + static_cast<unsigned>(b) * 7U + 3U) %
                                                  static_cast<unsigned>(domain));
                for (int s = 0; s < K; ++s) {
                    const int ch = (static_cast<int>(rep) + b + s) % 4;
                    peer_h[r][(static_cast<std::size_t>(b) * K + s) * H + ch] = bf16(1.F);
                }
            }
        }
        for (int p = 0; p < peers; ++p) {
            const unsigned rep = cross ? (static_cast<unsigned>(p) / tp_per_rep) : 0U;
            for (int b = 0; b < B; ++b) {
                const int idx  = p * B + b;
                auto& row      = cfgs_all[idx];
                pos_all[idx]   = 20 + static_cast<int>(rep) * 10 + b;
                nonces_all[idx] = 1001ULL + rep * 17ULL + static_cast<std::uint64_t>(b);
                if (b == 0) {
                    row.temperature        = 0.F;
                    row.presence_penalty   = 1.25F;
                    row.frequency_penalty  = 0.5F;
                    row.repetition_penalty = 1.5F;
                    row.mask_slot          = 0;
                    row.flags              = Row::kFlagHasOutputPen | Row::kFlagHasFreqPen |
                                Row::kFlagHasRepPen | Row::kFlagHasMask;
                } else if (b == 1) {
                    row.temperature        = 0.75F;
                    row.top_k              = 12;
                    row.top_p              = 0.9F;
                    row.min_p              = 0.05F;
                    row.presence_penalty   = 0.5F;
                    row.seed               = 777ULL + rep * 31ULL;
                    row.flags              = Row::kFlagHasOutputPen;
                } else {
                    live_all[idx] = 0;
                }
            }
        }

        const auto* dev_cfg = reinterpret_cast<const Row*>(f.upload(cfgs_all).data);
        Tensor t_pos_all(f.upload(pos_all), DType::I32, {eff});
        Tensor t_non_all(f.upload(nonces_all), DType::U64, {eff});
        Tensor t_live_all(f.upload(live_all), DType::I32, {eff});

        std::vector<Tensor> t_hidden, t_anc;
        for (unsigned r = 0; r < tc.ranks; ++r) {
            t_hidden.push_back(Tensor(f.upload(peer_h[r]), DType::BF16, {H, K, B}));
            t_anc.push_back(Tensor(f.upload(peer_anc[r]), DType::I32, {B}));
        }

        SimulatedVtp group(tc.ranks);
        const CoupledVocabConfig base{.vocab_size   = domain,
                                      .shard_rows   = rows,
                                      .vtp_size     = tc.ranks,
                                      .vtp_replicas = tc.replicas,
                                      .hidden_size  = H,
                                      .max_batch    = B,
                                      .vtp_group    = &group};
        const CoupledVocabConfig single{
            .vocab_size = domain, .shard_rows = domain, .hidden_size = H, .max_batch = B};

        WorkspaceArena ws(f.allocate(CoupledVocabExecutor::markov_workspace_bytes(base)));
        WorkspaceArena ref_ws(f.allocate(CoupledVocabExecutor::markov_workspace_bytes(single)));

        std::vector<Tensor> out_d, out_i, out_p;
        for (unsigned r = 0; r < tc.ranks; ++r) {
            out_d.push_back(f.output(DType::I32, {K, B}));
            out_i.push_back(f.output(DType::I32, {cap, K, B}));
            out_p.push_back(f.output(DType::FP32, {cap, K, B}));
        }
        auto ref_d = f.output(DType::I32, {K, B});
        auto ref_i = f.output(DType::I32, {cap, K, B});
        auto ref_p = f.output(DType::FP32, {cap, K, B});

        group.run(f.exec, [&](unsigned r) {
            auto cfg        = base;
            cfg.shard_begin = static_cast<int>(r) * rows;
            cfg.vtp_rank    = r;
            const int loff  = cross ? static_cast<int>(r) * B : 0;
            SamplingBatchView batch;
            batch.rows_all_dev    = dev_cfg;
            batch.rows_local_dev  = dev_cfg + loff;
            batch.masks           = mask_tables[r];
            batch.positions_all   = t_pos_all;
            batch.positions_local = t_pos_all.slice(0, loff, B);
            batch.nonces_all      = t_non_all;
            batch.nonces_local    = t_non_all.slice(0, loff, B);
            batch.live_rows_all   = t_live_all;
            batch.live_rows_local = t_live_all.slice(0, loff, B);
            CoupledVocabExecutor(cfg).propose_markov_block(
                t_hidden[r], shard_heads[r], markov_emb, shard_mheads[r], batch, t_anc[r], out_d[r],
                out_i[r], out_p[r], ws, f.exec);
        });

        if (cross) {
            REQUIRE(group.rounds.size() == 2U + static_cast<std::size_t>(K - 1) * 2U + 1U);
            CHECK(group.rounds[0].call ==
                  CollectiveCall{Collective::AllGather, DType::BF16, H * K * B});
            CHECK(group.rounds[1].call == CollectiveCall{Collective::AllGather, DType::I32, B});
            for (int s = 0; s < K; ++s) {
                const std::size_t k_idx = 2U + static_cast<std::size_t>(s) * 2U;
                CHECK(group.rounds[k_idx].call ==
                      CollectiveCall{Collective::AllToAll, DType::I64, cap * B});
                if (s + 1 < K) {
                    CHECK(group.rounds[k_idx + 1U].call ==
                          CollectiveCall{Collective::AllGather, DType::I32, B});
                }
            }
        } else {
            REQUIRE(group.rounds.size() == static_cast<std::size_t>(K));
            for (int s = 0; s < K; ++s) {
                CHECK(group.rounds[s].call ==
                      CollectiveCall{Collective::AllGather, DType::I64, cap * B});
            }
        }

        for (unsigned r = 0; r < tc.ranks; ++r) {
            const int loff = cross ? static_cast<int>(r) * B : 0;
            SamplingBatchView ref_batch;
            ref_batch.rows_all_dev    = dev_cfg + loff;
            ref_batch.rows_local_dev  = dev_cfg + loff;
            ref_batch.masks           = full_mask_tbl;
            ref_batch.positions_all   = t_pos_all.slice(0, loff, B);
            ref_batch.positions_local = t_pos_all.slice(0, loff, B);
            ref_batch.nonces_all      = t_non_all.slice(0, loff, B);
            ref_batch.nonces_local    = t_non_all.slice(0, loff, B);
            ref_batch.live_rows_all   = t_live_all.slice(0, loff, B);
            ref_batch.live_rows_local = t_live_all.slice(0, loff, B);
            CoupledVocabExecutor(single).propose_markov_block(
                t_hidden[r], full_head, markov_emb, full_mhead, ref_batch, t_anc[r], ref_d, ref_i,
                ref_p, ref_ws, f.exec);

            CHECK(f.read<int>(out_d[r].const_memory_span()) ==
                  f.read<int>(ref_d.const_memory_span()));
            CHECK(f.read<int>(out_i[r].const_memory_span()) ==
                  f.read<int>(ref_i.const_memory_span()));
            const auto gp = f.read<float>(out_p[r].const_memory_span());
            const auto rp = f.read<float>(ref_p.const_memory_span());
            REQUIRE(gp.size() == rp.size());
            for (std::size_t j = 0; j < gp.size(); ++j) {
                CHECK(std::abs(gp[j] - rp[j]) < 1.e-5F);
            }
        }
    }
}

} // namespace
