#include "common/coupled_vocab.h"
#include "common/decode_graph_suite.h"
#include "common/stage_program.h"
#include "ninfer/comm/collective.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/buffer.h"
#include "cuda_bridge.h"
#include "ninfer/core/execution_arena.h"
#include "ninfer/core/transfer.h"
#include "ninfer/distributed/bootstrap.h"
#include "ninfer/distributed/deployment.h"
#include "ninfer/distributed/launcher.h"
#include "ninfer/engine/control_bus.h"
#include "ninfer/distributed/mux_control_transport.h"
#include "ninfer/net/mux.h"

#include <cuda_runtime.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::comm;
using namespace ninfer::distributed;
using namespace ninfer::models::common;

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    u += 0x7FFFU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

void fill_bf16_random(std::vector<std::uint16_t>& dst, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& v : dst) { v = f32_to_bf16(dist(rng)); }
}

Weight make_bf16_weight(const DeviceBuffer& buf, std::uint32_t rows, std::uint32_t cols) {
    Weight w{};
    w.memory_kind     = MemoryKind::Device;
    w.device_id       = buf.device_id();
    w.payload         = buf.data();
    w.payload_bytes   = buf.size();
    w.qtype           = QType::BF16;
    w.layout          = QuantLayout::Contiguous;
    w.ndim            = 2;
    w.shape[0]        = static_cast<std::int32_t>(rows);
    w.shape[1]        = static_cast<std::int32_t>(cols);
    w.padded_shape[0] = static_cast<std::int32_t>(rows);
    w.padded_shape[1] = static_cast<std::int32_t>(cols);
    w.qdata           = buf.data();
    w.n               = static_cast<std::int32_t>(rows);
    w.k               = static_cast<std::int32_t>(cols);
    return w;
}

std::vector<std::byte> str_bytes(std::string_view s) {
    std::vector<std::byte> out(s.size());
    std::memcpy(out.data(), s.data(), s.size());
    return out;
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::uint32_t rank       = 0;
        std::string master       = "127.0.0.1";
        std::uint16_t port       = 29660;
        std::string backend      = "roce_verbs";
        bool intra_node          = false;
        unsigned graph_rounds    = 50;
        std::string proxy_host;
        std::uint16_t proxy_port = 0;
        std::string worker_bin;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next     = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument("missing arg for " + a); }
                return argv[++i];
            };
            if (a == "--rank") { rank = static_cast<std::uint32_t>(std::stoul(next())); }
            else if (a == "--master") { master = next(); }
            else if (a == "--port") { port = static_cast<std::uint16_t>(std::stoul(next())); }
            else if (a == "--backend") { backend = next();
            } else if (a == "--intra-node") {
                intra_node = true;
            } else if (a == "--graph-rounds") {
                graph_rounds = static_cast<unsigned>(std::stoul(next()));
            } else if (a == "--proxy-host") {
                proxy_host = next();
            } else if (a == "--proxy-port") {
                proxy_port = static_cast<std::uint16_t>(std::stoul(next()));
            } else if (a == "--worker-bin") {
                worker_bin = next();
            } else {
                throw std::invalid_argument("unknown flag: " + a);
            }
        }

        // Mode B: Leader-only cross-node NodeProxy fault-injection verification.
        if (!proxy_host.empty() && proxy_port > 0) {
            engine::ShmControlConfig scfg{};
            scfg.rank_count = 1;
            engine::ShmControlBus local_shm(scfg);
            ProcessLauncher launcher;
            launcher.launch_local_worker(0, local_shm.take_worker_fds(0),
                                         {worker_bin, "--mode", "shm-worker"});

            net::MuxClient client(1);
            std::shared_ptr<net::MuxSession> sess;
            const auto ddl = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < ddl) {
                try {
                    sess = client.connect(proxy_host, proxy_port, "/internal/mux", {}, 500);
                    break;
                } catch (...) { std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
            }
            if (!sess) { throw std::runtime_error("failed to connect to remote NodeProxy"); }

            distributed::MuxRemoteControlTransport remote_tx;
            remote_tx.attach_node_session(1, sess);
            engine::HierarchicalControlBus hbus(2, &local_shm, {0}, &remote_tx, {{1, {1}}});

            for (std::uint64_t step = 1; step <= 5; ++step) {
                const auto sh = str_bytes("cross_node_step_" + std::to_string(step));
                const std::vector<engine::RankDelta> d{{0, str_bytes("r0")}, {1, str_bytes("r1")}};
                hbus.broadcast_step(step, sh, d);
                const auto acks = hbus.wait_acks(step, 2, 3000);
                if (acks.size() != 2) { throw std::runtime_error("expected 2 ACKs"); }
            }
            std::cout << "CROSS_NODE_HEALTHY_STEPS_PASS\n";
            std::cout.flush();

            // Wait for external SIGKILL fault injection on remote .51 worker -> detect < 3s!
            const auto t_wait = std::chrono::steady_clock::now();
            bool remote_dead  = false;
            while (std::chrono::steady_clock::now() - t_wait < std::chrono::seconds(15)) {
                if (!hbus.peer_alive(1)) {
                    remote_dead = true;
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            if (!remote_dead) { throw std::runtime_error("did not detect remote NodeProxy death"); }

            const auto t_down = std::chrono::steady_clock::now();
            launcher.teardown_all(2000);
            const auto down_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                     std::chrono::steady_clock::now() - t_down)
                                     .count();
            if (launcher.active_count() != 0 || down_ms > 2500) {
                throw std::runtime_error("teardown slow or incomplete");
            }
            std::cout << "CROSS_NODE_FAULT_RECOVERY_PASS teardown_ms=" << down_ms << "\n";
            return 0;
        }

        // Mode A: Dual-Spark Bootstrap + CoupledVocabExecutor + DecodeGraphSuite + PpStageLink P+2
        DeviceContext ctx(0);
        const ExecutionView compute_exec  = ctx.compute_view();
        const ExecutionView pipeline_exec = ctx.view(StreamDomain::Pipeline);

        model::ParallelConfig pcfg{};
        pcfg.tp_size       = 2;
        pcfg.vocab_tp_size = 2;
        pcfg.ranks_per_node = intra_node ? 2 : 1;
        const auto topo    = model::build_topology(pcfg);
        const auto digest  = compute_topology_digest(topo);

        std::unique_ptr<BootstrapCoordinator> coord;
        if (rank == 0) {
            coord = std::make_unique<BootstrapCoordinator>(master, port, 2, digest);
            coord->start();
        }
        BootstrapClient bcli;
        bcli.connect(master, port, rank, digest, 20000);

        auto make_group = [&](model::GroupId gid, StreamDomain dom, model::GroupUsage usage) {
            CommGroupCreateParams gp{};
            gp.description.id            = gid;
            gp.description.members       = {0, 1};
            gp.description.stream_domain = dom;
            gp.description.usage         = usage;
            gp.description.fabric = intra_node ? model::GroupFabricProfile::IntraNodeHighSpeed
                                               : model::GroupFabricProfile::InterCliqueRdma;
            gp.local_group_rank          = rank;
            gp.device_id                 = ctx.device_id();
            gp.policy                    = CommSelectionPolicy::explicit_backend(backend);

            auto pl  = CommBackendRegistry::instance().select(gp);
            if (!pl) { throw std::runtime_error("No backend for requested fabric: " + backend); }
            auto grp = pl->create_group(gp);
            const auto eps =
                bcli.exchange_group_endpoints(gid, 2, rank, grp->local_endpoint(), 20000);
            grp->connect(eps, std::chrono::steady_clock::now() + std::chrono::seconds(20));
            return grp;
        };

        auto vtp_group = make_group(1, StreamDomain::Compute, model::GroupUsage::General);
        auto pp_group  = make_group(2, StreamDomain::Pipeline, model::GroupUsage::PeerExchange);
        vtp_group->warmup(&compute_exec);
        pp_group->warmup(&pipeline_exec);
        bcli.barrier(100, 10000);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(pipeline_exec)));

        if (rank == 0) {
            std::cout << "=== L2 Runtime Suite backend=" << vtp_group->backend_name() << " ===\n";
            std::cout << "  PASS bootstrap_rendezvous digest=" << digest << "\n";
        }

        // ---- Test 1: CoupledVocabExecutor (VTP=2 vs VTP=1 reference) + XGrammar + Penalty + ZeroSource + Graph ----
        {
            constexpr std::int32_t V       = 2048;
            constexpr std::int32_t V_loc   = V / 2;
            constexpr std::int32_t H       = 512;
            constexpr std::int32_t B       = 4;
            constexpr std::int32_t W       = 4;
            constexpr std::int32_t kWordsFull  = (V + 31) / 32;
            constexpr std::int32_t kWordsShard = (V_loc + 31) / 32;

            std::mt19937 rng(777);
            std::vector<std::uint16_t> h_lm_full(static_cast<std::size_t>(V) * H);
            std::vector<std::uint16_t> h_hidden_1(static_cast<std::size_t>(H) * B);
            std::vector<std::uint16_t> h_hidden_w(static_cast<std::size_t>(H) * B * W);
            fill_bf16_random(h_lm_full, rng, 0.25F);
            fill_bf16_random(h_hidden_1, rng, 0.8F);
            fill_bf16_random(h_hidden_w, rng, 0.8F);

            // Full LM head for single-GPU reference + local shard for VTP=2
            DeviceBuffer d_lm_full(0, h_lm_full.size() * sizeof(std::uint16_t));
            d_lm_full.copy_from_host(h_lm_full.data(), d_lm_full.size());
            Weight w_lm_full = make_bf16_weight(d_lm_full, V, H);

            const std::int32_t shard_begin = static_cast<std::int32_t>(rank) * V_loc;
            DeviceBuffer d_lm_shard(0, static_cast<std::size_t>(V_loc) * H * sizeof(std::uint16_t));
            d_lm_shard.copy_from_host(h_lm_full.data() + static_cast<std::size_t>(shard_begin) * H,
                                      d_lm_shard.size());
            Weight w_lm_shard = make_bf16_weight(d_lm_shard, V_loc, H);

            DeviceBuffer d_h1(0, h_hidden_1.size() * sizeof(std::uint16_t));
            DeviceBuffer d_hw(0, h_hidden_w.size() * sizeof(std::uint16_t));
            d_h1.copy_from_host(h_hidden_1.data(), d_h1.size());
            d_hw.copy_from_host(h_hidden_w.data(), d_hw.size());
            Tensor t_h1(d_h1.span(), DType::BF16, {H, B});
            Tensor t_hw(d_hw.span(), DType::BF16, {H, W * B});

            // Committed token counts & XGrammar bitmask (allow ~35% of tokens, mixed across both shards!)
            std::vector<std::int32_t> h_counts(static_cast<std::size_t>(B) * V, 0);
            for (std::int32_t b = 0; b < B; ++b) {
                for (std::int32_t v = 0; v < V; v += 7) { h_counts[b * V + v] = (v + b) % 4; }
            }
            DeviceBuffer d_counts(0, h_counts.size() * sizeof(std::int32_t));
            d_counts.copy_from_host(h_counts.data(), d_counts.size());

            std::vector<std::uint32_t> h_mask_full(static_cast<std::size_t>(B) * W * kWordsFull, 0U);
            for (std::int32_t b = 0; b < B; ++b) {
                for (std::int32_t col = 0; col < W; ++col) {
                    for (std::int32_t w = 0; w < kWordsFull; ++w) {
                        h_mask_full[(b * W + col) * kWordsFull + w] =
                            (0x5A5A5A5AU ^ static_cast<std::uint32_t>(w * 17 + b + col * 3));
                    }
                }
            }
            // Extract shard-local mask slice [shard_begin/32 .. +kWordsShard) per (b, col)
            std::vector<std::uint32_t> h_mask_shard(static_cast<std::size_t>(B) * W * kWordsShard, 0U);
            const std::int32_t word_off = shard_begin / 32;
            for (std::int32_t b = 0; b < B; ++b) {
                for (std::int32_t col = 0; col < W; ++col) {
                    std::memcpy(h_mask_shard.data() + (b * W + col) * kWordsShard,
                                h_mask_full.data() + (b * W + col) * kWordsFull + word_off,
                                static_cast<std::size_t>(kWordsShard) * sizeof(std::uint32_t));
                }
            }
            DeviceBuffer d_mask_full(0, h_mask_full.size() * sizeof(std::uint32_t));
            DeviceBuffer d_mask_shard(0, h_mask_shard.size() * sizeof(std::uint32_t));
            d_mask_full.copy_from_host(h_mask_full.data(), d_mask_full.size());
            d_mask_shard.copy_from_host(h_mask_shard.data(), d_mask_shard.size());

            // Row 2 is inactive (ZeroSource test!)
            std::vector<std::int32_t> h_live     = {1, 1, 0, 1};
            std::vector<std::int32_t> h_pos      = {10, 20, 0, 30};
            std::vector<std::int32_t> h_val_col1 = {1, 1, 0, 1};
            std::vector<std::int32_t> h_val_colw = {W, W, 0, W};
            std::vector<std::int32_t> h_extents  = {W - 1, W - 1, 0, W - 1};
            std::vector<std::int32_t> h_drafts(static_cast<std::size_t>(W - 1) * B);
            for (std::size_t i = 0; i < h_drafts.size(); ++i) {
                h_drafts[i] = static_cast<std::int32_t>((i * 137 + 11) % V);
            }

            DeviceBuffer d_live(0, B * sizeof(std::int32_t));
            DeviceBuffer d_pos(0, B * sizeof(std::int32_t));
            DeviceBuffer d_val1(0, B * sizeof(std::int32_t));
            DeviceBuffer d_valw(0, B * sizeof(std::int32_t));
            DeviceBuffer d_ext(0, B * sizeof(std::int32_t));
            DeviceBuffer d_drafts(0, h_drafts.size() * sizeof(std::int32_t));
            d_live.copy_from_host(h_live.data(), d_live.size());
            d_pos.copy_from_host(h_pos.data(), d_pos.size());
            d_val1.copy_from_host(h_val_col1.data(), d_val1.size());
            d_valw.copy_from_host(h_val_colw.data(), d_valw.size());
            d_ext.copy_from_host(h_extents.data(), d_ext.size());
            d_drafts.copy_from_host(h_drafts.data(), d_drafts.size());

            Tensor t_live(d_live.span(), DType::I32, {B});
            Tensor t_pos(d_pos.span(), DType::I32, {B});
            Tensor t_val1(d_val1.span(), DType::I32, {B});
            Tensor t_valw(d_valw.span(), DType::I32, {B});
            Tensor t_ext(d_ext.span(), DType::I32, {B});
            Tensor t_drafts(d_drafts.span(), DType::I32, {W - 1, B});

            std::vector<ops::SamplingConfig> cfg_full(B), cfg_shard(B);
            for (std::int32_t b = 0; b < B; ++b) {
                ops::SamplingConfig c{};
                c.temperature       = (b == 0) ? 0.0F : 0.75F;
                c.top_k             = 12;
                c.top_p             = 0.9F;
                c.min_p             = 0.05F;
                c.presence_penalty  = 1.2F;
                c.frequency_penalty = 0.35F;
                c.seed              = 1000ULL + static_cast<unsigned long long>(b);
                c.token_counts      = reinterpret_cast<const std::int32_t*>(d_counts.data()) + b * V;
                cfg_full[b]         = c;
                cfg_full[b].mask    = ops::SamplingMask{
                    reinterpret_cast<const std::uint32_t*>(d_mask_full.data()) + b * W * kWordsFull,
                    kWordsFull, 0};
                cfg_shard[b]      = c;
                cfg_shard[b].mask = ops::SamplingMask{
                    reinterpret_cast<const std::uint32_t*>(d_mask_shard.data()) + b * W * kWordsShard,
                    kWordsShard, shard_begin};
            }
            DeviceBuffer d_cfg_full(0, B * sizeof(ops::SamplingConfig));
            DeviceBuffer d_cfg_shard(0, B * sizeof(ops::SamplingConfig));
            d_cfg_full.copy_from_host(cfg_full.data(), d_cfg_full.size());
            d_cfg_shard.copy_from_host(cfg_shard.data(), d_cfg_shard.size());

            // Reference VTP=1 executor + Distributed VTP=2 executor
            CoupledVocabConfig v1_cfg{};
            v1_cfg.vocab_size  = V;
            v1_cfg.shard_begin = 0;
            v1_cfg.shard_rows  = V;
            v1_cfg.vtp_rank    = 0;
            v1_cfg.vtp_size    = 1;
            v1_cfg.hidden_size = H;
            v1_cfg.max_batch   = B;
            v1_cfg.max_width   = W;
            CoupledVocabExecutor ref_exec(v1_cfg);

            CoupledVocabConfig v2_cfg = v1_cfg;
            v2_cfg.shard_begin        = shard_begin;
            v2_cfg.shard_rows         = V_loc;
            v2_cfg.vtp_rank           = rank;
            v2_cfg.vtp_size           = 2;
            v2_cfg.vtp_group          = vtp_group.get();
            CoupledVocabExecutor dist_exec(v2_cfg);

            DeviceBuffer ws_ref_buf(0, CoupledVocabExecutor::workspace_bytes(v1_cfg));
            DeviceBuffer ws_dist_buf(0, CoupledVocabExecutor::workspace_bytes(v2_cfg));
            WorkspaceArena ws_ref(ws_ref_buf.span());
            WorkspaceArena ws_dist(ws_dist_buf.span());

            DeviceBuffer d_tok_ref(0, B * sizeof(std::int32_t));
            DeviceBuffer d_tok_dist(0, B * sizeof(std::int32_t));
            DeviceBuffer d_prob_ref(0, B * sizeof(float));
            DeviceBuffer d_prob_dist(0, B * sizeof(float));
            Tensor t_tok_ref(d_tok_ref.span(), DType::I32, {B});
            Tensor t_tok_dist(d_tok_dist.span(), DType::I32, {B});
            Tensor t_prob_ref(d_prob_ref.span(), DType::FP32, {B});
            Tensor t_prob_dist(d_prob_dist.span(), DType::FP32, {B});

            // 1a. Fast greedy unmasked path (linear_candidates Top1 -> 8 B/tok AllGather)
            ref_exec.propose_top1(t_h1, w_lm_full, t_pos, t_live, t_tok_ref, ws_ref, compute_exec);
            dist_exec.propose_top1(t_h1, w_lm_shard, t_pos, t_live, t_tok_dist, ws_dist, compute_exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
            std::vector<std::int32_t> tok_r(B), tok_d(B);
            d_tok_ref.copy_to_host(tok_r.data(), d_tok_ref.size());
            d_tok_dist.copy_to_host(tok_d.data(), d_tok_dist.size());
            if (tok_r != tok_d || tok_d[2] != 0) {
                throw std::runtime_error("VTP=2 propose_top1 mismatch vs VTP=1");
            }
            if (rank == 0) { std::cout << "  PASS coupled_vocab_fast_greedy_vtp2\n"; }

            // 1b. Masked + Penalized + Stochastic + ZeroSource + KeysWithLse + DecodeGraphSuite (Body+Head split!)
            ref_exec.sample_step(t_h1, w_lm_full,
                                 reinterpret_cast<const ops::SamplingConfig*>(d_cfg_full.data()),
                                 t_pos, t_live, t_val1, Tensor{}, false, ops::SamplePurpose::Decode,
                                 t_tok_ref, t_prob_ref, ws_ref, compute_exec);

            DecodeGraphSuite suite;
            const DecodeGraphKey bkey{static_cast<std::uint32_t>(B), 1U,
                                      SamplingPathKind::FastGreedy, GraphPhaseKind::SplitBody};
            const DecodeGraphKey hkey{static_cast<std::uint32_t>(B), 1U,
                                      SamplingPathKind::CandidateMasked, GraphPhaseKind::SplitHead};
            auto body_fn = [&]() {
                // Lightweight body placeholder (e.g. token position ready)
            };
            auto head_fn = [&]() {
                dist_exec.sample_step(
                    t_h1, w_lm_shard,
                    reinterpret_cast<const ops::SamplingConfig*>(d_cfg_shard.data()), t_pos,
                    t_live, t_val1, Tensor{}, false, ops::SamplePurpose::Decode, t_tok_dist,
                    t_prob_dist, ws_dist, compute_exec);
            };
            for (unsigned r = 0; r < graph_rounds; ++r) {
                (void)suite.run_phase(bkey, compute_exec, body_fn);
                (void)suite.run_phase(hkey, compute_exec, head_fn);
            }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
            if (suite.body_hits() < graph_rounds - 1 || suite.head_hits() < graph_rounds - 1) {
                throw std::runtime_error("DecodeGraphSuite did not hit cache on replay");
            }

            std::vector<float> prob_r(B), prob_d(B);
            d_tok_ref.copy_to_host(tok_r.data(), d_tok_ref.size());
            d_tok_dist.copy_to_host(tok_d.data(), d_tok_dist.size());
            d_prob_ref.copy_to_host(prob_r.data(), d_prob_ref.size());
            d_prob_dist.copy_to_host(prob_d.data(), d_prob_dist.size());
            for (std::int32_t b = 0; b < B; ++b) {
                if (tok_r[b] != tok_d[b]) {
                    throw std::runtime_error("VTP=2 XGrammar+penalty sample mismatch at row " +
                                             std::to_string(b));
                }
                if (h_live[b] != 0 && std::fabs(prob_r[b] - prob_d[b]) > 1e-4F) {
                    throw std::runtime_error("VTP=2 top1_prob LSE mismatch at row " +
                                             std::to_string(b));
                }
            }
            // Dynamically flip XGrammar bitmask to mask out tok_r[0] WITHOUT recapturing HeadDecisionGraph!
            const std::int32_t banned = tok_r[0];
            h_mask_full[banned / 32] &= ~(1U << (banned % 32));
            d_mask_full.copy_from_host(h_mask_full.data(), d_mask_full.size());
            if (banned >= shard_begin && banned < shard_begin + V_loc) {
                const std::int32_t loc = banned - shard_begin;
                h_mask_shard[loc / 32] &= ~(1U << (loc % 32));
                d_mask_shard.copy_from_host(h_mask_shard.data(), d_mask_shard.size());
            }
            ref_exec.sample_step(t_h1, w_lm_full,
                                 reinterpret_cast<const ops::SamplingConfig*>(d_cfg_full.data()),
                                 t_pos, t_live, t_val1, Tensor{}, false, ops::SamplePurpose::Decode,
                                 t_tok_ref, t_prob_ref, ws_ref, compute_exec);
            // Replay existing cached HeadDecisionGraph with mutated mask (ZERO recapture!)
            const auto misses_before = suite.head_misses();
            (void)suite.run_phase(bkey, compute_exec, body_fn);
            (void)suite.run_phase(hkey, compute_exec, head_fn);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
            if (suite.head_misses() != misses_before) {
                throw std::runtime_error("DecodeGraphSuite recaptured unexpectedly");
            }
            d_tok_ref.copy_to_host(tok_r.data(), d_tok_ref.size());
            d_tok_dist.copy_to_host(tok_d.data(), d_tok_dist.size());
            if (tok_d[0] == banned || tok_r != tok_d) {
                throw std::runtime_error("Dynamic XGrammar mask update inside HeadDecisionGraph failed");
            }
            if (rank == 0) {
                std::cout << "  PASS coupled_vocab_xgrammar_penalty_zerosource_graph_x"
                          << graph_rounds << " (dynamic mask excluded token " << banned << " -> "
                          << tok_d[0] << ")\n";
            }

            // 1c. Speculative verify_and_accept (W=4) across VTP=2 + Graph
            DeviceBuffer d_lic_tok_ref(0, W * B * sizeof(std::int32_t));
            DeviceBuffer d_lic_tok_dist(0, W * B * sizeof(std::int32_t));
            DeviceBuffer d_lic_cnt_ref(0, B * sizeof(std::int32_t));
            DeviceBuffer d_lic_cnt_dist(0, B * sizeof(std::int32_t));
            Tensor t_lt_ref(d_lic_tok_ref.span(), DType::I32, {W, B});
            Tensor t_lt_dist(d_lic_tok_dist.span(), DType::I32, {W, B});
            Tensor t_lc_ref(d_lic_cnt_ref.span(), DType::I32, {B});
            Tensor t_lc_dist(d_lic_cnt_dist.span(), DType::I32, {B});

            ref_exec.verify_and_accept(
                t_hw, w_lm_full, reinterpret_cast<const ops::SamplingConfig*>(d_cfg_full.data()),
                t_drafts, t_ext, t_pos, t_valw, t_live, t_lt_ref, t_lc_ref, ws_ref, compute_exec);

            const DecodeGraphKey vkey{static_cast<std::uint32_t>(B), static_cast<std::uint32_t>(W),
                                      SamplingPathKind::CandidateMasked,
                                      GraphPhaseKind::SpecDecision};
            for (unsigned r = 0; r < graph_rounds; ++r) {
                (void)suite.run_phase(vkey, compute_exec, [&]() {
                    dist_exec.verify_and_accept(
                        t_hw, w_lm_shard,
                        reinterpret_cast<const ops::SamplingConfig*>(d_cfg_shard.data()), t_drafts,
                        t_ext, t_pos, t_valw, t_live, t_lt_dist, t_lc_dist, ws_dist, compute_exec);
                });
            }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
            std::vector<std::int32_t> lt_r(W * B), lt_d(W * B), lc_r(B), lc_d(B);
            d_lic_tok_ref.copy_to_host(lt_r.data(), d_lic_tok_ref.size());
            d_lic_tok_dist.copy_to_host(lt_d.data(), d_lic_tok_dist.size());
            d_lic_cnt_ref.copy_to_host(lc_r.data(), d_lic_cnt_ref.size());
            d_lic_cnt_dist.copy_to_host(lc_d.data(), d_lic_cnt_dist.size());
            if (lc_r != lc_d || lt_r != lt_d) {
                throw std::runtime_error("VTP=2 verify_and_accept mismatch vs VTP=1");
            }
            if (rank == 0) {
                std::cout << "  PASS coupled_vocab_verify_accept_W4_vtp2_graph_x" << graph_rounds
                          << "\n";
            }
        }

        // ---- Test 2: StageProgramRuntime + PpStageLink P+2 dual-frontier (32 x 1 MiB microbatches) ----
        {
            constexpr std::size_t kSlotBytes = 1024U * 1024U; // 1 MiB BF16 hidden chunk
            constexpr std::uint32_t kSlots   = 4U;            // P + 2 = 4 dual-frontier slots
            constexpr std::uint32_t kMicros  = 32U;

            PpStageLink link(*pp_group, 1U - rank, kSlotBytes, kSlots, &ctx);
            PipelineStageBindings pbind{};
            pbind.pp_rank   = rank;
            pbind.pp_size   = 2U;
            pbind.prev_link = (rank == 1U) ? &link : nullptr;
            pbind.next_link = (rank == 0U) ? &link : nullptr;
            StageProgramRuntime stage(StageScheduleKind::PipelineDualFrontier, pbind);

            if (stage.max_in_flight_frontiers() != 4U) {
                throw std::runtime_error("Expected P+2=4 in-flight frontiers");
            }

            // The H2D copies stay in flight until the batch of slots drains.
            // Keep each pinned source live and immutable over that interval.
            PinnedHostBuffer h_stage(kSlotBytes * (rank == 0U ? kSlots : 1U));

            for (std::uint32_t m = 0; m < kMicros; ++m) {
                const std::uint32_t slot = m % kSlots;
                if (rank == 0U) {
                    const std::uint8_t val = static_cast<std::uint8_t>((m * 37U + 13U) & 0xFFU);
                    const auto source      = h_stage.span().subspan(slot * kSlotBytes, kSlotBytes);
                    std::memset(source.data, val, kSlotBytes);
                    MemorySpan sspan = link.send_slot_span(slot);
                    copy_bytes_async(sspan, source, compute_exec);
                    Tensor t_src(sspan, DType::BF16,
                                 {512, static_cast<std::int32_t>(kSlotBytes / 1024U)});
                    stage.send_to_next_stage(m, t_src, compute_exec, pipeline_exec);
                    // Sync every kSlots microbatches to respect ring slot reuse.
                    if ((m + 1U) % kSlots == 0U) {
                        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(pipeline_exec)));
                    }
                } else {
                    MemorySpan rspan = link.recv_slot_span(slot);
                    Tensor t_dst(rspan, DType::BF16,
                                 {512, static_cast<std::int32_t>(kSlotBytes / 1024U)});
                    stage.recv_from_prev_stage(m, t_dst, pipeline_exec, compute_exec);
                    copy_bytes_async(h_stage.span(), rspan, compute_exec);
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
                    const std::uint8_t exp = static_cast<std::uint8_t>((m * 37U + 13U) & 0xFFU);
                    const auto* got        = reinterpret_cast<const std::uint8_t*>(h_stage.data());
                    for (std::size_t idx : {std::size_t{0}, kSlotBytes / 3, kSlotBytes - 1}) {
                        if (got[idx] != exp) {
                            throw std::runtime_error("PpStageLink P+2 microbatch " +
                                                     std::to_string(m) + " byte mismatch");
                        }
                    }
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(compute_exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(pipeline_exec)));
            bcli.barrier(200, 10000);
            if (rank == 0) {
                std::cout << "  PASS pp_stage_link_P_plus_2_dual_frontier microbatches=" << kMicros
                          << " bytes_each=" << kSlotBytes << "\n";
            }
        }

        vtp_group->close(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        pp_group->close(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        bcli.close();
        if (coord) { coord->stop(); }
        if (rank == 0) {
            std::cout << "L2_RUNTIME_DIST_ALL_PASS backend=" << backend << "\n";
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_test_l2_runtime_dist error: " << e.what() << "\n";
        return 1;
    }
}
