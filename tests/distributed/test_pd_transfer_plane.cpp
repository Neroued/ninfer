#include "runtime/context/transfer_plane.h"
#include "runtime/router/cluster_router.h"

#include <chrono>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
using namespace ninfer;
using namespace ninfer::runtime;
using namespace ninfer::runtime::context_plane;

void require(bool cond, const std::string& msg) {
    if (!cond) throw std::runtime_error("CHECK FAILED: " + msg);
}

void require_throws(const std::function<void()>& fn, const std::string& msg) {
    try {
        fn();
    } catch (...) { return; }
    throw std::runtime_error("EXPECTED THROW: " + msg);
}

std::vector<std::byte> make_pattern_bytes(std::size_t n, std::uint8_t seed) {
    std::vector<std::byte> out(n);
    for (std::size_t i = 0; i < n; ++i)
        out[i] = static_cast<std::byte>((seed * 37U + i * 13U + (i >> 8)) & 0xFFU);
    return out;
}

void test_heterogeneous_topology_remapping() {
    // Ground-truth full tensor: 4 layers x 8 heads x 64 bytes/layer/head = 2048 bytes.
    constexpr std::uint32_t kLayers = 4;
    constexpr std::uint32_t kHeads  = 8;
    constexpr std::uint32_t kStride = 64;
    const auto truth                = make_pattern_bytes(std::size_t(kLayers) * kHeads * kStride, 7);

    const auto run_case = [&](std::uint32_t src_tp, std::uint32_t dst_tp) {
        const std::uint32_t src_h = kHeads / src_tp;
        const std::uint32_t dst_h = kHeads / dst_tp;
        std::vector<StateTransferObject> objs;
        std::vector<std::vector<std::byte>> src_storage(src_tp);
        std::unordered_map<std::uint32_t, std::span<const std::byte>> src_views;

        for (std::uint32_t r = 0; r < src_tp; ++r) {
            src_storage[r].resize(std::size_t(kLayers) * src_h * kStride);
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const std::size_t truth_off = (std::size_t(l) * kHeads + r * src_h) * kStride;
                const std::size_t dst_off   = std::size_t(l) * src_h * kStride;
                std::memcpy(src_storage[r].data() + dst_off, truth.data() + truth_off,
                            std::size_t(src_h) * kStride);
            }
            StateTransferObject o;
            o.object_id = 10 + r;
            o.kind      = ContextObjectKind::RecurrentState;
            o.src_rank  = r;
            o.layout    = {.layer_begin          = 0,
                           .layer_end            = kLayers,
                           .head_begin           = r * src_h,
                           .head_end             = (r + 1U) * src_h,
                           .total_heads          = kHeads,
                           .token_begin          = 0,
                           .token_end            = 1,
                           .page_size_tokens     = 1,
                           .dtype                = DType::FP32,
                           .bytes_per_layer_head = kStride};
            o.payload_bytes = src_storage[r].size();
            objs.push_back(o);
            src_views.emplace(o.object_id, src_storage[r]);
        }

        const auto plan = plan_heterogeneous_state_remap(objs, dst_tp);
        std::vector<std::vector<std::byte>> dst_storage(
            dst_tp, std::vector<std::byte>(std::size_t(kLayers) * dst_h * kStride, std::byte{0}));
        std::vector<std::span<std::byte>> dst_views;
        for (auto& buf : dst_storage) dst_views.push_back(buf);
        apply_heterogeneous_state_remap(plan, src_views, dst_views);

        // Verify EVERY (layer, head) on EVERY destination rank matches ground truth byte-for-byte!
        for (std::uint32_t dr = 0; dr < dst_tp; ++dr) {
            for (std::uint32_t l = 0; l < kLayers; ++l) {
                const std::size_t truth_off = (std::size_t(l) * kHeads + dr * dst_h) * kStride;
                const std::size_t got_off   = std::size_t(l) * dst_h * kStride;
                require(std::memcmp(dst_storage[dr].data() + got_off, truth.data() + truth_off,
                                    std::size_t(dst_h) * kStride) == 0,
                        "heterogeneous remap mismatch for P(TP" + std::to_string(src_tp) +
                            ")->D(TP" + std::to_string(dst_tp) + ")");
            }
        }
    };

    run_case(2, 1); // Flagship P(TP2) -> D(DP8/TP1)
    run_case(4, 2); // P(TP4) -> D(TP2)
    run_case(1, 2); // P(TP1) -> D(TP2)
    run_case(2, 2); // Homogeneous P(TP2) -> D(TP2)

    // Verify incomplete coverage is strictly rejected.
    StateTransferObject incomplete;
    incomplete.object_id     = 1;
    incomplete.layout        = {.layer_begin          = 0,
                                .layer_end            = 2,
                                .head_begin           = 0,
                                .head_end             = 4,
                                .total_heads          = 8,
                                .bytes_per_layer_head = 32};
    incomplete.payload_bytes = incomplete.layout.expected_bytes();
    require_throws([&] { (void)plan_heterogeneous_state_remap(std::span(&incomplete, 1), 1); },
                   "incomplete head coverage must throw");

    std::cout << "HETEROGENEOUS_PD_REMAP PASS (TP2->TP1, TP4->TP2, TP1->TP2, TP2->TP2)\n";
}

void test_1p_1d_tcp_polymorphic_full_state_handoff_and_router() {
    // 1. ClusterRouter PD role separation (2 Prefill replicas + 2 Decode replicas).
    const std::vector<ReplicaTopologyDescriptor> descs{
        {.replica_id = 0, .domain_id = 0, .failure_domain_id = 0, .max_concurrency = 4, .coupled_ep = false, .role = ReplicaRole::Prefill},
        {.replica_id = 1, .domain_id = 1, .failure_domain_id = 1, .max_concurrency = 4, .coupled_ep = false, .role = ReplicaRole::Prefill},
        {.replica_id = 2, .domain_id = 2, .failure_domain_id = 2, .max_concurrency = 8, .coupled_ep = true,  .role = ReplicaRole::Decode},
        {.replica_id = 3, .domain_id = 2, .failure_domain_id = 2, .max_concurrency = 8, .coupled_ep = true,  .role = ReplicaRole::Decode},
    };
    ClusterRouter router(descs, /*max_pending=*/16);
    const auto p_dec = router.admit_and_route(
        {.request_id = 501, .prompt_tokens = 2048, .estimated_output_tokens = 256});
    require(p_dec.kind == RouteOutcomeKind::Assigned &&
                (p_dec.replica_id == 0 || p_dec.replica_id == 1),
            "PD initial admission must route strictly to Prefill replicas");
    const auto d_dec = router.select_decode_handoff_target(501, 2048, p_dec.replica_id);
    require(d_dec.kind == RouteOutcomeKind::Assigned &&
                (d_dec.replica_id == 2 || d_dec.replica_id == 3),
            "PD decode handoff must route strictly to Decode replicas");

    // 2. Real TCP loopback 1P -> 1D polymorphic transfer of ALL 4 state kinds:
    //    KvCachePages + RecurrentState (GDN/KDA) + ConvState + DraftCachePages!
    auto receiver = TcpKvTransferTransport::create_receiver("127.0.0.1", 0);
    auto sender   = TcpKvTransferTransport::create_sender("127.0.0.1", receiver->listen_port());

    std::set<std::uint64_t> prefill_reclaimed, decode_released;
    KvTransferPlane plane(
        /*decode_staging_budget=*/4ULL << 20,
        {.on_prefill_reclaim = [&](std::uint64_t tid, std::uint64_t) { prefill_reclaimed.insert(tid); },
         .on_decode_release  = [&](std::uint64_t tid, std::uint64_t) { decode_released.insert(tid); }});

    const std::array<ContextObjectKind, 4> kinds{
        ContextObjectKind::KvCachePages, ContextObjectKind::RecurrentState,
        ContextObjectKind::ConvState, ContextObjectKind::DraftCachePages};
    const std::array<std::size_t, 4> sizes{65536, 32768, 4096, 16384};

    SequenceContextTransferRequest req;
    req.transfer_id    = 9001;
    req.request_id     = 501;
    req.src_replica_id = p_dec.replica_id;
    req.dst_replica_id = d_dec.replica_id;
    req.prompt_tokens  = 2048;
    req.handoff_token  = 4242;
    req.src_tp_size    = 2;
    req.dst_tp_size    = 1;

    std::vector<std::vector<std::byte>> src_payloads(4);
    std::unordered_map<std::uint32_t, std::span<const std::byte>> push_map;
    for (std::uint32_t i = 0; i < 4; ++i) {
        src_payloads[i] = make_pattern_bytes(sizes[i], static_cast<std::uint8_t>(11 + i * 5));
        StateTransferObject obj;
        obj.object_id      = i + 1;
        obj.kind           = kinds[i];
        obj.src_rank       = 0;
        obj.payload_bytes  = sizes[i];
        obj.checksum_fnv64 = compute_transfer_checksum(src_payloads[i]);
        obj.src_window     = {.window_id = 100 + i, .offset_bytes = i * 4096ULL};
        obj.dst_window     = {.window_id = 200 + i, .offset_bytes = i * 4096ULL};
        obj.layout         = {.layer_begin          = 0,
                              .layer_end            = 4,
                              .head_begin           = 0,
                              .head_end             = 4,
                              .total_heads          = 4,
                              .token_begin          = 0,
                              .token_end            = (i == 0 || i == 3) ? 2048U : 1U,
                              .page_size_tokens     = 16,
                              .dtype                = DType::BF16,
                              .bytes_per_layer_head = static_cast<std::uint32_t>(sizes[i] / 16U)};
        req.objects.push_back(obj);
        push_map.emplace(obj.object_id, src_payloads[i]);
    }

    require(plane.reserve_decode_slot(req), "reserve_decode_slot must succeed");
    require(plane.state_of(9001) == TransferState::Reserved, "state Reserved");
    require(plane.reserved_bytes() == req.total_payload_bytes(), "reserved_bytes matches total");

    // Push all 4 polymorphic objects over real TCP with prefer_copy_engine=true hint.
    plane.push_all(9001, *sender, push_map, {.prefer_copy_engine = true});
    require(plane.state_of(9001) == TransferState::Transferring, "state Transferring");

    // Poll non-blocking on receiver until Ready.
    std::vector<std::uint64_t> ready;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (ready.empty()) {
        ready = plane.poll_receive(*receiver);
        if (ready.empty()) {
            require(std::chrono::steady_clock::now() < deadline, "TCP receive timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    require(ready.size() == 1 && ready[0] == 9001 && plane.state_of(9001) == TransferState::Ready,
            "transfer 9001 transitioned to Ready");

    // Commit handoff to D -> verifies byte-for-byte integrity across ALL 4 object kinds and
    // triggers immediate Prefill reclamation!
    const auto got_map = plane.commit_decode_handoff(9001);
    require(plane.state_of(9001) == TransferState::Committed, "state Committed");
    require(prefill_reclaimed.contains(9001), "Prefill state must reclaim immediately on commit");
    for (std::uint32_t i = 0; i < 4; ++i) {
        const auto it = got_map.find(i + 1);
        require(it != got_map.end() && it->second == src_payloads[i],
                std::string("received mismatch for ") + context_object_kind_name(kinds[i]));
    }
    plane.release_decode_staging(9001);
    require(decode_released.contains(9001) && plane.reserved_bytes() == 0,
            "Decode staging cleanly released (0 leaked bytes)");
    std::cout << "PD_1P1D_TCP_POLYMORPHIC_HANDOFF PASS (KV + Recurrent + Conv + Draft = "
              << req.total_payload_bytes() << "B)\n";

    // 3. Budget backpressure, mid-transfer cancel, checksum corruption & replica disconnect!
    {
        SequenceContextTransferRequest huge = req;
        huge.transfer_id                    = 9002;
        huge.objects[0].payload_bytes       = 8ULL << 20; // exceeds 4 MiB budget
        require(!plane.reserve_decode_slot(huge), "staging budget exhaustion returns false");

        // Cancel mid-flight -> reclaims BOTH P and D immediately.
        SequenceContextTransferRequest r2 = req;
        r2.transfer_id                    = 9003;
        r2.request_id                     = 502;
        require(plane.reserve_decode_slot(r2), "reserve 9003");
        plane.cancel(9003, receiver.get(), "client_cancelled");
        require(plane.state_of(9003) == TransferState::Cancelled &&
                    prefill_reclaimed.contains(9003) && decode_released.contains(9003) &&
                    plane.reserved_bytes() == 0,
                "cancel must reclaim BOTH P and D with 0 leaked bytes");

        // Replica disconnect -> fails and reclaims all in-flight transfers for that replica.
        SequenceContextTransferRequest r3 = req;
        r3.transfer_id                    = 9004;
        r3.request_id                     = 503;
        require(plane.reserve_decode_slot(r3), "reserve 9004");
        const auto impacted = plane.on_replica_disconnected(r3.dst_replica_id, receiver.get());
        require(impacted.size() == 1 && impacted[0] == 9004 &&
                    plane.state_of(9004) == TransferState::Failed &&
                    prefill_reclaimed.contains(9004) && decode_released.contains(9004) &&
                    plane.reserved_bytes() == 0,
                "replica disconnect must fail & reclaim all affected transfers cleanly");

        // Checksum corruption detection -> transitions to Failed and reclaims!
        SequenceContextTransferRequest r4 = req;
        r4.transfer_id                    = 9005;
        r4.request_id                     = 504;
        r4.objects                        = {req.objects[0]};
        r4.objects[0].checksum_fnv64 ^= 0xDEADBEEFULL; // intentionally wrong checksum
        require(plane.reserve_decode_slot(r4), "reserve 9005");
        plane.push_all(9005, *sender, {{1U, src_payloads[0]}});
        const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (plane.state_of(9005) != TransferState::Failed) {
            (void)plane.poll_receive(*receiver);
            require(std::chrono::steady_clock::now() < dl, "corrupt checksum detection timed out");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        require(prefill_reclaimed.contains(9005) && decode_released.contains(9005) &&
                    plane.reserved_bytes() == 0,
                "checksum failure must auto-reclaim both P and D");
    }
    std::cout << "PD_CANCEL_DISCONNECT_CHECKSUM_RECLAIM PASS (0 leaked bytes/slots)\n";
}

} // namespace

int main() {
    try {
        test_heterogeneous_topology_remapping();
        test_1p_1d_tcp_polymorphic_full_state_handoff_and_router();
        std::cout << "PASS: Wave D Polymorphic PD Disaggregation (KvTransferPlane, TCP transport, heterogeneous remap, role routing)\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
