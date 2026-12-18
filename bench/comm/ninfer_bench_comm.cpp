#include "ninfer/comm/collective.h"
#include "ninfer/comm/pipeline_link.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/transfer.h"
#include "ninfer/ops/normalization.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::comm;

void send_all(int fd, const void* buf, std::size_t n) {
    const auto* p = static_cast<const std::byte*>(buf);
    while (n > 0) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) { throw std::runtime_error("tcp send failed"); }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

void recv_all(int fd, void* buf, std::size_t n) {
    auto* p = static_cast<std::byte*>(buf);
    while (n > 0) {
        const ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) { throw std::runtime_error("tcp recv failed"); }
        p += r;
        n -= static_cast<std::size_t>(r);
    }
}

int connect_peer_tcp(std::uint32_t rank, const std::string& host, std::uint16_t port) {
    if (rank == 0) {
        const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { throw std::runtime_error("socket() failed"); }
        int yes = 1;
        ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = INADDR_ANY;
        }
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(srv, 4) != 0) {
            ::close(srv);
            throw std::runtime_error("bind/listen failed on " + host + ":" + std::to_string(port));
        }
        const int cli = ::accept(srv, nullptr, nullptr);
        ::close(srv);
        if (cli < 0) { throw std::runtime_error("accept() failed"); }
        int one = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return cli;
    }

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (true) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { throw std::runtime_error("socket() failed"); }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            throw std::runtime_error("invalid master host IP: " + host);
        }
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            return fd;
        }
        ::close(fd);
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("TCP bootstrap connect timed out");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

std::vector<std::byte> exchange_blob(int fd, std::uint32_t rank, const std::vector<std::byte>& local) {
    const auto local_sz = static_cast<std::uint64_t>(local.size());
    std::uint64_t rem_sz = 0;
    std::vector<std::byte> remote;
    if (rank == 0) {
        send_all(fd, &local_sz, sizeof(local_sz));
        if (local_sz > 0) { send_all(fd, local.data(), local_sz); }
        recv_all(fd, &rem_sz, sizeof(rem_sz));
        remote.resize(rem_sz);
        if (rem_sz > 0) { recv_all(fd, remote.data(), rem_sz); }
    } else {
        recv_all(fd, &rem_sz, sizeof(rem_sz));
        remote.resize(rem_sz);
        if (rem_sz > 0) { recv_all(fd, remote.data(), rem_sz); }
        send_all(fd, &local_sz, sizeof(local_sz));
        if (local_sz > 0) { send_all(fd, local.data(), local_sz); }
    }
    return remote;
}

void tcp_barrier(int fd, std::uint32_t rank) {
    std::uint32_t tok = 0xCAFEBABEU;
    std::uint32_t got = 0;
    if (rank == 0) {
        send_all(fd, &tok, 4);
        recv_all(fd, &got, 4);
    } else {
        recv_all(fd, &got, 4);
        send_all(fd, &tok, 4);
    }
}

double percentile(std::vector<double> values, double p) {
    std::sort(values.begin(), values.end());
    const double pos = p * static_cast<double>(values.size() - 1);
    const auto idx   = static_cast<std::size_t>(pos);
    const auto next  = std::min(idx + 1, values.size() - 1);
    return values[idx] + (pos - static_cast<double>(idx)) * (values[next] - values[idx]);
}

struct Options {
    std::uint32_t rank   = 0;
    std::string master   = "192.168.100.50";
    std::uint16_t port   = 29550;
    std::string backend  = "auto"; // auto | roce_verbs | nccl
    std::string op       = "sum";  // sum | gather | scatter | broadcast | peer | send | varlen | pplink
    std::string mode     = "graph"; // graph | eager
    std::string workload = "collective"; // collective | overlap
    bool use_window      = false; // true -> HostPinned registered ScopedSymmetricWindow (C3)
    bool verify          = false; // run full correctness + 1000-round Graph verification suite
    unsigned chain       = 32;
    unsigned samples     = 15;
    unsigned verify_rounds = 1000;
    std::vector<std::size_t> bytes;
};

Options parse_args(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        auto next_val = [&]() -> std::string {
            if (i + 1 >= argc) { throw std::invalid_argument("missing value for " + std::string(a)); }
            return argv[++i];
        };
        if (a == "--rank") { o.rank = static_cast<std::uint32_t>(std::stoul(next_val())); }
        else if (a == "--master") { o.master = next_val(); }
        else if (a == "--port") { o.port = static_cast<std::uint16_t>(std::stoul(next_val())); }
        else if (a == "--backend") { o.backend = next_val(); }
        else if (a == "--op") { o.op = next_val(); }
        else if (a == "--mode") { o.mode = next_val(); }
        else if (a == "--workload") { o.workload = next_val(); }
        else if (a == "--window") { o.use_window = (std::stoi(next_val()) != 0); }
        else if (a == "--verify") { o.verify = true; }
        else if (a == "--verify-rounds") { o.verify_rounds = static_cast<unsigned>(std::stoul(next_val())); }
        else if (a == "--chain") { o.chain = static_cast<unsigned>(std::stoul(next_val())); }
        else if (a == "--samples") { o.samples = static_cast<unsigned>(std::stoul(next_val())); }
        else if (a == "--bytes") {
            std::string list = next_val();
            std::size_t pos  = 0;
            while (pos < list.size()) {
                const auto comma = list.find(',', pos);
                const auto tok   = list.substr(pos, comma - pos);
                if (!tok.empty()) { o.bytes.push_back(std::stoull(tok)); }
                if (comma == std::string::npos) { break; }
                pos = comma + 1;
            }
        } else {
            throw std::invalid_argument("unknown flag: " + std::string(a));
        }
    }
    if (o.bytes.empty()) {
        o.bytes = {64, 256, 4096, 10240, 16384, 40960, 131072, 1048576, 10485760, 16777216};
    }
    return o;
}

void verify_all_ops(DeviceContext& dev, CollectiveGroup& group, std::uint32_t rank, int fd,
                    unsigned graph_rounds) {
    auto exec = dev.compute_view();
    auto pipe = dev.view(StreamDomain::Pipeline);
    const std::size_t max_b = 4U << 20;

    // Allocate BOTH DeviceBuffer and registered HostPinned (C3) buffers!
    DeviceBuffer d_src(dev.device_id(), max_b * 2);
    DeviceBuffer d_dst(dev.device_id(), max_b * 2);
    PinnedHostBuffer p_src(max_b * 2);
    PinnedHostBuffer p_dst(max_b * 2);
    ScopedSymmetricWindow win_src(group, p_src.span());
    ScopedSymmetricWindow win_dst(group, p_dst.span());

    auto check_eq = [&](const std::vector<float>& got, const std::vector<float>& exp,
                        const char* label) {
        if (got.size() != exp.size()) { throw std::runtime_error(std::string(label) + ": size"); }
        for (std::size_t i = 0; i < got.size(); ++i) {
            if (std::fabs(got[i] - exp[i]) > 1e-3F) {
                throw std::runtime_error(std::string(label) + ": mismatch at " + std::to_string(i) +
                                         " got=" + std::to_string(got[i]) +
                                         " exp=" + std::to_string(exp[i]));
            }
        }
    };

    // 1. AllReduce FP32 Sum across small (256B, 10240B, 40960B) and bulk (262144B, 2097152B)
    for (std::size_t bytes : {std::size_t(256), std::size_t(10240), std::size_t(40960),
                              std::size_t(262144), std::size_t(2097152)}) {
        const std::size_t n = bytes / 4;
        std::vector<float> h_in(n), h_out(n, 0.0F), h_exp(n);
        for (std::size_t i = 0; i < n; ++i) {
            h_in[i]  = static_cast<float>(rank + 1U) * (1.0F + 0.01F * static_cast<float>(i % 97U));
            h_exp[i] = 3.0F * (1.0F + 0.01F * static_cast<float>(i % 97U));
        }
        d_src.copy_from_host(h_in.data(), bytes);
        d_dst.fill(0);
        group.enqueue({Collective::AllReduce, DType::FP32, n, Reduction::Sum, 0},
                      d_src.span().subspan(0, bytes), d_dst.span().subspan(0, bytes), &exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        d_dst.copy_to_host(h_out.data(), bytes);
        check_eq(h_out, h_exp, "AllReduce-FP32");
    }

    // 2. AllGather, ReduceScatter, Broadcast, Peer, Send (including C3 zero-copy registered window!)
    for (bool pinned : {false, true}) {
        for (std::size_t bytes : {std::size_t(256), std::size_t(16388), std::size_t(40960),
                                  std::size_t(262148), std::size_t(1048576)}) {
            const std::size_t n = bytes / 4;
            std::vector<float> h_in(n), h_out(n * 2, 0.0F), h_exp_ag(n * 2);
            for (std::size_t i = 0; i < n; ++i) {
                h_in[i]            = static_cast<float>(rank * 1000U + (i % 500U));
                h_exp_ag[i]        = static_cast<float>(0U * 1000U + (i % 500U));
                h_exp_ag[n + i]    = static_cast<float>(1U * 1000U + (i % 500U));
            }
            MemorySpan src_s = pinned ? p_src.span().subspan(0, bytes) : d_src.span().subspan(0, bytes);
            MemorySpan dst_s = pinned ? p_dst.span().subspan(0, bytes * 2) : d_dst.span().subspan(0, bytes * 2);
            if (pinned) {
                std::memcpy(p_src.data(), h_in.data(), bytes);
                std::memset(p_dst.data(), 0, bytes * 2);
            } else {
                d_src.copy_from_host(h_in.data(), bytes);
                d_dst.fill(0);
            }
            group.enqueue({Collective::AllGather, DType::FP32, n, Reduction::Sum, 0}, src_s, dst_s, &exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            if (pinned) { std::memcpy(h_out.data(), p_dst.data(), bytes * 2); }
            else { d_dst.copy_to_host(h_out.data(), bytes * 2); }
            check_eq(h_out, h_exp_ag, pinned ? "AllGather-C3-ZeroCopy" : "AllGather-Device");

            // Broadcast from root 0
            std::vector<float> h_bcast(n, 0.0F), h_exp_bc(n);
            for (std::size_t i = 0; i < n; ++i) { h_exp_bc[i] = static_cast<float>(i % 500U); }
            if (pinned) { std::memset(p_dst.data(), 0, bytes); } else { d_dst.fill(0); }
            group.enqueue({Collective::Broadcast, DType::FP32, n, Reduction::Sum, 0},
                          src_s, dst_s.subspan(0, bytes), &exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            if (pinned) { std::memcpy(h_bcast.data(), p_dst.data(), bytes); }
            else { d_dst.copy_to_host(h_bcast.data(), bytes); }
            check_eq(h_bcast, h_exp_bc, pinned ? "Broadcast-C3-ZeroCopy" : "Broadcast-Device");

            // Peer bidirectional exchange
            std::vector<float> h_peer(n, 0.0F), h_exp_peer(n);
            for (std::size_t i = 0; i < n; ++i) {
                h_exp_peer[i] = static_cast<float>((1U - rank) * 1000U + (i % 500U));
            }
            if (pinned) { std::memset(p_dst.data(), 0, bytes); } else { d_dst.fill(0); }
            const PeerTransfer xfer{1U - rank, src_s, dst_s.subspan(0, bytes)};
            group.exchange(std::span<const PeerTransfer>{&xfer, 1}, &exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            if (pinned) { std::memcpy(h_peer.data(), p_dst.data(), bytes); }
            else { d_dst.copy_to_host(h_peer.data(), bytes); }
            check_eq(h_peer, h_exp_peer, pinned ? "Peer-C3-ZeroCopy" : "Peer-Device");
        }
    }

    // 3. PpStageLink multi-slot 2 MiB eager + CUDA Graph replay (exercises one-sided zero-copy + 0-SM wait!)
    {
        const std::size_t slot_b = 2U << 20;
        DeviceBuffer pp_src(dev.device_id(), slot_b);
        DeviceBuffer pp_dst(dev.device_id(), slot_b);
        PpStageLink pplink(group, 1U - rank, slot_b, 4, &dev);
        const std::size_t n = slot_b / 4;
        std::vector<float> h_in(n), h_out(n, 0.0F);
        for (unsigned slot = 0; slot < 4U; ++slot) {
            for (std::size_t i = 0; i < n; ++i) {
                h_in[i] = static_cast<float>((i + slot * 17U) % 1021U) * 0.25F;
            }
            pp_src.copy_from_host(h_in.data(), slot_b);
            pp_dst.fill(0);
            if (rank == 0) {
                const ConstMemorySpan f = pp_src.span().subspan(0, slot_b);
                pplink.send_packed(slot, std::span<const ConstMemorySpan>{&f, 1}, exec, pipe);
            } else {
                const MemorySpan f{pp_dst.span().subspan(0, slot_b)};
                pplink.receive_packed(slot, std::span<const MemorySpan>{&f, 1}, pipe, exec);
            }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(pipe)));
            if (rank == 1) {
                pp_dst.copy_to_host(h_out.data(), slot_b);
                check_eq(h_out, h_in, "PpStageLink-2MiB");
            }
        }
        // Also verify one-sided exchange() inside CUDA Graph capture + multi-round replay!
        const std::size_t g_b = 262144;
        const std::size_t g_n = g_b / 4;
        std::vector<float> gh_in(g_n), gh_out(g_n, 0.0F);
        for (std::size_t i = 0; i < g_n; ++i) { gh_in[i] = static_cast<float>(i % 733U) * 0.5F; }
        pp_src.copy_from_host(gh_in.data(), g_b);
        pp_dst.fill(0);
        cudaGraph_t pgraph     = nullptr;
        cudaGraphExec_t pgexec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(cuda_stream_of(pipe), cudaStreamCaptureModeRelaxed));
        if (rank == 0) {
            const ConstMemorySpan f = pp_src.span().subspan(0, g_b);
            pplink.send_packed(0, std::span<const ConstMemorySpan>{&f, 1}, pipe, pipe);
        } else {
            const MemorySpan f{pp_dst.span().subspan(0, g_b)};
            pplink.receive_packed(0, std::span<const MemorySpan>{&f, 1}, pipe, pipe);
        }
        CUDA_CHECK(cudaStreamEndCapture(cuda_stream_of(pipe), &pgraph));
        CUDA_CHECK(cudaGraphInstantiate(&pgexec, pgraph, nullptr, nullptr, 0));
        for (unsigned r = 0; r < graph_rounds; ++r) {
            if (rank == 1) { pp_dst.fill(0); }
            CUDA_CHECK(cudaGraphLaunch(pgexec, cuda_stream_of(pipe)));
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(pipe)));
            if (rank == 1) {
                pp_dst.copy_to_host(gh_out.data(), g_b);
                check_eq(gh_out, gh_in, "PpStageLink-Graph");
            }
        }
        CUDA_CHECK(cudaGraphExecDestroy(pgexec));
        CUDA_CHECK(cudaGraphDestroy(pgraph));
    }

    // 4. Device-driven Variable All-to-All (including ZeroSource asymmetric 0B <-> 8192B!)
    {
        const std::size_t stride = 65536;
        DeviceBuffer v_send(dev.device_id(), 2 * stride);
        DeviceBuffer v_recv(dev.device_id(), 2 * stride);
        DeviceBuffer v_sb(dev.device_id(), 2 * sizeof(std::uint64_t));
        DeviceBuffer v_rb(dev.device_id(), 2 * sizeof(std::uint64_t));
        v_recv.fill(0);

        // Rank 0 sends 12288 B -> Rank 1; Rank 1 sends 0 B (ZeroSource!) -> Rank 0.
        const std::uint64_t sb0 = (rank == 0) ? 12288ULL : 0ULL;
        const std::uint64_t h_sb[2] = {rank == 1 ? sb0 : 0ULL, rank == 0 ? sb0 : 0ULL};
        v_sb.copy_from_host(h_sb, sizeof(h_sb));
        v_rb.fill(0);
        std::vector<std::uint32_t> h_payload(12288 / 4);
        for (std::size_t i = 0; i < h_payload.size(); ++i) {
            h_payload[i] = static_cast<std::uint32_t>(0x12340000U + i);
        }
        if (rank == 0) {
            v_send.copy_from_host(h_payload.data(), 12288, stride); // peer=1 slot
        }

        DeviceVarlenAllToAll desc{};
        desc.send_base              = v_send.data();
        desc.recv_base              = v_recv.data();
        desc.send_peer_stride       = stride;
        desc.recv_peer_stride       = stride;
        desc.send_bytes_dev         = reinterpret_cast<const std::uint64_t*>(v_sb.data());
        desc.recv_bytes_dev         = reinterpret_cast<std::uint64_t*>(v_rb.data());
        desc.max_peer_send_bytes    = stride;
        desc.max_peer_receive_bytes = stride;
        group.variable_all_to_all(desc, &exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::uint64_t got_rb[2]{0, 0};
        v_rb.copy_to_host(got_rb, sizeof(got_rb));
        if (rank == 0) {
            if (got_rb[1] != 0ULL) { throw std::runtime_error("VarlenA2A ZeroSource recv_bytes != 0"); }
        } else {
            if (got_rb[0] != 12288ULL) { throw std::runtime_error("VarlenA2A recv_bytes != 12288"); }
            std::vector<std::uint32_t> got_pay(12288 / 4);
            v_recv.copy_to_host(got_pay.data(), 12288, 0);
            if (got_pay != h_payload) { throw std::runtime_error("VarlenA2A payload mismatch"); }
        }
    }

    // 5. 1000-round CUDA Graph capture & replay stability test (mixing 10KB C1 + 256KB C3!)
    {
        DecodeGraphDefinition def;
        def.capture(cuda_stream_of(exec), [&]() {
            group.enqueue({Collective::AllReduce, DType::BF16, 5120, Reduction::Sum, 0},
                          d_src.span().subspan(0, 10240), d_dst.span().subspan(0, 10240), &exec,
                          CommExecutionHint{0, true, true});
            const PeerTransfer xfer{1U - rank, p_src.span().subspan(0, 131072),
                                    p_dst.span().subspan(0, 131072)};
            group.exchange(std::span<const PeerTransfer>{&xfer, 1}, &exec,
                           CommExecutionHint{0, true, true});
        });
        DecodeGraphExecutable gexec;
        gexec.instantiate(def);
        for (unsigned r = 0; r < graph_rounds; ++r) { gexec.launch(cuda_stream_of(exec)); }
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
        group.check();
    }

    tcp_barrier(fd, rank);
    if (rank == 0) {
        std::cout << "VERIFY_ALL_PASS backend=" << group.backend_name()
                  << " graph_rounds=" << graph_rounds << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        const Options o = parse_args(argc, argv);
        DeviceContext dev(0);
        auto exec = dev.compute_view();

        const int fd = connect_peer_tcp(o.rank, o.master, o.port);

        CommGroupCreateParams params{};
        params.description.id            = 0;
        params.description.members       = {0, 1};
        params.description.stream_domain = StreamDomain::Compute;
        params.description.usage         = (o.op == "peer" || o.op == "send" || o.op == "pplink")
                                               ? model::GroupUsage::PeerExchange
                                               : model::GroupUsage::General;
        params.description.fabric        = model::GroupFabricProfile::InterCliqueRdma;
        params.local_group_rank          = o.rank;
        params.device_id                 = dev.device_id();
        params.policy = (o.backend == "auto") ? CommSelectionPolicy::auto_select()
                                              : CommSelectionPolicy::explicit_backend(o.backend);

        auto plugin = CommBackendRegistry::instance().select(params);
        if (!plugin) {
            throw std::runtime_error("No comm backend plugin matched policy=" + o.backend);
        }
        auto group = plugin->create_group(params);

        const auto local_ep  = group->local_endpoint();
        const auto remote_ep = exchange_blob(fd, o.rank, local_ep);
        std::vector<std::vector<std::byte>> endpoints(2);
        endpoints[o.rank]      = local_ep;
        endpoints[1U - o.rank] = remote_ep;
        group->connect(endpoints, std::chrono::steady_clock::now() + std::chrono::seconds(30));
        group->warmup(&exec);
        tcp_barrier(fd, o.rank);

        if (o.verify) {
            verify_all_ops(dev, *group, o.rank, fd, o.verify_rounds);
            group->close(std::chrono::steady_clock::now() + std::chrono::seconds(5));
            ::close(fd);
            return 0;
        }

        const std::size_t max_bytes = *std::max_element(o.bytes.begin(), o.bytes.end());
        const std::size_t alloc_b   = std::max<std::size_t>(max_bytes * 2U, 4096U);

        DeviceBuffer d_src, d_dst, d_vsend, d_vrecv, d_vsb, d_vrb;
        PinnedHostBuffer p_src, p_dst;
        ScopedSymmetricWindow win_src, win_dst;
        MemorySpan src_span{}, dst_span{};

        // Initialize deterministic non-zero finite payloads (0x3C = +1.0 in BF16/FP16 high bytes,
        // avoiding all-zero compression or zero-skipping fast paths on network/memory fabrics).
        std::vector<std::uint8_t> init_pattern(alloc_b);
        for (std::size_t i = 0; i < alloc_b; ++i) {
            init_pattern[i] = static_cast<std::uint8_t>(((i * 131U + o.rank * 37U) & 0x3FU) | 0x20U);
        }

        if (o.use_window) {
            p_src    = PinnedHostBuffer(alloc_b);
            p_dst    = PinnedHostBuffer(alloc_b);
            std::memcpy(p_src.data(), init_pattern.data(), alloc_b);
            std::memcpy(p_dst.data(), init_pattern.data(), alloc_b);
            win_src  = ScopedSymmetricWindow(*group, p_src.span());
            win_dst  = ScopedSymmetricWindow(*group, p_dst.span());
            src_span = p_src.span();
            dst_span = p_dst.span();
        } else {
            d_src    = DeviceBuffer(dev.device_id(), alloc_b);
            d_dst    = DeviceBuffer(dev.device_id(), alloc_b);
            d_src.copy_from_host(init_pattern.data(), alloc_b);
            d_dst.copy_from_host(init_pattern.data(), alloc_b);
            src_span = d_src.span();
            dst_span = d_dst.span();
        }

        if (o.op == "varlen") {
            d_vsend = DeviceBuffer(dev.device_id(), alloc_b);
            d_vrecv = DeviceBuffer(dev.device_id(), alloc_b);
            d_vsb   = DeviceBuffer(dev.device_id(), 2 * sizeof(std::uint64_t));
            d_vrb   = DeviceBuffer(dev.device_id(), 2 * sizeof(std::uint64_t));
            d_vsend.copy_from_host(init_pattern.data(), alloc_b);
            d_vrecv.copy_from_host(init_pattern.data(), alloc_b);
        }

        if (o.rank == 0) {
            std::cout << "# regime=" << (o.chain == 1 ? "single_step_latency" : "pipelined_chain")
                      << " chain=" << o.chain << " payload=nonzero_deterministic\n";
            std::cout << "backend,operation,bytes,chain,regime,mode,window,p50_us,p95_us,min_us,payload_GBps\n";
        }

        for (const std::size_t bytes : o.bytes) {
            auto run_one = [&](bool captured) {
                const CommExecutionHint hint{0, captured, true};
                if (o.op == "sum") {
                    group->enqueue({Collective::AllReduce, DType::BF16, bytes / 2U, Reduction::Sum, 0},
                                   dst_span.subspan(0, bytes), dst_span.subspan(0, bytes), &exec, hint);
                } else if (o.op == "gather") {
                    group->enqueue({Collective::AllGather, DType::U8, bytes, Reduction::Sum, 0},
                                   dst_span.subspan(std::size_t(o.rank) * bytes, bytes),
                                   dst_span.subspan(0, bytes * 2U), &exec, hint);
                } else if (o.op == "scatter") {
                    group->enqueue({Collective::ReduceScatter, DType::BF16, bytes / 2U, Reduction::Sum, 0},
                                   src_span.subspan(0, bytes * 2U), dst_span.subspan(0, bytes), &exec, hint);
                } else if (o.op == "broadcast") {
                    group->enqueue({Collective::Broadcast, DType::U8, bytes, Reduction::Sum, 0},
                                   dst_span.subspan(0, bytes), dst_span.subspan(0, bytes), &exec, hint);
                } else if (o.op == "peer") {
                    const PeerTransfer xfer{1U - o.rank, src_span.subspan(0, bytes),
                                            dst_span.subspan(0, bytes)};
                    group->exchange(std::span<const PeerTransfer>{&xfer, 1}, &exec, hint);
                } else if (o.op == "send") {
                    PeerTransfer xfer{};
                    xfer.peer = 1U - o.rank;
                    if (o.rank == 0) { xfer.send = src_span.subspan(0, bytes); }
                    else { xfer.receive = dst_span.subspan(0, bytes); }
                    group->exchange(std::span<const PeerTransfer>{&xfer, 1}, &exec, hint);
                } else if (o.op == "varlen") {
                    DeviceVarlenAllToAll desc{};
                    desc.send_base              = d_vsend.data();
                    desc.recv_base              = d_vrecv.data();
                    desc.send_peer_stride       = max_bytes;
                    desc.recv_peer_stride       = max_bytes;
                    desc.send_bytes_dev         = reinterpret_cast<const std::uint64_t*>(d_vsb.data());
                    desc.recv_bytes_dev         = reinterpret_cast<std::uint64_t*>(d_vrb.data());
                    desc.max_peer_send_bytes    = max_bytes;
                    desc.max_peer_receive_bytes = max_bytes;
                    group->variable_all_to_all(desc, &exec, hint);
                } else {
                    throw std::invalid_argument("unsupported op: " + o.op);
                }
            };

            if (o.op == "varlen") {
                const std::uint64_t sb[2] = {o.rank == 1 ? bytes : 0ULL, o.rank == 0 ? bytes : 0ULL};
                d_vsb.copy_from_host(sb, sizeof(sb));
                d_vrb.fill(0);
            }

            // Prime + capture if graph mode.
            run_one(false);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

            DeviceBuffer fence_buf(dev.device_id(), 8);
            fence_buf.fill(0);
            EventTimer timer(dev, exec);
            DecodeGraphDefinition gdef;
            DecodeGraphExecutable gexec;
            // Prime fence & target op on stream before capture (exact match to v1 collective.cpp).
            group->enqueue({Collective::AllReduce, DType::U64, 1, Reduction::Max, 0},
                           fence_buf.span(), fence_buf.span(), &exec,
                           CommExecutionHint{0, false, false});
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            if (o.mode == "graph") {
                gdef.capture(cuda_stream_of(exec), [&]() {
                    run_one(true);
                    group->enqueue({Collective::AllReduce, DType::U64, 1, Reduction::Max, 0},
                                   fence_buf.span(), fence_buf.span(), &exec,
                                   CommExecutionHint{0, true, false});
                    timer.start_external();
                    for (unsigned c = 0; c < o.chain; ++c) { run_one(true); }
                    timer.record_stop_external();
                });
                gexec.instantiate(gdef);
                gexec.launch(cuda_stream_of(exec));
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            }

            std::vector<double> local_us(o.samples, 0.0);
            for (unsigned s = 0; s < o.samples; ++s) {
                if (o.mode == "graph") {
                    gexec.launch(cuda_stream_of(exec));
                    CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                    local_us[s] =
                        (static_cast<double>(timer.elapsed_ms()) * 1000.0) / static_cast<double>(o.chain);
                } else {
                    group->enqueue({Collective::AllReduce, DType::U64, 1, Reduction::Max, 0},
                                   fence_buf.span(), fence_buf.span(), &exec,
                                   CommExecutionHint{0, false, false});
                    timer.start();
                    for (unsigned c = 0; c < o.chain; ++c) { run_one(false); }
                    const float ms = timer.stop_ms();
                    local_us[s] = (static_cast<double>(ms) * 1000.0) / static_cast<double>(o.chain);
                }
            }

            // Exchange sample timings and take slower rank per sample (exact v1 methodology!).
            std::vector<std::byte> my_bytes(o.samples * sizeof(double));
            std::memcpy(my_bytes.data(), local_us.data(), my_bytes.size());
            const auto peer_bytes = exchange_blob(fd, o.rank, my_bytes);
            std::vector<double> peer_us(o.samples, 0.0);
            std::memcpy(peer_us.data(), peer_bytes.data(), peer_bytes.size());

            if (o.rank == 0) {
                std::vector<double> slow_us(o.samples);
                for (unsigned s = 0; s < o.samples; ++s) {
                    slow_us[s] = std::max(local_us[s], peer_us[s]);
                }
                const double p50  = percentile(slow_us, 0.50);
                const double p95  = percentile(slow_us, 0.95);
                const double mn   = *std::min_element(slow_us.begin(), slow_us.end());
                const double gbps = static_cast<double>(bytes) / p50 / 1000.0;
                const char* regime = (o.chain == 1) ? "single_step" : "pipelined_chain";
                std::cout << group->backend_name() << ',' << o.op << ',' << bytes << ',' << o.chain
                          << ',' << regime << ',' << o.mode << ',' << (o.use_window ? 1 : 0) << ','
                          << std::fixed << std::setprecision(3) << p50 << ',' << p95 << ',' << mn
                          << ',' << gbps << '\n';
                std::cout.flush();
            }
        }

        group->close(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        ::close(fd);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_bench_comm error: " << e.what() << "\n";
        return 1;
    }
}
