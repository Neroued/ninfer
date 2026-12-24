#include "ninfer/comm/collective.h"
#include "ninfer/comm/moe.h"
#include "ninfer/core/buffer.h"
#include "decode_graph.h"
#include "cuda_bridge.h"
#include "ninfer/core/weight_bank.h"

#include <arpa/inet.h>
#include <cuda_runtime.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer;
using namespace ninfer::comm;

// Portable IEEE-754 float32 <-> BF16 conversion (pure C++, no CUDA device header needed).
std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t lsb = (u >> 16) & 1U;
    u += 0x7FFFU + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float x               = 0.0F;
    std::memcpy(&x, &u, sizeof(x));
    return x;
}

void fill_bf16_random(std::vector<std::uint16_t>& dst, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (auto& v : dst) { v = f32_to_bf16(dist(rng)); }
}

void send_all(int fd, const void* buf, std::size_t n) {
    const auto* p = static_cast<const std::byte*>(buf);
    while (n > 0) {
        const ssize_t w = ::send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) { throw std::runtime_error("TCP send failed"); }
        p += w;
        n -= static_cast<std::size_t>(w);
    }
}

void recv_all(int fd, void* buf, std::size_t n) {
    auto* p = static_cast<std::byte*>(buf);
    while (n > 0) {
        const ssize_t r = ::recv(fd, p, n, 0);
        if (r <= 0) { throw std::runtime_error("TCP recv failed"); }
        p += r;
        n -= static_cast<std::size_t>(r);
    }
}

int connect_peer_tcp(std::uint32_t rank, const std::string& host, std::uint16_t port) {
    if (rank == 0) {
        const int srv = ::socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { throw std::runtime_error("socket failed"); }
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
            throw std::runtime_error("bind/listen failed");
        }
        const int cli = ::accept(srv, nullptr, nullptr);
        ::close(srv);
        if (cli < 0) { throw std::runtime_error("accept failed"); }
        int one = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
        return cli;
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (true) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { throw std::runtime_error("socket failed"); }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port   = htons(port);
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            ::close(fd);
            throw std::runtime_error("invalid master host");
        }
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
            int one = 1;
            ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            return fd;
        }
        ::close(fd);
        if (std::chrono::steady_clock::now() >= deadline) {
            throw std::runtime_error("TCP bootstrap timeout");
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
}

std::vector<std::byte> exchange_blob(int fd, std::uint32_t rank, const std::vector<std::byte>& local) {
    const auto local_sz  = static_cast<std::uint64_t>(local.size());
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

struct ShardedBankStorage {
    DeviceBuffer gu;
    DeviceBuffer dn;
    DeviceBuffer expert_indices;
    ExpertBankDeviceView view{};
};

ShardedBankStorage build_ep_sharded_bank(const std::vector<std::uint16_t>& full_gu,
                                         const std::vector<std::uint16_t>& full_dn,
                                         std::uint32_t E, std::uint32_t H, std::uint32_t I,
                                         const std::vector<std::uint32_t>& local_logical_ids) {
    const std::size_t gu_e_elems = static_cast<std::size_t>(2U * I) * H;
    const std::size_t dn_e_elems = static_cast<std::size_t>(H) * I;
    const std::uint32_t P        = static_cast<std::uint32_t>(local_logical_ids.size());

    std::vector<std::uint16_t> loc_gu(P * gu_e_elems);
    std::vector<std::uint16_t> loc_dn(P * dn_e_elems);
    std::vector<std::uint32_t> idx(E, UINT32_MAX);

    for (std::uint32_t p = 0; p < P; ++p) {
        const std::uint32_t e = local_logical_ids[p];
        idx[e]                = p;
        std::memcpy(loc_gu.data() + p * gu_e_elems, full_gu.data() + e * gu_e_elems,
                    gu_e_elems * sizeof(std::uint16_t));
        std::memcpy(loc_dn.data() + p * dn_e_elems, full_dn.data() + e * dn_e_elems,
                    dn_e_elems * sizeof(std::uint16_t));
    }

    ShardedBankStorage out{};
    out.gu = DeviceBuffer(0, loc_gu.size() * sizeof(std::uint16_t));
    out.dn = DeviceBuffer(0, loc_dn.size() * sizeof(std::uint16_t));
    out.expert_indices = DeviceBuffer(0, E * sizeof(std::uint32_t));
    out.gu.copy_from_host(loc_gu.data(), out.gu.size());
    out.dn.copy_from_host(loc_dn.data(), out.dn.size());
    out.expert_indices.copy_from_host(idx.data(), out.expert_indices.size());

    out.view.count                  = E;
    out.view.memory_kind            = MemoryKind::Device;
    out.view.device_id              = 0;
    out.view.gate_up.codes          = out.gu.data();
    out.view.gate_up.code_stride    = gu_e_elems * sizeof(std::uint16_t);
    out.view.gate_up.format         = QType::BF16;
    out.view.gate_up.layout         = QuantLayout::Contiguous;
    out.view.gate_up.expert_indices = reinterpret_cast<const std::uint32_t*>(out.expert_indices.data());
    out.view.gate_up.physical_count = P;

    out.view.down.codes          = out.dn.data();
    out.view.down.code_stride    = dn_e_elems * sizeof(std::uint16_t);
    out.view.down.format         = QType::BF16;
    out.view.down.layout         = QuantLayout::Contiguous;
    out.view.down.expert_indices = reinterpret_cast<const std::uint32_t*>(out.expert_indices.data());
    out.view.down.physical_count = P;
    return out;
}

// 2D ETP inner sharding along intermediate I -> I/2 (gate rows [half*r..], up rows [I+half*r..], down cols [half*r..]).
ShardedBankStorage build_etp_sharded_bank(const std::vector<std::uint16_t>& full_gu,
                                          const std::vector<std::uint16_t>& full_dn,
                                          std::uint32_t E, std::uint32_t H, std::uint32_t I,
                                          std::uint32_t etp_rank, std::uint32_t etp_size) {
    const std::uint32_t I_loc = I / etp_size;
    const std::uint32_t i_off = etp_rank * I_loc;
    std::vector<std::uint16_t> loc_gu(E * (2U * I_loc) * H);
    std::vector<std::uint16_t> loc_dn(E * H * I_loc);

    for (std::uint32_t e = 0; e < E; ++e) {
        const std::uint16_t* fgu = full_gu.data() + static_cast<std::size_t>(e) * (2U * I) * H;
        std::uint16_t* lgu       = loc_gu.data() + static_cast<std::size_t>(e) * (2U * I_loc) * H;
        // Gate slice [i_off .. i_off + I_loc)
        std::memcpy(lgu, fgu + static_cast<std::size_t>(i_off) * H,
                    static_cast<std::size_t>(I_loc) * H * sizeof(std::uint16_t));
        // Up slice [I + i_off .. I + i_off + I_loc)
        std::memcpy(lgu + static_cast<std::size_t>(I_loc) * H,
                    fgu + static_cast<std::size_t>(I + i_off) * H,
                    static_cast<std::size_t>(I_loc) * H * sizeof(std::uint16_t));

        const std::uint16_t* fdn = full_dn.data() + static_cast<std::size_t>(e) * H * I;
        std::uint16_t* ldn       = loc_dn.data() + static_cast<std::size_t>(e) * H * I_loc;
        for (std::uint32_t h = 0; h < H; ++h) {
            std::memcpy(ldn + static_cast<std::size_t>(h) * I_loc,
                        fdn + static_cast<std::size_t>(h) * I + i_off,
                        static_cast<std::size_t>(I_loc) * sizeof(std::uint16_t));
        }
    }

    ShardedBankStorage out{};
    out.gu = DeviceBuffer(0, loc_gu.size() * sizeof(std::uint16_t));
    out.dn = DeviceBuffer(0, loc_dn.size() * sizeof(std::uint16_t));
    out.gu.copy_from_host(loc_gu.data(), out.gu.size());
    out.dn.copy_from_host(loc_dn.data(), out.dn.size());

    out.view.count               = E;
    out.view.memory_kind         = MemoryKind::Device;
    out.view.device_id           = 0;
    out.view.gate_up.codes       = out.gu.data();
    out.view.gate_up.code_stride = static_cast<std::size_t>(2U * I_loc) * H * sizeof(std::uint16_t);
    out.view.gate_up.format      = QType::BF16;
    out.view.gate_up.layout      = QuantLayout::Contiguous;
    out.view.down.codes          = out.dn.data();
    out.view.down.code_stride    = static_cast<std::size_t>(H) * I_loc * sizeof(std::uint16_t);
    out.view.down.format         = QType::BF16;
    out.view.down.layout         = QuantLayout::Contiguous;
    return out;
}

void check_bf16_close(const std::vector<std::uint16_t>& ref, const std::vector<std::uint16_t>& got,
                      float max_abs_tol, float min_cos, const std::string& label,
                      std::uint32_t rank) {
    if (ref.size() != got.size()) {
        throw std::runtime_error(label + ": size mismatch");
    }
    float max_abs = 0.0F;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const float a = bf16_to_f32(ref[i]);
        const float b = bf16_to_f32(got[i]);
        max_abs       = std::max(max_abs, std::fabs(a - b));
        dot += double(a) * double(b);
        na += double(a) * double(a);
        nb += double(b) * double(b);
    }
    const double cos = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    if (max_abs > max_abs_tol || cos < min_cos) {
        throw std::runtime_error("FAIL rank=" + std::to_string(rank) + " [" + label +
                                 "] max_abs=" + std::to_string(max_abs) +
                                 " (tol=" + std::to_string(max_abs_tol) +
                                 ") cos=" + std::to_string(cos));
    }
    if (rank == 0) {
        std::cout << "  PASS " << label << " max_abs=" << max_abs << " cos=" << cos << "\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::uint32_t rank   = 0;
        std::string master   = "192.168.100.50";
        std::uint16_t port   = 29650;
        std::string backend  = "roce_verbs";
        std::string fabric   = "auto"; // auto | intra | inter
        unsigned graph_iters = 50;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            auto next     = [&]() -> std::string {
                if (i + 1 >= argc) { throw std::invalid_argument("missing arg for " + a); }
                return argv[++i];
            };
            if (a == "--rank") { rank = static_cast<std::uint32_t>(std::stoul(next())); }
            else if (a == "--master") { master = next(); }
            else if (a == "--port") { port = static_cast<std::uint16_t>(std::stoul(next())); }
            else if (a == "--backend") { backend = next(); }
            else if (a == "--fabric") { fabric = next(); }
            else if (a == "--graph-rounds") { graph_iters = static_cast<unsigned>(std::stoul(next())); }
            else { throw std::invalid_argument("unknown flag: " + a); }
        }

        DeviceContext ctx(0);
        const ExecutionView exec = ctx.compute_view();

        const int fd = connect_peer_tcp(rank, master, port);

        // Bootstrap CollectiveGroup
        CommGroupCreateParams gp{};
        gp.description.id            = 0;
        gp.description.members       = {0, 1};
        gp.description.stream_domain = StreamDomain::Compute;
        gp.description.usage         = model::GroupUsage::General;
        if (fabric == "intra") {
            gp.description.fabric = model::GroupFabricProfile::IntraNodeHighSpeed;
        } else if (fabric == "inter") {
            gp.description.fabric = model::GroupFabricProfile::InterCliqueRdma;
        } else {
            gp.description.fabric = (backend == "roce_verbs")
                                        ? model::GroupFabricProfile::InterCliqueRdma
                                        : model::GroupFabricProfile::IntraNodeHighSpeed;
        }
        gp.local_group_rank          = rank;
        gp.device_id                 = ctx.device_id();
        gp.policy                    = (backend == "auto")
                                           ? CommSelectionPolicy::auto_select()
                                           : CommSelectionPolicy::explicit_backend(backend);

        auto comm_plugin = CommBackendRegistry::instance().select(gp);
        auto group       = comm_plugin->create_group(gp);
        const auto local_ep  = group->local_endpoint();
        const auto remote_ep = exchange_blob(fd, rank, local_ep);
        std::vector<std::vector<std::byte>> eps(2);
        eps[rank]      = local_ep;
        eps[1U - rank] = remote_ep;
        group->connect(eps, std::chrono::steady_clock::now() + std::chrono::seconds(30));
        group->warmup(&exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        // Shared deterministic MoE test problem (identical weights on both ranks).
        constexpr std::uint32_t E   = 16;
        constexpr std::uint32_t K   = 4;
        constexpr std::uint32_t H   = 512;
        constexpr std::uint32_t I   = 256;
        constexpr std::uint32_t I_s = 128;
        constexpr std::uint32_t T   = 8;

        std::mt19937 rng(2026);
        std::vector<std::uint16_t> h_x_r0(H * T), h_x_r1(H * T);
        std::vector<std::uint16_t> h_res_r0(H * T), h_res_r1(H * T);
        std::vector<std::uint16_t> h_router((E + 1U) * H);
        std::vector<std::uint16_t> h_gu(E * (2U * I) * H);
        std::vector<std::uint16_t> h_dn(E * H * I);
        std::vector<std::uint16_t> h_sh_gu((2U * I_s) * H);
        std::vector<std::uint16_t> h_sh_dn(H * I_s);

        fill_bf16_random(h_x_r0, rng, 0.5F);
        fill_bf16_random(h_x_r1, rng, 0.5F);
        fill_bf16_random(h_res_r0, rng, 0.25F);
        fill_bf16_random(h_res_r1, rng, 0.25F);
        fill_bf16_random(h_router, rng, 0.4F);
        fill_bf16_random(h_gu, rng, 0.12F);
        fill_bf16_random(h_dn, rng, 0.12F);
        fill_bf16_random(h_sh_gu, rng, 0.12F);
        fill_bf16_random(h_sh_dn, rng, 0.12F);

        const auto& my_h_x   = (rank == 0) ? h_x_r0 : h_x_r1;
        const auto& my_h_res = (rank == 0) ? h_res_r0 : h_res_r1;

        DeviceBuffer d_x(0, H * T * sizeof(std::uint16_t));
        DeviceBuffer d_res(0, H * T * sizeof(std::uint16_t));
        DeviceBuffer d_x_rep(0, H * T * sizeof(std::uint16_t));
        DeviceBuffer d_res_rep(0, H * T * sizeof(std::uint16_t));
        d_x.copy_from_host(my_h_x.data(), d_x.size());
        d_res.copy_from_host(my_h_res.data(), d_res.size());
        d_x_rep.copy_from_host(h_x_r0.data(), d_x_rep.size());
        d_res_rep.copy_from_host(h_res_r0.data(), d_res_rep.size());

        DeviceBuffer d_rt(0, h_router.size() * sizeof(std::uint16_t));
        DeviceBuffer d_sh_gu(0, h_sh_gu.size() * sizeof(std::uint16_t));
        DeviceBuffer d_sh_dn(0, h_sh_dn.size() * sizeof(std::uint16_t));
        d_rt.copy_from_host(h_router.data(), d_rt.size());
        d_sh_gu.copy_from_host(h_sh_gu.data(), d_sh_gu.size());
        d_sh_dn.copy_from_host(h_sh_dn.data(), d_sh_dn.size());
        Weight w_rt    = make_bf16_weight(d_rt, E + 1U, H);
        Weight w_sh_gu = make_bf16_weight(d_sh_gu, 2U * I_s, H);
        Weight w_sh_dn = make_bf16_weight(d_sh_dn, H, I_s);

        // Full bank for exact local single-GPU reference
        std::vector<std::uint32_t> all_ids(E);
        for (std::uint32_t e = 0; e < E; ++e) { all_ids[e] = e; }
        auto full_bank = build_ep_sharded_bank(h_gu, h_dn, E, H, I, all_ids);

        // Default EP=2 sharded bank (rank 0: [0..7], rank 1: [8..15])
        std::vector<std::uint32_t> ep_ids;
        for (std::uint32_t e = rank * 8U; e < (rank + 1U) * 8U; ++e) { ep_ids.push_back(e); }
        auto ep_bank = build_ep_sharded_bank(h_gu, h_dn, E, H, I, ep_ids);

        // EPLB replicated bank: experts 0, 1, 8, 9 replicated on BOTH ranks!
        std::vector<std::uint32_t> eplb_ids = ep_ids;
        if (rank == 0) { eplb_ids.push_back(8); eplb_ids.push_back(9); }
        else           { eplb_ids.push_back(0); eplb_ids.push_back(1); }
        auto eplb_bank = build_ep_sharded_bank(h_gu, h_dn, E, H, I, eplb_ids);
        std::vector<eplb::EplbA2aHeader> headers(E);
        std::vector<std::uint16_t> owners;
        std::vector<std::uint32_t> meta(E);
        for (std::uint32_t e = 0; e < E; ++e) {
            const auto primary = e / 8U;
            const bool replicated = e % 8U < 2;
            auto& hdr = headers[e];
            hdr.owner_offset = static_cast<std::uint32_t>(owners.size());
            hdr.max_r = replicated ? 2 : 1;
            owners.push_back(primary);
            if (replicated) { owners.push_back(1U - primary); }
            const auto idx = primary == rank ? 0 : (replicated ? 1 : eplb::kReplicaAbsent);
            meta[e] = eplb::pack_replica_meta(idx, hdr.max_r, 0);
        }
        DeviceBuffer d_meta(0, meta.size() * sizeof(meta[0]));
        DeviceBuffer d_headers(0, headers.size() * sizeof(headers[0]));
        DeviceBuffer d_owners(0, owners.size() * sizeof(owners[0]));
        DeviceBuffer d_tokens(0, sizeof(std::uint32_t));
        const std::uint32_t global_tokens = 2U * T;
        d_meta.copy_from_host(meta.data(), d_meta.size());
        d_headers.copy_from_host(headers.data(), d_headers.size());
        d_owners.copy_from_host(owners.data(), d_owners.size());
        d_tokens.copy_from_host(&global_tokens, d_tokens.size());
        const eplb::MoeLayerEplbView layer{
            reinterpret_cast<const std::uint32_t*>(d_meta.data()),
            reinterpret_cast<const eplb::EplbA2aHeader*>(d_headers.data()),
            reinterpret_cast<const std::uint16_t*>(d_owners.data()),
            reinterpret_cast<const std::uint32_t*>(d_tokens.data()),
            E, static_cast<std::uint32_t>(owners.size()), 1, 0};

        // Base topology spec
        MoeTopologySpec base_spec{};
        base_spec.num_global_experts      = E;
        base_spec.top_k                   = K;
        base_spec.hidden_size             = H;
        base_spec.intermediate_size       = I;
        base_spec.max_tokens_per_step     = T;
        base_spec.min_tokens_per_step     = 1;
        base_spec.routing.kind            = ops::MoeRoutingKind::TopKSoftmax;
        base_spec.routing.experts         = static_cast<int>(E);
        base_spec.routing.hidden          = static_cast<int>(H);
        base_spec.routing.top_k           = static_cast<int>(K);
        base_spec.routing.renormalize     = true;
        base_spec.routing.has_shared_gate = true;
        base_spec.shared.kind             = ops::SharedExpertKind::Scaled;
        base_spec.shared.ffn.hidden       = static_cast<int>(H);
        base_spec.shared.ffn.intermediate = static_cast<int>(I_s);
        base_spec.epilogue                = ops::MoeEpilogue::AddResidual;
        base_spec.device_context          = &ctx;

        // Compute exact single-GPU reference for my_h_x and for h_x_r0 (replicated)
        auto res_plugin = MoeBackendRegistry::instance().find("local_resident");
        auto ref_be     = res_plugin->create(base_spec);
        ref_be->prepare(base_spec);
        DeviceBuffer ref_ws(0, ref_be->workspace_bytes(base_spec));
        DeviceBuffer d_out_ref(0, H * T * sizeof(std::uint16_t));
        DeviceBuffer d_out_ref_rep(0, H * T * sizeof(std::uint16_t));
        DeviceBuffer d_out_got(0, H * T * sizeof(std::uint16_t));

        Tensor t_x(d_x.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_res(d_res.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_x_rep(d_x_rep.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_res_rep(d_res_rep.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_out_ref(d_out_ref.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_out_ref_rep(d_out_ref_rep.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});
        Tensor t_out_got(d_out_got.span(), DType::BF16, {static_cast<int>(H), static_cast<int>(T)});

        MoeDispatchInput ref_in{};
        ref_in.hidden                    = t_x;
        ref_in.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
        ref_in.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
        ref_in.epilogue                  = ops::MoeEpilogue::AddResidual;
        ref_in.exec_options.aux_residual = &t_res;
        ref_be->dispatch_and_compute(ref_in, full_bank.view, t_out_ref, ref_ws.span(), exec);

        ref_in.hidden                    = t_x_rep;
        ref_in.exec_options.aux_residual = &t_res_rep;
        ref_be->dispatch_and_compute(ref_in, full_bank.view, t_out_ref_rep, ref_ws.span(), exec);
        CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));

        std::vector<std::uint16_t> h_ref(H * T), h_ref_rep(H * T), h_got(H * T);
        d_out_ref.copy_to_host(h_ref.data(), d_out_ref.size());
        d_out_ref_rep.copy_to_host(h_ref_rep.data(), d_out_ref_rep.size());

        // Also compute T=1 replicated reference
        Tensor t_x1 = t_x_rep.slice(1, 0, 1);
        Tensor t_res1 = t_res_rep.slice(1, 0, 1);
        std::vector<std::uint16_t> h_ref1(h_ref_rep.begin(), h_ref_rep.begin() + H);

        if (rank == 0) {
            std::cout << "=== Distributed MoE Suite backend=" << group->backend_name() << " ===\n";
        }

        // ---- Test 1: ep_varlen_a2a BF16 partitioned (DP2xEP2) + Shared overlap + Graph ----
        const auto varlen_pl = MoeBackendRegistry::instance().find("ep_varlen_a2a");
        bool varlen_supported = false;
        {
            MoeTopologySpec ep_spec = base_spec;
            ep_spec.ep_rank         = rank;
            ep_spec.ep_size         = 2;
            ep_spec.ep_group        = group.get();
            ep_spec.ep_wire_format  = ops::EpWireFormat::Bf16;

            auto auto_pl = MoeBackendRegistry::instance().select(ep_spec);
            if (!auto_pl || (auto_pl->name() != "ep_varlen_a2a" && auto_pl->name() != "ep_dense_agrs")) {
                throw std::runtime_error("Auto select did not pick an EP MoE backend");
            }
            varlen_supported = (varlen_pl != nullptr && varlen_pl->priority(ep_spec) >= 0);
            if (rank == 0 && !varlen_supported) {
                std::cout << "  SKIP ep_varlen_a2a tests (transport " << group->backend_name()
                          << " does not expose device variable_all_to_all)\n";
            }
            if (varlen_supported) {
            auto be = varlen_pl->create(ep_spec);
            be->prepare(ep_spec);
            DeviceBuffer ws(0, be->workspace_bytes(ep_spec));

            MoeDispatchInput din{};
            din.hidden                    = t_x;
            din.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
            din.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
            din.epilogue                  = ops::MoeEpilogue::AddResidual;
            din.exec_options.aux_residual = &t_res;

            d_out_got.fill(0);
            be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref, h_got, 2.5e-2F, 0.9999F, "ep_varlen_a2a_bf16_eager", rank);

            // Graph capture & replay (100% device-driven varlen A2A!)
            if (varlen_supported) {
                din.graph_capture_mode = true;
                DecodeGraphDefinition gdef;
                DecodeGraphExecutable gexec;
                gdef.capture(cuda_stream_of(exec), [&]() {
                    be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
                });
                gexec.instantiate(gdef);
                for (unsigned r = 0; r < graph_iters; ++r) {
                    gexec.launch(cuda_stream_of(exec));
                }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                check_bf16_close(h_ref, h_got, 2.5e-2F, 0.9999F,
                                 "ep_varlen_a2a_bf16_graph_x" + std::to_string(graph_iters), rank);
            }

            // ---- Test 3: ZeroSource (rank 0 sends T=8, rank 1 owns 0 tokens!) ----
            {
                MoeDispatchInput z_in = din;
                z_in.graph_capture_mode = false;
                if (rank == 1) {
                    z_in.hidden      = Tensor{};
                    z_in.owned_count = 0U;
                }
                d_out_got.fill(0);
                be->dispatch_and_compute(z_in, ep_bank.view, t_out_got, ws.span(), exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                if (rank == 0) {
                    d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                    check_bf16_close(h_ref, h_got, 2.5e-2F, 0.9999F, "ep_varlen_a2a_zerosource",
                                     rank);
                }
            }

            // ---- Test 4: Replicated input (TP2+EP2) T=8 and T=1 (rank 1 ZeroSource!) ----
            {
                MoeDispatchInput rep_in{};
                rep_in.hidden                    = t_x_rep;
                rep_in.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
                rep_in.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
                rep_in.epilogue                  = ops::MoeEpilogue::AddResidual;
                rep_in.exec_options.aux_residual = &t_res_rep;
                rep_in.ep_input_replicated       = true;

                d_out_got.fill(0);
                be->dispatch_and_compute(rep_in, ep_bank.view, t_out_got, ws.span(), exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                check_bf16_close(h_ref_rep, h_got, 3.0e-2F, 0.9998F,
                                 "ep_varlen_a2a_replicated_T8", rank);

                // T=1 replicated (rank 0 owns 1, rank 1 owns 0!)
                Tensor t_out1 = t_out_got.slice(1, 0, 1);
                rep_in.hidden                    = t_x1;
                rep_in.exec_options.aux_residual = &t_res1;
                d_out_got.fill(0);
                be->dispatch_and_compute(rep_in, ep_bank.view, t_out1, ws.span(), exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                std::vector<std::uint16_t> h_got1(H);
                d_out_got.copy_to_host(h_got1.data(), H * sizeof(std::uint16_t));
                check_bf16_close(h_ref1, h_got1, 3.0e-2F, 0.9998F,
                                 "ep_varlen_a2a_replicated_T1_zerosource", rank);
            }

            // ---- Test 5: EPLB multi-replica hot experts ----
            {
                MoeDispatchInput eplb_in{};
                eplb_in.eplb_view                 = &layer;
                eplb_in.hidden                    = t_x;
                eplb_in.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
                eplb_in.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
                eplb_in.epilogue                  = ops::MoeEpilogue::AddResidual;
                eplb_in.exec_options.aux_residual = &t_res;

                d_out_got.fill(0);
                be->dispatch_and_compute(eplb_in, eplb_bank.view, t_out_got, ws.span(), exec);
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                check_bf16_close(h_ref, h_got, 2.5e-2F, 0.9999F, "ep_varlen_a2a_eplb_replicated",
                                 rank);
            }
            } // if (varlen_supported)
        }

        // ---- Test 2: ep_varlen_a2a FP8-g128 wire compression + Graph ----
        if (varlen_supported) {
            MoeTopologySpec fp8_spec = base_spec;
            fp8_spec.ep_rank         = rank;
            fp8_spec.ep_size         = 2;
            fp8_spec.ep_group        = group.get();
            fp8_spec.ep_wire_format  = ops::EpWireFormat::Fp8E4m3;

            auto be = MoeBackendRegistry::instance().find("ep_varlen_a2a")->create(fp8_spec);
            be->prepare(fp8_spec);
            DeviceBuffer ws(0, be->workspace_bytes(fp8_spec));

            MoeDispatchInput din{};
            din.hidden                    = t_x;
            din.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
            din.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
            din.epilogue                  = ops::MoeEpilogue::AddResidual;
            din.exec_options.aux_residual = &t_res;

            d_out_got.fill(0);
            be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref, h_got, 8.0e-2F, 0.9990F, "ep_varlen_a2a_fp8g128_eager", rank);

            if (varlen_supported) {
                din.graph_capture_mode = true;
                DecodeGraphDefinition gdef;
                DecodeGraphExecutable gexec;
                gdef.capture(cuda_stream_of(exec), [&]() {
                    be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
                });
                gexec.instantiate(gdef);
                for (unsigned r = 0; r < graph_iters; ++r) { gexec.launch(cuda_stream_of(exec)); }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                check_bf16_close(h_ref, h_got, 8.0e-2F, 0.9990F,
                                 "ep_varlen_a2a_fp8g128_graph", rank);
            }
        }

        // ---- Test 6: ep_dense_agrs (partitioned AG+RS, replicated 1-AR, EPLB ReplicaGated, Graph) ----
        {
            MoeTopologySpec ag_spec = base_spec;
            ag_spec.ep_rank         = rank;
            ag_spec.ep_size         = 2;
            ag_spec.ep_group        = group.get();

            auto be = MoeBackendRegistry::instance().find("ep_dense_agrs")->create(ag_spec);
            be->prepare(ag_spec);
            DeviceBuffer ws(0, be->workspace_bytes(ag_spec));

            // 6a: Partitioned MoeTokenPacket AG+RS + Graph (works on BOTH roce_verbs AND nccl!)
            MoeDispatchInput din{};
            din.hidden                    = t_x;
            din.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
            din.shared_weights            = ops::SharedExpertWeights{w_sh_gu, w_sh_dn};
            din.epilogue                  = ops::MoeEpilogue::AddResidual;
            din.exec_options.aux_residual = &t_res;

            d_out_got.fill(0);
            be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref, h_got, 3.0e-2F, 0.9998F, "ep_dense_agrs_partitioned_eager",
                             rank);

            {
                din.graph_capture_mode = true;
                DecodeGraphDefinition gdef;
                DecodeGraphExecutable gexec;
                gdef.capture(cuda_stream_of(exec), [&]() {
                    be->dispatch_and_compute(din, ep_bank.view, t_out_got, ws.span(), exec);
                });
                gexec.instantiate(gdef);
                for (unsigned r = 0; r < graph_iters; ++r) { gexec.launch(cuda_stream_of(exec)); }
                CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
                d_out_got.copy_to_host(h_got.data(), d_out_got.size());
                check_bf16_close(h_ref, h_got, 3.0e-2F, 0.9998F, "ep_dense_agrs_partitioned_graph",
                                 rank);
            }

            // 6b: Replicated single-AR fast path
            MoeDispatchInput rep_in = din;
            rep_in.hidden                    = t_x_rep;
            rep_in.exec_options.aux_residual = &t_res_rep;
            rep_in.ep_input_replicated       = true;
            rep_in.graph_capture_mode        = false;
            d_out_got.fill(0);
            be->dispatch_and_compute(rep_in, ep_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref_rep, h_got, 3.0e-2F, 0.9998F, "ep_dense_agrs_replicated_1AR",
                             rank);

            // 6c: EPLB ReplicaGated
            din.eplb_view = &layer;
            din.graph_capture_mode = false;
            d_out_got.fill(0);
            be->dispatch_and_compute(din, eplb_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref, h_got, 3.0e-2F, 0.9998F, "ep_dense_agrs_eplb_replica_gated",
                             rank);
        }

        // ---- Test 7: local_resident ETP=2 (2D inner intermediate sharding + AllReduce + Graph) ----
        {
            const std::uint32_t I_loc   = I / 2U;
            const std::uint32_t I_s_loc = I_s / 2U;
            auto etp_bank = build_etp_sharded_bank(h_gu, h_dn, E, H, I, rank, 2U);

            // Shard shared_expert along I_s/2 identically
            std::vector<std::uint16_t> loc_sh_gu((2U * I_s_loc) * H);
            std::vector<std::uint16_t> loc_sh_dn(H * I_s_loc);
            const std::uint32_t s_off = rank * I_s_loc;
            std::memcpy(loc_sh_gu.data(), h_sh_gu.data() + static_cast<std::size_t>(s_off) * H,
                        static_cast<std::size_t>(I_s_loc) * H * sizeof(std::uint16_t));
            std::memcpy(loc_sh_gu.data() + static_cast<std::size_t>(I_s_loc) * H,
                        h_sh_gu.data() + static_cast<std::size_t>(I_s + s_off) * H,
                        static_cast<std::size_t>(I_s_loc) * H * sizeof(std::uint16_t));
            for (std::uint32_t h = 0; h < H; ++h) {
                std::memcpy(loc_sh_dn.data() + static_cast<std::size_t>(h) * I_s_loc,
                            h_sh_dn.data() + static_cast<std::size_t>(h) * I_s + s_off,
                            static_cast<std::size_t>(I_s_loc) * sizeof(std::uint16_t));
            }
            DeviceBuffer d_lsh_gu(0, loc_sh_gu.size() * sizeof(std::uint16_t));
            DeviceBuffer d_lsh_dn(0, loc_sh_dn.size() * sizeof(std::uint16_t));
            d_lsh_gu.copy_from_host(loc_sh_gu.data(), d_lsh_gu.size());
            d_lsh_dn.copy_from_host(loc_sh_dn.data(), d_lsh_dn.size());
            Weight w_lsh_gu = make_bf16_weight(d_lsh_gu, 2U * I_s_loc, H);
            Weight w_lsh_dn = make_bf16_weight(d_lsh_dn, H, I_s_loc);

            MoeTopologySpec etp_spec            = base_spec;
            etp_spec.intermediate_size          = I_loc;
            etp_spec.shared.ffn.intermediate    = static_cast<int>(I_s_loc);
            etp_spec.ep_size                    = 1;
            etp_spec.etp_rank                   = rank;
            etp_spec.etp_size                   = 2;
            etp_spec.etp_group                  = group.get();

            auto be = MoeBackendRegistry::instance().select(etp_spec)->create(etp_spec);
            be->prepare(etp_spec);
            DeviceBuffer ws(0, be->workspace_bytes(etp_spec));

            MoeDispatchInput din{};
            din.hidden                    = t_x_rep;
            din.routing_weights           = ops::MoeRoutingInputs{w_rt, {}};
            din.shared_weights            = ops::SharedExpertWeights{w_lsh_gu, w_lsh_dn};
            din.epilogue                  = ops::MoeEpilogue::AddResidual;
            din.exec_options.aux_residual = &t_res_rep;

            d_out_got.fill(0);
            be->dispatch_and_compute(din, etp_bank.view, t_out_got, ws.span(), exec);
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref_rep, h_got, 3.0e-2F, 0.9998F, "local_resident_etp2_eager", rank);

            DecodeGraphDefinition gdef;
            DecodeGraphExecutable gexec;
            gdef.capture(cuda_stream_of(exec), [&]() {
                be->dispatch_and_compute(din, etp_bank.view, t_out_got, ws.span(), exec);
            });
            gexec.instantiate(gdef);
            for (unsigned r = 0; r < graph_iters; ++r) { gexec.launch(cuda_stream_of(exec)); }
            CUDA_CHECK(cudaStreamSynchronize(cuda_stream_of(exec)));
            d_out_got.copy_to_host(h_got.data(), d_out_got.size());
            check_bf16_close(h_ref_rep, h_got, 3.0e-2F, 0.9998F, "local_resident_etp2_graph", rank);
        }

        if (rank == 0) {
            std::cout << "MOE_DIST_ALL_PASS backend=" << group->backend_name()
                      << " graph_rounds=" << graph_iters << "\n";
        }
        group->close(std::chrono::steady_clock::now() + std::chrono::seconds(5));
        ::close(fd);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ninfer_test_moe_dist error: " << e.what() << "\n";
        return 1;
    }
}
