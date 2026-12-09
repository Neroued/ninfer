#include "ninfer/distributed/deployment.h"

#include "ninfer/core/config.h"

#include <stdexcept>
#include <string>

namespace ninfer::distributed {
namespace {

void hash_u64(std::uint64_t& h, std::uint64_t v) noexcept {
    // 64-bit FNV-1a mix
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFULL;
        h *= 1099511628211ULL;
    }
}

DeploymentConfig parse_root(const config::ConfigNode& root) {
    DeploymentConfig cfg{};
    cfg.master_host          = root.string_or("master_host", cfg.master_host);
    cfg.bootstrap_port       = static_cast<std::uint16_t>(root.u32_or("bootstrap_port", cfg.bootstrap_port));
    cfg.control_mux_port     = static_cast<std::uint16_t>(root.u32_or("control_mux_port", cfg.control_mux_port));
    cfg.bootstrap_timeout_ms = root.u32_or("bootstrap_timeout_ms", cfg.bootstrap_timeout_ms);
    cfg.shutdown_timeout_ms  = root.u32_or("shutdown_timeout_ms", cfg.shutdown_timeout_ms);

    const std::string comm_be = root.string_or("comm_backend", "auto");
    cfg.comm_policy = (comm_be == "auto" || comm_be.empty())
                          ? comm::CommSelectionPolicy::auto_select()
                          : comm::CommSelectionPolicy::explicit_backend(comm_be);

    if (const auto pt = root.table("parallel"); pt.valid()) {
        cfg.parallel.dp_size          = pt.u32_or("dp", cfg.parallel.dp_size);
        cfg.parallel.pp_size          = pt.u32_or("pp", cfg.parallel.pp_size);
        cfg.parallel.pcp_size         = pt.u32_or("pcp", cfg.parallel.pcp_size);
        cfg.parallel.tp_size          = pt.u32_or("tp", cfg.parallel.tp_size);
        cfg.parallel.adp_size         = pt.u32_or("adp", cfg.parallel.adp_size);
        cfg.parallel.dcp_size         = pt.u32_or("dcp", cfg.parallel.dcp_size);
        cfg.parallel.sp_size          = pt.u32_or("sp", cfg.parallel.sp_size);
        cfg.parallel.ep_size          = pt.u32_or("ep", cfg.parallel.ep_size);
        cfg.parallel.etp_size         = pt.u32_or("etp", cfg.parallel.etp_size);
        cfg.parallel.vocab_tp_size    = pt.u32_or("vocab_tp", cfg.parallel.vocab_tp_size);
        cfg.parallel.ranks_per_node   = pt.u32_or("ranks_per_node", cfg.parallel.ranks_per_node);
        cfg.parallel.ranks_per_clique = pt.u32_or("ranks_per_clique", cfg.parallel.ranks_per_clique);
    }

    const auto node_tables = root.array_of_tables("nodes");
    for (std::size_t i = 0; i < node_tables.size(); ++i) {
        const auto& nt = node_tables[i];
        NodeLaunchSpec n{};
        n.node_id            = nt.u32_or("node_id", static_cast<std::uint32_t>(i));
        n.clique_id          = nt.u32_or("clique_id", n.node_id);
        n.host               = nt.string_or("host", "127.0.0.1");
        n.data_ip            = nt.string_or("data_ip", n.host);
        n.ssh_user           = nt.string_or("ssh_user", "");
        n.worker_binary      = nt.string_or("worker_binary", "");
        n.roce_hcas          = nt.string_or("roce_hcas", "");
        n.nccl_socket_ifname = nt.string_or("nccl_socket_ifname", "");
        n.is_local           = nt.bool_or("local", (i == 0));

        const auto dev_strs = nt.string_array("devices");
        for (const auto& ds : dev_strs) {
            n.device_ids.push_back(static_cast<std::uint32_t>(std::stoul(ds)));
        }
        if (n.device_ids.empty()) {
            const std::uint32_t gpus = nt.u32_or("gpus", 1U);
            for (std::uint32_t d = 0; d < gpus; ++d) { n.device_ids.push_back(d); }
        }
        cfg.nodes.push_back(std::move(n));
    }

    return cfg;
}

} // namespace

DeploymentConfig parse_deployment_toml(std::string_view toml_text) {
    return parse_root(config::ConfigNode::parse_toml(toml_text));
}

DeploymentConfig load_deployment_toml(const std::filesystem::path& path) {
    return parse_root(config::ConfigNode::load_file(path));
}

model::ExecutionTopology build_deployment_topology(const DeploymentConfig& cfg) {
    model::ParallelConfig pcfg = cfg.parallel;
    if (!cfg.nodes.empty()) {
        pcfg.rank_localities.clear();
        pcfg.rank_device_ids.clear();
        for (const auto& node : cfg.nodes) {
            for (std::uint32_t local_idx = 0; local_idx < node.device_ids.size(); ++local_idx) {
                ninfer::Locality loc{};
                loc.node_id    = node.node_id;
                loc.clique_id  = node.clique_id;
                loc.domain_id = 0U;
                pcfg.rank_localities.push_back(loc);
                pcfg.rank_device_ids.push_back(node.device_ids[local_idx]);
            }
        }
    }
    return model::build_topology(pcfg);
}

std::uint64_t compute_topology_digest(const model::ExecutionTopology& topo) noexcept {
    std::uint64_t h = 14695981039346656037ULL;
    const auto& c   = topo.config;
    hash_u64(h, topo.world_size());
    hash_u64(h, c.dp_size);
    hash_u64(h, c.pp_size);
    hash_u64(h, c.pcp_size);
    hash_u64(h, c.tp_size);
    hash_u64(h, c.adp_size);
    hash_u64(h, c.dcp_size);
    hash_u64(h, c.sp_size);
    hash_u64(h, c.ep_size);
    hash_u64(h, c.etp_size);
    hash_u64(h, c.vocab_tp_size);
    for (const auto& r : topo.ranks) {
        hash_u64(h, r.rank);
        hash_u64(h, r.device_id);
        hash_u64(h, r.locality.node_id);
        hash_u64(h, r.locality.clique_id);
        hash_u64(h, r.locality.domain_id);
        hash_u64(h, r.dp.rank);
        hash_u64(h, r.pp.rank);
        hash_u64(h, r.pcp.rank);
        hash_u64(h, r.tp.rank);
        hash_u64(h, r.ep.rank);
        hash_u64(h, r.etp.rank);
        hash_u64(h, r.vocab_tp.rank);
    }
    for (const auto& g : topo.groups) {
        hash_u64(h, g.id);
        hash_u64(h, static_cast<std::uint64_t>(g.usage));
        hash_u64(h, static_cast<std::uint64_t>(g.stream_domain));
        hash_u64(h, g.members.size());
        for (const auto m : g.members) { hash_u64(h, m); }
        hash_u64(h, static_cast<std::uint64_t>(g.fabric));
    }
    return h;
}

} // namespace ninfer::distributed
