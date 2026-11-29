#include "ninfer/deployment.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>

namespace ninfer {
namespace {

[[noreturn]] void fail(const char* message) {
    throw std::invalid_argument(std::string("distributed: ") + message);
}

std::uint64_t checked_mul(std::uint64_t a, std::uint64_t b) {
    if (b && a > std::numeric_limits<std::uint64_t>::max() / b)
        fail("parallel world size overflow");
    return a * b;
}

} // namespace

void validate_parallel_geometry(const ParallelOptions& p, std::size_t world_size) {
    if (!p.tp || !p.ep || !p.dp || !p.pp || !p.adp) fail("parallel sizes must be positive");
    const auto dp_tp   = checked_mul(p.dp, p.tp);
    const auto product = checked_mul(dp_tp, p.pp);
    if (product != world_size)
        fail("world_size must equal dp * pp * tp");
    if (p.tp % p.adp != 0)
        fail("parallel.adp must divide parallel.tp");
    if (p.ep > dp_tp || dp_tp % p.ep != 0)
        fail("parallel.ep must divide dp * tp (EP cannot cross PP stages)");
    if (p.ep <= p.tp) {
        if (p.tp % p.ep != 0)
            fail("intra-replica parallel.ep must divide parallel.tp");
    } else {
        if (p.ep % p.tp != 0 || p.dp % (p.ep / p.tp) != 0)
            fail("cross-replica parallel.ep must be a multiple of parallel.tp and divide dp * tp");
    }
    const auto domain_stage_width = std::max(p.tp, p.ep);
    const auto vtp                = resolved_vocab_tp(p);
    if (!vtp || domain_stage_width % vtp != 0)
        fail("parallel.vocab_tp must divide max(tp, ep)");
    if (vtp <= p.tp ? (p.tp % vtp != 0) : (vtp % p.tp != 0))
        fail("parallel.vocab_tp must align with parallel.tp boundaries");
    if (p.mtp_expert_policy > MtpExpertPolicy::CoupledDomain)
        fail("invalid parallel.mtp_expert_policy");
    if (!p.stage_layers.empty()) {
        if (p.stage_layers.size() != p.pp)
            fail("parallel.stage_layers length must equal parallel.pp");
        for (auto count : p.stage_layers)
            if (!count) fail("parallel.stage_layers entries must be positive");
    }
}

void validate_deployment(const DeploymentOptions& options) {
    if (options.nodes.empty() || options.ranks.empty()) fail("nodes and ranks must not be empty");
    if (options.control_host.empty()) fail("control_host must not be empty");
    if (!options.connect_timeout_ms || !options.shutdown_timeout_ms)
        fail("connection and shutdown timeouts must be positive");
    if (options.communication_policy > CommunicationPolicy::Auto)
        fail("invalid communication policy");
    validate_parallel_geometry(options.parallel, options.ranks.size());

    std::set<std::uint32_t> nodes;
    for (const auto& node : options.nodes) {
        if (!nodes.insert(node.id).second) fail("duplicate node ID");
        if (!node.worker.is_absolute() || !node.artifact.is_absolute())
            fail("node worker and artifact paths must be absolute");
        if (node.id == options.coordinator_node) {
            if (!node.ssh.empty()) fail("coordinator node must use local launch");
        } else if (node.ssh.empty() || node.ssh.front() == '-') {
            fail("remote node requires an SSH destination");
        }
        for (const auto& [key, value] : node.environment) {
            if (key.empty() || key.find('=') != std::string::npos ||
                key.find('\0') != std::string::npos || value.find('\0') != std::string::npos)
                fail("invalid worker environment assignment");
        }
    }
    if (!nodes.contains(options.coordinator_node)) fail("coordinator node is absent");
    std::set<std::uint32_t> ranks;
    std::set<std::pair<std::uint32_t, int>> devices;
    for (const auto& rank : options.ranks) {
        if (rank.rank >= options.ranks.size() || !ranks.insert(rank.rank).second)
            fail("global ranks must be unique and cover [0,world_size)");
        if (!nodes.contains(rank.node)) fail("rank refers to an absent node");
        if (rank.device < 0 || !devices.emplace(rank.node, rank.device).second)
            fail("each rank requires a distinct nonnegative node/device pair");
    }
    for (const auto node : nodes)
        if (std::none_of(options.ranks.begin(), options.ranks.end(),
                         [node](const auto& rank) { return rank.node == node; }))
            fail("node has no ranks");
}

} // namespace ninfer
