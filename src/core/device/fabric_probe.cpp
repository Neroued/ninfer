#include "ninfer/core/device.h"
#include "cuda_bridge.h"

#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace ninfer {
namespace {

namespace fs = std::filesystem;

std::string canonical_path(const fs::path& p) {
    std::error_code ec;
    const auto out = fs::canonical(p, ec);
    return ec ? std::string{} : out.string();
}

std::string format_uuid_hex32(const cudaUUID_t& uuid) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(32U);
    for (const char raw : uuid.bytes) {
        const auto b = static_cast<unsigned char>(raw);
        out.push_back(kHex[b >> 4U]);
        out.push_back(kHex[b & 0x0FU]);
    }
    return out;
}

std::string query_pci_bus_id(int device_id) {
    char buf[64]{};
    if (cudaDeviceGetPCIBusId(buf, sizeof(buf), device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        return {};
    }
    std::string id(buf);
    for (char& c : id) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
    return id;
}

int read_sysfs_numa_node(const fs::path& dev_path) {
    std::ifstream f(dev_path / "numa_node");
    int node = -1;
    if (f >> node) { return node; }
    return -1;
}

bool detect_translated_iommu_no_pt() {
    std::ifstream cmdline("/proc/cmdline");
    bool enabled     = false;
    bool passthrough = false;
    for (std::string opt; cmdline >> opt;) {
        if (opt == "amd_iommu=on" || opt == "intel_iommu=on") { enabled = true; }
        if (opt == "iommu=pt" || opt == "iommu.passthrough=1") { passthrough = true; }
    }
    return enabled && !passthrough;
}

DeviceFabricInfo probe_device_fabric_uncached(std::int32_t device_id) {
    if (device_id < 0) {
        throw std::invalid_argument("probe_device_fabric requires non-negative device_id");
    }

    DeviceFabricInfo info{};
    info.device_id              = device_id;
    info.host                   = query_local_host_identity();
    info.wsl2_wddm              = (::access("/dev/dxg", F_OK) == 0);
    info.translated_iommu_no_pt = detect_translated_iommu_no_pt();

    int dev_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&dev_count));
    if (device_id >= dev_count) {
        throw std::out_of_range("probe_device_fabric: device_id out of range");
    }

    cudaDeviceProp props{};
    CUDA_CHECK(cudaGetDeviceProperties(&props, device_id));
    info.gpu_uuid   = format_uuid_hex32(props.uuid);
    info.pci_bus_id = query_pci_bus_id(device_id);
    if (!info.pci_bus_id.empty()) {
        const fs::path pci_dir = fs::path("/sys/bus/pci/devices") / info.pci_bus_id;
        info.pci_sysfs_path    = canonical_path(pci_dir);
        info.numa_node         = read_sysfs_numa_node(pci_dir);
    }

    // Build deterministic P2P clique ID across all visible GPUs bidirectionally reachable via P2P.
    std::vector<std::string> reachable_uuids;
    reachable_uuids.push_back(info.gpu_uuid);
    for (int peer = 0; peer < dev_count; ++peer) {
        if (peer == device_id) { continue; }
        int fwd = 0;
        int rev = 0;
        if (cudaDeviceCanAccessPeer(&fwd, device_id, peer) == cudaSuccess &&
            cudaDeviceCanAccessPeer(&rev, peer, device_id) == cudaSuccess &&
            fwd != 0 && rev != 0) {
            cudaDeviceProp pprops{};
            if (cudaGetDeviceProperties(&pprops, peer) == cudaSuccess) {
                reachable_uuids.push_back(format_uuid_hex32(pprops.uuid));
            }
        } else {
            (void)cudaGetLastError();
        }
    }
    info.p2p_clique_id = compute_p2p_clique_id(reachable_uuids);

    // Scan /sys/class/infiniband and score every HCA by PCIe common depth & NUMA affinity.
    std::error_code ec;
    for (fs::directory_iterator it("/sys/class/infiniband", ec), end; !ec && it != end;
         it.increment(ec)) {
        RdmaHcaAffinity h{};
        h.device_name       = it->path().filename().string();
        h.pci_sysfs_path    = canonical_path(it->path() / "device");
        h.numa_node         = read_sysfs_numa_node(it->path() / "device");
        h.pcie_common_depth = sysfs_common_path_depth(h.pci_sysfs_path, info.pci_sysfs_path);
        h.same_numa =
            (info.numa_node >= 0 && h.numa_node >= 0) ? (info.numa_node == h.numa_node) : true;
        h.is_bonded = (h.device_name.find("_bond_") != std::string::npos);
        info.rdma_hcas.push_back(std::move(h));
    }
    std::sort(info.rdma_hcas.begin(), info.rdma_hcas.end(),
              [](const RdmaHcaAffinity& a, const RdmaHcaAffinity& b) {
                  return std::tuple(a.is_bonded, !a.same_numa, -a.pcie_common_depth, a.device_name) <
                         std::tuple(b.is_bonded, !b.same_numa, -b.pcie_common_depth, b.device_name);
              });

    return info;
}

} // namespace

const DeviceFabricInfo& probe_device_fabric(std::int32_t device_id) {
    static std::mutex mu;
    static std::map<std::int32_t, DeviceFabricInfo> cache;
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(device_id);
    if (it != cache.end()) { return it->second; }
    auto [ins, _] = cache.emplace(device_id, probe_device_fabric_uncached(device_id));
    return ins->second;
}

Locality derive_default_locality(const DeviceFabricInfo& fabric) noexcept {
    Locality loc{};
    loc.node_id   = derive_host_node_id(fabric.host.boot_id);
    loc.domain_id = 0U;
    loc.clique_id = fabric.p2p_clique_id;
    loc.numa_node = (fabric.numa_node >= 0) ? static_cast<std::uint32_t>(fabric.numa_node) : 0U;
    return loc;
}

} // namespace ninfer
