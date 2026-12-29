#include "cuda_bridge.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace ninfer {
namespace {

void read_system_memory(DeviceMemorySnapshot& snapshot) {
    std::ifstream input("/proc/meminfo");
    std::string key;
    std::string rest;
    std::uint64_t kib = 0;
    while (input >> key >> kib) {
        std::getline(input, rest);
        if (key == "MemAvailable:") { snapshot.system_available_bytes = kib * 1024; }
        if (key == "MemTotal:") { snapshot.system_total_bytes = kib * 1024; }
        if (snapshot.system_available_bytes != 0 && snapshot.system_total_bytes != 0) { return; }
    }
    throw std::runtime_error("cannot read system memory availability from /proc/meminfo");
}

bool shares_host_memory(std::int32_t device_id) {
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        integrated = 0;
    }
    bool shared_mem = (integrated != 0);
#if defined(NINFER_TARGET_SPARK)
    shared_mem = true;
#endif
    return shared_mem;
}

} // namespace

DeviceMemorySnapshot device_memory_snapshot(std::int32_t device_id) {
    DeviceScope scope(device_id);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    snapshot.shared_physical_memory = shares_host_memory(device_id);
    return snapshot;
}

DeviceMemoryProfile probe_device_memory_profile(std::int32_t device_id) {
    const auto& fabric = probe_device_fabric(device_id);
    const bool unified = shares_host_memory(device_id);
    DeviceMemorySnapshot mem{};
    if (unified) { read_system_memory(mem); }
    auto profile = unified ? DeviceMemoryProfile::unified_soc(mem.system_total_bytes)
                 : fabric.wsl2_wddm ? DeviceMemoryProfile::wsl2_wddm_discrete()
                                    : DeviceMemoryProfile::dedicated_discrete();
    profile.host_node_id = derive_host_node_id(fabric.host.boot_id);
    profile.device_uuid  = fabric.gpu_uuid;
    return profile;
}

} // namespace ninfer
