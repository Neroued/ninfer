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

} // namespace

DeviceMemorySnapshot device_memory_snapshot(std::int32_t device_id) {
    DeviceScope scope(device_id);
    DeviceMemorySnapshot snapshot;
    CUDA_CHECK(cudaMemGetInfo(&snapshot.cuda_free_bytes, &snapshot.total_bytes));
    read_system_memory(snapshot);
    int integrated = 0;
    if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device_id) != cudaSuccess) {
        (void)cudaGetLastError();
        integrated = 0;
    }
    bool shared_mem = (integrated != 0);
#if defined(NINFER_TARGET_SPARK)
    shared_mem = true;
#endif
    snapshot.shared_physical_memory = shared_mem;
    return snapshot;
}


} // namespace ninfer
