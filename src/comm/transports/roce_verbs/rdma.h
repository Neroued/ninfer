#pragma once

#include "comm/transports/roce_verbs/protocol.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace ninfer::comm::roce {

struct Port {
    std::string device;
    std::uint8_t port       = 0;
    std::uint8_t link_layer = 0; // IBV_LINK_LAYER_ETHERNET or IBV_LINK_LAYER_INFINIBAND
    std::uint16_t lid       = 0; // non-zero for InfiniBand
    std::uint32_t gid_index = 0;
    std::uint32_t network   = 0;
    std::uint32_t mask      = 0;
    std::uint32_t ipv4      = 0;
    int pcie_common_depth   = 0;
    int numa_node           = -1;
    bool same_numa          = true;
    bool is_bonded          = false;
    std::array<std::byte, 16> gid{};
};

struct PortDiscoveryOptions {
    int device_id                 = -1;
    std::vector<std::string> hcas{};
    int forced_gid_index          = -1;
    bool allow_infiniband         = true;
    bool prefer_closest_pcie_tier = true;
};

[[nodiscard]] std::vector<Port> discover_ports(const PortDiscoveryOptions& opts = {});

struct WindowLocation {
    const std::byte* gpu_address = nullptr;
    std::uint32_t direct_id      = 0; // Set only after both peers registered their MRs.
    std::uint64_t offset         = 0;
};

class Link {
public:
    Link(std::int32_t device_id, model::GroupId group_id, unsigned rank, unsigned capacity,
         unsigned slots, unsigned lanes, bool enable_direct_windows, std::span<const Port> ports);
    ~Link();

    Link(const Link&)            = delete;
    Link& operator=(const Link&) = delete;

    [[nodiscard]] std::vector<std::byte> local_endpoint() const;
    void connect(std::span<const std::byte> remote_endpoint);

    // C3: Collective symmetric window registration (must be called in matching order on both ranks
    // after connect() and progress thread start).
    [[nodiscard]] SymmetricWindowHandle register_window(MemorySpan local_span);
    void unregister_window(SymmetricWindowHandle handle) noexcept;
    [[nodiscard]] WindowLocation lookup_window(const void* ptr, std::size_t bytes) const;

    [[nodiscard]] DeviceView device_view() const noexcept;
    [[nodiscard]] unsigned rails() const noexcept;
    [[nodiscard]] bool is_connected() const noexcept;

    // Invoked strictly by the single dedicated RoceProgressEngine thread (never calls CUDA).
    void progress();
    [[nodiscard]] bool pending() const noexcept;
    void signal_abort() noexcept;
    void close() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// C5: Dedicated high-frequency pinned progress engine with lock-free active spin before idle park.
class RoceProgressEngine {
public:
    explicit RoceProgressEngine(std::shared_ptr<std::atomic<bool>> stop);
    ~RoceProgressEngine();

    RoceProgressEngine(const RoceProgressEngine&)            = delete;
    RoceProgressEngine& operator=(const RoceProgressEngine&) = delete;

    void attach(Link& link);
    void detach(Link& link) noexcept;
    void drain(Link& small, Link& bulk, std::chrono::steady_clock::time_point deadline);
    [[nodiscard]] std::exception_ptr async_error() const noexcept;
    void ensure_started();
    void set_active(bool active) noexcept;
    void wake() noexcept;
    void check();
    void stop() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Process-wide shared progress engine for roce_verbs links.
[[nodiscard]] RoceProgressEngine& shared_progress_engine();

} // namespace ninfer::comm::roce
