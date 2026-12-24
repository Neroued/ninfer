// Two-process PP and graph-capable EP transport on a single physical GPU. Each
// endpoint has its own CUDA context. Only test binaries register this plugin.
#include "cuda_bridge.h"
#include "ninfer/core/buffer.h"
#include "ninfer/core/device.h"
#include "ninfer/comm/collective.h"
#include "ninfer/core/transfer.h"

#include <atomic>
#include <bit>
#include <cstring>
#include <deque>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace ninfer::test {
thread_local std::vector<std::vector<std::byte>> sent_payloads;
}

namespace {
using namespace ninfer;
constexpr auto kName = "synthetic_loopback";

struct LoopbackGroup final : comm::CollectiveGroup {
    comm::CommGroupCreateParams params;
    int fd = -1;

    explicit LoopbackGroup(const comm::CommGroupCreateParams& p) : params(p) {
        fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) throw std::runtime_error("socket failed");
    }

    ~LoopbackGroup() override { ::close(fd); }

    std::string_view backend_name() const noexcept override { return kName; }

    model::GroupId group_id() const noexcept override { return params.description.id; }

    std::uint32_t rank() const noexcept override { return params.local_group_rank; }

    std::uint32_t size() const noexcept override { return 2; }

    StreamDomain stream_domain() const noexcept override {
        return params.description.stream_domain;
    }

    Locality locality() const noexcept override { return params.locality; }

    model::GroupFabricProfile fabric_profile() const noexcept override {
        return params.description.fabric;
    }

    comm::SymmetricWindowHandle register_window(MemorySpan s) override { return {1, s}; }

    void unregister_window(comm::SymmetricWindowHandle) noexcept override {}

    std::vector<std::byte> local_endpoint() override {
        if (rank()) return {};
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        socklen_t len   = sizeof(addr);
        if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr.sun_family)) ||
            getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len) || listen(fd, 1))
            throw std::runtime_error("loopback bind failed");
        auto* first = reinterpret_cast<std::byte*>(&addr);
        return {first, first + len};
    }

    void connect(std::span<const std::vector<std::byte>> endpoints,
                 std::chrono::steady_clock::time_point) override {
        if (!rank()) {
            int peer = accept(fd, nullptr, nullptr);
            if (peer < 0) throw std::runtime_error("loopback accept failed");
            ::close(fd);
            fd = peer;
        } else if (::connect(fd, reinterpret_cast<const sockaddr*>(endpoints[0].data()),
                             endpoints[0].size())) {
            throw std::runtime_error("loopback connect failed");
        }
        const timeval timeout{10, 0};
        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)))
            throw std::runtime_error("loopback timeout setup failed");
    }

    void transfer(bool sender, ConstMemorySpan src, MemorySpan dst, const ExecutionView& exec) {
        const auto bytes = sender ? src.bytes : dst.bytes;
        std::vector<std::byte> message(sizeof(bytes) + bytes);
        MemorySpan host{message.data() + sizeof(bytes), bytes};
        if (sender) {
            std::memcpy(message.data(), &bytes, sizeof(bytes));
            copy_bytes(host, src, exec);
            if (rank() == 0) test::sent_payloads.emplace_back(host.data, host.data + bytes);
        }
        std::size_t off = 0;
        while (off < message.size()) {
            auto n = sender ? send(fd, message.data() + off, message.size() - off, MSG_NOSIGNAL)
                            : recv(fd, message.data() + off, message.size() - off, 0);
            if (n <= 0) throw std::runtime_error("loopback transfer failed");
            off += n;
        }
        if (!sender) {
            if (std::memcmp(message.data(), &bytes, sizeof(bytes)))
                throw std::runtime_error("pipeline transfer extent mismatch");
            copy_bytes(dst, host, exec);
        }
    }

    // The graph includes the communication itself. The two ranks run in separate worker
    // processes, so a stream callback can exchange pinned host data without calling CUDA.
    // This group is used on one compute stream only, including all graph replays.
    struct Round {
        LoopbackGroup* group;
        comm::CollectiveCall call;
        std::size_t bytes;
    };

    std::deque<Round> rounds;
    PinnedHostBuffer staging{2U << 20};
    std::atomic<bool> failed = false;

    std::exception_ptr async_error() const noexcept override {
        if (failed.load()) return std::make_exception_ptr(std::runtime_error("EP loopback failed"));
        return {};
    }

    void run(const Round& round) {
        const auto n = round.bytes;
        auto* local  = staging.data() + rank() * n;
        auto* peer   = staging.data() + (1 - rank()) * n;
        for (unsigned sender : {0U, 1U}) {
            std::size_t off = 0;
            while (off < n) {
                const auto len = rank() == sender ? send(fd, local + off, n - off, MSG_NOSIGNAL)
                                                  : recv(fd, peer + off, n - off, 0);
                if (len <= 0) {
                    failed.store(true);
                    return;
                }
                off += len;
            }
        }
        if (round.call.operation == comm::Collective::AllGather) return;
        if (round.call.dtype == DType::U32) {
            auto* values = reinterpret_cast<std::uint32_t*>(staging.data());
            for (std::size_t i = 0; i < n / 4; ++i) values[i] += values[i + n / 4];
        } else {
            const auto to_float = [](std::uint16_t x) {
                return std::bit_cast<float>(std::uint32_t{x} << 16);
            };
            auto* values = reinterpret_cast<std::uint16_t*>(staging.data());
            for (std::size_t i = 0; i < n / 2; ++i) {
                const auto sum  = to_float(values[i]) + to_float(values[i + n / 2]);
                const auto bits = std::bit_cast<std::uint32_t>(sum);
                values[i] =
                    static_cast<std::uint16_t>((bits + 0x7FFFU + ((bits >> 16) & 1U)) >> 16);
            }
        }
    }

    void enqueue(const comm::CollectiveCall& call, ConstMemorySpan src, MemorySpan dst,
                 const ExecutionView* exec, comm::CommExecutionHint) override {
        using Op = comm::Collective;
        if (call.operation == Op::Broadcast) {
            transfer(rank() == call.root, src, dst, *exec);
            return;
        }
        const auto n = src.bytes;
        if (2 * n > staging.size() ||
            !((call.operation == Op::AllGather && dst.bytes == 2 * n) ||
              (call.reduction == comm::Reduction::Sum &&
               (call.dtype == DType::BF16 || call.dtype == DType::U32) &&
               ((call.operation == Op::AllReduce && dst.bytes == n) ||
                (call.operation == Op::ReduceScatter && 2 * dst.bytes == n)))))
            throw std::logic_error("unexpected EP loopback operation");
        copy_bytes_async(staging.span().subspan(rank() * n, n), src, *exec);
        auto& round = rounds.emplace_back(this, call, n);
        CUDA_CHECK(cudaLaunchHostFunc(
            cuda_stream_of(*exec),
            [](void* ptr) {
                const auto& r = *static_cast<const Round*>(ptr);
                r.group->run(r);
            },
            &round));
        const auto off = call.operation == Op::ReduceScatter ? rank() * dst.bytes : 0;
        copy_bytes_async(dst, staging.span().subspan(off, dst.bytes), *exec);
    }

    void exchange(std::span<const comm::PeerTransfer> transfers, const ExecutionView* exec,
                  comm::CommExecutionHint) override {
        for (auto& t : transfers) transfer(t.send.bytes != 0, t.send, t.receive, *exec);
    }

    void variable_all_to_all(const comm::DeviceVarlenAllToAll&, const ExecutionView*,
                             comm::CommExecutionHint) override {
        throw std::logic_error("unexpected all-to-all");
    }
};

struct Plugin final : comm::CommBackendPlugin {
    std::string_view name() const noexcept override { return kName; }

    int priority(const comm::CommGroupCreateParams& p) const noexcept override {
        return p.policy.backend_name == name() && p.description.members.size() == 2 ? 1 : -1;
    }

    std::unique_ptr<comm::CollectiveGroup>
    create_group(const comm::CommGroupCreateParams& p) const override {
        return std::make_unique<LoopbackGroup>(p);
    }
};

const auto registered = [] {
    comm::CommBackendRegistry::instance().register_plugin(std::make_shared<Plugin>());
    return true;
}();
} // namespace
