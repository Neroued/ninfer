#include "distributed/shm_control_channel.h"
#include "distributed/shm_ring_layout.h"

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace ninfer::distributed {
namespace {

struct ScmMetaPayload {
    std::size_t ring_capacity_bytes   = 0;
    std::uint32_t broadcast_slots     = 0;
    std::uint32_t max_broadcast_bytes = 0;
    std::uint8_t has_slab             = 0;
};

void wait_socket_ready(int fd, short events, std::chrono::steady_clock::time_point deadline,
                       const char* op) {
    for (;;) {
        const auto now = std::chrono::steady_clock::now();
        if (now >= deadline) throw std::runtime_error(std::string(op) + ": timed out");
        const auto rem = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now);
        pollfd pfd{fd, events, 0};
        const int rc = ::poll(&pfd, 1, static_cast<int>(std::max<std::int64_t>(1, rem.count())));
        if (rc > 0) return;
        if (rc == 0) continue;
        if (errno == EINTR) continue;
        detail::throw_shm_sys(op);
    }
}

} // namespace

void close_shm_transfer_fds(ShmTransferFds& fds) noexcept {
    const auto close_one = [](int& fd) {
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    };
    close_one(fds.ring_fd);
    close_one(fds.slab_fd);
    close_one(fds.c2w_efd);
    close_one(fds.w2c_efd);
    close_one(fds.liveness_fd);
}

void send_shm_transfer_fds(int unix_sock_fd, const ShmTransferFds& fds, int timeout_ms) {
    if (unix_sock_fd < 0 || fds.ring_fd < 0 || fds.c2w_efd < 0 || fds.w2c_efd < 0 ||
        fds.liveness_fd < 0)
        throw std::invalid_argument("send_shm_transfer_fds: invalid descriptor");
    ScmMetaPayload meta{fds.ring_capacity_bytes, fds.broadcast_slots, fds.max_broadcast_bytes,
                        fds.slab_fd >= 0 ? std::uint8_t(1) : std::uint8_t(0)};
    std::array<int, 5> send_list{};
    int count          = 0;
    send_list[count++] = fds.ring_fd;
    send_list[count++] = fds.c2w_efd;
    send_list[count++] = fds.w2c_efd;
    send_list[count++] = fds.liveness_fd;
    if (fds.slab_fd >= 0) send_list[count++] = fds.slab_fd;

    iovec iov{};
    iov.iov_base = &meta;
    iov.iov_len  = sizeof(meta);

    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};
    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = CMSG_SPACE(sizeof(int) * static_cast<std::size_t>(count));

    cmsghdr* cmsg    = CMSG_FIRSTHDR(&msg);
    cmsg->cmsg_level = SOL_SOCKET;
    cmsg->cmsg_type  = SCM_RIGHTS;
    cmsg->cmsg_len   = CMSG_LEN(sizeof(int) * static_cast<std::size_t>(count));
    std::memcpy(CMSG_DATA(cmsg), send_list.data(), sizeof(int) * static_cast<std::size_t>(count));

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        const ssize_t rc = ::sendmsg(unix_sock_fd, &msg, MSG_NOSIGNAL);
        if (rc == static_cast<ssize_t>(sizeof(meta))) return;
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            wait_socket_ready(unix_sock_fd, POLLOUT, deadline, "sendmsg(SCM_RIGHTS)");
            continue;
        }
        detail::throw_shm_sys("sendmsg(SCM_RIGHTS)");
    }
}

ShmTransferFds recv_shm_transfer_fds(int unix_sock_fd, int timeout_ms) {
    if (unix_sock_fd < 0) throw std::invalid_argument("recv_shm_transfer_fds: invalid socket");
    ScmMetaPayload meta{};
    iovec iov{};
    iov.iov_base = &meta;
    iov.iov_len  = sizeof(meta);

    alignas(cmsghdr) char cmsg_buf[CMSG_SPACE(sizeof(int) * 5)]{};
    msghdr msg{};
    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cmsg_buf;
    msg.msg_controllen = sizeof(cmsg_buf);

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1, timeout_ms));
    for (;;) {
        const ssize_t rc = ::recvmsg(unix_sock_fd, &msg, MSG_CMSG_CLOEXEC);
        if (rc == static_cast<ssize_t>(sizeof(meta))) break;
        if (rc == 0) throw std::runtime_error("recvmsg(SCM_RIGHTS): peer closed socket");
        if (rc < 0 && errno == EINTR) continue;
        if (rc < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            wait_socket_ready(unix_sock_fd, POLLIN, deadline, "recvmsg(SCM_RIGHTS)");
            continue;
        }
        detail::throw_shm_sys("recvmsg(SCM_RIGHTS)");
    }

    const int expected = meta.has_slab ? 5 : 4;
    std::array<int, 5> got{-1, -1, -1, -1, -1};
    int found = 0;
    for (cmsghdr* cmsg = CMSG_FIRSTHDR(&msg); cmsg != nullptr; cmsg = CMSG_NXTHDR(&msg, cmsg)) {
        if (cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS) {
            const std::size_t data_bytes = cmsg->cmsg_len - CMSG_LEN(0);
            const int n                  = static_cast<int>(data_bytes / sizeof(int));
            const int copy_n             = std::min(n, 5 - found);
            std::memcpy(got.data() + found, CMSG_DATA(cmsg),
                        sizeof(int) * static_cast<std::size_t>(copy_n));
            found += copy_n;
        }
    }
    if (found < expected) {
        for (int i = 0; i < found; ++i)
            if (got[i] >= 0) ::close(got[i]);
        throw std::runtime_error("recvmsg(SCM_RIGHTS): received fewer descriptors than expected");
    }

    ShmTransferFds out;
    out.ring_fd             = got[0];
    out.c2w_efd             = got[1];
    out.w2c_efd             = got[2];
    out.liveness_fd         = got[3];
    out.slab_fd             = meta.has_slab ? got[4] : -1;
    out.ring_capacity_bytes = meta.ring_capacity_bytes;
    out.broadcast_slots     = meta.broadcast_slots;
    out.max_broadcast_bytes = meta.max_broadcast_bytes;
    return out;
}

} // namespace ninfer::distributed
