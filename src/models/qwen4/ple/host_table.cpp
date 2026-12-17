#include "qwen4/ple/host_table.h"

#include "ninfer/core/buffer.h"
#include "ninfer/core/q8_row.h"
#include "ninfer/hash.h"

#include <algorithm>
#include <bit>
#include <cerrno>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>

namespace ninfer::models::qwen4::ple {
namespace {

using Clock          = std::chrono::steady_clock;
constexpr int kSeals = F_SEAL_WRITE | F_SEAL_GROW | F_SEAL_SHRINK | F_SEAL_SEAL;

int checked(int result, const char* operation) {
    if (result < 0) throw std::system_error(errno, std::generic_category(), operation);
    return result;
}

struct Fd {
    int value;

    explicit Fd(int fd) : value(fd) {}

    ~Fd() { ::close(value); }

    Fd(const Fd&)            = delete;
    Fd& operator=(const Fd&) = delete;
};

struct Unmap {
    std::size_t bytes = 0;

    void operator()(std::byte* p) const noexcept { ::munmap(p, bytes); }
};

using Mapping = std::unique_ptr<std::byte, Unmap>;

Mapping map_table(int fd, std::size_t bytes, int protection) {
    void* p = ::mmap(nullptr, bytes, protection, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map PLE table");
    return Mapping(static_cast<std::byte*>(p), Unmap{bytes});
}

void wait_readable(int fd, Clock::time_point deadline) {
    pollfd pfd{fd, POLLIN, 0};
    for (;;) {
        const auto ms =
            std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (ms <= 0) throw std::runtime_error("PLE node sharing timed out");
        const auto n = ::poll(&pfd, 1, static_cast<int>(std::min<long long>(ms, INT_MAX)));
        if (n > 0) return;
        if (n < 0 && errno != EINTR) checked(n, "poll PLE socket");
    }
}

void check_peer(int fd) {
    ucred creds{};
    socklen_t len = sizeof(creds);
    checked(::getsockopt(fd, SOL_SOCKET, SO_PEERCRED, &creds, &len), "PLE peer credentials");
    if (creds.uid != ::geteuid()) throw std::runtime_error("PLE peer UID mismatch");
}

struct RightsMessage {
    char byte{};
    iovec data{&byte, sizeof(byte)};
    alignas(cmsghdr) std::byte control[CMSG_SPACE(sizeof(int))]{};
    msghdr msg{nullptr, 0, &data, 1, control, sizeof(control), 0};

    void send(int socket, int fd) {
        auto* c       = CMSG_FIRSTHDR(&msg);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type  = SCM_RIGHTS;
        c->cmsg_len   = CMSG_LEN(sizeof(fd));
        std::memcpy(CMSG_DATA(c), &fd, sizeof(fd));
        checked(static_cast<int>(::sendmsg(socket, &msg, MSG_NOSIGNAL)), "send PLE descriptor");
    }

    Fd receive(int socket) {
        const auto n = ::recvmsg(socket, &msg, MSG_CMSG_CLOEXEC);
        std::vector<int> fds;
        struct FdGuard {
            std::vector<int>& list;
            ~FdGuard() {
                for (int fd : list) {
                    if (fd >= 0) { ::close(fd); }
                }
            }
        } guard{fds};
        if (n >= 0) {
            for (auto* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
                if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
                    c->cmsg_len >= CMSG_LEN(sizeof(int))) {
                    const std::size_t payload = c->cmsg_len - CMSG_LEN(0);
                    const std::size_t count   = payload / sizeof(int);
                    for (std::size_t i = 0; i < count; ++i) {
                        int fd = -1;
                        std::memcpy(&fd, CMSG_DATA(c) + i * sizeof(int), sizeof(fd));
                        if (fd >= 0) { fds.push_back(fd); }
                    }
                }
            }
        }
        checked(static_cast<int>(n), "receive PLE descriptor");
        if (n != 1 || fds.size() != 1U || (msg.msg_flags & MSG_CTRUNC))
            throw std::runtime_error("invalid PLE descriptor message");
        const int result = fds.front();
        fds.front()      = -1;
        return Fd(result);
    }
};

void validate_q8_shard_scales(const LookupParameters& params, const TableShardMeta& shard,
                              const std::byte* shard_base) {
    const auto& g = shard.geometry;
    for (std::uint32_t r = 0; r < shard.rows; ++r) {
        const std::byte* scales = nullptr;
        if (g.rows_per_page) {
            scales = shard_base + weight_paged_row_offset(g, r) + params.row_width;
        } else if (g.layout == QuantLayout::RowSplit) {
            scales = shard_base + g.scale_offset +
                     static_cast<std::size_t>(r) * g.scale_row_bytes;
        } else {
            throw std::invalid_argument("unsupported Q8_G32_FP16 PLE layout");
        }
        if (!validate_q8_g32_scales(scales, params.row_width)) {
            throw std::invalid_argument("Host PLE Q8_G32_FP16 table contains non-finite scale");
        }
    }
}

void load_table(const artifact::Reader& reader, const LookupParameters& params, std::byte* base) {
    // Include the per-shard LUTs in the same immutable node allocation as the encoded shards.
    if (params.format == QType::NF4_G16_E4M3FN) {
        for (const auto& shard : params.shards) {
            const auto lut = make_nf4_bf16_lut(shard.divisor);
            std::memcpy(base, &lut, sizeof(lut));
            base += sizeof(lut);
        }
    }
    for (const auto& shard : params.shards) {
        reader.read_into(reader.directory().tensor(shard.object).offset,
                         {base, shard.geometry.bytes});
        if (params.format == QType::Q8_G32_FP16) {
            validate_q8_shard_scales(params, shard, base);
        }
        base += shard.geometry.bytes;
    }
}

Mapping share_table(const artifact::Reader& reader, const LookupParameters& params,
                    PleNodeSharingInfo node, std::string_view key, std::size_t bytes,
                    std::chrono::milliseconds timeout) {
    if (key.empty()) throw std::invalid_argument("multi-rank Host PLE needs a shared_table_key");
    Hasher128 hash;
    hash.update(key);
    hash.update(reader.artifact_id());
    hash.update_value(node.loader_global_rank);
    hash.update_value(::geteuid());
    const auto name = hash.finish();
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    std::memcpy(addr.sun_path + 1, &name, sizeof(name)); // abstract namespace
    constexpr socklen_t len = offsetof(sockaddr_un, sun_path) + 1 + sizeof(name);
    const auto* address     = reinterpret_cast<const sockaddr*>(&addr);
    const Fd socket(checked(::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0),
                            "create PLE socket"));
    const auto deadline = Clock::now() + timeout;
    if (!node.is_node_ple_loader) {
        while (::connect(socket.value, address, len) < 0) {
            if (errno != ECONNREFUSED && errno != EAGAIN && errno != EINTR)
                checked(-1, "connect PLE socket");
            if (Clock::now() >= deadline) throw std::runtime_error("PLE loader unavailable");
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        check_peer(socket.value);
        wait_readable(socket.value, deadline);
        const Fd table = RightsMessage{}.receive(socket.value);

        struct stat st {};

        checked(::fstat(table.value, &st), "stat PLE descriptor");
        const int seals = checked(::fcntl(table.value, F_GET_SEALS), "inspect PLE seals");
        if (st.st_size != static_cast<off_t>(bytes) || (seals & kSeals) != kSeals)
            throw std::runtime_error("inconsistent shared PLE table");
        return map_table(table.value, bytes, PROT_READ);
    }

    checked(::bind(socket.value, address, len), "bind PLE socket");
    checked(::listen(socket.value, SOMAXCONN), "listen PLE socket");
    const Fd writable(
        checked(::memfd_create("ninfer-ple", MFD_CLOEXEC | MFD_ALLOW_SEALING), "create PLE memfd"));
    checked(::ftruncate(writable.value, static_cast<off_t>(bytes)), "size PLE memfd");
    {
        auto mapped = map_table(writable.value, bytes, PROT_READ | PROT_WRITE);
        load_table(reader, params, mapped.get());
    }
    checked(::fcntl(writable.value, F_ADD_SEALS, kSeals), "seal PLE table");
    const auto path = "/proc/self/fd/" + std::to_string(writable.value);
    const Fd readonly(checked(::open(path.c_str(), O_RDONLY | O_CLOEXEC), "reopen PLE table"));
    auto mapped = map_table(readonly.value, bytes, PROT_READ);
    for (std::uint32_t i = 1; i < node.node_ple_ranks; ++i) {
        wait_readable(socket.value, deadline);
        const Fd peer(
            checked(::accept4(socket.value, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK),
                    "accept PLE peer"));
        check_peer(peer.value);
        RightsMessage{}.send(peer.value, readonly.value);
    }
    return mapped;
}

} // namespace

namespace detail {

EncodedRow locate_row(const LookupParameters& params, std::uint32_t global_row) {
    const auto index  = params.shard_index(global_row);
    const auto& shard = params.shards[index];
    const auto& g     = shard.geometry;
    const auto row    = global_row - shard.row_begin;
    if (g.rows_per_page) return {index, weight_paged_row_offset(g, row), g.row_bytes};
    if (g.layout == QuantLayout::RowSplit)
        return {index, row * g.code_bytes_per_row, params.row_width,
                g.scale_offset + row * g.scale_row_bytes, params.row_width / 32U * 2U};
    return {index, row * g.code_bytes_per_row, g.code_bytes_per_row};
}

void decode_row(QType format, std::span<const std::byte> encoded, const std::byte* split_scales,
                const Nf4Bf16Lut* lut, std::span<std::uint16_t> output) {
    if (format == QType::NF4_G16_E4M3FN) {
        decode_nf4_row(encoded, *lut, output);
    } else if (format == QType::BF16) {
        std::memcpy(output.data(), encoded.data(), output.size_bytes());
    } else if (format == QType::Q8_G32_FP16) {
        if (split_scales) {
            decode_q8_g32_row_validated(encoded.data(), split_scales, output);
        } else {
            decode_q8_g32_row_validated(encoded, output);
        }
    } else {
        throw std::invalid_argument("invalid PLE row format");
    }
}

} // namespace detail

struct HostTable::Impl {
    LookupParameters params;
    HostBuffer local;
    Mapping shared;
    const Nf4Bf16Lut* luts = nullptr;
    std::vector<const std::byte*> shards;

    Impl(const artifact::Reader& reader, const LookupParameters& p, PleNodeSharingInfo node,
         std::string_view key, std::chrono::milliseconds timeout)
        : params(p) {
        const auto lut_bytes =
            p.format == QType::NF4_G16_E4M3FN ? p.shards.size() * sizeof(Nf4Bf16Lut) : 0;
        const auto bytes = p.total_table_bytes() + lut_bytes;
        if (!bytes) throw std::invalid_argument("empty PLE table");
        if (node.node_ple_ranks <= 1) {
            local = HostBuffer(bytes);
            load_table(reader, params, local.data());
        } else {
            shared = share_table(reader, params, node, key, bytes, timeout);
        }
        const auto* base = shared ? shared.get() : local.data();
        if (lut_bytes) luts = reinterpret_cast<const Nf4Bf16Lut*>(base);
        base += lut_bytes;
        for (const auto& shard : params.shards) {
            shards.push_back(base);
            base += shard.geometry.bytes;
        }
    }
};

HostTable::HostTable(const artifact::Reader& reader, const LookupParameters& p,
                     PleNodeSharingInfo node, std::string_view key,
                     std::chrono::milliseconds timeout)
    : impl_(std::make_unique<Impl>(reader, p, node, key, timeout)) {}

HostTable::~HostTable() = default;

const LookupParameters& HostTable::parameters() const noexcept { return impl_->params; }

void HostTable::decode_row(std::uint32_t global_row, std::span<std::uint16_t> out) const {
    if (out.size() != parameters().row_width)
        throw std::invalid_argument("invalid PLE output width");
    const auto row   = detail::locate_row(parameters(), global_row);
    const auto* base = impl_->shards[row.shard];
    detail::decode_row(parameters().format, {base + row.offset, row.bytes},
                       row.scale_bytes ? base + row.scale_offset : nullptr,
                       impl_->luts ? impl_->luts + row.shard : nullptr, out);
}

RowDecoder::RowDecoder(const HostTable& table, TokenId eos, std::uint32_t workers)
    : table_(table), hasher_(table.parameters().hash, eos), errors_(workers) {
    if (!workers) throw std::invalid_argument("PLE requires at least one decoder worker");
    if (workers > 1) team_ = std::make_unique<TaskPool>(TaskPoolOptions{workers - 1, 1, {}, {}});
}

void RowDecoder::decode(TokenBatch batch, std::span<std::uint16_t> output,
                        const std::atomic<bool>& cancelled) {
    batch.validate();
    if (output.size() != batch.ids.size() * table_.parameters().embedding_elements())
        throw std::invalid_argument("invalid Host PLE output size");

    struct Job {
        RowDecoder& decoder;
        TokenBatch batch;
        std::span<std::uint16_t> output;
        const std::atomic<bool>& cancelled;
    } job{*this, batch, output, cancelled};

    const auto run = [](void* p, std::uint32_t rank, std::uint32_t size) noexcept {
        auto& j            = *static_cast<Job*>(p);
        auto& self         = j.decoder;
        const auto& params = self.table_.parameters();
        const auto n       = j.batch.ids.size();
        const auto width   = params.row_width;
        try {
            for (auto i = rank * n / size; i < (rank + 1) * n / size; ++i) {
                if (j.cancelled.load(std::memory_order_relaxed)) return;
                auto dst =
                    j.output.subspan(i * params.embedding_elements(), params.embedding_elements());
                HeadRows rows;
                if (!self.hasher_.rows(j.batch, i, rows)) {
                    std::ranges::fill(dst, 0);
                    continue;
                }
                for (std::size_t h = 0; h < kHeads; ++h)
                    self.table_.decode_row(rows[h], dst.subspan(h * width, width));
            }
        } catch (...) { self.errors_[rank] = std::current_exception(); }
    };
    std::ranges::fill(errors_, nullptr);
    const auto active = std::min(errors_.size(), batch.ids.size());
    if (active > 1 && batch.ids.size() >= 16U)
        team_->run_team(static_cast<std::uint32_t>(active), run, &job);
    else
        run(&job, 0, 1);
    for (const auto& error : errors_)
        if (error) std::rethrow_exception(error);
}

} // namespace ninfer::models::qwen4::ple
