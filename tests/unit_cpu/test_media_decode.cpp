#include "ninfer/media/acquire.h"

#include <doctest.h>

#include <arpa/inet.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <string>
#include <thread>

namespace {
using namespace ninfer;

class MediaOrigin {
    int listener_ = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    std::jthread worker_;

public:
    std::atomic<int> hits{0};
    std::string url;

    MediaOrigin() {
        sockaddr_in addr{};
        addr.sin_family      = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        REQUIRE(::bind(listener_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        REQUIRE(::listen(listener_, 4) == 0);
        socklen_t len = sizeof(addr);
        REQUIRE(::getsockname(listener_, reinterpret_cast<sockaddr*>(&addr), &len) == 0);
        url     = "http://127.0.0.1:" + std::to_string(ntohs(addr.sin_port));
        worker_ = std::jthread([this] {
            for (;;) {
                const int fd = ::accept(listener_, nullptr, nullptr);
                if (fd < 0) return;
                ++hits;
                char buf[2048]{};
                auto n = ::recv(fd, buf, sizeof(buf), 0);
                if (n > 0) {
                    const std::string_view req(buf, static_cast<std::size_t>(n));
                    std::string_view reply = "200 OK\r\nContent-Length: 3\r\n\r\nabc";
                    if (req.starts_with("GET /redirect "))
                        reply = "302 Found\r\nLocation: /image\r\nContent-Length: 0\r\n\r\n";
                    if (req.starts_with("GET /invalid "))
                        reply = "302 Found\r\nLocation: file:///test\r\nContent-Length: 0\r\n\r\n";
                    if (req.starts_with("GET /error"))
                        reply = "404 Not Found\r\nContent-Length: 0\r\n\r\n";
                    if (req.starts_with("GET /chunked"))
                        reply = "200 OK\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n\r\n";
                    const auto wire = "HTTP/1.1 " + std::string(reply);
                    (void)::send(fd, wire.data(), wire.size(), MSG_NOSIGNAL);
                }
                ::close(fd);
            }
        });
    }

    ~MediaOrigin() {
        ::shutdown(listener_, SHUT_RDWR);
        worker_.join();
        ::close(listener_);
    }
};

TEST_CASE(
    "Media acquisition validates resolved destinations and redirects, budgets and cancellation") {
    MediaOrigin origin;
    using namespace media;
    const auto reject = [](const std::string& uri, const MediaAcquirePolicy& policy,
                           RequestErrorKind kind) {
        try {
            (void)acquire_media(uri, policy);
            FAIL("unexpected media success");
        } catch (const RequestError& ex) {
            CHECK(ex.kind() == kind);
            CHECK(std::string_view(ex.what()).find("secret") == std::string_view::npos);
            CHECK(std::string_view(ex.what()).find("failed to open media file") ==
                  std::string_view::npos);
        }
    };
    reject(origin.url + "/image?secret#secret", {}, RequestErrorKind::InvalidMedia);
    reject("https://127.0.0.1/image?secret", {}, RequestErrorKind::InvalidMedia);
    reject("https://secret:secret@localhost/image?secret", {}, RequestErrorKind::InvalidMedia);
    CHECK(sanitize_media_uri_for_error("https://user:secret@example.com/a?secret#secret") ==
          "https://example.com/a");
    CHECK(origin.hits == 0);
    MediaAcquirePolicy policy{.allow_local_files = false, .allow_private_networks = true};
    const std::vector<std::uint8_t> expected{'a', 'b', 'c'};
    CHECK(acquire_media(origin.url + "/redirect", policy) == expected);
    CHECK(origin.hits == 2);
    CHECK(acquire_media("data:image/png;base64,YWJj", policy) == expected);
    reject(origin.url + "/invalid", policy, RequestErrorKind::InvalidMedia);
    reject(origin.url + "/error?secret#secret", policy, RequestErrorKind::InvalidMedia);
    reject("file:///some/file", policy, RequestErrorKind::InvalidMedia);
    policy.max_bytes = 2;
    for (auto uri :
         {origin.url + "/image", origin.url + "/chunked", std::string("data:;base64,YWJj")})
        reject(uri, policy, RequestErrorKind::MediaBudgetExceeded);
    const int before    = origin.hits;
    policy.is_cancelled = [] { return true; };
    reject(origin.url, policy, RequestErrorKind::Cancelled);
    policy.is_cancelled = {};
    policy.deadline     = std::chrono::steady_clock::now();
    reject(origin.url, policy, RequestErrorKind::Cancelled);
    CHECK(origin.hits == before);
}
} // namespace
