#include "serve/systemone_transport.h"

#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

int main() {
    httplib::Server server;
    server.set_payload_max_length(8192);
    server.set_payload_max_length_for_path("/v1/systemone", 2048);
    server.set_pre_routing_handler([](const auto& req, auto& res) {
        return ninfer::serve::systemone_content_coding(req.path, req, res);
    });
    const auto echo = [](const httplib::Request& req, httplib::Response& res) {
        res.set_content(req.body, "application/octet-stream");
    };
    server.Post("/v1/systemone", echo);
    server.Post("/other", echo);
    const int port = server.bind_to_any_port("127.0.0.1");
    if (port <= 0) { return 1; }
    std::thread listener([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    int failed = 0;
    try {
        httplib::Client client("127.0.0.1", port);
        client.set_read_timeout(5, 0);
        const auto check = [&](const char* path, const httplib::Headers& headers,
                               const std::string& body, int status, const std::string& decoded) {
            const auto response = client.Post(path, headers, body, "application/json");
            if (!response || response->status != status || (status == 200 && response->body != decoded)) {
                throw std::runtime_error(std::string(path) + ": expected " + std::to_string(status) +
                                         ", got " + (response ? std::to_string(response->status) : "no response"));
            }
        };
        const auto zstd = [](const std::string& value) {
            std::string out(ZSTD_compressBound(value.size()), '\0');
            const auto n = ZSTD_compress(out.data(), out.size(), value.data(), value.size(), 1);
            if (ZSTD_isError(n)) { throw std::runtime_error("zstd fixture failed"); }
            out.resize(n);
            return out;
        };
        const std::string sample(2048, 'x');
        check("/v1/systemone", {{"Content-Encoding", "zstd"}}, zstd(sample), 200, sample);
        const std::string oversized(2049, 'x');
        check("/v1/systemone", {{"Content-Encoding", "zstd"}}, zstd(oversized), 413, {});
        check("/v1/systemone", {}, oversized, 413, {});
        check("/other", {{"Content-Encoding", "zstd"}}, zstd(oversized), 200, oversized);
        check("/v1/systemone", {{"Content-Encoding", "zstd, gzip"}}, "{}", 415, {});
        check("/v1/systemone", {{"Content-Encoding", "identity"}, {"Content-Encoding", "gzip"}}, "{}", 415, {});
        check("/v1/systemone", {{"Content-Encoding", "br"}}, "{}", 415, {});
        check("/v1/systemone", {{"Content-Encoding", "identity"}}, "{}", 200, "{}");
        // gzip.compress(b'{}', mtime=0).
        const std::string gzip("\x1f\x8b\x08\x00\x00\x00\x00\x00\x02\x03\xab\xae\x05\x00\x43\xbf\xa6\xa3\x02\x00\x00\x00", 22);
        check("/v1/systemone", {{"Content-Encoding", "gzip"}}, gzip, 200, "{}");
        check("/v1/systemone", {{"Content-Encoding", "X-GZIP"}}, gzip, 200, "{}");
        const std::string deflate("\x78\x9c\xab\xae\x05\x00\x01\x75\x00\xf9", 10);
        check("/v1/systemone", {{"Content-Encoding", "deflate"}}, deflate, 200, "{}");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        failed = 1;
    }
    server.stop();
    listener.join();
    return failed;
}
