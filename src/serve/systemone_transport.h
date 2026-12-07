#pragma once

#include <httplib.h>
#include <string_view>

namespace ninfer::serve {

inline constexpr std::size_t kSystemOneMaxBodyBytes = 32U << 20;

inline httplib::Server::HandlerResponse systemone_content_coding(
    std::string_view path, const httplib::Request& req, httplib::Response& res) {
    using Outcome = httplib::Server::HandlerResponse;
    if (req.method != "POST" || path != "/v1/systemone" || !req.has_header("Content-Encoding")) {
        return Outcome::Unhandled;
    }
    const auto coding = req.get_header_value("Content-Encoding");
    if (req.get_header_value_count("Content-Encoding") == 1 &&
        (httplib::detail::case_ignore::equal(coding, "identity") ||
         httplib::detail::is_zlib_encoding(coding) || httplib::detail::is_zstd_encoding(coding))) {
        return Outcome::Unhandled;
    }
    res.status = 415;
    res.set_content(R"({"error":{"message":"Expected a single gzip, x-gzip, zstd or deflate content coding."}})",
                    "application/json");
    return Outcome::Handled;
}

} // namespace ninfer::serve
